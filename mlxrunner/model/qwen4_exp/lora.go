package qwen4_exp

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"hash/fnv"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
)

// Runtime LoRA adapters (OLLAMA_QWEN4_LORA).
//
// As for Inkling 2 (inkling2/lora.go), an adapter is never merged into the
// checkpoint: each targeted projection gains an unmerged low-rank side path,
// y = W·x + s·B(A·x), computed in BF16, so the published weights keep their
// stored precision. Requests opt in per request (api.Options.Adapter); the
// runner stamps the adapter on every batch row through Batch.Layout and salts
// the request's prefix-cache keys. Rows without an adapter skip every side
// path, so a request without one is bit-identical to a build without
// adapters.
//
// Adapters are either PEFT directories (adapter_config.json +
// adapter_model.safetensors) or standalone q4lora .safetensors files (which
// carry "__metadata__.q4lora" and may adapt linear_attn, self_attn,
// mlp.shared_expert, and shared_h routed mlp.experts.{gu_A,gu_B,dn_A,dn_B}).
// Routed-expert LoRA slices stay on SSD and stream straight into paired BF16
// slots locked 1:1 with expertSlots so every active expert gets exact BF16
// LoRA math without 4-bit re-quantization loss. The MTP head is never adapted.

// loraPair is one projection's side path: x[.., in] @ A [in, r] @ B [r, out].
// The adapter's scale is folded into B.
type loraPair struct {
	A, B *mlx.Array
}

func (p *loraPair) rank() int { return p.A.Dim(1) }

// adapterLayout is the Batch.Layout value of a row that runs one or more
// runtime adapters (e.g. "pi" or composed "pi+unbound:0.8").
type adapterLayout struct {
	id     int
	ids    []int
	scales []float32
	name   string
}

func (l adapterLayout) scaleFor(id int) (float32, bool) {
	if len(l.ids) == 0 {
		if l.id != 0 && l.id == id {
			return 1, true
		}
		return 0, false
	}
	for i, got := range l.ids {
		if got == id {
			if i < len(l.scales) {
				return l.scales[i], true
			}
			return 1, true
		}
	}
	return 0, false
}

// uniformAdapterScale reports whether every row of b activates adapter id with
// the same scale (used by routed-expert LoRA).
func uniformAdapterScale(b *batch.Batch, id int) (float32, bool) {
	if b == nil || len(b.Layout) == 0 {
		return 0, false
	}
	var scale float32
	for i, raw := range b.Layout {
		l, ok := raw.(adapterLayout)
		if !ok {
			return 0, false
		}
		s, has := l.scaleFor(id)
		if !has {
			return 0, false
		}
		if i == 0 {
			scale = s
		} else if s != scale {
			return 0, false
		}
	}
	return scale, true
}

// AdapterInfo describes a runtime LoRA adapter loaded on the model.
type AdapterInfo = api.Qwen4AdapterInfo

type loadedAdapter struct {
	id   int
	name string
	salt uint32
	info AdapterInfo
}

// rowMask reports which batch rows run adapter id: none, or a [rows, 1, 1]
// BF16 scale mask (nil mask when every row runs it at scale 1.0).
func rowMask(b *batch.Batch, id, rows int) (none bool, mask *mlx.Array) {
	if b == nil || len(b.Layout) == 0 {
		return true, nil
	}
	n := min(rows, len(b.Layout))
	count := 0
	allOne := true
	var uniformScale float32
	uniform := true
	for i := range n {
		if l, ok := b.Layout[i].(adapterLayout); ok {
			if s, has := l.scaleFor(id); has {
				if count == 0 {
					uniformScale = s
				} else if s != uniformScale {
					uniform = false
				}
				if s != 1 {
					allOne = false
				}
				count++
			}
		}
	}
	if count == 0 {
		return true, nil
	}
	// A one-row layout stamps every row of a single request's forward.
	if (len(b.Layout) == 1 && count == 1) || count == rows {
		if allOne {
			return false, nil
		}
		if uniform {
			return false, mlx.FromValue(uniformScale).AsType(mlx.DTypeBFloat16)
		}
	}
	on := make([]float32, rows)
	for i := range n {
		if l, ok := b.Layout[i].(adapterLayout); ok {
			if s, has := l.scaleFor(id); has {
				on[i] = s
			}
		}
	}
	return false, mlx.FromValues(on, rows, 1, 1).AsType(mlx.DTypeBFloat16)
}

func addDelta(y, d, mask *mlx.Array) *mlx.Array {
	if mask != nil {
		d = d.Multiply(mask)
	}
	return y.Add(d.AsType(y.DType()))
}

// sharedInput is the side paths of projections that read the same input:
// their A matrices concatenated, so one matmul serves them all.
type sharedInput struct {
	InA   *mlx.Array
	Pairs []*loraPair // nil entries are not adapted
}

func newSharedInput(pairs ...*loraPair) *sharedInput {
	var as []*mlx.Array
	for _, p := range pairs {
		if p != nil {
			as = append(as, p.A)
		}
	}
	if len(as) == 0 {
		return nil
	}
	in := mlx.ScopedEval(func() []*mlx.Array {
		return []*mlx.Array{mlx.Contiguous(mlx.Concatenate(as, 1), false)}
	})[0]
	return &sharedInput{InA: in, Pairs: pairs}
}

// deltas returns each pair's B(A·x), nil for unadapted pairs.
func (s *sharedInput) deltas(x *mlx.Array) []*mlx.Array {
	if s == nil {
		return nil
	}
	out := make([]*mlx.Array, len(s.Pairs))
	h := x.AsType(mlx.DTypeBFloat16).Matmul(s.InA)
	off := 0
	for i, p := range s.Pairs {
		if p == nil {
			continue
		}
		r := p.rank()
		out[i] = h.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(off, off+r)).Matmul(p.B)
		off += r
	}
	return out
}

// deltaNetLoRA is one adapter on one Gated DeltaNet layer: In covers
// in_proj_qkv, in_proj_z, in_proj_b and in_proj_a (in that order).
type deltaNetLoRA struct {
	id  int
	In  *sharedInput
	Out *loraPair
}

type deltaNetLoRAs []*deltaNetLoRA

// applyInputs adds the side paths to the projected qkv, z and ba (b and a
// concatenated, each heads wide).
func (ls deltaNetLoRAs) applyInputs(x, qkv, z, ba *mlx.Array, b *batch.Batch) (*mlx.Array, *mlx.Array, *mlx.Array) {
	for _, l := range ls {
		none, mask := rowMask(b, l.id, x.Dim(0))
		if none || l.In == nil {
			continue
		}
		d := l.In.deltas(x)
		if d[0] != nil {
			qkv = addDelta(qkv, d[0], mask)
		}
		if d[1] != nil {
			z = addDelta(z, d[1], mask)
		}
		if d[2] != nil || d[3] != nil {
			half := ba.Dim(ba.NumDims()-1) / 2
			zero := func() *mlx.Array { return mlx.Zeros(mlx.DTypeBFloat16, x.Dim(0), x.Dim(1), half) }
			db, da := d[2], d[3]
			if db == nil {
				db = zero()
			}
			if da == nil {
				da = zero()
			}
			ba = addDelta(ba, mlx.Concatenate([]*mlx.Array{db, da}, -1), mask)
		}
	}
	return qkv, z, ba
}

func (ls deltaNetLoRAs) applyOutput(y, x *mlx.Array, b *batch.Batch) *mlx.Array {
	for _, l := range ls {
		if l.Out == nil {
			continue
		}
		none, mask := rowMask(b, l.id, x.Dim(0))
		if none {
			continue
		}
		y = addDelta(y, x.AsType(mlx.DTypeBFloat16).Matmul(l.Out.A).Matmul(l.Out.B), mask)
	}
	return y
}

// qsaLoRA is one adapter on one QSA layer: In covers q_proj, k_proj and
// v_proj (in that order). The indexer is never adapted.
type qsaLoRA struct {
	id  int
	In  *sharedInput
	Out *loraPair
}

type qsaLoRAs []*qsaLoRA

func (ls qsaLoRAs) applyInputs(x, q, k, v *mlx.Array, b *batch.Batch) (*mlx.Array, *mlx.Array, *mlx.Array) {
	for _, l := range ls {
		none, mask := rowMask(b, l.id, x.Dim(0))
		if none || l.In == nil {
			continue
		}
		d := l.In.deltas(x)
		if d[0] != nil {
			q = addDelta(q, d[0], mask)
		}
		if d[1] != nil {
			k = addDelta(k, d[1], mask)
		}
		if d[2] != nil {
			v = addDelta(v, d[2], mask)
		}
	}
	return q, k, v
}

func (ls qsaLoRAs) applyOutput(y, x *mlx.Array, b *batch.Batch) *mlx.Array {
	for _, l := range ls {
		if l.Out == nil {
			continue
		}
		none, mask := rowMask(b, l.id, x.Dim(0))
		if none {
			continue
		}
		y = addDelta(y, x.AsType(mlx.DTypeBFloat16).Matmul(l.Out.A).Matmul(l.Out.B), mask)
	}
	return y
}

// Adapters returns metadata for every runtime LoRA adapter loaded on m.
func (m *Model) Adapters() []AdapterInfo {
	if len(m.adapters) == 0 {
		return nil
	}
	out := make([]AdapterInfo, len(m.adapters))
	for i, a := range m.adapters {
		out[i] = a.info
	}
	return out
}

// ConfiguredAdapters returns the name/path pairs configured in OLLAMA_QWEN4_LORA.
func ConfiguredAdapters() ([]AdapterInfo, error) {
	spec := strings.TrimSpace(os.Getenv(envLoRA))
	if spec == "" || spec == "off" {
		return nil, nil
	}
	entries, err := parseLoRASpec(spec)
	if err != nil {
		return nil, err
	}
	out := make([]AdapterInfo, len(entries))
	for i, e := range entries {
		out[i] = AdapterInfo{Name: e.name, Path: e.path}
	}
	return out, nil
}

// AdapterLayout returns the Batch.Layout value and prefix-cache key salt for
// a request that asks for one or more loaded adapters (e.g. "pi", "pi+unbound",
// or weighted "pi:1.0+unbound:0.7").
func (m *Model) AdapterLayout(name string) (any, uint32, error) {
	if len(m.adapters) == 0 {
		return nil, 0, fmt.Errorf("adapter %q requested but no adapter is loaded (set OLLAMA_QWEN4_LORA)", name)
	}
	parts := strings.Split(name, "+")
	if len(parts) == 1 && !strings.Contains(name, ":") {
		for _, a := range m.adapters {
			if a.name == name {
				return adapterLayout{ids: []int{a.id}, scales: []float32{1}, name: a.name}, a.salt, nil
			}
		}
		names := make([]string, len(m.adapters))
		for i, a := range m.adapters {
			names[i] = a.name
		}
		return nil, 0, fmt.Errorf("unknown adapter %q (loaded: %s)", name, strings.Join(names, ", "))
	}
	ids := make([]int, 0, len(parts))
	scales := make([]float32, 0, len(parts))
	canonical := make([]string, 0, len(parts))
	seen := map[int]bool{}
	for _, part := range parts {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		adName, scaleStr, hasScale := strings.Cut(part, ":")
		adName = strings.TrimSpace(adName)
		scale := float32(1)
		if hasScale {
			v, err := strconv.ParseFloat(strings.TrimSpace(scaleStr), 32)
			if err != nil || math.IsNaN(v) || math.IsInf(v, 0) {
				return nil, 0, fmt.Errorf("adapter %q: invalid scale %q", name, scaleStr)
			}
			scale = float32(v)
		}
		var found *loadedAdapter
		for i := range m.adapters {
			if m.adapters[i].name == adName {
				found = &m.adapters[i]
				break
			}
		}
		if found == nil {
			names := make([]string, len(m.adapters))
			for i, a := range m.adapters {
				names[i] = a.name
			}
			return nil, 0, fmt.Errorf("unknown adapter %q (loaded: %s)", adName, strings.Join(names, ", "))
		}
		if seen[found.id] {
			return nil, 0, fmt.Errorf("adapter %q listed twice in %q", adName, name)
		}
		seen[found.id] = true
		ids = append(ids, found.id)
		scales = append(scales, scale)
		canonical = append(canonical, fmt.Sprintf("%s:%g", found.name, scale))
	}
	if len(ids) == 0 {
		return nil, 0, fmt.Errorf("empty adapter spec %q", name)
	}
	sort.Strings(canonical)
	saltKey := strings.Join(canonical, "+")
	if len(ids) == 1 && scales[0] == 1 {
		saltKey = m.adapters[ids[0]-1].name
	}
	return adapterLayout{ids: ids, scales: scales, name: name}, adapterSalt(saltKey), nil
}

// adapterSalt derives a key salt with the top bit set, outside every token
// id, so salted and plain prefix-cache keys never match.
func adapterSalt(name string) uint32 {
	h := fnv.New32a()
	h.Write([]byte(name))
	return h.Sum32() | 1<<31
}

const envLoRA = "OLLAMA_QWEN4_LORA"

// loadLoRAFromEnv reads OLLAMA_QWEN4_LORA: "name=dir[,name=dir...]"; each
// dir is a PEFT adapter directory (or its adapter_model.safetensors).
func (m *Model) loadLoRAFromEnv() error {
	spec := strings.TrimSpace(os.Getenv(envLoRA))
	if spec == "" || spec == "off" {
		return nil
	}
	entries, err := parseLoRASpec(spec)
	if err != nil {
		return err
	}
	for _, e := range entries {
		ad, err := readPEFTAdapter(e.path)
		if err != nil {
			return fmt.Errorf("load Qwen4 adapter %q: %w", e.name, err)
		}
		ad.path = e.path
		if err := m.attachLoRA(e.name, ad); err != nil {
			return fmt.Errorf("attach Qwen4 adapter %q: %w", e.name, err)
		}
	}
	return nil
}

type loraSpecEntry struct{ name, path string }

func parseLoRASpec(spec string) ([]loraSpecEntry, error) {
	var out []loraSpecEntry
	seen := map[string]bool{}
	for _, part := range strings.Split(spec, ",") {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		name, path, ok := strings.Cut(part, "=")
		name, path = strings.TrimSpace(name), strings.TrimSpace(path)
		if !ok || name == "" || path == "" {
			return nil, fmt.Errorf("OLLAMA_QWEN4_LORA entry %q: want name=dir", part)
		}
		if seen[name] {
			return nil, fmt.Errorf("OLLAMA_QWEN4_LORA: adapter %q listed twice", name)
		}
		seen[name] = true
		out = append(out, loraSpecEntry{name, path})
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("OLLAMA_QWEN4_LORA=%q: no adapters", spec)
	}
	return out, nil
}

// loraTensor is one adapter matrix in row-major [rows, cols] F32 values.
type loraTensor struct {
	rows, cols int
	values     []float32
}

// loraModule is one projection's LoRA pair: A [r, in], B [out, r], with its
// resolved per-module scale (alpha/r).
type loraModule struct {
	A, B  loraTensor
	scale float32
}

// expertLoRAModule holds one layer's routed-expert shared_h tensors: GuA and
// DnB are tiny shared matrices loaded in RAM; GuB and DnA stay as SSD slices.
type expertLoRAModule struct {
	guA      loraTensor
	dnB      loraTensor
	guBSlice *expertLoRASlice
	dnASlice *expertLoRASlice
	scale    float32
}

// peftAdapter is a parsed PEFT or q4lora adapter: linear modules keyed by
// "N.kind.proj" (kind: linear_attn, self_attn, or shared_expert) and optional
// per-layer routed-expert shared_h modules.
type peftAdapter struct {
	modules     map[string]*loraModule
	experts     map[int]*expertLoRAModule
	openFiles   []*os.File
	scale       float32
	rank        int
	alpha       float64
	path        string
	expertMode  string
	hasFileLock bool
}

var (
	peftName       = regexp.MustCompile(`(?:^|\.)layers\.(\d+)\.(linear_attn|self_attn)\.([a-z_]+)\.lora_([AB])(?:\.weight)?$`)
	sharedLoRAName = regexp.MustCompile(`(?:^|\.)layers\.(\d+)\.mlp\.shared_expert\.(gate_proj|up_proj|down_proj)\.lora_([AB])(?:\.weight)?$`)
	expertLoRAName = regexp.MustCompile(`(?:^|\.)layers\.(\d+)\.mlp\.experts\.(gu_A|gu_B|dn_A|dn_B)$`)
)

func q4TargetKey(kind, proj string) string {
	switch kind {
	case "self_attn":
		if proj == "o_proj" {
			return "o"
		}
		return "qkv"
	case "linear_attn":
		switch proj {
		case "out_proj":
			return "dn_out"
		case "in_proj_qkv", "in_proj_z":
			return "dn_in"
		case "in_proj_a", "in_proj_b":
			return "dn_ab"
		}
	case "shared_expert":
		return "shared"
	}
	return ""
}

func readPEFTAdapter(path string) (*peftAdapter, error) {
	dir, file := path, filepath.Join(path, "adapter_model.safetensors")
	isFile := false
	if st, err := os.Stat(path); err == nil && !st.IsDir() {
		dir, file = filepath.Dir(path), path
		isFile = true
	}
	cfgPath := filepath.Join(dir, "adapter_config.json")
	_, cfgStatErr := os.Stat(cfgPath)
	if isFile && cfgStatErr != nil {
		return readQ4LoRAAdapter(file)
	}
	var cfg struct {
		R          float64        `json:"r"`
		Alpha      float64        `json:"lora_alpha"`
		UseRSLoRA  bool           `json:"use_rslora"`
		UseDoRA    bool           `json:"use_dora"`
		PeftType   string         `json:"peft_type"`
		RankPatter map[string]any `json:"rank_pattern"`
		AlphaPat   map[string]any `json:"alpha_pattern"`
	}
	raw, err := os.ReadFile(cfgPath)
	if err != nil {
		return nil, err
	}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return nil, fmt.Errorf("adapter_config.json: %w", err)
	}
	if cfg.PeftType != "" && cfg.PeftType != "LORA" {
		return nil, fmt.Errorf("peft_type %q is not LORA", cfg.PeftType)
	}
	if cfg.UseDoRA {
		return nil, fmt.Errorf("DoRA adapters are not supported")
	}
	if len(cfg.RankPatter) > 0 || len(cfg.AlphaPat) > 0 {
		return nil, fmt.Errorf("per-module rank/alpha patterns are not supported")
	}
	if cfg.R <= 0 || cfg.Alpha <= 0 {
		return nil, fmt.Errorf("adapter_config.json: r %v alpha %v", cfg.R, cfg.Alpha)
	}
	scale := cfg.Alpha / cfg.R
	if cfg.UseRSLoRA {
		scale = cfg.Alpha / math.Sqrt(cfg.R)
	}
	tensors, err := readSafetensors(file)
	if err != nil {
		return nil, err
	}
	ad := &peftAdapter{modules: map[string]*loraModule{}, scale: float32(scale), rank: int(cfg.R), alpha: cfg.Alpha, path: path}
	for name, t := range tensors {
		var key, ab string
		if mt := peftName.FindStringSubmatch(name); mt != nil {
			key, ab = mt[1]+"."+mt[2]+"."+mt[3], mt[4]
		} else if sm := sharedLoRAName.FindStringSubmatch(name); sm != nil {
			key, ab = sm[1]+".shared_expert."+sm[2], sm[3]
		} else {
			return nil, fmt.Errorf("tensor %s is not a Qwen4 attention/DeltaNet/shared_expert LoRA matrix", name)
		}
		mod := ad.modules[key]
		if mod == nil {
			mod = &loraModule{scale: ad.scale}
			ad.modules[key] = mod
		}
		if ab == "A" {
			mod.A = t
		} else {
			mod.B = t
		}
		if t.rows*t.cols == 0 {
			return nil, fmt.Errorf("tensor %s is empty", name)
		}
	}
	for key, mod := range ad.modules {
		if mod.A.values == nil || mod.B.values == nil {
			return nil, fmt.Errorf("%s: lora_A and lora_B must both be present", key)
		}
		if mod.A.rows != mod.B.cols || float64(mod.A.rows) != cfg.R {
			return nil, fmt.Errorf("%s: A [%d,%d] B [%d,%d] do not share rank %v", key, mod.A.rows, mod.A.cols, mod.B.rows, mod.B.cols, cfg.R)
		}
	}
	return ad, nil
}

// readQ4LoRAAdapter reads a standalone q4lora .safetensors file. Linear and
// shared_expert LoRAs (plus tiny shared gu_A/dn_B matrices) are read into RAM;
// per-expert 3D tensors gu_B [E, r, 2I] and dn_A [E, I, r] stay on SSD as
// expertLoRASlice handles streamed into expertSlots on demand.
func readQ4LoRAAdapter(path string) (*peftAdapter, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	keepOpen := false
	defer func() {
		if !keepOpen {
			f.Close()
		}
	}()
	var lenBuf [8]byte
	if _, err := f.ReadAt(lenBuf[:], 0); err != nil {
		return nil, err
	}
	headerLen := binary.LittleEndian.Uint64(lenBuf[:])
	if headerLen == 0 || headerLen > 64<<20 {
		return nil, fmt.Errorf("%s: header of %d bytes", path, headerLen)
	}
	head := make([]byte, headerLen)
	if _, err := f.ReadAt(head, 8); err != nil {
		return nil, err
	}
	var entries map[string]json.RawMessage
	if err := json.Unmarshal(head, &entries); err != nil {
		return nil, fmt.Errorf("%s: header: %w", path, err)
	}
	var q4meta struct {
		R           float64              `json:"r"`
		Alpha       float64              `json:"alpha"`
		ExpertMode  string               `json:"expert_mode"`
		TargetRanks map[string][]float64 `json:"target_ranks"`
	}
	if rawMeta, ok := entries["__metadata__"]; ok {
		var metaMap map[string]string
		if err := json.Unmarshal(rawMeta, &metaMap); err == nil {
			if q4json, ok := metaMap["q4lora"]; ok && q4json != "" {
				if err := json.Unmarshal([]byte(q4json), &q4meta); err != nil {
					return nil, fmt.Errorf("%s: q4lora metadata: %w", path, err)
				}
			}
		}
	}
	defaultScale := float32(1)
	if q4meta.R > 0 && q4meta.Alpha > 0 {
		defaultScale = float32(q4meta.Alpha / q4meta.R)
	}
	if q4meta.ExpertMode != "" && q4meta.ExpertMode != "shared_h" {
		return nil, fmt.Errorf("%s: unsupported q4lora expert_mode %q (want shared_h)", path, q4meta.ExpertMode)
	}
	scaleFor := func(targetKey string) float32 {
		if tr, ok := q4meta.TargetRanks[targetKey]; ok && len(tr) >= 2 && tr[0] > 0 && tr[1] > 0 {
			return float32(tr[1] / tr[0])
		}
		return defaultScale
	}

	dataStart := int64(8 + headerLen)
	names := make([]string, 0, len(entries))
	for k := range entries {
		if k != "__metadata__" {
			names = append(names, k)
		}
	}
	sort.Strings(names)

	ad := &peftAdapter{
		modules:    map[string]*loraModule{},
		experts:    map[int]*expertLoRAModule{},
		scale:      defaultScale,
		rank:       int(q4meta.R),
		alpha:      q4meta.Alpha,
		path:       path,
		expertMode: q4meta.ExpertMode,
	}

	read2D := func(name string, dtype string, shape []int, offsets [2]int64) (loraTensor, error) {
		if len(shape) != 2 {
			return loraTensor{}, fmt.Errorf("%s: %s has %d dims, want 2", path, name, len(shape))
		}
		size := map[string]int{"F32": 4, "F16": 2, "BF16": 2}[dtype]
		if size == 0 {
			return loraTensor{}, fmt.Errorf("%s: %s has dtype %s, want F32, F16 or BF16", path, name, dtype)
		}
		count := shape[0] * shape[1]
		if offsets[1]-offsets[0] != int64(count*size) {
			return loraTensor{}, fmt.Errorf("%s: %s byte range does not match its shape", path, name)
		}
		buf := make([]byte, count*size)
		if _, err := f.ReadAt(buf, dataStart+offsets[0]); err != nil {
			return loraTensor{}, fmt.Errorf("%s: read %s: %w", path, name, err)
		}
		values := make([]float32, count)
		for i := range values {
			switch dtype {
			case "F32":
				values[i] = math.Float32frombits(binary.LittleEndian.Uint32(buf[4*i:]))
			case "BF16":
				values[i] = math.Float32frombits(uint32(binary.LittleEndian.Uint16(buf[2*i:])) << 16)
			default:
				values[i] = halfToFloat(binary.LittleEndian.Uint16(buf[2*i:]))
			}
		}
		return loraTensor{rows: shape[0], cols: shape[1], values: values}, nil
	}

	for _, name := range names {
		var e struct {
			DType   string   `json:"dtype"`
			Shape   []int    `json:"shape"`
			Offsets [2]int64 `json:"data_offsets"`
		}
		if err := json.Unmarshal(entries[name], &e); err != nil {
			return nil, fmt.Errorf("%s: %s: %w", path, name, err)
		}
		if em := expertLoRAName.FindStringSubmatch(name); em != nil {
			layerIdx, _ := strconv.Atoi(em[1])
			ex := ad.experts[layerIdx]
			if ex == nil {
				ex = &expertLoRAModule{scale: defaultScale}
				ad.experts[layerIdx] = ex
			}
			switch em[2] {
			case "gu_A":
				t, err := read2D(name, e.DType, e.Shape, e.Offsets)
				if err != nil {
					return nil, err
				}
				ex.guA = t
				ex.scale = scaleFor("exp_gu")
			case "dn_B":
				t, err := read2D(name, e.DType, e.Shape, e.Offsets)
				if err != nil {
					return nil, err
				}
				ex.dnB = t
			case "gu_B", "dn_A":
				if len(e.Shape) != 3 {
					return nil, fmt.Errorf("%s: %s has %d dims, want 3", path, name, len(e.Shape))
				}
				size := int64(map[string]int{"F32": 4, "F16": 2, "BF16": 2}[e.DType])
				if size == 0 {
					return nil, fmt.Errorf("%s: %s has dtype %s", path, name, e.DType)
				}
				rowBytes := int64(e.Shape[1]) * int64(e.Shape[2]) * size
				if e.Offsets[1]-e.Offsets[0] != int64(e.Shape[0])*rowBytes {
					return nil, fmt.Errorf("%s: %s byte range does not match shape %v", path, name, e.Shape)
				}
				sl := &expertLoRASlice{
					file:       f,
					dataOffset: dataStart + e.Offsets[0],
					dtype:      e.DType,
					experts:    e.Shape[0],
					d1:         e.Shape[1],
					d2:         e.Shape[2],
					elemBytes:  size,
					rowBytes:   rowBytes,
				}
				if em[2] == "gu_B" {
					ex.guBSlice = sl
				} else {
					ex.dnASlice = sl
				}
				keepOpen = true
			}
			continue
		}
		var key, kind, proj, ab string
		if mt := peftName.FindStringSubmatch(name); mt != nil {
			key, kind, proj, ab = mt[1]+"."+mt[2]+"."+mt[3], mt[2], mt[3], mt[4]
		} else if sm := sharedLoRAName.FindStringSubmatch(name); sm != nil {
			key, kind, proj, ab = sm[1]+".shared_expert."+sm[2], "shared_expert", sm[2], sm[3]
		} else {
			return nil, fmt.Errorf("tensor %s is not a Qwen4 attention/DeltaNet/shared_expert/experts LoRA matrix", name)
		}
		t, err := read2D(name, e.DType, e.Shape, e.Offsets)
		if err != nil {
			return nil, err
		}
		if t.rows*t.cols == 0 {
			return nil, fmt.Errorf("tensor %s is empty", name)
		}
		mod := ad.modules[key]
		if mod == nil {
			mod = &loraModule{scale: scaleFor(q4TargetKey(kind, proj))}
			ad.modules[key] = mod
		}
		if ab == "A" {
			mod.A = t
		} else {
			mod.B = t
		}
	}
	for key, mod := range ad.modules {
		if mod.A.values == nil || mod.B.values == nil {
			return nil, fmt.Errorf("%s: lora_A and lora_B must both be present", key)
		}
		if mod.A.rows != mod.B.cols {
			return nil, fmt.Errorf("%s: A [%d,%d] B [%d,%d] do not share rank", key, mod.A.rows, mod.A.cols, mod.B.rows, mod.B.cols)
		}
	}
	for layerIdx, ex := range ad.experts {
		if (ex.guA.values != nil) != (ex.guBSlice != nil) {
			return nil, fmt.Errorf("layer %d: experts gu_A and gu_B must both be present", layerIdx)
		}
		if (ex.dnB.values != nil) != (ex.dnASlice != nil) {
			return nil, fmt.Errorf("layer %d: experts dn_A and dn_B must both be present", layerIdx)
		}
	}
	if keepOpen {
		ad.openFiles = append(ad.openFiles, f)
	}
	return ad, nil
}

// readSafetensors reads every 2-D F32/F16/BF16 tensor of a safetensors file.
func readSafetensors(path string) (map[string]loraTensor, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var lenBuf [8]byte
	if _, err := f.ReadAt(lenBuf[:], 0); err != nil {
		return nil, err
	}
	n := binary.LittleEndian.Uint64(lenBuf[:])
	if n == 0 || n > 64<<20 {
		return nil, fmt.Errorf("%s: header of %d bytes", path, n)
	}
	head := make([]byte, n)
	if _, err := f.ReadAt(head, 8); err != nil {
		return nil, err
	}
	var entries map[string]json.RawMessage
	if err := json.Unmarshal(head, &entries); err != nil {
		return nil, fmt.Errorf("%s: header: %w", path, err)
	}
	names := make([]string, 0, len(entries))
	for k := range entries {
		if k != "__metadata__" {
			names = append(names, k)
		}
	}
	sort.Strings(names)
	out := make(map[string]loraTensor, len(names))
	for _, name := range names {
		var e struct {
			DType   string   `json:"dtype"`
			Shape   []int    `json:"shape"`
			Offsets [2]int64 `json:"data_offsets"`
		}
		if err := json.Unmarshal(entries[name], &e); err != nil {
			return nil, fmt.Errorf("%s: %s: %w", path, name, err)
		}
		if len(e.Shape) != 2 {
			return nil, fmt.Errorf("%s: %s has %d dims, want 2", path, name, len(e.Shape))
		}
		size := map[string]int{"F32": 4, "F16": 2, "BF16": 2}[e.DType]
		if size == 0 {
			return nil, fmt.Errorf("%s: %s has dtype %s, want F32, F16 or BF16", path, name, e.DType)
		}
		count := e.Shape[0] * e.Shape[1]
		if e.Offsets[1]-e.Offsets[0] != int64(count*size) {
			return nil, fmt.Errorf("%s: %s byte range does not match its shape", path, name)
		}
		buf := make([]byte, count*size)
		if _, err := f.ReadAt(buf, 8+int64(n)+e.Offsets[0]); err != nil {
			return nil, fmt.Errorf("%s: read %s: %w", path, name, err)
		}
		values := make([]float32, count)
		for i := range values {
			switch e.DType {
			case "F32":
				values[i] = math.Float32frombits(binary.LittleEndian.Uint32(buf[4*i:]))
			case "BF16":
				values[i] = math.Float32frombits(uint32(binary.LittleEndian.Uint16(buf[2*i:])) << 16)
			default:
				values[i] = halfToFloat(binary.LittleEndian.Uint16(buf[2*i:]))
			}
		}
		out[name] = loraTensor{rows: e.Shape[0], cols: e.Shape[1], values: values}
	}
	return out, nil
}

func halfToFloat(h uint16) float32 {
	sign := uint32(h>>15) << 31
	exp := uint32(h>>10) & 0x1f
	mant := uint32(h) & 0x3ff
	switch {
	case exp == 0 && mant == 0:
		return math.Float32frombits(sign)
	case exp == 0:
		e := int32(-14)
		for mant&0x400 == 0 {
			mant <<= 1
			e--
		}
		mant &= 0x3ff
		return math.Float32frombits(sign | uint32(e+127)<<23 | mant<<13)
	case exp == 0x1f:
		return math.Float32frombits(sign | 0xff<<23 | mant<<13)
	}
	return math.Float32frombits(sign | (exp+112)<<23 | mant<<13)
}

// attachLoRA installs an adapter on the main layers. Shapes are checked
// against each projection before anything is installed, so a bad adapter
// leaves the model (and adapters already loaded) untouched.
func (m *Model) attachLoRA(name string, ad *peftAdapter) error {
	for _, a := range m.adapters {
		if a.name == name {
			return fmt.Errorf("adapter %q is already loaded", name)
		}
	}
	id := len(m.adapters) + 1
	hidden := int(m.HiddenSize)
	pair := func(key string, in, out int) (*loraPair, error) {
		mod := ad.modules[key]
		if mod == nil {
			return nil, nil
		}
		if mod.A.cols != in || mod.B.rows != out {
			return nil, fmt.Errorf("%s: adapter A[%d,%d] B[%d,%d] does not fit projection in %d out %d",
				key, mod.A.rows, mod.A.cols, mod.B.rows, mod.B.cols, in, out)
		}
		modScale := mod.scale
		if modScale == 0 {
			modScale = ad.scale
		}
		ab := mlx.ScopedEval(func() []*mlx.Array {
			A := mlx.FromValues(mod.A.values, mod.A.rows, mod.A.cols).Transpose(1, 0).AsType(mlx.DTypeBFloat16)
			B := mlx.MulScalar(mlx.FromValues(mod.B.values, mod.B.rows, mod.B.cols), modScale).Transpose(1, 0).AsType(mlx.DTypeBFloat16)
			return []*mlx.Array{mlx.Contiguous(A, false), mlx.Contiguous(B, false)}
		})
		return &loraPair{A: ab[0], B: ab[1]}, nil
	}
	used := 0
	type pendingDN struct {
		attn *linearAttention
		l    *deltaNetLoRA
	}
	type pendingQSA struct {
		attn *fullAttention
		l    *qsaLoRA
	}
	type pendingShared struct {
		moe *sparseMoE
		l   *sharedExpertLoRA
	}
	type pendingExpert struct {
		moe   *sparseMoE
		slots *expertSlots
		l     *expertLoRA
	}
	var dns []pendingDN
	var qsas []pendingQSA
	var shareds []pendingShared
	var expPending []pendingExpert
	for key := range ad.modules {
		idx, _ := strconv.Atoi(strings.SplitN(key, ".", 2)[0])
		if idx < 0 || idx >= len(m.Layers) || m.Layers[idx] == nil {
			return fmt.Errorf("%s: no main layer %d", key, idx)
		}
		layer := m.Layers[idx]
		if strings.Contains(key, ".linear_attn.") && layer.Linear == nil ||
			strings.Contains(key, ".self_attn.") && layer.Attention == nil ||
			strings.Contains(key, ".shared_expert.") && (layer.MoE == nil || layer.MoE.Shared == nil) {
			return fmt.Errorf("%s: layer %d is a different kind", key, idx)
		}
	}
	for idx := range ad.experts {
		if idx < 0 || idx >= len(m.Layers) || m.Layers[idx] == nil || m.Layers[idx].MoE == nil {
			return fmt.Errorf("layer %d: no MoE block for routed-expert LoRA", idx)
		}
	}
	for i, layer := range m.Layers {
		if layer == nil {
			continue
		}
		p := func(proj string) string {
			kind := "self_attn"
			if layer.Linear != nil {
				kind = "linear_attn"
			}
			return fmt.Sprintf("%d.%s.%s", i, kind, proj)
		}
		if a := layer.Linear; a != nil {
			valueDim := int(m.LinearNumValueHeads * m.LinearValueHeadDim)
			var ps [5]*loraPair
			for j, t := range []struct {
				proj    string
				in, out int
			}{
				{"in_proj_qkv", hidden, int(a.QKV.OutputDim())},
				{"in_proj_z", hidden, int(a.Z.OutputDim())},
				{"in_proj_b", hidden, int(a.B.OutputDim())},
				{"in_proj_a", hidden, int(a.A.OutputDim())},
				{"out_proj", valueDim, int(a.Out.OutputDim())},
			} {
				pr, err := pair(p(t.proj), t.in, t.out)
				if err != nil {
					return err
				}
				if pr != nil {
					used++
				}
				ps[j] = pr
			}
			if a.B.OutputDim() != a.A.OutputDim() && (ps[2] != nil || ps[3] != nil) {
				return fmt.Errorf("layer %d: in_proj_b and in_proj_a widths differ", i)
			}
			l := &deltaNetLoRA{id: id, In: newSharedInput(ps[0], ps[1], ps[2], ps[3]), Out: ps[4]}
			if l.In != nil || l.Out != nil {
				dns = append(dns, pendingDN{a, l})
			}
		} else if a := layer.Attention; a != nil {
			attnDim := int(m.NumAttentionHeads * m.HeadDim)
			var ps [4]*loraPair
			for j, t := range []struct {
				proj    string
				in, out int
			}{
				{"q_proj", hidden, int(a.QProj.OutputDim())},
				{"k_proj", hidden, int(a.KProj.OutputDim())},
				{"v_proj", hidden, int(a.VProj.OutputDim())},
				{"o_proj", attnDim, int(a.OProj.OutputDim())},
			} {
				pr, err := pair(p(t.proj), t.in, t.out)
				if err != nil {
					return err
				}
				if pr != nil {
					used++
				}
				ps[j] = pr
			}
			l := &qsaLoRA{id: id, In: newSharedInput(ps[0], ps[1], ps[2]), Out: ps[3]}
			if l.In != nil || l.Out != nil {
				qsas = append(qsas, pendingQSA{a, l})
			}
		}
		if moe := layer.MoE; moe != nil && moe.Shared != nil {
			inter := int(moe.Shared.GateProj.OutputDim())
			var ps [3]*loraPair
			for j, t := range []struct {
				proj    string
				in, out int
			}{
				{"gate_proj", hidden, inter},
				{"up_proj", hidden, inter},
				{"down_proj", inter, hidden},
			} {
				pr, err := pair(fmt.Sprintf("%d.shared_expert.%s", i, t.proj), t.in, t.out)
				if err != nil {
					return err
				}
				if pr != nil {
					used++
				}
				ps[j] = pr
			}
			sl := &sharedExpertLoRA{id: id, In: newSharedInput(ps[0], ps[1]), Out: ps[2]}
			if sl.In != nil || sl.Out != nil {
				shareds = append(shareds, pendingShared{moe, sl})
			}
		}
		if ex := ad.experts[i]; ex != nil {
			moe := layer.MoE
			numExperts := int(m.NumExperts)
			moeInter := int(m.MoeIntermediateSize)
			el := &expertLoRA{id: id}
			exScale := ex.scale
			if exScale == 0 {
				exScale = ad.scale
			}
			bankSize := numExperts
			if moe.Slots != nil {
				bankSize = moe.Slots.slots
			}
			if ex.guA.values != nil && ex.guBSlice != nil {
				r := ex.guA.rows
				if ex.guA.cols != hidden || ex.guBSlice.experts != numExperts || ex.guBSlice.d1 != r || ex.guBSlice.d2 != 2*moeInter {
					return fmt.Errorf("layer %d: experts gu_A[%d,%d] gu_B[%d,%d,%d] mismatch H=%d E=%d 2I=%d",
						i, ex.guA.rows, ex.guA.cols, ex.guBSlice.experts, ex.guBSlice.d1, ex.guBSlice.d2, hidden, numExperts, 2*moeInter)
				}
				el.GuA = mlx.ScopedEval(func() []*mlx.Array {
					a := mlx.MulScalar(mlx.FromValues(ex.guA.values, r, hidden), exScale).Transpose(1, 0).AsType(mlx.DTypeBFloat16)
					return []*mlx.Array{mlx.Contiguous(a, false)}
				})[0]
				buf := make([]byte, bankSize*r*2*moeInter*2)
				scratch := make([]byte, ex.guBSlice.rowBytes)
				stride := r * 2 * moeInter * 2
				for slot := range bankSize {
					expert := slot
					if moe.Slots != nil {
						expert = moe.Slots.slotExpert[slot]
					}
					if expert >= 0 {
						if err := ex.guBSlice.readBF16Into(expert, buf[slot*stride:(slot+1)*stride], scratch); err != nil {
							return fmt.Errorf("layer %d: read gu_B[%d]: %w", i, expert, err)
						}
					}
				}
				el.GuB = mlx.FromBytes(buf, mlx.DTypeBFloat16, bankSize, r, 2*moeInter)
				mlx.Eval(el.GuB)
				if moe.Slots != nil {
					el.guBSlice = ex.guBSlice
					el.scratch = scratch
				}
				used++
			}
			if ex.dnB.values != nil && ex.dnASlice != nil {
				r := ex.dnB.cols
				if ex.dnB.rows != hidden || ex.dnASlice.experts != numExperts || ex.dnASlice.d1 != moeInter || ex.dnASlice.d2 != r {
					return fmt.Errorf("layer %d: experts dn_A[%d,%d,%d] dn_B[%d,%d] mismatch H=%d E=%d I=%d",
						i, ex.dnASlice.experts, ex.dnASlice.d1, ex.dnASlice.d2, ex.dnB.rows, ex.dnB.cols, hidden, numExperts, moeInter)
				}
				el.DnB = mlx.ScopedEval(func() []*mlx.Array {
					b := mlx.MulScalar(mlx.FromValues(ex.dnB.values, hidden, r), exScale).Transpose(1, 0).AsType(mlx.DTypeBFloat16)
					return []*mlx.Array{mlx.Contiguous(b, false)}
				})[0]
				buf := make([]byte, bankSize*moeInter*r*2)
				scratch := make([]byte, ex.dnASlice.rowBytes)
				stride := moeInter * r * 2
				for slot := range bankSize {
					expert := slot
					if moe.Slots != nil {
						expert = moe.Slots.slotExpert[slot]
					}
					if expert >= 0 {
						if err := ex.dnASlice.readBF16Into(expert, buf[slot*stride:(slot+1)*stride], scratch); err != nil {
							return fmt.Errorf("layer %d: read dn_A[%d]: %w", i, expert, err)
						}
					}
				}
				el.DnA = mlx.FromBytes(buf, mlx.DTypeBFloat16, bankSize, moeInter, r)
				mlx.Eval(el.DnA)
				if moe.Slots != nil {
					el.dnASlice = ex.dnASlice
					if len(el.scratch) < len(scratch) {
						el.scratch = scratch
					}
				}
				used++
			}
			expPending = append(expPending, pendingExpert{moe: moe, slots: moe.Slots, l: el})
		}
	}
	wantModules := len(ad.modules)
	for _, ex := range ad.experts {
		if ex.guA.values != nil {
			wantModules++
		}
		if ex.dnB.values != nil {
			wantModules++
		}
	}
	if used != wantModules {
		return fmt.Errorf("adapter has %d modules, %d match Qwen4 projections", wantModules, used)
	}
	for _, d := range dns {
		d.attn.LoRA = append(d.attn.LoRA, d.l)
	}
	for _, q := range qsas {
		q.attn.LoRA = append(q.attn.LoRA, q.l)
	}
	for _, sh := range shareds {
		sh.moe.SharedLoRA = append(sh.moe.SharedLoRA, sh.l)
	}
	for _, ep := range expPending {
		ep.moe.ExpertLoRA = append(ep.moe.ExpertLoRA, ep.l)
		if ep.slots != nil {
			ep.slots.loraBanks = append(ep.slots.loraBanks, ep.l)
		}
	}
	m.loraFiles = append(m.loraFiles, ad.openFiles...)
	rank := ad.rank
	if rank == 0 {
		for _, mod := range ad.modules {
			rank = mod.A.rows
			break
		}
	}
	m.adapters = append(m.adapters, loadedAdapter{
		id:   id,
		name: name,
		salt: adapterSalt(name),
		info: AdapterInfo{
			Name:    name,
			Path:    ad.path,
			Rank:    rank,
			Alpha:   ad.alpha,
			Scale:   ad.scale,
			Modules: used,
		},
	})
	return nil
}
