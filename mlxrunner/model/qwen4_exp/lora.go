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
// Adapters are PEFT directories (adapter_config.json +
// adapter_model.safetensors) over the Hugging Face module names:
// layers.N.linear_attn.{in_proj_qkv,in_proj_z,in_proj_b,in_proj_a,out_proj}
// on Gated DeltaNet layers and layers.N.self_attn.{q,k,v,o}_proj on QSA
// layers. These are the names the MLX checkpoint uses too, so no fusion is
// needed (llama.cpp's GGUF fuses qkv and z into one tensor). The MTP head is
// never adapted.

// loraPair is one projection's side path: x[.., in] @ A [in, r] @ B [r, out].
// The adapter's scale is folded into B.
type loraPair struct {
	A, B *mlx.Array
}

func (p *loraPair) rank() int { return p.A.Dim(1) }

// adapterLayout is the Batch.Layout value of a row that runs an adapter.
type adapterLayout struct {
	id   int
	name string
}

type loadedAdapter struct {
	id   int
	name string
	salt uint32
}

// rowMask reports which batch rows run adapter id: none, or a [rows, 1, 1]
// BF16 0/1 mask for a mix (nil mask when every row runs it).
func rowMask(b *batch.Batch, id, rows int) (none bool, mask *mlx.Array) {
	if b == nil || len(b.Layout) == 0 {
		return true, nil
	}
	on := make([]float32, rows)
	count := 0
	for i := 0; i < rows && i < len(b.Layout); i++ {
		if l, ok := b.Layout[i].(adapterLayout); ok && l.id == id {
			on[i] = 1
			count++
		}
	}
	// A one-row layout stamps every row of a single request's forward.
	if len(b.Layout) == 1 && count == 1 {
		return false, nil
	}
	switch count {
	case 0:
		return true, nil
	case rows:
		return false, nil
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

// AdapterLayout returns the Batch.Layout value and prefix-cache key salt for
// a request that asks for the named adapter.
func (m *Model) AdapterLayout(name string) (any, uint32, error) {
	for _, a := range m.adapters {
		if a.name == name {
			return adapterLayout{id: a.id, name: a.name}, a.salt, nil
		}
	}
	if len(m.adapters) == 0 {
		return nil, 0, fmt.Errorf("adapter %q requested but no adapter is loaded (set OLLAMA_QWEN4_LORA)", name)
	}
	names := make([]string, len(m.adapters))
	for i, a := range m.adapters {
		names[i] = a.name
	}
	return nil, 0, fmt.Errorf("unknown adapter %q (loaded: %s)", name, strings.Join(names, ", "))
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

// loraModule is one projection's PEFT pair: A [r, in], B [out, r].
type loraModule struct{ A, B loraTensor }

// peftAdapter is a parsed adapter: modules keyed by "N.kind.proj" (kind
// linear_attn or self_attn) and the scale s applied to B·A.
type peftAdapter struct {
	modules map[string]*loraModule
	scale   float32
}

var peftName = regexp.MustCompile(`(?:^|\.)layers\.(\d+)\.(linear_attn|self_attn)\.([a-z_]+)\.lora_([AB])\.weight$`)

func readPEFTAdapter(path string) (*peftAdapter, error) {
	dir, file := path, filepath.Join(path, "adapter_model.safetensors")
	if st, err := os.Stat(path); err == nil && !st.IsDir() {
		dir, file = filepath.Dir(path), path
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
	raw, err := os.ReadFile(filepath.Join(dir, "adapter_config.json"))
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
	ad := &peftAdapter{modules: map[string]*loraModule{}, scale: float32(scale)}
	for name, t := range tensors {
		mt := peftName.FindStringSubmatch(name)
		if mt == nil {
			return nil, fmt.Errorf("tensor %s is not a Qwen4 attention/DeltaNet LoRA matrix", name)
		}
		key := mt[1] + "." + mt[2] + "." + mt[3]
		mod := ad.modules[key]
		if mod == nil {
			mod = &loraModule{}
			ad.modules[key] = mod
		}
		if mt[4] == "A" {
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
		ab := mlx.ScopedEval(func() []*mlx.Array {
			A := mlx.FromValues(mod.A.values, mod.A.rows, mod.A.cols).Transpose(1, 0).AsType(mlx.DTypeBFloat16)
			B := mlx.MulScalar(mlx.FromValues(mod.B.values, mod.B.rows, mod.B.cols), ad.scale).Transpose(1, 0).AsType(mlx.DTypeBFloat16)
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
	var dns []pendingDN
	var qsas []pendingQSA
	for key := range ad.modules {
		idx, _ := strconv.Atoi(strings.SplitN(key, ".", 2)[0])
		if idx < 0 || idx >= len(m.Layers) || m.Layers[idx] == nil {
			return fmt.Errorf("%s: no main layer %d", key, idx)
		}
		layer := m.Layers[idx]
		if strings.Contains(key, ".linear_attn.") && layer.Linear == nil ||
			strings.Contains(key, ".self_attn.") && layer.Attention == nil {
			return fmt.Errorf("%s: layer %d is a different attention kind", key, idx)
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
			continue
		}
		if a := layer.Attention; a != nil {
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
	}
	if used != len(ad.modules) {
		return fmt.Errorf("adapter has %d modules, %d match Qwen4 attention/DeltaNet projections", len(ad.modules), used)
	}
	for _, d := range dns {
		d.attn.LoRA = append(d.attn.LoRA, d.l)
	}
	for _, q := range qsas {
		q.attn.LoRA = append(q.attn.LoRA, q.l)
	}
	m.adapters = append(m.adapters, loadedAdapter{id: id, name: name, salt: adapterSalt(name)})
	return nil
}
