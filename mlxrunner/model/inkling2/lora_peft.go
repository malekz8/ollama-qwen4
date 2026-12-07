package inkling2

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
)

// PEFT adapters (adapter_config.json + adapter_model.safetensors) trained on
// the stock Inkling-2-Mini over the checkpoint's own module names:
//
//	language_model.layers.N.attn.{wq_du,wk_dv,wv_dv,wo_ud,gate_attn,wr_du}.lora_{A,B}.weight  A [r, in], B [out, r]
//	language_model.layers.N.mlp.experts.{w1,w2,w3}.lora_{A,B}.weight                           per-expert (3-D)
//
// (an optional base_model.model. / model. prefix is accepted). The attention
// matrices are returned under the GGUF-style names attachLoRA reads. Expert
// matrices are listed by peftExpertTensors and handled by the expert side
// path; they are never read here, so a 1.4 GB adapter costs only its
// attention part at load.

var peftAttnName = regexp.MustCompile(`^(?:base_model\.model\.)?(?:model\.)?language_model\.layers\.(\d+)\.attn\.(wq_du|wk_dv|wv_dv|wo_ud|gate_attn|wr_du)\.lora_([AB])\.weight$`)
var peftExpertName = regexp.MustCompile(`^(?:base_model\.model\.)?(?:model\.)?language_model\.layers\.(\d+)\.mlp\.experts\.(w1|w2|w3)\.lora_([AB])\.weight$`)

var peftToGGUF = map[string]string{
	"wq_du": "attn_q", "wk_dv": "attn_k", "wv_dv": "attn_v", "wo_ud": "attn_output",
	"gate_attn": "attn_gate", "wr_du": "attn_rel",
}

// isPEFTPath reports whether an OLLAMA_INKLING_LORA path names a PEFT adapter
// (a directory or a .safetensors file) rather than a llama.cpp GGUF.
func isPEFTPath(path string) bool {
	if st, err := os.Stat(path); err == nil && st.IsDir() {
		return true
	}
	return strings.HasSuffix(strings.ToLower(path), ".safetensors")
}

// peftFiles returns the adapter's config and safetensors paths.
func peftFiles(path string) (cfgPath, stPath string) {
	if st, err := os.Stat(path); err == nil && st.IsDir() {
		return filepath.Join(path, "adapter_config.json"), filepath.Join(path, "adapter_model.safetensors")
	}
	return filepath.Join(filepath.Dir(path), "adapter_config.json"), path
}

// peftConfig is the part of adapter_config.json the side path depends on.
type peftConfig struct {
	R, Alpha float64
}

func readPEFTConfig(path string) (peftConfig, error) {
	var cfg struct {
		R          float64        `json:"r"`
		Alpha      float64        `json:"lora_alpha"`
		UseRSLoRA  bool           `json:"use_rslora"`
		UseDoRA    bool           `json:"use_dora"`
		PeftType   string         `json:"peft_type"`
		RankPatt   map[string]any `json:"rank_pattern"`
		AlphaPatt  map[string]any `json:"alpha_pattern"`
		LoraBias   bool           `json:"lora_bias"`
		FanInFanOu bool           `json:"fan_in_fan_out"`
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return peftConfig{}, err
	}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return peftConfig{}, fmt.Errorf("%s: %w", path, err)
	}
	switch {
	case cfg.PeftType != "" && cfg.PeftType != "LORA":
		return peftConfig{}, fmt.Errorf("peft_type %q is not LORA", cfg.PeftType)
	case cfg.UseDoRA || cfg.UseRSLoRA:
		return peftConfig{}, fmt.Errorf("DoRA / rsLoRA adapters are not supported")
	case len(cfg.RankPatt) > 0 || len(cfg.AlphaPatt) > 0:
		return peftConfig{}, fmt.Errorf("per-module rank/alpha patterns are not supported")
	case cfg.LoraBias || cfg.FanInFanOu:
		return peftConfig{}, fmt.Errorf("lora_bias / fan_in_fan_out adapters are not supported")
	case cfg.R <= 0 || cfg.Alpha <= 0:
		return peftConfig{}, fmt.Errorf("%s: r %v lora_alpha %v", path, cfg.R, cfg.Alpha)
	}
	return peftConfig{R: cfg.R, Alpha: cfg.Alpha}, nil
}

// safetensorsEntry is one tensor of a safetensors header.
type safetensorsEntry struct {
	DType   string   `json:"dtype"`
	Shape   []int    `json:"shape"`
	Offsets [2]int64 `json:"data_offsets"`
}

// readSafetensorsHeader returns the data start offset and the tensor entries.
func readSafetensorsHeader(path string) (int64, map[string]safetensorsEntry, error) {
	f, err := os.Open(path)
	if err != nil {
		return 0, nil, err
	}
	defer f.Close()
	var lenBuf [8]byte
	if _, err := f.ReadAt(lenBuf[:], 0); err != nil {
		return 0, nil, err
	}
	n := binary.LittleEndian.Uint64(lenBuf[:])
	if n == 0 || n > 64<<20 {
		return 0, nil, fmt.Errorf("%s: header of %d bytes", path, n)
	}
	head := make([]byte, n)
	if _, err := f.ReadAt(head, 8); err != nil {
		return 0, nil, err
	}
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(head, &raw); err != nil {
		return 0, nil, fmt.Errorf("%s: header: %w", path, err)
	}
	out := make(map[string]safetensorsEntry, len(raw))
	for k, v := range raw {
		if k == "__metadata__" {
			continue
		}
		var e safetensorsEntry
		if err := json.Unmarshal(v, &e); err != nil {
			return 0, nil, fmt.Errorf("%s: %s: %w", path, k, err)
		}
		out[k] = e
	}
	return 8 + int64(n), out, nil
}

// readSafetensorsFloats reads one F32/F16/BF16 tensor as F32 values.
func readSafetensorsFloats(f *os.File, start int64, e safetensorsEntry) ([]float32, error) {
	size := map[string]int{"F32": 4, "F16": 2, "BF16": 2}[e.DType]
	if size == 0 {
		return nil, fmt.Errorf("dtype %s, want F32, F16 or BF16", e.DType)
	}
	count := 1
	for _, d := range e.Shape {
		count *= d
	}
	if e.Offsets[1]-e.Offsets[0] != int64(count*size) {
		return nil, fmt.Errorf("byte range does not match shape %v", e.Shape)
	}
	buf := make([]byte, count*size)
	if _, err := f.ReadAt(buf, start+e.Offsets[0]); err != nil {
		return nil, err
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
	return values, nil
}

// readPEFTAdapter returns a PEFT adapter's attention matrices under the
// GGUF-style names and its alpha (attachLoRA scales by alpha/rank). Expert
// matrices are skipped here (see peftExpertTensors); any other tensor is an
// error, so a module the side path cannot apply never goes unnoticed.
func readPEFTAdapter(path string) (map[string]loraTensor, float32, error) {
	cfgPath, stPath := peftFiles(path)
	cfg, err := readPEFTConfig(cfgPath)
	if err != nil {
		return nil, 0, err
	}
	start, entries, err := readSafetensorsHeader(stPath)
	if err != nil {
		return nil, 0, err
	}
	f, err := os.Open(stPath)
	if err != nil {
		return nil, 0, err
	}
	defer f.Close()
	names := make([]string, 0, len(entries))
	for k := range entries {
		names = append(names, k)
	}
	sort.Strings(names)
	out := map[string]loraTensor{}
	for _, name := range names {
		if peftExpertName.MatchString(name) {
			continue
		}
		m := peftAttnName.FindStringSubmatch(name)
		if m == nil {
			return nil, 0, fmt.Errorf("%s: tensor %s is not an Inkling attention or expert LoRA matrix", stPath, name)
		}
		e := entries[name]
		if len(e.Shape) != 2 {
			return nil, 0, fmt.Errorf("%s: %s has shape %v, want 2-D", stPath, name, e.Shape)
		}
		if float64(map[string]int{"A": e.Shape[0], "B": e.Shape[1]}[m[3]]) != cfg.R {
			return nil, 0, fmt.Errorf("%s: %s shape %v does not have rank %v", stPath, name, e.Shape, cfg.R)
		}
		values, err := readSafetensorsFloats(f, start, e)
		if err != nil {
			return nil, 0, fmt.Errorf("%s: %s: %w", stPath, name, err)
		}
		key := fmt.Sprintf("blk.%s.%s.weight.lora_%s", m[1], peftToGGUF[m[2]], strings.ToLower(m[3]))
		out[key] = loraTensor{rows: e.Shape[0], cols: e.Shape[1], values: values}
	}
	return out, float32(cfg.Alpha), nil
}

// peftExpertTensors lists a PEFT adapter's expert matrices by layer and
// module (w1, w2, w3) and A/B, with their safetensors entries.
func peftExpertTensors(path string) (map[int]map[string]map[string]safetensorsEntry, error) {
	_, stPath := peftFiles(path)
	_, entries, err := readSafetensorsHeader(stPath)
	if err != nil {
		return nil, err
	}
	out := map[int]map[string]map[string]safetensorsEntry{}
	for name, e := range entries {
		m := peftExpertName.FindStringSubmatch(name)
		if m == nil {
			continue
		}
		var layer int
		fmt.Sscanf(m[1], "%d", &layer)
		if out[layer] == nil {
			out[layer] = map[string]map[string]safetensorsEntry{}
		}
		if out[layer][m[2]] == nil {
			out[layer][m[2]] = map[string]safetensorsEntry{}
		}
		out[layer][m[2]][m[3]] = e
	}
	return out, nil
}
