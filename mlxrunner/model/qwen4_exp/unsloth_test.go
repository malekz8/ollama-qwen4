package qwen4_exp

import (
	"bytes"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/ollama/ollama/fs/safetensors"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/nn"
)

func testValues(n int, factor float32) []float32 {
	v := make([]float32, n)
	for i := range v {
		v[i] = float32((i*37)%101-50) * factor
	}
	return v
}

func maxRelError(t *mlxtest.T, got, want *mlx.Array) (float64, float64) {
	got, want = got.AsType(mlx.DTypeFloat32), want.AsType(mlx.DTypeFloat32)
	mlx.Eval(got, want)
	g, w := got.Floats(), want.Floats()
	var peak, errMax float64
	for i := range w {
		peak = math.Max(peak, math.Abs(float64(w[i])))
		errMax = math.Max(errMax, math.Abs(float64(g[i]-w[i])))
	}
	return errMax, peak
}

func TestNormalizeMLXName(t *testing.T) {
	for in, want := range map[string]string{
		"model.layers.3.mlp.switch_mlp.down_proj.weight":       "model.language_model.layers.3.mlp.experts.down_proj.weight",
		"model.layers.3.mlp.switch_mlp.gate_proj.weight_scale": "model.language_model.layers.3.mlp.experts.gate_proj.weight_scale",
		"model.embed_tokens.weight":                            "model.language_model.embed_tokens.weight",
		"model.language_model.layers.1.ple.x":                  "model.language_model.layers.1.ple.x",
		"lm_head.weight":                                       "lm_head.weight",
		"mtp.layers.0.mlp.experts.down_proj.weight":            "mtp.layers.0.mlp.experts.down_proj.weight",
	} {
		if got := normalizeMLXName(in); got != want {
			t.Errorf("normalizeMLXName(%q) = %q, want %q", in, got, want)
		}
	}
}

// mlx-lm exports split gate/up into two banks and use 5-bit down projections.
func TestSparseMoESplitGateUpFiveBit(t *testing.T) {
	const experts, hidden, intermediate, group = 4, 128, 64, 64
	mlxtest.Run(t, func(t *mlxtest.T) {
		prefix := "model.language_model.layers.0.mlp"
		tensors := map[string]*mlx.Array{}
		for name, dims := range map[string][]int{
			"gate": {experts, hidden}, "shared_expert_gate": {1, hidden},
			"shared_expert.gate_proj": {intermediate, hidden},
			"shared_expert.up_proj":   {intermediate, hidden},
			"shared_expert.down_proj": {hidden, intermediate},
		} {
			tensors[prefix+"."+name+".weight"] = mlx.FromValues(testValues(dims[0]*dims[1], 0.001), dims...)
		}
		quant := map[string]*model.TensorQuantInfo{}
		dense := map[string]*mlx.Array{}
		for _, p := range []struct {
			name       string
			rows, cols int
			bits       int
		}{
			{"gate_proj", intermediate, hidden, 4},
			{"up_proj", intermediate, hidden, 4},
			{"down_proj", hidden, intermediate, 5},
		} {
			key := prefix + ".experts." + p.name + ".weight"
			source := mlx.FromValues(testValues(experts*p.rows*p.cols, 0.001+float32(p.bits)*1e-5), experts, p.rows, p.cols)
			w, s, b := mlx.Quantize(source, group, p.bits, "affine")
			tensors[key], tensors[key+"_scale"], tensors[key+"_qbias"] = w, s, b
			quant[key] = &model.TensorQuantInfo{QuantType: map[int]string{4: "int4", 5: "int5"}[p.bits], GroupSize: group}
			dense[p.name] = mlx.Dequantize(w, s, b, group, p.bits, "affine", nil).AsType(mlx.DTypeFloat32)
			if p.bits == 5 {
				// MLX's zero-exact affine rounding errs by up to one step
				// (range/31 at 5 bits); 4-bit-sized error would mean bad packing.
				if e, peak := maxRelError(t, dense[p.name], source); e > 1.05*2*peak/31 {
					t.Fatalf("5-bit round trip error %g, peak %g", e, peak)
				}
			}
		}
		m := &Model{Config: &Config{HiddenSize: hidden, NumExpertsPerTok: 2}, tensorQuant: quant}
		m.quantGroup, m.quantBits, m.quantMode = group, 4, "affine"
		moe, err := m.loadSparseMoE(model.NewLinearFactory(tensors, group, 4, "affine", quant), tensors, prefix, false)
		if err != nil {
			t.Fatal(err)
		}
		if moe.Down.Bits != 5 || moe.GateUp.Bits != 4 {
			t.Fatalf("bits gate_up=%d down=%d, want 4/5", moe.GateUp.Bits, moe.Down.Bits)
		}
		reference := *moe
		gateUp := mlx.Concatenate([]*mlx.Array{dense["gate_proj"], dense["up_proj"]}, 1)
		reference.GateUp = &expertProjection{Weight: mlx.Transpose(gateUp, 0, 2, 1)}
		reference.Down = &expertProjection{Weight: mlx.Transpose(dense["down_proj"], 0, 2, 1)}
		for _, tokens := range []int{1, 3, 64} {
			x := mlx.FromValues(testValues(tokens*hidden, 0.02), 1, tokens, hidden)
			if e, peak := maxRelError(t, moe.Forward(x, m.Config), reference.Forward(x, m.Config)); math.IsNaN(e) || e > 0.005*peak {
				t.Fatalf("%d tokens: max error %g, reference peak %g", tokens, e, peak)
			}
		}
	})
}

// The export appends block_inject_weight to input_mix_weight_down.
func TestHyperConnectionPackedDownRows(t *testing.T) {
	const hc, hidden, lowrank = 4, 16, 8
	cfg := &Config{HCCount: hc, HiddenSize: hidden, HCLowRank: lowrank, RMSNormEps: 1e-6}
	mlxtest.Run(t, func(t *mlxtest.T) {
		down := mlx.FromValues(testValues(lowrank*hc*hidden, 0.01), lowrank, hc*hidden)
		inject := mlx.FromValues(testValues(hc*hc*hidden, 0.013), hc, hc*hidden)
		up := mlx.FromValues(testValues(hc*hidden*lowrank, 0.01), hc*hidden, lowrank)
		norm := mlx.FromValues(testValues(hc*hidden, 0.001), hc*hidden)
		separate := map[string]*mlx.Array{
			"p.hc_norm.weight": norm, "p.input_mix_weight_down.weight": down,
			"p.input_mix_weight_up.weight": up, "p.block_inject_weight.weight": inject,
		}
		packed := map[string]*mlx.Array{
			"p.hc_norm.weight": norm, "p.input_mix_weight_up.weight": up,
			"p.input_mix_weight_down.weight": mlx.Concatenate([]*mlx.Array{down, inject}, 0),
		}
		var outs []*mlx.Array
		for _, tensors := range []map[string]*mlx.Array{separate, packed} {
			h, err := loadHyperConnection(model.NewLinearFactory(tensors, 0, 0, "", nil), tensors, "p", true, cfg)
			if err != nil {
				t.Fatal(err)
			}
			x := mlx.FromValues(testValues(3*hc*hidden, 0.05), 1, 3, hc*hidden)
			branch, state := h.Prepare(x, cfg)
			outs = append(outs, h.Inject(state, mlx.Mul(branch, mlx.FromValue(float32(0.5))), cfg))
		}
		if e, peak := maxRelError(t, outs[1], outs[0]); e > 1e-6*math.Max(peak, 1) {
			t.Fatalf("packed rows differ: max error %g, peak %g", e, peak)
		}
	})
}

// Per-head affine Engram tables read from the host must equal a resident
// quantized embedding over the concatenated tables.
func TestPerHeadAffinePLELookup(t *testing.T) {
	const prefix, rowWidth, group, bits = "model.layers.1.ple", 64, 64, 4
	headRows := []int{3, 5, 2}
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	mlxtest.Run(t, func(t *mlxtest.T) {
		total := 0
		for _, r := range headRows {
			total += r
		}
		w, s, b := mlx.Quantize(mlx.FromValues(testValues(total*rowWidth, 0.003), total, rowWidth), group, bits, "affine")
		s, b = s.AsType(mlx.DTypeBFloat16), b.AsType(mlx.DTypeBFloat16)
		mlx.Eval(w, s, b)
		layers := map[string]manifest.Layer{}
		quant := map[string]*model.TensorQuantInfo{}
		start := 0
		for head, rows := range headRows {
			name := perHeadPLETableName(prefix, head)
			sl := func(a *mlx.Array) *mlx.Array {
				out := a.Slice(mlx.Slice(start, start+rows), mlx.Slice())
				mlx.Eval(out)
				return mlx.Contiguous(out, false)
			}
			hw, hs, hb := sl(w), sl(s), sl(b)
			mlx.Eval(hw, hs, hb)
			data := []*safetensors.TensorData{
				safetensors.NewTensorDataFromBytes(name, "U32", []int32{int32(rows), int32(w.Dim(1))}, hw.Bytes()),
				safetensors.NewTensorDataFromBytes(name+".scale", "BF16", []int32{int32(rows), int32(s.Dim(1))}, hs.Bytes()),
				safetensors.NewTensorDataFromBytes(name+".bias", "BF16", []int32{int32(rows), int32(b.Dim(1))}, hb.Bytes()),
			}
			blob, err := io.ReadAll(safetensors.BuildPackedSafetensorsReaderWithMetadata(data, map[string]string{"quant_type": "int4", "group_size": "64"}))
			if err != nil {
				t.Fatal(err)
			}
			layer, err := manifest.NewLayer(bytes.NewReader(blob), manifest.MediaTypeImageTensor)
			if err != nil {
				t.Fatal(err)
			}
			layer.Name = name
			layers[name] = layer
			quant[name] = &model.TensorQuantInfo{QuantType: "INT4", GroupSize: 64}
			start += rows
		}
		table, err := openPerHeadPLETable(layers, quant, prefix, len(headRows), rowWidth)
		if err != nil {
			t.Fatal(err)
		}
		defer table.close()
		if table.totalRows != int64(total) || table.shards[2].rowStart != 8 {
			t.Fatalf("rows %d, head 2 start %d", table.totalRows, table.shards[2].rowStart)
		}
		if got := len((&Model{hostPLE: map[string]*hostPLETable{"x": table}}).SkippedTensorNames()); got != 9 {
			t.Fatalf("skipped %d names, want 9", got)
		}
		idList := []int64{9, 0, 3, 3, 7, 2}
		ids := mlx.FromValues(idList, 2, 3)
		want := (&nn.QuantizedEmbedding{Weight: w, Scales: s, QBiases: b, GroupSize: group, Bits: bits, Mode: "affine"}).Forward(ids)
		got := table.lookup(ids)
		mlx.Eval(got, want)
		if !slices.Equal(got.AsType(mlx.DTypeFloat32).Floats(), want.AsType(mlx.DTypeFloat32).Floats()) {
			t.Fatalf("host lookup differs from resident embedding")
		}
	})
}

// TestParseUnslothConfig parses the real export's config.json when it is on disk.
func TestParseUnslothConfig(t *testing.T) {
	home, _ := os.UserHomeDir()
	data, err := os.ReadFile(filepath.Join(home, "models", "Qwen4-35B-A3B-MLX-4bit", "config.json"))
	if err != nil {
		t.Skip("unsloth config not present:", err)
	}
	cfg, err := parseConfig(data)
	if err != nil {
		t.Fatal(err)
	}
	if cfg.NumHiddenLayers != 40 || cfg.HiddenSize != 2048 || cfg.MTPNumHiddenLayers != 1 {
		t.Fatalf("unexpected config: layers=%d hidden=%d mtp=%d", cfg.NumHiddenLayers, cfg.HiddenSize, cfg.MTPNumHiddenLayers)
	}
}

func TestNormalizeMLXTensorsUnshiftsNorms(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		ones := func() *mlx.Array { return mlx.FromValues([]float32{1.5, 0.75}, 2).AsType(mlx.DTypeBFloat16) }
		tensors := map[string]*mlx.Array{
			"model.layers.0.attn_hyper_connection.hc_norm.weight":  ones(),
			"model.hyper_connection_mixer.hc_norm.weight":          ones(),
			"model.layers.1.ple.norm_conv.weight":                  ones(),
			"model.layers.3.self_attn.indexer.q_layernorm.weight":  ones(),
			"model.layers.3.self_attn.k_norm.weight":               ones(),
			"model.layers.0.linear_attn.norm.weight":               ones(),
			"model.layers.0.mlp.gate.weight":                       ones(),
			"mtp.layers.0.attn_hyper_connection.hc_norm.weight":    ones(),
			"model.language_model.layers.0.input_layernorm.weight": ones(),
		}
		normalizeMLXTensors(tensors)
		want := map[string]float32{
			"model.language_model.layers.0.attn_hyper_connection.hc_norm.weight": 0.5,
			"model.language_model.hyper_connection_mixer.hc_norm.weight":         0.5,
			"model.language_model.layers.1.ple.norm_conv.weight":                 0.5,
			"model.language_model.layers.3.self_attn.indexer.q_layernorm.weight": 0.5,
			"model.language_model.layers.3.self_attn.k_norm.weight":              0.5,
			"model.language_model.layers.0.linear_attn.norm.weight":              1.5,
			"model.language_model.layers.0.mlp.gate.weight":                      1.5,
			"mtp.layers.0.attn_hyper_connection.hc_norm.weight":                  1.5,
			"model.language_model.layers.0.input_layernorm.weight":               1.5,
		}
		if len(tensors) != len(want) {
			t.Fatalf("got %d tensors, want %d", len(tensors), len(want))
		}
		for name, first := range want {
			v, ok := tensors[name]
			if !ok {
				t.Fatalf("missing %s", name)
			}
			got := v.AsType(mlx.DTypeFloat32)
			mlx.Eval(got)
			if f := got.Floats(); f[0] != first {
				t.Errorf("%s: got %v, want first %v", name, f, first)
			}
		}
	})
}
