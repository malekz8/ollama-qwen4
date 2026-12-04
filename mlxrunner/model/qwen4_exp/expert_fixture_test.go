package qwen4_exp

import (
	"fmt"
	"math/rand/v2"
	"path/filepath"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/model"
)

// expertFixture is a tiny stack of Qwen 4 MoE layers whose routed banks are
// stored like the mlx-lm import: separate 4-bit gate and up banks and a
// 5-bit down bank (affine, group 64, BF16 scales and biases), one blob per
// bank, named as the blob stores them.
type expertFixture struct {
	layers, experts, topK, hidden, inter int

	blobs   map[string]string                 // blob tensor name -> file
	quant   map[string]*model.TensorQuantInfo // normalized names
	tensors map[string]*mlx.Array             // loader names (normalized), all weights
	// fused gate|up and down banks per layer, as the resident model holds them
	gateUp, down [][3]*mlx.Array
}

const fixtureGroup = 64

func newExpertFixture(t *mlxtest.T, dir string, layers, experts, topK, hidden, inter int, seed uint64) *expertFixture {
	t.Helper()
	f := &expertFixture{
		layers: layers, experts: experts, topK: topK, hidden: hidden, inter: inter,
		blobs: map[string]string{}, quant: map[string]*model.TensorQuantInfo{}, tensors: map[string]*mlx.Array{},
	}
	r := rand.New(rand.NewPCG(seed, seed^0x9e3779b97f4a7c15))
	values := func(n int, scale float64) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(r.NormFloat64() * scale)
		}
		return v
	}
	dense := func(name string, scale float64, dims ...int) {
		n := 1
		for _, d := range dims {
			n *= d
		}
		f.tensors[name] = mlx.FromValues(values(n, scale), dims...).AsType(mlx.DTypeBFloat16)
	}
	for l := range layers {
		prefix := fmt.Sprintf("model.language_model.layers.%d.mlp", l)
		dense(prefix+".gate.weight", 1.0/float64(hidden)*8, experts, hidden)
		dense(prefix+".shared_expert_gate.weight", 0.05, 1, hidden)
		dense(prefix+".shared_expert.gate_proj.weight", 0.05, inter, hidden)
		dense(prefix+".shared_expert.up_proj.weight", 0.05, inter, hidden)
		dense(prefix+".shared_expert.down_proj.weight", 0.05, hidden, inter)
		banks := map[string][3]*mlx.Array{}
		for _, p := range []struct {
			name       string
			rows, cols int
			bits       int
		}{
			{"gate_proj", inter, hidden, 4},
			{"up_proj", inter, hidden, 4},
			{"down_proj", hidden, inter, 5},
		} {
			source := mlx.FromValues(values(experts*p.rows*p.cols, 0.08), experts, p.rows, p.cols)
			w, s, b := mlx.Quantize(source, fixtureGroup, p.bits, "affine")
			s, b = s.AsType(mlx.DTypeBFloat16), b.AsType(mlx.DTypeBFloat16)
			mlx.Eval(w, s, b)
			blobName := fmt.Sprintf("model.layers.%d.mlp.switch_mlp.%s.weight", l, p.name)
			path := filepath.Join(dir, fmt.Sprintf("layer%d-%s.safetensors", l, p.name))
			quantType := fmt.Sprintf("int%d", p.bits)
			if err := mlx.SaveSafetensorsWithMetadata(path, map[string]*mlx.Array{blobName: w, blobName + ".scale": s, blobName + ".bias": b},
				map[string]string{"quant_type": quantType, "group_size": "64"}); err != nil {
				t.Fatal(err)
			}
			f.blobs[blobName] = path
			key := normalizeMLXName(blobName)
			f.quant[key] = &model.TensorQuantInfo{QuantType: quantType, GroupSize: fixtureGroup}
			f.tensors[key], f.tensors[key+"_scale"], f.tensors[key+"_qbias"] = w, s, b
			banks[p.name] = [3]*mlx.Array{w, s, b}
		}
		var gu [3]*mlx.Array
		for i := range gu {
			gu[i] = mlx.Concatenate([]*mlx.Array{banks["gate_proj"][i], banks["up_proj"][i]}, 1)
		}
		mlx.Eval(gu[:]...)
		f.gateUp = append(f.gateUp, gu)
		f.down = append(f.down, banks["down_proj"])
	}
	return f
}

func (f *expertFixture) config() *Config {
	return &Config{
		HiddenSize: int32(f.hidden), NumExpertsPerTok: int32(f.topK), NumExperts: int32(f.experts),
		MoeIntermediateSize: int32(f.inter), NumHiddenLayers: int32(f.layers),
	}
}

func (f *expertFixture) shape() expertStoreShape {
	return expertStoreShape{layers: f.layers, experts: f.experts, hidden: f.hidden, intermediate: f.inter, group: fixtureGroup, bits: 4, mode: "affine"}
}

// perExpert is one expert's bytes in a layer (gate, up and down banks).
func (f *expertFixture) perExpert() int64 {
	var n int64
	for _, a := range append(f.gateUp[0][:], f.down[0][:]...) {
		n += int64(a.NumBytes() / f.experts)
	}
	return n
}

func (f *expertFixture) input(tokens int, seed uint64) *mlx.Array {
	r := rand.New(rand.NewPCG(seed, 7))
	v := make([]float32, tokens*f.hidden)
	for i := range v {
		v[i] = float32(r.NormFloat64())
	}
	return mlx.FromValues(v, 1, tokens, f.hidden).AsType(mlx.DTypeBFloat16)
}
