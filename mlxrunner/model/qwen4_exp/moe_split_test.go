package qwen4_exp

import (
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/model"
)

// legacyMoEForward is sparseMoE.Forward before it was split into route,
// routeDown and weightRoutes (commit 5ef33e4).
func legacyMoEForward(m *sparseMoE, x *mlx.Array, cfg *Config) *mlx.Array {
	dims := x.Dims()
	B, L := int32(dims[0]), int32(dims[1])
	topK := cfg.NumExpertsPerTok

	probs := mlx.SoftmaxAxis(m.Gate.Forward(x), -1, true)
	indices := mlx.Argpartition(mlx.Neg(probs), int(topK)-1, -1)
	indices = indices.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, int(topK)))
	scores := mlx.TakeAlongAxis(probs, indices, -1)
	scores = mlx.Div(scores, mlx.Sum(scores, -1, true))

	xFlat := mlx.Reshape(mlx.ExpandDims(mlx.ExpandDims(x, -2), -2), B*L, 1, 1, cfg.HiddenSize)
	indexFlat := mlx.Reshape(indices, B*L, topK)
	doSort := B*L >= 64
	var inverse *mlx.Array
	if doSort {
		all := mlx.Flatten(indexFlat)
		order := mlx.Argsort(all, 0)
		inverse = mlx.Argsort(order, 0)
		xFlat = mlx.ExpandDims(mlx.Take(mlx.Squeeze(xFlat, 1), mlx.FloorDivideScalar(order, topK), 0), 1)
		indexFlat = mlx.Reshape(mlx.Take(all, order, 0), B*L*topK, 1)
	}

	gateUp := m.GateUp.Forward(xFlat, indexFlat, doSort)
	mid := gateUp.Dim(-1) / 2
	gate := gateUp.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(0, mid))
	up := gateUp.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(mid, mlx.End))
	hidden := mlx.SwiGLU(gate, up)
	down := m.Down.Forward(hidden, indexFlat, doSort)
	if doSort {
		down = mlx.Reshape(mlx.Take(mlx.Squeeze(mlx.Squeeze(down, 2), 1), inverse, 0), B*L, topK, cfg.HiddenSize)
	} else {
		down = mlx.Squeeze(down, 2)
	}
	differentiated := mlx.Reshape(down, B, L, topK, cfg.HiddenSize)
	out := mlx.Sum(mlx.Mul(differentiated, mlx.ExpandDims(scores, -1)), 2, false)

	shared := m.Shared.Forward(x)
	shared = mlx.Mul(shared, mlx.Sigmoid(m.SharedGate.Forward(x)))
	return mlx.Add(out, shared)
}

func bitsOf(a *mlx.Array) []float32 {
	a = a.AsType(mlx.DTypeFloat32)
	mlx.Eval(a)
	return a.Floats()
}

// Splitting the resident forward must not change a bit.
func TestSparseMoESplitMatchesLegacy(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		f := newExpertFixture(t, dir, 1, 160, 8, 128, 64, 3)
		m := &Model{Config: f.config(), tensorQuant: f.quant, quantGroup: fixtureGroup, quantBits: 4, quantMode: "affine"}
		moe, err := m.loadSparseMoE(model.NewLinearFactory(f.tensors, fixtureGroup, 4, "affine", f.quant), f.tensors, "model.language_model.layers.0.mlp", false)
		if err != nil {
			t.Fatal(err)
		}
		for _, tokens := range []int{1, 5, 64, 96, 130} {
			x := f.input(tokens, uint64(tokens))
			if got, want := bitsOf(moe.Forward(x, m.Config)), bitsOf(legacyMoEForward(moe, x, m.Config)); !slices.Equal(got, want) {
				t.Fatalf("%d tokens: split forward differs from the legacy forward", tokens)
			}
		}
	})
}
