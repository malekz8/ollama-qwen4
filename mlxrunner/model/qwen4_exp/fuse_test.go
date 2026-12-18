package qwen4_exp

import (
	"fmt"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/nn"
)

func quantLinear(r *rand.Rand, out, in, bits int) nn.LinearLayer {
	v := make([]float32, out*in)
	for i := range v {
		v[i] = float32(r.NormFloat64() * 0.02)
	}
	w, s, b := mlx.Quantize(mlx.FromValues(v, out, in).AsType(mlx.DTypeBFloat16), 64, bits, "affine")
	return &nn.QuantizedLinear{Weight: w, Scales: s, QBiases: b, GroupSize: 64, Bits: bits, Mode: "affine"}
}

// The merged projections give the separate projections' outputs bit for
// bit at every row count that takes them, at Qwen 4's real shapes (Gated
// DeltaNet qkv/z/b/a and the shared expert's gate/up/gate scalar, affine
// 8-bit group 64 over the 2048-wide hidden state).
func TestMergedLinearsBitIdentical(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		r := rand.New(rand.NewPCG(11, 12))
		const in = 2048
		for _, group := range []struct {
			name   string
			widths []int
		}{
			{"deltanet", []int{8192, 4096, 32, 32}},
			{"shared", []int{512, 512, 1}},
		} {
			var parts []nn.LinearLayer
			for _, w := range group.widths {
				parts = append(parts, quantLinear(r, w, in, 8))
			}
			m := mergeLinears(parts...)
			if m == nil {
				t.Fatalf("%s: not merged", group.name)
			}
			for _, shape := range [][2]int{{1, 1}, {1, 2}, {1, 3}, {1, 4}, {1, 5}, {1, 8}, {2, 1}, {2, 4}} {
				rows := shape[0] * shape[1]
				v := make([]float32, rows*in)
				for i := range v {
					v[i] = float32(r.NormFloat64())
				}
				x := mlx.FromValues(v, shape[0], shape[1], in).AsType(mlx.DTypeBFloat16)
				got := m.forward(x)
				for i, p := range parts {
					want := p.Forward(x)
					if viaPart := m.Parts[i].Forward(x); true {
						mlx.Eval(viaPart, want)
						if !slices.Equal(viaPart.AsType(mlx.DTypeFloat32).Floats(), want.AsType(mlx.DTypeFloat32).Floats()) {
							t.Fatalf("%s part %d: the row view differs from the original projection", group.name, i)
						}
					}
					mlx.Eval(want, got[i])
					name := fmt.Sprintf("%s part %d shape %v", group.name, i, shape)
					if !slices.Equal(want.Dims(), got[i].Dims()) {
						t.Fatalf("%s: dims %v, want %v", name, got[i].Dims(), want.Dims())
					}
					a, b := want.AsType(mlx.DTypeFloat32).Floats(), got[i].AsType(mlx.DTypeFloat32).Floats()
					if !slices.Equal(a, b) {
						n := 0
						for j := range a {
							if a[j] != b[j] {
								n++
							}
						}
						t.Errorf("%s: %d of %d values differ", name, n, len(a))
					}
				}
			}
		}
	})
}

// The parts are views of the merged arrays: merging keeps one copy.
func TestMergedLinearsShareMemory(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		r := rand.New(rand.NewPCG(13, 14))
		before := mlx.ActiveMemory()
		var bytes int
		kept := mlx.ScopedArrays(func() []*mlx.Array {
			var parts []nn.LinearLayer
			for _, w := range []int{8192, 4096, 32, 32} {
				p := quantLinear(r, w, 2048, 8)
				q := p.(*nn.QuantizedLinear)
				mlx.Eval(q.Weight, q.Scales, q.QBiases)
				parts = append(parts, p)
			}
			m := mergeLinears(parts...)
			bytes = m.Merged.Weight.NumBytes() + m.Merged.Scales.NumBytes() + m.Merged.QBiases.NumBytes()
			return mlx.Collect(m)
		})
		grown := mlx.ActiveMemory() - before
		if grown > bytes+bytes/10 {
			t.Fatalf("merging holds %d bytes for %d bytes of merged weights", grown, bytes)
		}
		t.Logf("held %d bytes for %d merged (%d arrays)", grown, bytes, len(kept))
	})
}

// quantizeLinearAttention makes every Gated DeltaNet projection of m affine
// 8-bit (from its float weights), and the shared expert's gate, up and
// gate scalar; when merge is set, merges each group and makes the
// hyper-connections' scalars once (as loadHyperConnection does).
func quantizeLinearAttention(t *mlxtest.T, m *Model, merge bool) {
	t.Helper()
	q := func(l nn.LinearLayer) nn.LinearLayer {
		w, s, b := mlx.Quantize(l.(*nn.Linear).Weight, 64, 8, "affine")
		return &nn.QuantizedLinear{Weight: w, Scales: s, QBiases: b, GroupSize: 64, Bits: 8, Mode: "affine"}
	}
	layers := slices.Clone(m.Layers)
	if m.MTP != nil {
		layers = append(layers, m.MTP.Layer)
	}
	for _, l := range layers {
		a := l.Linear
		a.QKV, a.Z, a.B, a.A = q(a.QKV), q(a.Z), q(a.B), q(a.A)
		if merge {
			if a.InProj = mergeLinears(a.QKV, a.Z, a.B, a.A); a.InProj == nil {
				t.Fatal("DeltaNet projections not merged")
			}
		}
		moe := l.MoE
		moe.Shared.GateProj, moe.Shared.UpProj, moe.SharedGate = q(moe.Shared.GateProj), q(moe.Shared.UpProj), q(moe.SharedGate)
		moe.SharedIn = nil
		if merge {
			if moe.SharedIn = mergeLinears(moe.Shared.GateProj, moe.Shared.UpProj, moe.SharedGate); moe.SharedIn == nil {
				t.Fatal("shared expert projections not merged")
			}
			l.AttentionConnection.hoistConstants(m.Config)
			l.MLPConnection.hoistConstants(m.Config)
		}
	}
	if merge {
		m.OutputMixer.hoistConstants(m.Config)
		if m.MTP != nil {
			m.MTP.Mixer.hoistConstants(m.Config)
		}
	}
}

// The fused decode graph (merged DeltaNet and shared-expert projections,
// hyper-connection scalars made at load)
// gives the unfused graph's logits bit for bit, in greedy decoding and in
// MTP speculative verify forwards (2-4 rows).
func TestFusedModelMatchesUnfused(t *testing.T) {
	prev := hcMetalKernels
	hcMetalKernels = false
	defer func() { hcMetalKernels = prev }()
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		f := tinyFixture(t, dir)
		if f.hidden%64 != 0 {
			t.Skipf("fixture hidden %d is not a multiple of 64", f.hidden)
		}
		const n, depth = 14, 3
		plain := f.fullModel(t, nil)
		quantizeLinearAttention(t, plain, false)
		fused := f.fullModel(t, nil)
		quantizeLinearAttention(t, fused, true)
		want, wantLogits := greedy(plain, tinyPrompt(), n)
		got, gotLogits := greedy(fused, tinyPrompt(), n)
		if !slices.Equal(got, want) {
			t.Fatalf("fused greedy %v, unfused %v", got, want)
		}
		for i := range wantLogits {
			if !slices.Equal(gotLogits[i], wantLogits[i]) {
				t.Fatalf("forward %d logits differ", i)
			}
		}
		_, _, _, specWant := speculative(t, plain, tinyPrompt(), n, depth, want)
		_, _, _, specGot := speculative(t, fused, tinyPrompt(), n, depth, want)
		for i := range specWant {
			if !slices.Equal(specGot[i], specWant[i]) {
				t.Fatalf("speculative forward %d logits differ", i)
			}
		}
	})
}
