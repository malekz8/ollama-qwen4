package mlx

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/ollama/ollama/mlx/mlxthread/mlxthreadtest"
)

func randBF16(rng *rand.Rand, scale float64, dims ...int) *Array {
	n := 1
	for _, d := range dims {
		n *= d
	}
	vals := make([]float32, n)
	for i := range vals {
		vals[i] = float32(rng.NormFloat64() * scale)
	}
	return FromValues(vals, dims...).AsType(DTypeBFloat16)
}

func TestQwen4HCKernels(t *testing.T) {
	withMLXThread(t, func(t *mlxthreadtest.T) {
		if !MetalIsAvailable() || !isAppleGPU() {
			t.Skip("requires Apple Metal GPU")
		}
		const B, L, S, H = 1, 4, 4, 2048
		rng := rand.New(rand.NewPCG(42, 7))
		eps := float32(1e-6)
		epsArr := NewScalarArray(eps)
		countArr := NewScalarArray(float32(S)).AsType(DTypeBFloat16)

		x := randBF16(rng, 1.0, B, L, S, H)
		w := AddScalar(randBF16(rng, 0.1, S, H), 1)
		mix := randBF16(rng, 1.0, B, L, S, H)
		branch := randBF16(rng, 1.0, B, L, H)
		logits := randBF16(rng, 1.0, B, L, S)
		Eval(x, w, mix, branch, logits, epsArr, countArr)

		// 1. StreamRMSNorm parity
		gotNorm := Qwen4StreamRMSNorm(x, w, epsArr)
		if gotNorm == nil {
			t.Fatal("Qwen4StreamRMSNorm returned nil")
		}
		x32 := x.AsType(DTypeFloat32)
		refNorm := Mul(Mul(x32, Div(NewScalarArray(1), Add(Mean(Mul(x32, x32), -1, true), epsArr).Sqrt())), w.AsType(DTypeFloat32)).AsType(DTypeBFloat16)
		Eval(gotNorm, refNorm)
		diffN := maxAbsDiff(gotNorm, refNorm)
		t.Logf("StreamRMSNorm diff=%g", diffN)
		if diffN > 2e-2 {
			t.Fatalf("StreamRMSNorm max diff = %g", diffN)
		}

		// 2. HCMix parity
		gotMix := Qwen4HCMix(gotNorm, mix)
		if gotMix == nil {
			t.Fatal("Qwen4HCMix returned nil")
		}
		refMix := Div(Sum(Mul(gotNorm, Sigmoid(mix)), 2, false), countArr)
		Eval(gotMix, refMix)
		diffM := maxAbsDiff(gotMix, refMix)
		t.Logf("HCMix diff=%g", diffM)
		if diffM > 2e-2 {
			t.Fatalf("HCMix max diff = %g", diffM)
		}

		// 3. HCInject parity
		gotInj := Qwen4HCInject(x, branch, logits)
		if gotInj == nil {
			t.Fatal("Qwen4HCInject returned nil")
		}
		wt := Mul(Sigmoid(Div(logits, countArr)), FromValue(float32(2)).AsType(DTypeBFloat16))
		refInj := Add(x, Mul(ExpandDims(wt, -1), ExpandDims(branch, -2)))
		Eval(gotInj, refInj)
		diffI := maxAbsDiff(gotInj, refInj)
		t.Logf("HCInject diff=%g", diffI)
		if diffI > 0.0625 {
			t.Fatalf("HCInject max diff = %g", diffI)
		}
	})
}

func maxAbsDiff(a, b *Array) float64 {
	af := a.AsType(DTypeFloat32)
	bf := b.AsType(DTypeFloat32)
	Eval(af, bf)
	av, bv := af.Floats(), bf.Floats()
	var m float64
	for i := range av {
		if f := math.Abs(float64(av[i] - bv[i])); f > m {
			m = f
		}
	}
	return m
}
