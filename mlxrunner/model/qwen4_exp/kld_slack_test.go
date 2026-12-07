package qwen4_exp

import (
	"math"
	"math/rand"
	"testing"
)

func randDist(r *rand.Rand, n int, sharp float64) []float32 {
	out := make([]float32, n)
	var sum float64
	w := make([]float64, n)
	for i := range w {
		w[i] = math.Exp(sharp * r.NormFloat64())
		sum += w[i]
	}
	for i := range w {
		out[i] = float32(w[i] / sum)
	}
	return out
}

func klOf(p []float32, q []float64) float64 {
	var kl float64
	for i, v := range p {
		if v > 0 {
			kl += float64(v) * math.Log(float64(v)/max(q[i], 1e-30))
		}
	}
	return kl
}

func TestInducedDistSlack(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	for trial := 0; trial < 50; trial++ {
		n := 64
		p, q := randDist(r, n, 2), randDist(r, n, 3)
		out := make([]float64, n)
		var std float64
		for i := range p {
			std += math.Min(float64(p[i]), float64(q[i]))
		}
		if a := inducedDistSlack(p, q, 0, 0, out); math.Abs(a-std) > 1e-6 || klOf(p, out) > 1e-6 {
			t.Fatalf("slack 0 not lossless: accept %v vs %v, kl %v", a, std, klOf(p, out))
		}
		prevA, prevKL := std, 0.0
		for _, eps := range []float64{0.1, 0.3, 1, 3} {
			a := inducedDistSlack(p, q, 0, eps, out)
			var sum, want float64
			for i := range out {
				sum += out[i]
				want += math.Min(float64(q[i]), (1+eps)*float64(p[i]))
			}
			if math.Abs(sum-1) > 1e-6 || math.Abs(a-want) > 1e-6 {
				t.Fatalf("eps %v: sum %v accept %v want %v", eps, sum, a, want)
			}
			kl := klOf(p, out)
			if a < prevA-1e-9 || kl < prevKL-1e-9 {
				t.Fatalf("eps %v: accept %v kl %v not monotone (prev %v %v)", eps, a, kl, prevA, prevKL)
			}
			prevA, prevKL = a, kl
		}
		inducedDistSlack(p, q, 0, 1e9, out)
		for i := range out {
			if math.Abs(out[i]-float64(q[i])) > 1e-6 {
				t.Fatalf("huge slack should accept every draft: out %v q %v", out[i], q[i])
			}
		}
	}
}
