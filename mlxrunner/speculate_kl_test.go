package mlxrunner

import (
	"math"
	"testing"
)

func TestKKTTargetOptRow(t *testing.T) {
	p := []float64{0.50, 0.25, 0.15, 0.10}
	q := []float64{0.30, 0.40, 0.20, 0.10}
	r := make([]float64, len(p))

	// Very large mu recovers exact p (KL ~ 0).
	kktTargetOptRow(p, q, 1e6, r)
	for i := range p {
		if math.Abs(r[i]-p[i]) > 1e-4 {
			t.Fatalf("large mu: r[%d]=%v, want %v", i, r[i], p[i])
		}
	}

	// Moderate mu increases overlap sum min(q, r) above sum min(q, p) with finite KL.
	kktTargetOptRow(p, q, 0.6, r)
	var sumR, overlapP, overlapR, kl float64
	for i := range p {
		sumR += r[i]
		overlapP += min(p[i], q[i])
		overlapR += min(r[i], q[i])
		kl += p[i] * math.Log(p[i]/r[i])
	}
	if math.Abs(sumR-1.0) > 1e-6 {
		t.Fatalf("sum(r)=%v, want 1", sumR)
	}
	if overlapR <= overlapP {
		t.Fatalf("expected KKT overlap %v > exact overlap %v", overlapR, overlapP)
	}
	if kl <= 0 || kl > 0.1 {
		t.Fatalf("unexpected KLD=%v", kl)
	}
}
