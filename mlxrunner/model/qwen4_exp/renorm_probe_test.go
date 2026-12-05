package qwen4_exp

import (
	"math"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

// The probe's two limits: identical expert outputs make renormalization
// exact (error 0, cos 1); orthogonal outputs make it worse than dropping
// (cos 0, error sqrt(||D||^2 + (m/(1-m))^2 ||K||^2) > ||D||).
func TestRenormProbeLimits(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		const k, h = 4, 8
		w := []float32{0.6, 0.25, 0.1, 0.05} // tau 0.08 drops the 0.05 route
		run := func(e []float32) renormProbeAcc {
			renormProbePath = "x"
			renormProbeStats = nil
			defer func() { renormProbePath = "" }()
			probeRenorm(0, mlx.FromValues(e, 1, 1, k, h), mlx.FromValues(w, 1, 1, k), mlx.Zeros(mlx.DTypeFloat32, 1, 1, h))
			return renormProbeStats[1][0]
		}
		same := make([]float32, k*h)
		ortho := make([]float32, k*h)
		for i := range k {
			for j := range h {
				same[i*h+j] = 1
			}
			ortho[i*h+i] = 1
		}
		a := run(same)
		if a.DropRows != 1 || math.Abs(a.Mass-0.05) > 1e-6 || a.RenormRel > 1e-5 || math.Abs(a.CosDK-1) > 1e-5 || a.RenormBetter != 1 {
			t.Fatalf("identical outputs: %+v", a)
		}
		b := run(ortho)
		if math.Abs(b.CosDK) > 1e-6 || b.RenormBetter != 0 || b.RenormOverDrop <= 1 {
			t.Fatalf("orthogonal outputs: %+v", b)
		}
		t.Logf("orthogonal: renorm error / drop error = %.3f, energy ratio %.4f vs 1/(1-m) %.4f", b.RenormOverDrop, b.EnergyRatio, b.EnergyBound)
	})
}
