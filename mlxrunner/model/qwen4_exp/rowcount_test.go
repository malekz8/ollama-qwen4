package qwen4_exp

import (
	"math/rand/v2"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

// TestQuantizedMatmulRowCount records whether a 4-bit affine projection of
// Qwen 4's shapes gives each row the same bits when that row runs alone
// (1-row decode step) as inside an M-row forward (MTP verify). MLX routes
// M = 1 to qmv and M >= 2 to qmv_wide / qmv_mma on this GPU, which reduce in
// a different order. Informational: it logs, it does not fail.
func TestQuantizedMatmulRowCount(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		r := rand.New(rand.NewPCG(1, 2))
		for _, shape := range [][2]int{{2048, 12352}, {4096, 2048}, {2048, 512}} {
			K, N := shape[0], shape[1]
			wv := make([]float32, N*K)
			for i := range wv {
				wv[i] = float32(r.NormFloat64() * 0.02)
			}
			w := mlx.FromValues(wv, N, K).AsType(mlx.DTypeBFloat16)
			qw, qs, qb := mlx.Quantize(w, 64, 4, "affine")
			const maxM = 8
			xv := make([]float32, maxM*K)
			for i := range xv {
				xv[i] = float32(r.NormFloat64())
			}
			x := mlx.FromValues(xv, maxM, K).AsType(mlx.DTypeBFloat16)
			one := make([][]float32, maxM)
			for i := range maxM {
				y := mlx.QuantizedMatmul(x.Slice(mlx.Slice(i, i+1), mlx.Slice()), qw, qs, qb, true, 64, 4, "affine", nil)
				one[i] = y.AsType(mlx.DTypeFloat32).Floats()
			}
			for M := 2; M <= maxM; M++ {
				y := mlx.QuantizedMatmul(x.Slice(mlx.Slice(0, M), mlx.Slice()), qw, qs, qb, true, 64, 4, "affine", nil).AsType(mlx.DTypeFloat32).Floats()
				diff := 0
				for i := range M {
					for j := range N {
						if y[i*N+j] != one[i][j] {
							diff++
						}
					}
				}
				t.Logf("K %d N %d: M=%d differs from 1-row results at %d of %d outputs", K, N, M, diff, M*N)
			}
		}
	})
}
