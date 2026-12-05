package qwen4_exp

import (
	"encoding/json"
	"log/slog"
	"math"
	"os"
	"strings"
	"sync"

	"github.com/ollama/ollama/mlx"
)

// OLLAMA_QWEN4_RENORM_PROBE=<path> (analysis only; run in exact mode, where
// every routed expert is computed) measures, at every MoE visit, what
// dropping the routes whose normalized weight is below tau would do, with and
// without renormalizing the kept weights, against the full output. For each
// token row and tau in renormProbeTaus:
//
//	D = sum of dropped w_i E_i      (plain dropping's error is -D)
//	K = sum of kept    w_i E_i,     m = dropped mass
//	renorm output K/(1-m), so its error is K/(1-m) - (K+D) = K m/(1-m) - D
//
// It sums per layer: rows with drops, mean m, ||D||, ||renorm error||, the
// share of rows where renorm is closer, cos(D, K), and the routed output's
// energy ratio ||K/(1-m)||^2 / ||K+D||^2 (RScale's R) next to 1/(1-m); all
// norms are also relative to the layer's whole MoE output (routed + shared).
// The per-layer sums are written to path as JSON after each request.
const envRenormProbe = "OLLAMA_QWEN4_RENORM_PROBE"

var renormProbeTaus = []float32{0.05, 0.08, 0.12}

var renormProbePath = strings.TrimSpace(os.Getenv(envRenormProbe))

type renormProbeAcc struct {
	Rows, DropRows                 float64
	Mass, DropRel, RenormRel       float64
	RenormBetter, CosDK            float64
	EnergyRatio, EnergyBound       float64
	RenormOverDrop                 float64
	DropRelRouted, RenormRelRouted float64
}

var (
	renormProbeMu sync.Mutex
	// renormProbeStats[tau index][layer]
	renormProbeStats [][]renormProbeAcc
)

// probeRenorm measures one visit: x [B, L, H] input, down [B, L, k, H] route
// outputs, scores [B, L, k] normalized weights, shared [B, L, H].
func probeRenorm(layer int, down, scores, shared *mlx.Array) {
	if renormProbePath == "" || layer < 0 {
		return
	}
	dims := down.Dims()
	k, h := dims[len(dims)-2], dims[len(dims)-1]
	rows := down.Size() / (k * h)
	e := down.AsType(mlx.DTypeFloat32).Reshape(rows, k, h)
	w := scores.AsType(mlx.DTypeFloat32).Reshape(rows, k, 1)
	s := shared.AsType(mlx.DTypeFloat32).Reshape(rows, h)
	full := mlx.Sum(mlx.Mul(e, w), 1, false) // [rows, h]
	norm := func(a *mlx.Array) *mlx.Array { return mlx.Sum(mlx.Mul(a, a), -1, false).Sqrt() }
	total := norm(mlx.Add(full, s))
	fullN := norm(full)
	var outs []*mlx.Array
	for _, tau := range renormProbeTaus {
		keep := mlx.Sub(mlx.NewScalarArray(1), w.Less(mlx.NewScalarArray(tau)).AsType(mlx.DTypeFloat32))
		kw := mlx.Mul(w, keep)
		K := mlx.Sum(mlx.Mul(e, kw), 1, false)
		D := mlx.Sub(full, K)
		m := mlx.Sum(mlx.Sub(w, kw), 1, false).Reshape(rows)                                          // dropped mass
		scale := mlx.Div(m, mlx.Maximum(mlx.Sub(mlx.NewScalarArray(1), m), mlx.NewScalarArray(1e-3))) // m/(1-m)
		renErr := mlx.Sub(mlx.Mul(K, scale.Reshape(rows, 1)), D)
		dot := mlx.Sum(mlx.Mul(D, K), -1, false)
		renOut := mlx.Add(K, mlx.Mul(K, scale.Reshape(rows, 1))) // K/(1-m)
		outs = append(outs, m, norm(D), norm(renErr), norm(K), dot, norm(renOut))
	}
	outs = append(outs, total, fullN)
	mlx.Eval(outs...)
	vals := make([][]float32, len(outs))
	for i, a := range outs {
		vals[i] = a.Floats()
	}
	tot, fn := vals[len(vals)-2], vals[len(vals)-1]
	renormProbeMu.Lock()
	defer renormProbeMu.Unlock()
	if renormProbeStats == nil {
		renormProbeStats = make([][]renormProbeAcc, len(renormProbeTaus))
	}
	for t := range renormProbeTaus {
		for len(renormProbeStats[t]) <= layer {
			renormProbeStats[t] = append(renormProbeStats[t], renormProbeAcc{})
		}
		a := &renormProbeStats[t][layer]
		mm, dN, rN, kN, dot, roN := vals[6*t], vals[6*t+1], vals[6*t+2], vals[6*t+3], vals[6*t+4], vals[6*t+5]
		for r := range rows {
			a.Rows++
			if mm[r] <= 0 {
				continue
			}
			a.DropRows++
			a.Mass += float64(mm[r])
			a.DropRel += float64(dN[r] / max(tot[r], 1e-12))
			a.RenormRel += float64(rN[r] / max(tot[r], 1e-12))
			a.DropRelRouted += float64(dN[r] / max(fn[r], 1e-12))
			a.RenormRelRouted += float64(rN[r] / max(fn[r], 1e-12))
			if rN[r] < dN[r] {
				a.RenormBetter++
			}
			a.RenormOverDrop += float64(rN[r] / max(dN[r], 1e-12))
			a.CosDK += float64(dot[r] / max(dN[r]*kN[r], 1e-12))
			a.EnergyRatio += float64(roN[r] * roN[r] / max(fn[r]*fn[r], 1e-12))
			a.EnergyBound += 1 / math.Max(float64(1-mm[r]), 1e-3)
		}
	}
}

// writeRenormProbe writes the per-layer sums.
func writeRenormProbe() {
	if renormProbePath == "" {
		return
	}
	renormProbeMu.Lock()
	data, err := json.Marshal(map[string]any{"taus": renormProbeTaus, "layers": renormProbeStats})
	renormProbeMu.Unlock()
	if err == nil {
		err = os.WriteFile(renormProbePath, data, 0o644)
	}
	if err != nil {
		slog.Warn("Qwen renorm probe", "path", renormProbePath, "error", err)
	}
}
