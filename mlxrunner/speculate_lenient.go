package mlxrunner

import (
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"
	"sync"

	"github.com/ollama/ollama/mlx"
)

// Lenient draft acceptance (OLLAMA_SPEC_LENIENT=delta, 0 < delta <= 1, off by
// default). Besides the usual speculative rule (accept with min(1, p/q), which
// under greedy decoding accepts only the argmax), a draft token is accepted
// when the target, after the request's penalties and think bias, gives it at
// least delta times the probability of its most likely token. Lossy: near
// ties the target would have broken the other way are kept. Grammar-
// constrained rounds keep the exact rule.
const envSpecLenient = "OLLAMA_SPEC_LENIENT"

var specLenient = sync.OnceValues(func() (float64, error) {
	return parseSpecLenient(os.Getenv(envSpecLenient))
})

func parseSpecLenient(v string) (float64, error) {
	v = strings.TrimSpace(v)
	if v == "" || strings.EqualFold(v, "off") || v == "0" {
		return 0, nil
	}
	d, err := strconv.ParseFloat(v, 64)
	if err != nil || math.IsNaN(d) || d <= 0 || d > 1 {
		return 0, fmt.Errorf("%s=%q: want off or a number in (0, 1]", envSpecLenient, v)
	}
	return d, nil
}

// lenientMask returns 1 for each draft position whose token scores within
// log(delta) of that row's best score ([draftCount] int32), or nil when off.
func (r *Runner) lenientMask(slot int, rowLogits, draftTokens *mlx.Array, draftCount int) *mlx.Array {
	delta, err := specLenient()
	// A model may set its own delta (e.g. OLLAMA_QWEN4_SPEC_LENIENT), so two
	// models served by one process need not share it.
	if m, ok := r.Model.(interface{ SpecLenient() (float64, bool) }); ok {
		if d, set := m.SpecLenient(); set {
			delta, err = d, nil
		}
	}
	if err != nil || delta <= 0 {
		return nil
	}
	scores := r.Sampler.SpeculativeScores(slot, rowLogits, draftTokens)
	if scores == nil {
		return nil
	}
	if scores.NumDims() == 3 {
		scores = scores.Squeeze(0)
	}
	scores = scores.Slice(mlx.Slice(0, draftCount), mlx.Slice()).AsType(mlx.DTypeFloat32)
	ids := draftTokens.Reshape(draftCount, 1).AsType(mlx.DTypeInt32)
	chosen := scores.TakeAlongAxis(ids, -1).Squeeze(-1)
	best := scores.MaxAxis(-1, false)
	// best - chosen <= -log(delta)
	return best.Subtract(chosen).LessEqual(mlx.FromValue(float32(-math.Log(delta)))).AsType(mlx.DTypeInt32)
}
