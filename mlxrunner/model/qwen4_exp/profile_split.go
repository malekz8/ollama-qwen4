package qwen4_exp

import (
	"log/slog"
	"os"
	"sync"
	"time"

	"github.com/ollama/ollama/mlx"
)

// OLLAMA_QWEN4_PROFILE=split evaluates each stage of every layer on its own
// and times it, to split the GPU time of a step (after inkling2's
// profile_split.go). The extra syncs cost time themselves (one wait per
// stage), so the totals run above an unprofiled step; use the shares, not
// the sum. Results are unchanged: the same graph runs, only in more pieces.
// The expert cache logs the stage times with each request's stats.
const envProfile = "OLLAMA_QWEN4_PROFILE"

var splitProfiling = os.Getenv(envProfile) == "split"

// splitProfile sums the stage times of profiled forwards.
type splitProfile struct {
	Forwards int
	// Embed is the token embedding and stream expansion; PLE the n-gram
	// features added before some layers; AttnPrep the attention
	// hyper-connection's Prepare; DeltaNet and QSA the token mixers (linear
	// and full attention); AttnInject the attention Inject; MLPPrep the MLP
	// connection's Prepare; Router the router (softmax, top-k), evaluated
	// before the expert cache's routing read; Experts the expert gathers,
	// shared expert and route weighting (the expert cache's own read waits
	// are inside); MLPInject the MLP Inject; Tail the output mixer's Reduce; Head the
	// vocabulary projection (Unembed).
	Embed, PLE, AttnPrep, DeltaNet, QSA, AttnInject time.Duration
	MLPPrep, Router, Experts, MLPInject, Tail, Head time.Duration
}

var (
	splitMu    sync.Mutex
	splitTimes splitProfile
)

func splitMark(part *time.Duration, arrays ...*mlx.Array) {
	if !splitProfiling {
		return
	}
	start := time.Now()
	mlx.Eval(arrays...)
	d := time.Since(start)
	splitMu.Lock()
	*part += d
	splitMu.Unlock()
}

func splitForwardDone() {
	if !splitProfiling {
		return
	}
	splitMu.Lock()
	splitTimes.Forwards++
	splitMu.Unlock()
}

// takeSplitProfile returns and clears the accumulated stage times.
func takeSplitProfile() splitProfile {
	splitMu.Lock()
	defer splitMu.Unlock()
	out := splitTimes
	splitTimes = splitProfile{}
	return out
}

// logValue reports each stage in ms per token.
func (p splitProfile) logValue(tokens uint64) slog.Value {
	per := func(d time.Duration) float64 {
		if tokens == 0 {
			return 0
		}
		return float64(d.Microseconds()) / 1e3 / float64(tokens)
	}
	total := p.Embed + p.PLE + p.AttnPrep + p.DeltaNet + p.QSA + p.AttnInject + p.MLPPrep + p.Router + p.Experts + p.MLPInject + p.Tail + p.Head
	return slog.GroupValue(
		slog.Int("forwards", p.Forwards),
		slog.Float64("embed", per(p.Embed)),
		slog.Float64("ple", per(p.PLE)),
		slog.Float64("attn_prep", per(p.AttnPrep)),
		slog.Float64("deltanet", per(p.DeltaNet)),
		slog.Float64("qsa", per(p.QSA)),
		slog.Float64("attn_inject", per(p.AttnInject)),
		slog.Float64("mlp_prep", per(p.MLPPrep)),
		slog.Float64("router", per(p.Router)),
		slog.Float64("experts", per(p.Experts)),
		slog.Float64("mlp_inject", per(p.MLPInject)),
		slog.Float64("tail", per(p.Tail)),
		slog.Float64("head", per(p.Head)),
		slog.Float64("total", per(total)),
	)
}
