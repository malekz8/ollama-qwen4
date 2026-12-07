package qwen4_exp

import (
	"log/slog"
	"math"
	"os"
	"strconv"
	"strings"
)

// OLLAMA_QWEN4_SPEC_LENIENT sets Qwen 4's lenient draft acceptance delta
// (off, or 0 < delta <= 1), in place of the runner-wide OLLAMA_SPEC_LENIENT,
// so one service can run Inkling with its delta and Qwen 4 with another.
// Unset: the runner-wide setting applies. Lenient acceptance is lossy:
// measure it with cmd/qwen4-kld -lenient.
const envQwen4SpecLenient = "OLLAMA_QWEN4_SPEC_LENIENT"

var qwen4SpecLenient, qwen4SpecLenientSet = func() (float64, bool) {
	v := strings.TrimSpace(os.Getenv(envQwen4SpecLenient))
	if v == "" {
		return 0, false
	}
	if strings.EqualFold(v, "off") || v == "0" {
		return 0, true
	}
	d, err := strconv.ParseFloat(v, 64)
	if err != nil || math.IsNaN(d) || d <= 0 || d > 1 {
		slog.Warn("Qwen lenient acceptance: want off or a number in (0, 1]; using the runner-wide setting", "env", envQwen4SpecLenient, "value", v)
		return 0, false
	}
	return d, true
}()

// SpecLenient reports Qwen 4's own lenient delta, if set.
func (m *Model) SpecLenient() (float64, bool) { return qwen4SpecLenient, qwen4SpecLenientSet }

// OLLAMA_QWEN4_SPEC_SLACK=eps (> 0, off by default) relaxes Qwen 4's standard
// speculative acceptance from min(1, p/q) to min(1, (1+eps) p/q): each draft
// token's accepted mass is capped at (1+eps) times its target probability,
// the KL-cheapest way to buy acceptance (kld_math.go inducedDistSlack).
// Lossy at T > 0, a no-op under greedy decoding. Measure it with
// cmd/qwen4-kld -slack. On the Dec 7 MTP (Q5_K, 2864 MB): eps 0.3 gave
// lenient 0.5's depth-1 acceptance (0.861) at KLD 0.045 vs bf16 (lenient 0.5: 0.066).
const envQwen4SpecSlack = "OLLAMA_QWEN4_SPEC_SLACK"

var qwen4SpecSlack = func() float64 {
	v := strings.TrimSpace(os.Getenv(envQwen4SpecSlack))
	if v == "" || strings.EqualFold(v, "off") {
		return 0
	}
	e, err := strconv.ParseFloat(v, 64)
	if err != nil || math.IsNaN(e) || math.IsInf(e, 0) || e < 0 {
		slog.Warn("Qwen slack acceptance: want off or a number >= 0; off", "env", envQwen4SpecSlack, "value", v)
		return 0
	}
	return e
}()

// SpecSlack reports Qwen 4's acceptance slack (0: standard acceptance).
func (m *Model) SpecSlack() float64 { return qwen4SpecSlack }
