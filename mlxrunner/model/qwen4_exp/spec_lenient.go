package qwen4_exp

import (
	"fmt"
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
	d, set, err := parseQwen4SpecLenient(os.Getenv(envQwen4SpecLenient))
	if err != nil {
		slog.Warn("Qwen lenient acceptance: want off or a number in (0, 1]; using the runner-wide setting", "env", envQwen4SpecLenient, "value", strings.TrimSpace(os.Getenv(envQwen4SpecLenient)))
	}
	return d, set
}()

// parseQwen4SpecLenient reads OLLAMA_QWEN4_SPEC_LENIENT: set is false when
// the runner-wide setting applies (unset, or an invalid value: err).
func parseQwen4SpecLenient(v string) (delta float64, set bool, err error) {
	v = strings.TrimSpace(v)
	if v == "" {
		return 0, false, nil
	}
	if strings.EqualFold(v, "off") || v == "0" {
		return 0, true, nil
	}
	d, perr := strconv.ParseFloat(v, 64)
	if perr != nil || math.IsNaN(d) || d <= 0 || d > 1 {
		return 0, false, fmt.Errorf("%s=%q: want off or a number in (0, 1]", envQwen4SpecLenient, v)
	}
	return d, true, nil
}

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
	e, err := parseQwen4SpecSlack(os.Getenv(envQwen4SpecSlack))
	if err != nil {
		slog.Warn("Qwen slack acceptance: want off or a number >= 0; off", "env", envQwen4SpecSlack, "value", strings.TrimSpace(os.Getenv(envQwen4SpecSlack)))
	}
	return e
}()

// parseQwen4SpecSlack reads OLLAMA_QWEN4_SPEC_SLACK (0: off; an invalid
// value is off, with err).
func parseQwen4SpecSlack(v string) (float64, error) {
	v = strings.TrimSpace(v)
	if v == "" || strings.EqualFold(v, "off") {
		return 0, nil
	}
	e, err := strconv.ParseFloat(v, 64)
	if err != nil || math.IsNaN(e) || math.IsInf(e, 0) || e < 0 {
		return 0, fmt.Errorf("%s=%q: want off or a number >= 0", envQwen4SpecSlack, v)
	}
	return e, nil
}

// SpecSlack reports Qwen 4's acceptance slack (0: standard acceptance).
func (m *Model) SpecSlack() float64 { return qwen4SpecSlack }

// OLLAMA_QWEN4_KL_MU=mu (> 0, off by default) enables exact KKT KL-optimal
// speculative acceptance (r = argmax_r sum min(q, r) - mu * KL(p || r)) on
// sparse top-k/top-p sampled verify rounds. Smaller mu buys more acceptance at
// higher KLD; mu -> +inf recovers standard lossless acceptance.
const envQwen4KLMu = "OLLAMA_QWEN4_KL_MU"

var qwen4KLMu = func() float64 {
	mu, err := parseQwen4KLMu(os.Getenv(envQwen4KLMu))
	if err != nil {
		slog.Warn("Qwen KKT KL mu: want off or a number > 0; off", "env", envQwen4KLMu, "value", strings.TrimSpace(os.Getenv(envQwen4KLMu)))
	}
	return mu
}()

func parseQwen4KLMu(v string) (float64, error) {
	v = strings.TrimSpace(v)
	if v == "" || strings.EqualFold(v, "off") || v == "0" {
		return 0, nil
	}
	mu, err := strconv.ParseFloat(v, 64)
	if err != nil || math.IsNaN(mu) || math.IsInf(mu, 0) || mu <= 0 {
		return 0, fmt.Errorf("%s=%q: want off or a number > 0", envQwen4KLMu, v)
	}
	return mu, nil
}

// SpecKLMu reports Qwen 4's KKT KL-optimal acceptance penalty mu (0: off).
func (m *Model) SpecKLMu() float64 { return qwen4KLMu }

// OLLAMA_QWEN4_KL_TARGET=t (> 0, off by default) runs a closed-loop per-request
// controller over KKT mu so live speculative KL(p || r) tracks target t nats
// (preventing high-entropy tasks from exceeding the KLD budget while spending
// unused KLD headroom on low-entropy code/math tasks).
const envQwen4KLTarget = "OLLAMA_QWEN4_KL_TARGET"

var qwen4KLTarget = func() float64 {
	t, err := parseQwen4KLTarget(os.Getenv(envQwen4KLTarget))
	if err != nil {
		slog.Warn("Qwen KKT KL target: want off or a number > 0; off", "env", envQwen4KLTarget, "value", strings.TrimSpace(os.Getenv(envQwen4KLTarget)))
	}
	return t
}()

func parseQwen4KLTarget(v string) (float64, error) {
	v = strings.TrimSpace(v)
	if v == "" || strings.EqualFold(v, "off") || v == "0" {
		return 0, nil
	}
	t, err := strconv.ParseFloat(v, 64)
	if err != nil || math.IsNaN(t) || math.IsInf(t, 0) || t <= 0 {
		return 0, fmt.Errorf("%s=%q: want off or a number > 0", envQwen4KLTarget, v)
	}
	return t, nil
}

// SpecKLTarget reports Qwen 4's closed-loop per-token KLD target (0: off).
func (m *Model) SpecKLTarget() float64 { return qwen4KLTarget }
