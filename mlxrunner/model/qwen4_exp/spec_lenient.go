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
