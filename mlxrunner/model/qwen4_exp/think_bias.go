package qwen4_exp

import (
	"log/slog"
	"os"
	"strings"

	"github.com/ollama/ollama/mlxrunner/sample"
	"github.com/ollama/ollama/mlxrunner/tokenizer"
)

// Thinking-only penalties (sample/think_markers.go, ported from Inkling): the
// overthinking markers (" wait", " Hmm", line-start "Wait", ...) get a logit
// bias only inside Qwen's <think> ... </think> segment. The sampler seeds
// each slot's gate from its prompt, so a prompt that ends in an open <think>
// starts inside and one rendered with thinking off (an empty, closed block)
// starts outside: answers, tool calls and think=false runs are untouched.
const (
	envThinkBias    = "OLLAMA_QWEN4_THINK_BIAS"    // bias (default -2); 0 or off disables
	envThinkMarkers = "OLLAMA_QWEN4_THINK_MARKERS" // paper | paper+line (default)
	envDRY          = "OLLAMA_QWEN4_DRY"           // DRY loop breaker: off (default), on, or mult[:base[:allowed[:last_n]]]
)

func drySpecFromEnv() string {
	return strings.TrimSpace(os.Getenv(envDRY))
}

func dryConfigFromEnv(tok *tokenizer.Tokenizer) (*sample.DRYConfig, error) {
	spec := drySpecFromEnv()
	if spec == "" {
		return nil, nil
	}
	var encode func(string) []int32
	if tok != nil {
		encode = func(w string) []int32 { return tok.Encode(w, false) }
	}
	return sample.BuildDRYConfig(encode, spec)
}

// DRYConfig is the runner hook: the DRY n-gram loop breaker for this model's
// sampler (nil: off).
func (m *Model) DRYConfig() *sample.DRYConfig {
	cfg, err := dryConfigFromEnv(m.tok)
	if err != nil {
		slog.Warn("qwen4 DRY disabled", "error", err)
		return nil
	}
	if cfg == nil {
		return nil
	}
	slog.Info("qwen4 DRY loop breaker", "spec", cfg.String(), "breakers", len(cfg.Breakers))
	return cfg
}

func thinkBiasFromEnv() (sample.ThinkMarkerConfig, error) {
	return sample.ThinkMarkerConfigFromEnv(envThinkBias, envThinkMarkers)
}

// buildThinkBias resolves <think>, its closers and the markers against tok
// (nil when off or the tokenizer has no <think> token).
func buildThinkBias(tok *tokenizer.Tokenizer, cfg sample.ThinkMarkerConfig) (*sample.ThinkBias, []string) {
	if tok == nil || cfg.Bias == 0 {
		return nil, nil
	}
	open, ok := tok.GetSpecialToken("<think>")
	if !ok {
		return nil, nil
	}
	var closeIDs []int32
	for _, name := range []string{"</think>", "<|im_end|>", "<|im_start|>"} {
		if id, ok := tok.GetSpecialToken(name); ok {
			closeIDs = append(closeIDs, id)
		}
	}
	encode := func(w string) []int32 { return tok.Encode(w, false) }
	return sample.NewThinkMarkerBias(encode, []int32{open}, closeIDs, cfg)
}

// ThinkBias is the runner hook: the think-only marker bias for this model's
// sampler (nil: off).
func (m *Model) ThinkBias() *sample.ThinkBias {
	cfg, err := thinkBiasFromEnv()
	if err != nil {
		slog.Warn("qwen4 think bias disabled", "error", err)
		return nil
	}
	tb, skipped := buildThinkBias(m.tok, cfg)
	if tb == nil {
		slog.Info("qwen4 think bias off")
		return nil
	}
	slog.Info("qwen4 think bias", "tokens", len(tb.Tokens), "bias", tb.Bias, "line_start", cfg.LineStart,
		"skipped", strings.Join(skipped, ","))
	return tb
}
