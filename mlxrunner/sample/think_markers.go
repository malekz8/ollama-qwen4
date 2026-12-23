package sample

import (
	"fmt"
	"os"
	"strconv"
	"strings"
)

// Thinking-only penalties shared by the models that think in a marked
// segment (Inkling's <|content_thinking|>, Qwen's <think>): the overthinking
// markers of the qwenara studio (the same 49 words its MLX and llama.cpp
// servers use) get a logit bias, but only while the model is inside the
// thinking segment. Answers, tool calls and runs with thinking off are
// untouched.

// DefaultThinkMarkerBias is the default think-only marker bias.
const DefaultThinkMarkerBias = -2

// ThinkMarkers are the paper's 49 overthinking markers. Words that are not a
// single token in a vocabulary are skipped.
var ThinkMarkers = []string{
	" perhaps", " maybe", " wait", " Wait", " actually", " hold", " Hmm", " hmm", " Alternatively",
	" alternatively", " However", " however", " instead", " Instead", " But", " but", " though",
	" although", " yet", " rather", " unless", " otherwise", " nonetheless", " nevertheless",
	" regardless", " still", " anyway", " Or", " or", " either", " whether", " uncertain", " unsure",
	" possibly", " might", " could", " another", " different", " reconsider", " rethink", " backtrack",
	" retry", " revisit", " doubt", " confused", " wrong", " mistake", " error", " incorrect",
}

// LineStartMarkers are hesitation words at the start of a line (no leading
// space), where looped reasoning models tend to second-guess.
var LineStartMarkers = []string{
	"Wait", "Hmm", "Hmmm", "Actually", "Maybe", "Perhaps", "Alternatively",
	" Actually", "Hold", "Check", "Verify", "Double", "Let's",
}

// ThinkMarkerConfig is a model's parsed think-penalty environment.
type ThinkMarkerConfig struct {
	Bias      float32
	LineStart bool
}

// ThinkMarkerConfigFromEnv reads biasEnv (a bias, default -2; 0 or off
// disables) and markersEnv (paper, or paper+line, the default).
func ThinkMarkerConfigFromEnv(biasEnv, markersEnv string) (ThinkMarkerConfig, error) {
	cfg := ThinkMarkerConfig{Bias: DefaultThinkMarkerBias, LineStart: true}
	if s := strings.TrimSpace(os.Getenv(biasEnv)); s != "" {
		if strings.EqualFold(s, "off") {
			cfg.Bias = 0
		} else {
			v, err := strconv.ParseFloat(s, 32)
			if err != nil {
				return cfg, fmt.Errorf("%s=%q: %w", biasEnv, s, err)
			}
			cfg.Bias = float32(v)
		}
	}
	switch s := strings.ToLower(strings.TrimSpace(os.Getenv(markersEnv))); s {
	case "", "paper+line":
	case "paper":
		cfg.LineStart = false
	default:
		return cfg, fmt.Errorf("%s=%q: want paper or paper+line", markersEnv, s)
	}
	return cfg, nil
}

// NewThinkMarkerBias resolves the markers with encode (a word -> its tokens)
// and returns the bias for the given open and close tokens, plus the words
// skipped because they are not one token. Nil when the bias is zero or there
// is no open token.
func NewThinkMarkerBias(encode func(string) []int32, open, close []int32, cfg ThinkMarkerConfig) (*ThinkBias, []string) {
	if cfg.Bias == 0 || len(open) == 0 {
		return nil, nil
	}
	words := ThinkMarkers
	if cfg.LineStart {
		words = append(append([]string(nil), ThinkMarkers...), LineStartMarkers...)
	}
	var ids []int32
	var skipped []string
	seen := map[int32]bool{}
	for _, w := range words {
		enc := encode(w)
		if len(enc) != 1 {
			skipped = append(skipped, w)
			continue
		}
		if !seen[enc[0]] {
			seen[enc[0]] = true
			ids = append(ids, enc[0])
		}
	}
	return &ThinkBias{Open: open, Close: close, Tokens: ids, Bias: cfg.Bias}, skipped
}

// FormatThinkMarkerBias is the settings-report form of a bias ("off" for 0).
func FormatThinkMarkerBias(b float32) string {
	if b == 0 {
		return "off"
	}
	return fmt.Sprint(b)
}
