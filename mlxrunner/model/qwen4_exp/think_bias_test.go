package qwen4_exp

import (
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlxrunner/sample"
	"github.com/ollama/ollama/mlxrunner/tokenizer"
)

// qwen4Tokenizer loads the Qwen 4 tokenizer from a local checkpoint
// (OLLAMA_QWEN4_TEST_MODEL, default ~/models/Qwen4-35B-A3B-MLX-4bit).
func qwen4Tokenizer(t *testing.T) *tokenizer.Tokenizer {
	t.Helper()
	dir := os.Getenv("OLLAMA_QWEN4_TEST_MODEL")
	if dir == "" {
		home, _ := os.UserHomeDir()
		dir = filepath.Join(home, "models", "Qwen4-35B-A3B-MLX-4bit")
	}
	data, err := os.ReadFile(filepath.Join(dir, "tokenizer.json"))
	if err != nil {
		t.Skipf("no local Qwen 4 tokenizer: %v", err)
	}
	cfg, _ := os.ReadFile(filepath.Join(dir, "tokenizer_config.json"))
	tok, err := tokenizer.LoadFromBytesWithConfig(data, &tokenizer.TokenizerConfig{TokenizerConfigJSON: cfg})
	if err != nil {
		t.Fatal(err)
	}
	return tok
}

func TestThinkBiasQwen4Vocab(t *testing.T) {
	tok := qwen4Tokenizer(t)
	tb, skipped := buildThinkBias(tok, sample.ThinkMarkerConfig{Bias: -2, LineStart: true})
	if tb == nil {
		t.Fatal("no think bias")
	}
	if !slices.Equal(tb.Open, []int32{248068}) {
		t.Errorf("open = %v, want <think> 248068", tb.Open)
	}
	for _, id := range []int32{248069, 248046, 248045} { // </think>, <|im_end|>, <|im_start|>
		if !slices.Contains(tb.Close, id) {
			t.Errorf("close set %v lacks %d", tb.Close, id)
		}
	}
	for _, w := range []string{" wait", " Hmm", "Wait", "Hmm"} {
		enc := tok.Encode(w, false)
		if len(enc) != 1 || !slices.Contains(tb.Tokens, enc[0]) {
			t.Errorf("%q (%v) missing from the penalized tokens", w, enc)
		}
	}
	for _, id := range tb.Tokens {
		if id >= 248044 {
			t.Errorf("special token %d among the markers", id)
		}
	}
	t.Logf("%d penalized tokens, skipped %v", len(tb.Tokens), skipped)

	// Thinking on: the rendered prompt ends inside <think>; off: the empty
	// block is closed, so answers are untouched.
	if !tb.After(false, []int32{248045, 1, 248068}) {
		t.Error("an open <think> should start inside")
	}
	if tb.After(false, []int32{248068, 248069}) {
		t.Error("a closed <think></think> should start outside")
	}

	if off, _ := buildThinkBias(tok, sample.ThinkMarkerConfig{}); off != nil {
		t.Error("zero bias should turn the penalties off")
	}
}

func TestThinkBiasQwen4Env(t *testing.T) {
	for _, c := range []struct {
		bias, markers string
		want          sample.ThinkMarkerConfig
		err           bool
	}{
		{"", "", sample.ThinkMarkerConfig{Bias: -2, LineStart: true}, false},
		{"-3.5", "paper", sample.ThinkMarkerConfig{Bias: -3.5}, false},
		{"off", "", sample.ThinkMarkerConfig{LineStart: true}, false},
		{"x", "", sample.ThinkMarkerConfig{}, true},
		{"", "all", sample.ThinkMarkerConfig{}, true},
	} {
		t.Setenv(envThinkBias, c.bias)
		t.Setenv(envThinkMarkers, c.markers)
		got, err := thinkBiasFromEnv()
		if (err != nil) != c.err || (!c.err && got != c.want) {
			t.Errorf("bias %q markers %q: %+v, %v; want %+v (err %v)", c.bias, c.markers, got, err, c.want, c.err)
		}
	}
}
