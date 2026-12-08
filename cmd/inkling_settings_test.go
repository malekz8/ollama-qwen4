package cmd

import (
	"bytes"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
)

func testView() settingsView {
	now := time.Date(2026, 11, 22, 12, 0, 0, 0, time.UTC)
	return settingsView{
		opts: runOptions{Model: "inkling2-mini:oq25e", WordWrap: true, Think: &api.ThinkValue{Value: "high"},
			Options: map[string]any{"temperature": 0.0, "num_ctx": 16384}},
		verbose: true, host: "127.0.0.1:11435", now: now,
		show:    &api.ShowResponse{Parameters: "expert_mode                    threshold\nstop                           \"<|end_message|>\""},
		running: &api.ProcessModelResponse{Name: "inkling2-mini:oq25e", Size: 4951189516, ContextLength: 32768, ExpiresAt: now.Add(4 * time.Minute)},
		ink: &api.InklingSettingsResponse{Settings: []api.InklingSetting{
			{Group: "service", Name: "OLLAMA_CONTEXT_LENGTH", Value: "32768", Source: "env", Help: "Context length"},
			{Group: "experts", Name: "OLLAMA_INKLING_EXPERT_BUDGET_MB", Value: "2750 MB", Default: "off", Source: "env", Help: "RAM for resident expert slots"},
			{Group: "experts", Name: "OLLAMA_INKLING_THRESHOLD", Value: "0.08", Default: "0.08", Source: "default", Help: "routing weight cutoff"},
			{Group: "kv cache", Name: "OLLAMA_INKLING_KV_FLOOR", Value: "x", Default: "4", Source: "env", Help: "bits", Error: "bad floor"},
			{Group: "qwen4 experts", Name: "OLLAMA_QWEN4_EXPERT_TAU", Value: "0.12", Default: "0.08", Source: "env", Help: "qwen routing weight cutoff"},
			{Group: "thinking", Name: "OLLAMA_INKLING_THINK_MARKERS", Value: "paper+line", Default: "paper+line", Source: "default", Help: "words", Unused: "think bias is off"},
		}},
	}
}

func TestSettingsPrint(t *testing.T) {
	var b bytes.Buffer
	testView().print(&b)
	out := b.String()
	for _, want := range []string{
		"Session", "inkling2-mini:oq25e", "think            high", "verbose          on",
		"parameters       num_ctx 16384", "temperature 0",
		"parameters       expert_mode threshold", "unloads in 4m0s", "context 32768",
		"Service  (127.0.0.1:11435)", "CONTEXT_LENGTH         32768 [env]",
		"Inkling experts  (OLLAMA_INKLING_*)", "EXPERT_BUDGET_MB       2750 MB [env]", "default off",
		"THRESHOLD              0.08 ", "! bad floor (the model will not load)",
		"(unused: think bias is off)", "launchctl kickstart",
		"Qwen4 experts  (OLLAMA_QWEN4_*)", "  EXPERT_TAU             0.12 [env]",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("missing %q in:\n%s", want, out)
		}
	}
	if strings.Contains(out, "0.08; default") {
		t.Errorf("a value at its default should not repeat the default:\n%s", out)
	}
}

func TestSettingsPrintGroupAndStock(t *testing.T) {
	v := testView()
	v.groupArg = "kv"
	var b bytes.Buffer
	v.print(&b)
	out := b.String()
	if !strings.Contains(out, "KV_FLOOR") || strings.Contains(out, "Session") || strings.Contains(out, "EXPERT_BUDGET_MB") {
		t.Errorf("/settings kv:\n%s", out)
	}

	v = testView()
	v.groupArg = "qwen4"
	b.Reset()
	v.print(&b)
	out = b.String()
	if !strings.Contains(out, "EXPERT_TAU") || strings.Contains(out, "Inkling experts") || strings.Contains(out, "Session") {
		t.Errorf("/settings qwen4:\n%s", out)
	}

	v = testView()
	v.ink, v.inkErr, v.running = nil, api.StatusError{StatusCode: http.StatusNotFound}, nil
	b.Reset()
	v.print(&b)
	out = b.String()
	if !strings.Contains(out, "has no /api/inkling/settings") || !strings.Contains(out, "loads on your next message") {
		t.Errorf("stock server:\n%s", out)
	}
}
