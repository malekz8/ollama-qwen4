package server

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/middleware"
	"github.com/ollama/ollama/types/model"
)

func TestQwen4AdaptersHandler(t *testing.T) {
	gin.SetMode(gin.TestMode)
	t.Setenv("OLLAMA_QWEN4_LORA", "pi=/tmp/pi-lora,code=/tmp/code-lora")
	s := &Server{sched: &Scheduler{loaded: map[string]*runnerRef{}}}
	r := gin.New()
	r.GET("/api/qwen4/adapters", s.Qwen4AdaptersHandler)

	w := httptest.NewRecorder()
	r.ServeHTTP(w, httptest.NewRequest(http.MethodGet, "/api/qwen4/adapters", nil))
	if w.Code != http.StatusOK {
		t.Fatalf("status = %d body = %s", w.Code, w.Body.String())
	}
	var resp api.Qwen4AdaptersResponse
	if err := json.Unmarshal(w.Body.Bytes(), &resp); err != nil {
		t.Fatal(err)
	}
	if len(resp.Configured) != 2 || resp.Configured[0].Name != "pi" || resp.Configured[0].Path != "/tmp/pi-lora" {
		t.Fatalf("configured = %+v", resp.Configured)
	}
	if resp.Loaded == nil || len(resp.Loaded) != 0 {
		t.Fatalf("loaded = %+v, want empty non-nil slice", resp.Loaded)
	}
	if resp.Error != "" {
		t.Fatalf("unexpected error: %s", resp.Error)
	}
}

func TestXAdapterAppliedHeaders(t *testing.T) {
	gin.SetMode(gin.TestMode)
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	const modelName = "qwen4-test"

	for _, tc := range []struct {
		name    string
		adapter string
		want    string
		stream  bool
	}{
		{"generate_none_nonstream", "", "none", false},
		{"generate_pi_nonstream", "pi", "pi", false},
		{"generate_none_stream", "", "none", true},
		{"generate_pi_stream", "pi", "pi", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			mock := mockRunner{
				CompletionResponse: llm.CompletionResponse{
					Content:        "ok",
					Done:           true,
					DoneReason:     llm.DoneReasonStop,
					AppliedAdapter: tc.want,
				},
			}
			s := newServerWithMockRunner(t, &mock)
			createSafetensorsTestModel(t, modelName, model.ConfigV2{
				ModelFormat: "safetensors", Capabilities: []string{"completion"},
			}, nil)
			r := gin.New()
			r.POST("/api/generate", s.GenerateHandler)
			srv := httptest.NewServer(r)
			defer srv.Close()
			opts := map[string]any{}
			if tc.adapter != "" {
				opts["adapter"] = tc.adapter
			}
			stream := tc.stream
			body, _ := json.Marshal(api.GenerateRequest{
				Model:   modelName,
				Prompt:  "hi",
				Options: opts,
				Stream:  &stream,
			})
			resp, err := srv.Client().Post(srv.URL+"/api/generate", "application/json", bytes.NewReader(body))
			if err != nil {
				t.Fatal(err)
			}
			resp.Body.Close()
			if resp.StatusCode != http.StatusOK {
				t.Fatalf("status = %d", resp.StatusCode)
			}
			if got := resp.Header.Get("X-Adapter-Applied"); got != tc.want {
				t.Fatalf("X-Adapter-Applied = %q, want %q", got, tc.want)
			}
		})
	}

	for _, tc := range []struct {
		name    string
		adapter string
		want    string
		stream  bool
		openai  bool
	}{
		{"chat_none_nonstream", "", "none", false, false},
		{"chat_pi_nonstream", "pi", "pi", false, false},
		{"chat_pi_stream", "pi", "pi", true, false},
		{"v1_chat_none_nonstream", "", "none", false, true},
		{"v1_chat_pi_nonstream", "pi", "pi", false, true},
		{"v1_chat_pi_stream", "pi", "pi", true, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			mock := mockRunner{
				CompletionResponse: llm.CompletionResponse{
					Content:        "hello",
					Done:           true,
					DoneReason:     llm.DoneReasonStop,
					AppliedAdapter: tc.want,
				},
			}
			s := newServerWithMockRunner(t, &mock)
			createSafetensorsTestModel(t, modelName, model.ConfigV2{
				ModelFormat: "safetensors", Capabilities: []string{"completion"},
			}, nil)

			r := gin.New()
			var path string
			var body []byte
			if tc.openai {
				r.POST("/v1/chat/completions", middleware.ChatMiddleware(nil), s.ChatHandler)
				path = "/v1/chat/completions"
				payload := map[string]any{
					"model":    modelName,
					"messages": []map[string]any{{"role": "user", "content": "hi"}},
					"stream":   tc.stream,
				}
				if tc.adapter != "" {
					payload["adapter"] = tc.adapter
				}
				body, _ = json.Marshal(payload)
			} else {
				r.POST("/api/chat", s.ChatHandler)
				path = "/api/chat"
				opts := map[string]any{}
				if tc.adapter != "" {
					opts["adapter"] = tc.adapter
				}
				stream := tc.stream
				body, _ = json.Marshal(api.ChatRequest{
					Model:    modelName,
					Messages: []api.Message{{Role: "user", Content: "hi"}},
					Options:  opts,
					Stream:   &stream,
				})
			}
			srv := httptest.NewServer(r)
			defer srv.Close()
			resp, err := srv.Client().Post(srv.URL+path, "application/json", bytes.NewReader(body))
			if err != nil {
				t.Fatal(err)
			}
			resp.Body.Close()
			if resp.StatusCode != http.StatusOK {
				t.Fatalf("status = %d", resp.StatusCode)
			}
			if got := resp.Header.Get("X-Adapter-Applied"); got != tc.want {
				t.Fatalf("X-Adapter-Applied = %q, want %q", got, tc.want)
			}
		})
	}
}
