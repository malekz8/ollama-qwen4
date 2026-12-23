package server

import (
	"context"
	"net/http"
	"net/http/httptest"
	"net/url"
	"testing"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/api"
)

// The client's request (POST with a JSON body) and curl's (GET ?model=) both
// reach the handler; a model that does not exist is a note, not an error.
func TestInklingSettingsHandler(t *testing.T) {
	gin.SetMode(gin.TestMode)
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	t.Setenv("OLLAMA_QWEN4_EXPERT_BUDGET_MB", "2540")
	t.Setenv("OLLAMA_QWEN4_PREFETCH_N", "4")
	s := &Server{}
	r := gin.New()
	r.GET("/api/qwen4/settings", s.InklingSettingsHandler)
	r.POST("/api/qwen4/settings", s.InklingSettingsHandler)
	r.GET("/api/inkling/settings", s.InklingSettingsHandler)
	r.POST("/api/inkling/settings", s.InklingSettingsHandler)
	srv := httptest.NewServer(r)
	defer srv.Close()

	base, _ := url.Parse(srv.URL)
	client := api.NewClient(base, srv.Client())
	resp, err := client.InklingSettings(context.Background(), "nope:latest")
	if err != nil {
		t.Fatal(err)
	}
	if resp.Note == "" || resp.Model != "" {
		t.Errorf("missing model: note %q model %q", resp.Note, resp.Model)
	}
	found := map[string]api.InklingSetting{}
	for _, st := range resp.Settings {
		found[st.Name] = st
	}
	if st := found["OLLAMA_QWEN4_EXPERT_BUDGET_MB"]; st.Value != "2540 MB" || st.Source != "env" || st.Group != "qwen4 experts" {
		t.Errorf("qwen4 budget: %+v", st)
	}
	if st := found["OLLAMA_QWEN4_PREFETCH_N"]; st.Value != "4" || st.Default != "8" || st.Group != "qwen4 prefetch" {
		t.Errorf("qwen4 prefetch n: %+v", st)
	}
	if st := found["OLLAMA_CONTEXT_LENGTH"]; st.Group != "service" {
		t.Errorf("service settings missing: %+v", st)
	}

	for _, path := range []string{"/api/qwen4/settings?model=nope:latest", "/api/inkling/settings?model=nope:latest"} {
		get, err := http.Get(srv.URL + path)
		if err != nil {
			t.Fatal(err)
		}
		get.Body.Close()
		if get.StatusCode != http.StatusOK {
			t.Errorf("GET %s: %s", path, get.Status)
		}
	}
}
