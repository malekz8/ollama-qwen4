package server

import (
	"net/http"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/mlxrunner"
	"github.com/ollama/ollama/mlxrunner/model/qwen4_exp"
	"github.com/ollama/ollama/types/model"
)

// Qwen4AdaptersHandler answers GET /api/qwen4/adapters[?model=<name>]:
// configured OLLAMA_QWEN4_LORA adapters plus the adapters actively loaded on
// the running MLX runner.
func (s *Server) Qwen4AdaptersHandler(c *gin.Context) {
	resp := api.Qwen4AdaptersResponse{
		Configured: []api.Qwen4AdapterInfo{},
		Loaded:     []api.Qwen4AdapterInfo{},
	}
	configured, err := qwen4_exp.ConfiguredAdapters()
	if err != nil {
		resp.Error = err.Error()
	} else if len(configured) > 0 {
		resp.Configured = configured
	}

	if s.sched != nil {
		filter := c.Query("model")
		var want model.Name
		if filter != "" {
			want = model.ParseName(filter)
		}
		s.sched.loadedMu.Lock()
		runners := make([]*runnerRef, 0, len(s.sched.loaded))
		for _, r := range s.sched.loaded {
			runners = append(runners, r)
		}
		s.sched.loadedMu.Unlock()

		for _, r := range runners {
			r.refMu.Lock()
			m, llama, loading := r.model.Load(), r.llama, r.loading
			r.refMu.Unlock()
			if m == nil || llama == nil || loading {
				continue
			}
			client, ok := llama.(*mlxrunner.Client)
			if !ok {
				continue
			}
			if filter != "" && !model.ParseName(m.Name).EqualFold(want) {
				continue
			}
			resp.Model = model.ParseName(m.ShortName).DisplayShortest()
			if loaded := client.LoadedAdapters(c.Request.Context()); len(loaded) > 0 {
				resp.Loaded = loaded
			}
			break
		}
	}

	c.JSON(http.StatusOK, resp)
}
