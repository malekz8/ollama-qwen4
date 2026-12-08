package server

import (
	"fmt"
	"net/http"
	"os"
	"strings"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/mlxrunner/model/inkling2"
	"github.com/ollama/ollama/mlxrunner/model/qwen4_exp"
)

// inklingServiceEnvs are the stock Ollama settings that shape an Inkling
// session; /api/inkling/settings reports them beside the OLLAMA_INKLING_* and
// OLLAMA_QWEN4_* ones.
var inklingServiceEnvs = []string{
	"OLLAMA_HOST", "OLLAMA_CONTEXT_LENGTH", "OLLAMA_KEEP_ALIVE", "OLLAMA_NUM_PARALLEL",
	"OLLAMA_MAX_LOADED_MODELS", "OLLAMA_LOAD_TIMEOUT", "OLLAMA_MODELS", "OLLAMA_NOPRUNE",
}

// InklingSettingsHandler answers GET /api/inkling/settings[?model=name] and
// POST {"model": name} (what the client sends): the
// settings this server process (and so the runners it starts) would apply at
// the next model load.
func (s *Server) InklingSettingsHandler(c *gin.Context) {
	var resp api.InklingSettingsResponse
	var params map[string]any
	name := c.Query("model")
	if c.Request.Method == http.MethodPost && c.Request.ContentLength != 0 {
		var req api.InklingSettingsRequest
		if err := c.ShouldBindJSON(&req); err != nil {
			c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
			return
		}
		name = req.Model
	}
	if name != "" {
		if m, err := GetModel(name); err == nil {
			params, resp.Model = m.Options, name
		} else {
			resp.Note = fmt.Sprintf("model %q: %v; expert_mode shown without its Modelfile parameters", name, err)
		}
	}
	env := envconfig.AsMap()
	for _, name := range inklingServiceEnvs {
		v, ok := env[name]
		if !ok {
			continue
		}
		src := "default"
		if strings.TrimSpace(os.Getenv(name)) != "" {
			src = "env"
		}
		value := fmt.Sprint(v.Value)
		if name == "OLLAMA_CONTEXT_LENGTH" && value == "0" {
			value = "auto"
		}
		resp.Settings = append(resp.Settings, api.InklingSetting{Group: "service", Name: name, Value: value, Source: src, Help: v.Description})
	}
	resp.Settings = append(resp.Settings, inkling2.Settings(params)...)
	resp.Settings = append(resp.Settings, qwen4_exp.Settings()...) // groups "qwen4 ..."
	resp.Settings = append(resp.Settings, inklingWebSetting())
	c.JSON(http.StatusOK, resp)
}
