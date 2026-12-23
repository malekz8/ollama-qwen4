package server

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/url"
	"strings"
	"time"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/mlxrunner"
	"github.com/ollama/ollama/types/model"
)

// inklingExpertsTimeout bounds one proxied read of a runner's feed.
const inklingExpertsTimeout = 3 * time.Second

// expertFeedRunner is a loaded MLX runner that may serve the Inkling expert
// event feed.
type expertFeedRunner struct {
	name string
	port int
}

// expertFeedRunners lists the loaded MLX runners (the Inkling fork's SSD
// expert cache runs only in them), optionally only the model named.
func (s *Scheduler) expertFeedRunners(name string) []expertFeedRunner {
	s.loadedMu.Lock()
	runners := make([]*runnerRef, 0, len(s.loaded))
	for _, r := range s.loaded {
		runners = append(runners, r)
	}
	s.loadedMu.Unlock()

	var want model.Name
	if name != "" {
		want = model.ParseName(name)
	}
	var out []expertFeedRunner
	for _, r := range runners {
		r.refMu.Lock()
		m, llama, loading := r.model.Load(), r.llama, r.loading
		r.refMu.Unlock()
		if m == nil || llama == nil || loading {
			continue
		}
		if _, ok := llama.(*mlxrunner.Client); !ok {
			continue
		}
		if name != "" && !model.ParseName(m.Name).EqualFold(want) {
			continue
		}
		out = append(out, expertFeedRunner{name: model.ParseName(m.ShortName).DisplayShortest(), port: llama.GetPort()})
	}
	return out
}

// InklingExpertsHandler answers GET /api/inkling/experts[?since=<forward>
// &limit=<forwards>&resident=0&model=<name>]: the expert event feed of the
// loaded Inkling model (EXPERT-EVENTS.md), {"available": false} when none is
// loaded or its feed is off.
func (s *Server) InklingExpertsHandler(c *gin.Context) {
	query := url.Values{}
	for _, k := range []string{"since", "limit", "resident"} {
		if v := c.Query(k); v != "" {
			query.Set(k, v)
		}
	}
	var notes []string
	for _, r := range s.sched.expertFeedRunners(c.Query("model")) {
		resp, err := fetchExpertFeed(c.Request.Context(), r.port, query)
		if err != nil {
			notes = append(notes, fmt.Sprintf("%s: %v", r.name, err))
			continue
		}
		if !resp.Available {
			if resp.Note != "" {
				notes = append(notes, r.name+": "+resp.Note)
			}
			continue
		}
		resp.Model = r.name
		c.JSON(http.StatusOK, resp)
		return
	}
	resp := api.InklingExpertsResponse{Note: "no loaded Qwen 4 model with the SSD expert cache"}
	if len(notes) != 0 {
		resp.Note = strings.Join(notes, "; ")
	}
	c.JSON(http.StatusOK, resp)
}

func fetchExpertFeed(ctx context.Context, port int, query url.Values) (api.InklingExpertsResponse, error) {
	var resp api.InklingExpertsResponse
	ctx, cancel := context.WithTimeout(ctx, inklingExpertsTimeout)
	defer cancel()
	u := fmt.Sprintf("http://127.0.0.1:%d/v1/inkling/experts", port)
	if len(query) != 0 {
		u += "?" + query.Encode()
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u, nil)
	if err != nil {
		return resp, err
	}
	res, err := http.DefaultClient.Do(req)
	if err != nil {
		return resp, err
	}
	defer res.Body.Close()
	if res.StatusCode != http.StatusOK {
		// An older runner build without the route answers 404.
		return resp, fmt.Errorf("runner answered %s", res.Status)
	}
	return resp, json.NewDecoder(res.Body).Decode(&resp)
}
