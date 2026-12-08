package qwen4_exp

import (
	"log/slog"
	"os"
	"strings"
	"time"

	"github.com/ollama/ollama/mlx"
)

// OLLAMA_QWEN4_MEMLOG=1 logs MLX memory (active, buffer cache, peak since the
// previous line) at each layer of every forward longer than a decode step
// (prefill chunks), to find what drives memory up during long prompts. It
// reads counters only; it evaluates nothing.
const envMemlog = "OLLAMA_QWEN4_MEMLOG"

var memlog = parseMemlog(os.Getenv(envMemlog))

// parseMemlog reads OLLAMA_QWEN4_MEMLOG: only "1" turns it on.
func parseMemlog(v string) bool { return strings.TrimSpace(v) == "1" }

type memlogForward struct {
	on    bool
	rows  int
	start time.Time
}

func beginMemlog(rows int) memlogForward {
	if !memlog || rows <= eventDecodeTokens {
		return memlogForward{}
	}
	mlx.ResetPeakMemory()
	slog.Info("Qwen memlog forward", "rows", rows, "active_mb", mlx.ActiveMemory()>>20, "cache_mb", mlx.CacheMemory()>>20)
	return memlogForward{on: true, rows: rows, start: time.Now()}
}

func (f memlogForward) mark(layer int, stage string) {
	if !f.on {
		return
	}
	slog.Info("Qwen memlog", "layer", layer, "stage", stage, "ms", time.Since(f.start).Milliseconds(),
		"active_mb", mlx.ActiveMemory()>>20, "cache_mb", mlx.CacheMemory()>>20, "peak_mb", mlx.PeakMemory()>>20)
	mlx.ResetPeakMemory()
}
