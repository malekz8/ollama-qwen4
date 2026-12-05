package qwen4_exp

import (
	"log/slog"
	"os"
	"runtime/pprof"
	"strings"
	"sync"
	"time"
)

// OLLAMA_QWEN4_CPUPROFILE=<path> writes a Go CPU profile of the runner to
// path, starting at the first request (the first time the expert cache logs
// a request) and stopping 90 seconds later, to see where the host time
// between a visit's routing read and its gathers goes (go tool pprof).
const envCPUProfile = "OLLAMA_QWEN4_CPUPROFILE"

const cpuProfileSeconds = 90

var cpuProfileOnce sync.Once

func startCPUProfile() {
	path := strings.TrimSpace(os.Getenv(envCPUProfile))
	if path == "" {
		return
	}
	cpuProfileOnce.Do(func() {
		f, err := os.Create(path)
		if err != nil {
			slog.Warn("Qwen CPU profile", "path", path, "error", err)
			return
		}
		if err := pprof.StartCPUProfile(f); err != nil {
			slog.Warn("Qwen CPU profile", "path", path, "error", err)
			f.Close()
			return
		}
		slog.Info("Qwen CPU profile started", "path", path, "seconds", cpuProfileSeconds)
		time.AfterFunc(cpuProfileSeconds*time.Second, func() {
			pprof.StopCPUProfile()
			f.Close()
			slog.Info("Qwen CPU profile written", "path", path)
		})
	})
}
