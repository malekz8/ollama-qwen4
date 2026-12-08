package qwen4_exp

import (
	"log/slog"
	"os"
	"runtime/pprof"
	"strconv"
	"strings"
	"sync"
	"time"
)

// OLLAMA_QWEN4_CPUPROFILE=<path> writes a Go CPU profile of the runner to
// path, starting at the first request (the first time the expert cache logs
// a request) and stopping OLLAMA_QWEN4_CPUPROFILE_SECONDS (default 90)
// later, to see where the runner's CPU time goes (go tool pprof).
const (
	envCPUProfile        = "OLLAMA_QWEN4_CPUPROFILE"
	envCPUProfileSeconds = "OLLAMA_QWEN4_CPUPROFILE_SECONDS"
)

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
		seconds := cpuProfileSeconds(os.Getenv(envCPUProfileSeconds))
		slog.Info("Qwen CPU profile started", "path", path, "seconds", seconds)
		time.AfterFunc(time.Duration(seconds)*time.Second, func() {
			pprof.StopCPUProfile()
			f.Close()
			slog.Info("Qwen CPU profile written", "path", path)
		})
	})
}

// defaultCPUProfileSeconds is the profile length when
// OLLAMA_QWEN4_CPUPROFILE_SECONDS is unset or not a positive integer.
const defaultCPUProfileSeconds = 90

func cpuProfileSeconds(v string) int {
	if n, err := strconv.Atoi(strings.TrimSpace(v)); err == nil && n > 0 {
		return n
	}
	return defaultCPUProfileSeconds
}
