package qwen4_exp

import (
	"os"
	"strconv"
)

const envPrefillChunk = "OLLAMA_QWEN4_PREFILL_CHUNK"

// defaultPrefillChunk bounds the runner's 2,048-token prefill chunks when the
// SSD expert cache is on. Measured 2026-12-04 on the 16 GB M5 (2750 MB budget):
// 2,048-token chunks of a 6.6K-token prompt pushed wired memory from 8.4 GB to
// 13.3 GB (scratch that grows with the chunk's offset), and a 5.1K-token tool
// result hit a Metal out-of-memory panic.
const defaultPrefillChunk = 512

// PrefillChunkCap caps the prefill chunk (OLLAMA_QWEN4_PREFILL_CHUNK, a token
// count; 0 or "off" = the runner's default).
func (m *Model) PrefillChunkCap(offset int) int {
	return prefillChunkCap(os.Getenv(envPrefillChunk))
}

func prefillChunkCap(v string) int {
	if v == "off" || v == "0" {
		return 0
	}
	if n, err := strconv.Atoi(v); err == nil && n > 0 {
		return n
	}
	return defaultPrefillChunk
}
