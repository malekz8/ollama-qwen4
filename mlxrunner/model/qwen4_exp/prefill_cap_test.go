package qwen4_exp

import "testing"

func TestPrefillChunkCap(t *testing.T) {
	for v, want := range map[string]int{
		"":      defaultPrefillChunk,
		"off":   0,
		"0":     0,
		"256":   256,
		"2048":  2048,
		"-5":    defaultPrefillChunk,
		"x":     defaultPrefillChunk,
		" 128 ": defaultPrefillChunk, // not trimmed: falls back to the default
	} {
		if got := prefillChunkCap(v); got != want {
			t.Errorf("prefillChunkCap(%q) = %d, want %d", v, got, want)
		}
	}
	t.Setenv(envPrefillChunk, "384")
	if got := (&Model{}).PrefillChunkCap(0); got != 384 {
		t.Fatalf("PrefillChunkCap with %s=384: %d", envPrefillChunk, got)
	}
	t.Setenv(envPrefillChunk, "")
	if got := (&Model{}).PrefillChunkCap(4096); got != defaultPrefillChunk {
		t.Fatalf("PrefillChunkCap default: %d, want %d", got, defaultPrefillChunk)
	}
}
