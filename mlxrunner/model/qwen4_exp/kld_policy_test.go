package qwen4_exp

import (
	"slices"
	"testing"
)

func TestParsePolicy(t *testing.T) {
	for spec, want := range map[string]Policy{
		"exact":                 {Env: [][2]string{{envExpertMode, "exact"}}},
		"thr:0.08":              {Env: [][2]string{{envExpertMode, "threshold"}, {envExpertTau, "0.08"}}},
		"thr:0.12+prefetch:off": {Env: [][2]string{{envExpertMode, "threshold"}, {envExpertTau, "0.12"}, {envPrefetch, "off"}}},
		"thr:0.08+prefetch:router:4+block:2+draft:0.3+rough:0.1+share:0.05": {Block: 2, Env: [][2]string{
			{envExpertMode, "threshold"}, {envExpertTau, "0.08"}, {envPrefetch, "router"}, {envPrefetchN, "4"},
			{envDraftTau, "0.3"}, {envDraftRough, "0.1"}, {envDraftShare, "0.05"}}},
		"threshold+renorm+skip:off+overlap:off+direct:off+chunk:512": {Env: [][2]string{
			{envExpertMode, "threshold"}, {envThresholdRenorm, "on"}, {envSkipDropped, "off"}, {envOverlap, "off"},
			{envDirectSlots, "off"}, {envReadChunkKB, "512"}}},
		"exact+OLLAMA_QWEN4_PREFETCH_N=2+draft:off": {Env: [][2]string{{envExpertMode, "exact"}, {envPrefetchN, "2"}, {envDraftTau, "off"}}},
		"thr:0.1+thr:0.2": {Env: [][2]string{{envExpertMode, "threshold"}, {envExpertTau, "0.2"}}},
	} {
		got, err := ParsePolicy(spec)
		if err != nil {
			t.Fatalf("%q: %v", spec, err)
		}
		want.Name = spec
		if got.Name != want.Name || got.Block != want.Block || !slices.Equal(got.Env, want.Env) {
			t.Fatalf("%q: got %+v, want %+v", spec, got, want)
		}
	}
	for _, bad := range []string{
		"", "nope", "exact:1", "thr:x", "thr:-1", "thr:0.1:2", "prefetch", "prefetch:maybe", "prefetch:tau:0",
		"block:0", "block:x", "block:16", "draft", "draft:-1", "share:2", "rough:x", "renorm:maybe", "chunk:-1",
		"OLLAMA_QWEN4_EXPERT_BUDGET_MB=3000", "OLLAMA_QWEN4_EXPERT_READERS=2", "OLLAMA_QWEN4_MLX_CACHE_MB=1", "OLLAMA_SPEC_LENIENT=0.1",
	} {
		if p, err := ParsePolicy(bad); err == nil {
			t.Fatalf("%q accepted: %+v", bad, p)
		}
	}
}
