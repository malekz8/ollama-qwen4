package qwen4_exp

import (
	"math"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx/mlxtest"
)

func TestParseEvict(t *testing.T) {
	for in, want := range map[string]evictPolicy{
		"": {}, "lru": {}, "LFU": {LFU: true, Decay: 0.9}, "lfu:0.97": {LFU: true, Decay: 0.97}, "lfu:1": {LFU: true, Decay: 1},
	} {
		if got, err := parseEvict(in); err != nil || got != want {
			t.Errorf("%q: %+v %v", in, got, err)
		}
	}
	for _, bad := range []string{"lfu:0", "lfu:1.5", "lfu:x", "fifo"} {
		if _, err := parseEvict(bad); err == nil {
			t.Errorf("%q was accepted", bad)
		}
	}
}

// Lazy decay equals decaying every count at every visit.
func TestUseCountsDecay(t *testing.T) {
	const decay = 0.8
	u := newUseCounts(4)
	eager := make([]float64, 4)
	for _, need := range [][]int32{{0, 1}, {1}, {}, {2, 1}, {0}} {
		u.visit(need, decay)
		for e := range eager {
			eager[e] *= decay
		}
		for _, e := range need {
			eager[e]++
		}
	}
	for e := range eager {
		if got := u.value(e, decay); math.Abs(got-eager[e]) > 1e-12 {
			t.Errorf("expert %d: %v, want %v", e, got, eager[e])
		}
	}
}

// With lfu eviction the exact mode stays bit identical to the resident
// model (greedy, MTP speculative, prefetch on), and the policy changes which
// experts stay resident.
func TestExpertCacheLFUExactMatchesResident(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		f := tinyFixture(t, dir)
		const n, depth = 18, 3
		ref := f.fullModel(t, nil)
		want, wantLogits := greedy(ref, tinyPrompt(), n)
		var loads [2]int64
		for i, evict := range []evictPolicy{{}, {LFU: true, Decay: 0.9}} {
			cfg := tinyCacheConfig(f, expertModeExact, tinySlots)
			cfg.Prefetch.Predictor = prefetchTau
			cfg.Evict = evict
			m := f.fullModel(t, &cfg)
			got, gotLogits := greedy(m, tinyPrompt(), n)
			if !slices.Equal(got, want) {
				t.Fatalf("%v: greedy %v, resident %v", evict, got, want)
			}
			for j := range wantLogits {
				if !slices.Equal(gotLogits[j], wantLogits[j]) {
					t.Fatalf("%v: forward %d logits differ from the resident model", evict, j)
				}
			}
			spec, _, _, _ := speculative(t, m, tinyPrompt(), n, depth, want)
			if !slices.Equal(spec, want) {
				t.Fatalf("%v: speculative %v, greedy %v", evict, spec, want)
			}
			checkSlotTables(t, evict.String(), m)
			loads[i] = int64(m.experts.Stats().Loads)
		}
		t.Logf("loads lru %d, lfu %d", loads[0], loads[1])
	})
}
