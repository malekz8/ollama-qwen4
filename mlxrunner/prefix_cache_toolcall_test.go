package mlxrunner

import (
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/cache"
)

// TestToolCallMultiTurnPrefixCacheHit reproduces the three real-world causes of
// `cached: 0` on multi-turn tool-call conversations:
//  1. resumeOffset off-by-draftLookahead mismatch (cold eviction previously
//     merged away the resume checkpoint on MTP models with draftLookahead=1).
//  2. Multi-token assistant/thinking headers (e.g. 6-12 tokens before prompt
//     end) diverging before the preThinking=4 capture.
//  3. Trie splits losing TieredKVCache snapshots when TieredKVCache.Split
//     returned (nil, snapshot).
func TestToolCallMultiTurnPrefixCacheHit(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			tr := &snapshotTracker{}
			rec := &fakeRecurrentCache{tracker: tr}
			tiered := cache.NewTieredKVCache(prefixTiers())
			draft := &fakeRewindableCache{tracker: tr}
			pc := newPrefixCache([]cache.Cache{rec, tiered, draft})
			pc.draftLookahead = 1
			defer pc.close()

			feedStep := func(tokens []int32) {
				if len(tokens) == 0 {
					return
				}
				rec.feed(tokens)
				draft.feed(tokens)
				writeTiered([]*cache.TieredKVCache{tiered}, nil, tokens)
			}

			runTurn := func(prompt, generated []int32) int {
				s := pc.begin(prompt, nil)
				cached := len(prompt) - len(s.remaining)
				s.scheduleGenerationSnapshots()
				seed := len(prompt) - 1
				if cached < seed {
					feedStep(prompt[cached:seed])
				}
				s.attachPrefillSnapshots()
				if len(generated) > 0 {
					s.outputs = generated
					feedStep(prompt[seed:])
					feedStep(generated[:len(generated)-1])
				}
				s.close()
				return cached
			}

			ts := &tokenStream{}
			// Turn 1: system + tool schemas + user message + 8-token assistant/think header.
			sharedPrefix := ts.fresh(200)
			turn1Header := ts.fresh(8) // e.g. <|im_start|>assistant\n<think>\n</think>\n\n
			p1 := slices.Concat(sharedPrefix, turn1Header)
			g1 := ts.fresh(30) // thinking + <tool_call>...</tool_call>
			runTurn(p1, g1)

			// Simulate 16 GB Mac memory pressure evicting cold checkpoints before Turn 2.
			// Previously resumeOffset was 204 instead of 203 (draftLookahead=1), so
			// cold eviction merged the checkpoint away and Turn 2 got cached=0.
			for evictColdHistory([]*prefixCache{pc}, nil, nil) {
			}

			// Turn 2: re-rendered assistant tool call (header diverges 8 tokens
			// before len(p1), BEFORE the preThinking=4 capture!) + tool result + new header.
			turn2Suffix := ts.fresh(40)
			turn2Header := ts.fresh(8)
			p2 := slices.Concat(sharedPrefix, turn2Suffix, turn2Header)
			g2 := ts.fresh(25)
			cached2 := runTurn(p2, g2)
			if wantMin := len(p1) - 16 - pc.draftLookahead; cached2 < wantMin {
				t.Fatalf("turn 2 tool call got cached=%d, want >= %d (full shared prefix %d)", cached2, wantMin, len(sharedPrefix))
			}

			// Simulate cold eviction again before Turn 3.
			for evictColdHistory([]*prefixCache{pc}, nil, nil) {
			}

			// Turn 3: another tool call diverging 10 tokens before len(p2).
			p3 := slices.Concat(p2[:len(p2)-10], ts.fresh(35), ts.fresh(8))
			cached3 := runTurn(p3, ts.fresh(20))
			if wantMin := len(p2) - 16 - pc.draftLookahead; cached3 < wantMin {
				t.Fatalf("turn 3 tool call got cached=%d, want >= %d", cached3, wantMin)
			}
		})
	})
}

// TestTieredSplitPreservesSnapshotAcrossBranchSwitch verifies that splitting a
// trie edge containing a TieredKVCache snapshot preserves a restorable parent
// snapshot, so switching away to another conversation and returning to the
// split prefix gets a full cache hit instead of cached=0.
func TestTieredSplitPreservesSnapshotAcrossBranchSwitch(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			tiered := cache.NewTieredKVCache(prefixTiers())
			kv := cache.NewKVCache()
			pc := newPrefixCache([]cache.Cache{tiered, kv})
			defer pc.close()

			feedBoth := func(tokens []int32) {
				if len(tokens) == 0 {
					return
				}
				off := tiered.Offset()
				k, v := tokenKV(off, tokens)
				tiered.Update(nil, k, v)
				kv.Update(nil, k, v)
				mlx.Eval(tiered.State()...)
				mlx.Eval(kv.State()...)
			}

			run := func(prompt, gen []int32) int {
				s := pc.begin(prompt, nil)
				cached := len(prompt) - len(s.remaining)
				seed := len(prompt) - 1
				if cached < seed {
					feedBoth(prompt[cached:seed])
				}
				if len(gen) > 0 {
					s.outputs = gen
					feedBoth(prompt[seed:])
					feedBoth(gen[:len(gen)-1])
				}
				s.close()
				return cached
			}

			ts := &tokenStream{}
			shared := ts.fresh(120)
			// Turn 1: creates a single compressed edge [0, 149) with a tieredSnapshot.
			run(slices.Concat(shared, ts.fresh(20)), ts.fresh(10))

			// Turn 2: diverges at len(shared)=120 -> switchToPath calls splitNode on
			// [0, 149) at 120! Previously TieredKVCache.Split returned (nil, snap),
			// leaving the new parent [0, 120) with NO tiered snapshot.
			cached2 := run(slices.Concat(shared, ts.fresh(25)), ts.fresh(10))
			if cached2 != len(shared) {
				t.Fatalf("turn 2 cached=%d, want %d", cached2, len(shared))
			}

			// Turn 3: unrelated conversation switches live cache away from shared.
			run(ts.fresh(80), ts.fresh(10))

			// Turn 4: returns to shared prefix -> must restore from split parent [0, 120)!
			cached4 := run(slices.Concat(shared, ts.fresh(30)), ts.fresh(10))
			if cached4 != len(shared) {
				t.Fatalf("turn 4 after branch switch got cached=%d, want %d (split parent lost tiered snapshot)", cached4, len(shared))
			}
		})
	})
}
