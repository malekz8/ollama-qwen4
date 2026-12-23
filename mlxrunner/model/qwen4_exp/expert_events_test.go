package qwen4_exp

import (
	"os"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

// TestExpertEventsBitIdentical runs the tiny model in threshold mode with
// prefetch, once with the feed recording every forward and once with it
// off: outputs are bit identical, and the records add up the way
// EXPERT-EVENTS.md promises.
func TestExpertEventsBitIdentical(t *testing.T) {
	dir := t.TempDir()
	t.Setenv(envExpertEvents, "")
	idle := expertEventsIdle
	defer func() { expertEventsIdle = idle }()
	mlxtest.Run(t, func(t *mlxtest.T) {
		f := tinyFixture(t, dir)
		cfg := tinyCacheConfig(f, expertModeThreshold, tinySlots)
		cfg.Tau = 0.2
		cfg.Prefetch.N = 2
		run := func(feed string) (*Model, [][]float32) {
			os.Setenv(envExpertEvents, feed)
			m := f.model(t, &cfg)
			var out [][]float32
			for i, rows := range tinySteps {
				mlx.Scoped(func() { out = append(out, bitsOf(f.forward(m, f.input(rows, uint64(i))))) })
			}
			return m, out
		}
		off, wantOut := run("off")
		if off.experts.events != nil {
			t.Fatal("feed off, recorder built")
		}
		m, gotOut := run("always")
		for i := range wantOut {
			if !slices.Equal(wantOut[i], gotOut[i]) {
				t.Fatalf("forward %d differs with the feed on", i)
			}
		}
		resp, ok := m.ExpertEvents(0, 1024, true)
		if !ok || !resp.Available {
			t.Fatal("no feed")
		}
		if resp.Layers != tinyLayers || resp.Experts != tinyExperts || resp.TopK != tinyTopK || len(resp.Plan) != tinyLayers {
			t.Fatalf("shape %d layers %d experts top-%d plan %d", resp.Layers, resp.Experts, resp.TopK, len(resp.Plan))
		}
		if resp.SlotBytes <= 0 || resp.SlotMB <= 0 {
			t.Fatalf("missing top-level slot_bytes/slot_mb: bytes=%d mb=%g", resp.SlotBytes, resp.SlotMB)
		}
		decodeForwards := 0
		for _, rows := range tinySteps {
			if rows <= eventDecodeTokens {
				decodeForwards++
			}
		}
		if got := len(resp.Records); got != decodeForwards*tinyLayers {
			t.Fatalf("%d records, want %d", got, decodeForwards*tinyLayers)
		}
		var routes, misses, dropped uint64
		for _, r := range resp.Records {
			routes += uint64(r.Routes)
			misses += uint64(r.Misses)
			dropped += uint64(r.Dropped)
			// every chosen expert is in exactly one of hit, loaded, skipped
			seen := map[int]int{}
			for _, set := range [][]int{r.HitIDs, r.LoadedIDs, r.SkippedIDs} {
				for _, e := range set {
					seen[e]++
				}
			}
			for _, e := range r.ChosenIDs {
				if seen[e] != 1 {
					t.Fatalf("forward %d layer %d: expert %d in %d of hit/loaded/skipped (%+v)", r.Forward, r.Layer, e, seen[e], r)
				}
			}
			if len(seen) != len(r.ChosenIDs) {
				t.Fatalf("forward %d layer %d: hit/loaded/skipped hold experts nobody chose", r.Forward, r.Layer)
			}
			if r.Routes != r.Rows*tinyTopK || len(r.IDs) != tinyTopK {
				t.Fatalf("record routes %d rows %d ids %d", r.Routes, r.Rows, len(r.IDs))
			}
		}
		if routes != resp.Decode.Routes || misses != resp.Decode.Misses || dropped != resp.Decode.Dropped {
			t.Fatalf("records sum routes %d misses %d dropped %d, decode totals %+v", routes, misses, dropped, resp.Decode)
		}
		st := m.experts.Stats()
		if resp.Decode.Routes+resp.Prefill.Routes != st.Routes || resp.Decode.Tokens+resp.Prefill.Tokens != st.Tokens {
			t.Fatalf("totals %+v + %+v vs stats routes %d tokens %d", resp.Decode, resp.Prefill, st.Routes, st.Tokens)
		}
		var prefetched, wasted int
		for _, r := range resp.Records {
			prefetched += len(r.PrefetchedIDs)
			wasted += len(r.WastedIDs)
		}
		t.Logf("%d records, decode %+v, prefetched %d, wasted %d, dropped %d", len(resp.Records), resp.Decode, prefetched, wasted, dropped)
	})
}
