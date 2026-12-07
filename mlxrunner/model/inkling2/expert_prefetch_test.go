package inkling2

import (
	"bytes"
	"math"
	"math/rand/v2"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

func prefetchSetting(t fataler, spec string) prefetchConfig {
	t.Helper()
	p, err := ParsePrefetchSetting(spec, 0, 0)
	if err != nil {
		t.Fatal(err)
	}
	return p.cfg
}

// withPrefetch is a cache config with a prefetch setting (N 3 by default:
// the tiny model has 8 experts, top-2).
func withPrefetch(t fataler, cfg expertCacheConfig, spec string) expertCacheConfig {
	t.Helper()
	pf := prefetchSetting(t, spec)
	if pf.N == defaultPrefetchConfig().N {
		pf.N = 3
	}
	pf.PoolBytes, pf.DecayTokens = cfg.Prefetch.PoolBytes, cfg.Prefetch.DecayTokens
	cfg.Prefetch = pf
	return cfg
}

func TestPrefetchConfig(t *testing.T) {
	for spec, want := range map[string]string{
		"off": "off", "router": "router:8:1", "cooc:16": "cooc:16:1", "both:4:2": "both:4:2", "tau:4": "tau:4:1",
	} {
		p, err := ParsePrefetchSetting(spec, 0, 0)
		if err != nil || p.String() != want {
			t.Errorf("%q: %v %v", spec, p, err)
		}
	}
	if p, err := ParsePrefetchSetting("router", 8, 2); err != nil || p.String() != "router:8:2" {
		t.Errorf("defaults: %v %v", p, err)
	}
	for _, spec := range []string{"", "off:3", "both:0", "both:1:2:3", "ahead"} {
		if _, err := ParsePrefetchSetting(spec, 0, 0); err == nil {
			t.Errorf("%q: expected an error", spec)
		}
	}
	t.Setenv(envExpertBudget, "100")
	t.Setenv(envExpertPlan, "")
	t.Setenv("HOME", t.TempDir())
	t.Setenv(envExpertMode, "")
	cfg, _, err := loadExpertCacheConfig(nil)
	if err != nil || cfg.Prefetch.String() != "tau:8:1" || cfg.Prefetch.PoolBytes != 128e6 {
		t.Fatalf("default prefetch: %+v %v", cfg.Prefetch, err)
	}
	t.Setenv(envPrefetch, "router")
	t.Setenv(envPrefetchN, "8")
	t.Setenv(envPrefetchDepth, "2")
	t.Setenv(envPrefetchMB, "64")
	t.Setenv(envPrefetchCooc, "/x/cooc.json")
	cfg, _, err = loadExpertCacheConfig(nil)
	if err != nil || cfg.Prefetch.String() != "router:8:2" || cfg.Prefetch.PoolBytes != 64e6 || cfg.Prefetch.CoocPath != "/x/cooc.json" {
		t.Fatalf("env prefetch: %+v %v", cfg.Prefetch, err)
	}
	t.Setenv(envPrefetch, "sometimes")
	if _, _, err := loadExpertCacheConfig(nil); err == nil {
		t.Fatal("expected an error for an unknown predictor")
	}
}

type prefetchRun struct {
	logits []float32
	stats  ExpertCacheStats
}

// prefetchPrompts are a decode run, a grouped (segmented with 3 slots)
// prefill and a short prefill; every forward runs the loop core.
func prefetchPrompts(c textConfig) []struct {
	ids     []int32
	prefill int
} {
	r := rand.New(rand.NewPCG(31, 7))
	long := randomPrompt(r, 100, c.UnpaddedVocab)
	return []struct {
		ids     []int32
		prefill int
	}{{long[:40], 1}, {long, 96}, {tinyPrompt, 4}}
}

func runPrefetch(t *mlxtest.T, f *cacheFixture, cfg expertCacheConfig, tune func(*targetModel)) prefetchRun {
	t.Helper()
	m := f.cached(t, cfg)
	if tune != nil {
		tune(m)
	}
	var out []float32
	for _, p := range prefetchPrompts(f.c) {
		out = append(out, runPrompt(t, m, p.ids, p.prefill)...)
	}
	return prefetchRun{out, m.experts.Stats()}
}

// Prefetch never changes routing, residency or results: logits are bit
// identical with prefetch off and with every predictor, in exact and
// threshold modes, over decode steps, grouped (segmented) and short
// prefills and the loop core, also with slow reads that make on-demand reads
// wait for or take over prefetches.
func TestPrefetchBitIdentical(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			c := tinyOQConfig()
			f := newCacheFixture(t, dir, c, 41)
			ref := loadTiny(t, c, f.quantized)
			var want []float32
			for _, p := range prefetchPrompts(c) {
				want = append(want, runPrompt(t, ref, p.ids, p.prefill)...)
			}
			for _, mode := range []struct {
				name string
				cfg  expertCacheConfig
			}{
				{"exact", f.config(expertModeExact, 3)},
				{"threshold weight:0.45", thresholdConfig(f, 3, thresholdPolicy{Rule: thresholdWeight, Tau: 0.45})},
				{"threshold mass:0.3", thresholdConfig(f, 3, thresholdPolicy{Rule: thresholdMass, Tau: 0.3})},
			} {
				off := runPrefetch(t, f, withPrefetch(t, mode.cfg, "off"), nil)
				if mode.name == "exact" && !slices.Equal(off.logits, want) {
					t.Fatalf("exact without prefetch differs from the resident model")
				}
				if s := off.stats.PrefetchStats; s.Queued != 0 || s.Reads != 0 {
					t.Fatalf("%s off: prefetch counters %+v", mode.name, s)
				}
				for _, tc := range []struct {
					spec  string
					delay time.Duration
				}{
					{"router", 0}, {"cooc", 0}, {"both", 0}, {"both:3:2", 0}, {"both:4:2", 300 * time.Microsecond},
				} {
					coreTargets := 0
					var m *targetModel
					got := runPrefetch(t, f, withPrefetch(t, mode.cfg, tc.spec), func(cached *targetModel) {
						m = cached
						m.experts.store.readDelay = tc.delay
						m.experts.store.trackActive = true
						m.experts.pf.hook = func(ev prefetchEvent) {
							if m.plan[ev.target].pass > 0 {
								coreTargets++
							}
						}
					})
					name := mode.name + " prefetch " + tc.spec
					if !slices.Equal(got.logits, off.logits) {
						t.Fatalf("%s: logits differ from prefetch off (max |diff| %g)", name, maxAbsDiff(got.logits, off.logits))
					}
					a, b := got.stats, off.stats
					if a.Loads != b.Loads || a.Misses != b.Misses || a.Hits != b.Hits || a.Dropped != b.Dropped || a.DroppedMass != b.DroppedMass {
						t.Fatalf("%s: routing counters differ: %+v vs off %+v", name, a, b)
					}
					p := a.PrefetchStats
					served := p.StagedHits + p.InflightHit + p.Takeovers
					t.Logf("%s: visits %d predicted %d queued %d reads %d staged %d inflight %d takeovers %d cancelled %d wasted %d; recall queued %.2f; read wait %v (off %v)",
						name, p.Visits, p.Predicted, p.Queued, p.Reads, p.StagedHits, p.InflightHit, p.Takeovers, p.Cancelled, p.Wasted,
						float64(p.RecallHits[recallQueued])/float64(max(1, p.RecallMisses)), a.ReadWait, b.ReadWait)
					if p.Visits == 0 || p.Queued == 0 || served == 0 || coreTargets == 0 || p.RecallVisits == 0 {
						t.Fatalf("%s: prefetch did nothing: %+v (core targets %d)", name, p, coreTargets)
					}
					if n := m.experts.store.duplicates; n != 0 {
						t.Fatalf("%s: %d duplicate concurrent reads", name, n)
					}
					if a.BytesRead < b.BytesRead {
						t.Fatalf("%s: read %d bytes, fewer than without prefetch (%d)", name, a.BytesRead, b.BytesRead)
					}
				}
			}
		})
	})
}

// slotBytesMatch checks that every slot of every layer holds the file bytes
// of the expert mapped to it.
func slotBytesMatch(t *mlxtest.T, m *targetModel) {
	t.Helper()
	c := m.experts
	for _, s := range c.layers {
		tensors := c.store.layers[s.layer].tensors()
		banks := s.arrays()
		want := make([]byte, c.store.layers[s.layer].bytes())
		parts := c.store.split(s.layer, want)
		for slot, e := range s.slotExpert {
			if e < 0 {
				continue
			}
			if err := c.store.read(s.layer, e, parts); err != nil {
				t.Fatal(err)
			}
			for i, bank := range banks {
				if bank == nil {
					continue
				}
				data := bank.Bytes()
				stride := tensors[i].stride
				if !bytes.Equal(data[int64(slot)*stride:int64(slot+1)*stride], parts[i]) {
					t.Fatalf("layer %d slot %d (expert %d) part %d holds other bytes", s.layer, slot, e, i)
				}
			}
		}
	}
}

// A pool of about two experts under random prompts and slow reads: logits
// stay those of the resident model, slots hold the right bytes, no expert is
// read twice at once, and the pool stays within its capacity.
func TestPrefetchStagingChurn(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			c := tinyOQConfig()
			f := newCacheFixture(t, dir, c, 43)
			ref := loadTiny(t, c, f.quantized)
			cfg := withPrefetch(t, f.config(expertModeExact, 2), "both:4:2")
			cfg.Readers = 2
			biggest := slices.Max(f.perExpert)
			cfg.Prefetch.PoolBytes = 2*biggest + biggest/2
			for i := range cfg.Plan.Layers {
				cfg.Plan.Layers[i].Pinned = []int{(i * 5) % c.Experts}
			}
			m := f.cached(t, cfg)
			store := m.experts.store
			store.readDelay, store.trackActive = 200*time.Microsecond, true
			pool := m.experts.pf.pool
			maxUsed := int64(0)
			m.experts.pf.hook = func(prefetchEvent) {
				pool.mu.Lock()
				maxUsed = max(maxUsed, pool.used)
				pool.mu.Unlock()
			}
			r := rand.New(rand.NewPCG(44, 2))
			for trial := range 6 {
				n := 4 + r.IntN(60)
				prefill := 1 + r.IntN(n)
				ids := randomPrompt(r, n, c.UnpaddedVocab)
				if !slices.Equal(runPrompt(t, m, ids, prefill), runPrompt(t, ref, ids, prefill)) {
					t.Fatalf("trial %d: logits differ from the resident model", trial)
				}
				slotBytesMatch(t, m)
			}
			s := m.experts.Stats()
			p := s.PrefetchStats
			t.Logf("churn: %+v", p)
			if store.duplicates != 0 {
				t.Fatalf("%d reads of an expert started while another read of it ran", store.duplicates)
			}
			if maxUsed > cfg.Prefetch.PoolBytes || p.PoolFull == 0 || p.Wasted == 0 || p.StagedHits+p.InflightHit+p.Takeovers == 0 {
				t.Fatalf("pool: max used %d of %d, %+v", maxUsed, cfg.Prefetch.PoolBytes, p)
			}

			// Random prefetch, take and cancel calls straight on the pool,
			// checking each taken buffer against a direct read.
			pool.capacity = 3 * biggest
			store.readDelay = time.Millisecond
			want := make([]byte, biggest)
			for i := range 400 {
				key := stageKey{r.IntN(c.NumLayers), r.IntN(c.Experts)}
				switch r.IntN(5) {
				case 4:
					time.Sleep(time.Millisecond)
				case 0, 1:
					pool.prefetch(key, m.experts.pf.forward, i)
				case 2:
					e := pool.take(key)
					if e == nil {
						continue
					}
					<-e.done
					if e.err != nil {
						t.Fatal(e.err)
					}
					size := store.layers[key.layer].bytes()
					if err := store.read(key.layer, key.expert, store.split(key.layer, want[:size])); err != nil {
						t.Fatal(err)
					}
					if !bytes.Equal(e.buf, want[:size]) {
						t.Fatalf("op %d: staged layer %d expert %d holds other bytes", i, key.layer, key.expert)
					}
					pool.release(e)
				case 3:
					limit := i - r.IntN(10)
					pool.cancel(func(e *stagedEntry) bool { return e.target < limit })
				}
				pool.mu.Lock()
				used := pool.used
				pool.mu.Unlock()
				if used > pool.capacity {
					t.Fatalf("op %d: pool holds %d bytes of %d", i, used, pool.capacity)
				}
			}
			// Each state on purpose: a finished read, a running one, one still
			// queued behind it (the readers run one prefetch at a time) and a
			// cancelled one.
			pool.cancel(func(*stagedEntry) bool { return true })
			for pool.busy() {
				time.Sleep(time.Millisecond)
			}
			store.readDelay = 30 * time.Millisecond
			before := pool.snapshot()
			check := func(e *stagedEntry, key stageKey) {
				t.Helper()
				if e == nil {
					t.Fatalf("layer %d expert %d is not staged", key.layer, key.expert)
				}
				<-e.done
				size := store.layers[key.layer].bytes()
				if err := store.read(key.layer, key.expert, store.split(key.layer, want[:size])); err != nil || e.err != nil || !bytes.Equal(e.buf, want[:size]) {
					t.Fatalf("layer %d expert %d: staged bytes differ (%v, %v)", key.layer, key.expert, err, e.err)
				}
				pool.release(e)
			}
			ready, running, queued, cancelled := stageKey{0, 1}, stageKey{1, 2}, stageKey{2, 3}, stageKey{3, 4}
			for _, k := range []stageKey{ready, running, queued, cancelled} {
				pool.take(k) // not staged after the cancel above, or taken now
			}
			pool.prefetch(ready, 0, 0)
			for pool.state(ready) != stageReady {
				time.Sleep(time.Millisecond)
			}
			pool.prefetch(running, 0, 0)
			for pool.state(running) != stageReading {
				time.Sleep(time.Millisecond)
			}
			pool.prefetch(queued, 0, 0)
			pool.prefetch(cancelled, 0, 5)
			pool.cancel(func(e *stagedEntry) bool { return e.target == 5 })
			// Take all three before checking: the checks read the disk slowly.
			takenQueued := pool.take(queued)
			takenRunning := pool.take(running)
			takenReady := pool.take(ready)
			check(takenReady, ready)
			check(takenQueued, queued)
			check(takenRunning, running)
			if e := pool.take(cancelled); e != nil {
				t.Fatal("a cancelled prefetch is still staged")
			}
			if d := pool.snapshot().add(before, -1); d.Takeovers != 1 || d.InflightHit != 1 || d.StagedHits != 1 || d.Cancelled != 1 {
				t.Fatalf("staged states: %+v", d)
			}
			pool.clear()
			if pool.used != 0 || len(pool.entries) != 0 || pool.lru.Len() != 0 || store.duplicates != 0 {
				t.Fatalf("after clear: %d bytes, %d entries, %d duplicates", pool.used, len(pool.entries), store.duplicates)
			}
		})
	})
}

// The router look-ahead scores equal a CPU recomputation from the visit's
// FFN input and the next visit's norm and router, and the recall counters
// equal a CPU recount from the routing.
func TestPrefetchRouterRecall(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			c := tinyOQConfig()
			f := newCacheFixture(t, dir, c, 45)
			m := f.cached(t, withPrefetch(t, f.config(expertModeExact, 3), "router:3"))
			e, h := c.Experts, c.HiddenSize
			floats := func(a *mlx.Array) []float32 { return a.AsType(mlx.DTypeFloat32).Floats() }
			type key struct {
				forward uint64
				visit   int
			}
			predicted := map[key][]bool{}
			var maxErr float64
			events := 0
			m.experts.pf.hook = func(ev prefetchEvent) {
				events++
				x := floats(ev.input)
				l := m.Layers[ev.layer]
				norm, router, bias := floats(l.FeedForwardNorm), floats(l.FeedForward.Router), floats(l.FeedForward.Bias)
				rows := len(x) / h
				want := make([]float64, e)
				for row := range rows {
					v := x[row*h : (row+1)*h]
					var ss float64
					for _, a := range v {
						ss += float64(a) * float64(a)
					}
					inv := 1 / math.Sqrt(ss/float64(h)+float64(c.NormEps))
					for j := range e {
						var dot float64
						for i := range h {
							dot += float64(v[i]) * inv * float64(norm[i]) * float64(router[j*h+i])
						}
						want[j] += (1/(1+math.Exp(-dot)) + float64(bias[j])) / float64(rows)
					}
				}
				for j := range e {
					maxErr = max(maxErr, math.Abs(want[j]-float64(ev.router[j])))
				}
				set := make([]bool, e)
				for _, x := range ev.queued {
					set[x] = true
				}
				predicted[key{ev.forward, ev.target}] = set
			}
			var misses, hits int
			var mass, hitMass float64
			m.experts.hook = func(ev routeEvent) {
				set, ok := predicted[key{m.experts.pf.forward, m.experts.visit}]
				if !ok {
					return
				}
				sel, lg := floats(ev.selection), floats(ev.logits)
				perExpert := make([]float64, e)
				for row := range ev.selection.Dim(0) {
					ids, w := cpuRoute(sel[row*e:(row+1)*e], lg[row*e:(row+1)*e], c.TopK, c.RouteScale)
					for k, id := range ids {
						perExpert[id] += w[k] / float64(c.RouteScale)
					}
				}
				for x, w := range perExpert {
					if w == 0 || ev.resident[x] {
						continue
					}
					misses++
					mass += w
					if set[x] {
						hits++
						hitMass += w
					}
				}
			}
			for _, p := range prefetchPrompts(c) {
				runPrompt(t, m, p.ids, p.prefill)
			}
			s := m.experts.Stats().PrefetchStats
			rc, rm := s.recall(recallRouter)
			t.Logf("router scores max |err| %.2g over %d predictions; recall %.3f (mass %.3f) of %d misses; CPU %d/%d", maxErr, events, rc, rm, s.RecallMisses, hits, misses)
			if events == 0 || maxErr > 2e-2 {
				t.Fatalf("router look-ahead scores differ from the CPU recomputation by %g", maxErr)
			}
			if int(s.RecallMisses) != misses || int(s.RecallHits[recallQueued]) != hits || int(s.RecallHits[recallRouter]) != hits ||
				math.Abs(s.RecallMass-mass) > 1e-3*max(1, mass) || math.Abs(s.RecallHitMass[recallRouter]-hitMass) > 1e-3*max(1, hitMass) {
				t.Fatalf("recall counters %+v, CPU %d of %d misses (mass %g of %g)", s, hits, misses, hitMass, mass)
			}
			if s.RecallHits[recallCooc] != 0 || misses == 0 {
				t.Fatalf("cooc recall without the cooc predictor, or no misses: %+v", s)
			}
		})
	})
}

// `trace_tools.py cooc` counts the same pairs as the online table, and the
// file is a warm start that the cache loads.
func TestPrefetchCoocWarmStart(t *testing.T) {
	python, err := exec.LookPath("python3")
	if err != nil {
		t.Skip("python3 not found")
	}
	tools, err := filepath.Abs(filepath.Join("..", "..", "..", "runs", "trace_tools.py"))
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			c := tinyOQConfig()
			f := newCacheFixture(t, dir, c, 47)
			trace := filepath.Join(dir, "trace.bin")
			cfg := withPrefetch(t, f.config(expertModeExact, 3), "cooc:3:2")
			cfg.Prefetch.DecayTokens = 0
			cfg.RouteTrace = trace
			m := f.cached(t, cfg)
			for _, p := range prefetchPrompts(c) {
				runPrompt(t, m, p.ids, p.prefill)
			}
			online := m.experts.pf.cooc.clone()
			m.experts.Close()
			out := filepath.Join(dir, "cooc.json")
			if b, err := exec.Command(python, "-I", tools, "cooc", trace, "--depth", "2", "--out", out).CombinedOutput(); err != nil {
				t.Fatalf("%s cooc: %v\n%s", tools, err, b)
			} else {
				t.Logf("%s", b)
			}
			warm, err := readCoocWarmStart(out, m.plan, c.Experts, 2)
			if err != nil {
				t.Fatal(err)
			}
			for v := range len(m.plan) {
				for d := 1; d <= 2; d++ {
					i := online.slot(v, d)
					if !slices.Equal(online.count[i], warm.count[i]) || !slices.Equal(online.occ[i], warm.occ[i]) {
						t.Fatalf("visit %d distance %d: online counts differ from trace_tools.py cooc", v, d)
					}
				}
			}

			cfg = withPrefetch(t, f.config(expertModeExact, 3), "cooc:3")
			cfg.Prefetch.CoocPath = out
			warmed := f.cached(t, cfg)
			first := 0
			warmed.experts.pf.hook = func(ev prefetchEvent) {
				if ev.forward == 1 && len(ev.queued) != 0 {
					first++
				}
			}
			runPrompt(t, warmed, tinyPrompt[:3], 1)
			if first == 0 {
				t.Fatal("a warm-started cache predicted nothing in its first forward")
			}
			cfg.Prefetch.CoocPath = filepath.Join(dir, "missing.json")
			bad := newTinyModel(t, c)
			if err := bad.enableExpertCache(cfg, f.blobs); err != nil {
				t.Fatal(err)
			}
			if err := bad.LoadWeights(f.rest); err == nil {
				t.Fatal("expected an error for a missing warm start")
			}
			bad.experts.Close()
		})
	})
}

// TestPrefetchLatency measures decode time with a slow disk (each expert
// read sleeps INKLING_PREFETCH_DELAY, default 2ms), cooc warmed on the same
// prompt. Set INKLING_PREFETCH_BENCH=1.
func TestPrefetchLatency(t *testing.T) {
	if os.Getenv("INKLING_PREFETCH_BENCH") == "" {
		t.Skip("set INKLING_PREFETCH_BENCH=1")
	}
	delay := 2 * time.Millisecond
	if v := os.Getenv("INKLING_PREFETCH_DELAY"); v != "" {
		d, err := time.ParseDuration(v)
		if err != nil {
			t.Fatal(err)
		}
		delay = d
	}
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			c := tinyOQConfig()
			f := newCacheFixture(t, dir, c, 49)
			r := rand.New(rand.NewPCG(50, 1))
			prompt := randomPrompt(r, 80, c.UnpaddedVocab)
			var base []float32
			for _, mode := range []struct {
				name string
				cfg  expertCacheConfig
			}{
				{"exact", f.config(expertModeExact, 3)},
				{"threshold weight:0.45", thresholdConfig(f, 3, thresholdPolicy{Rule: thresholdWeight, Tau: 0.45})},
			} {
				var offMs float64
				for _, spec := range []string{"off", "router:3", "cooc:3", "both:3", "both:4", "both:3:2", "both:4:2"} {
					m := f.cached(t, withPrefetch(t, mode.cfg, spec))
					m.experts.store.readDelay = delay
					// Warm up: learn co-occurrence on the prompt; residency is the
					// same for every setting.
					runPrompt(t, m, prompt, 1)
					before := m.experts.Stats()
					start := time.Now()
					got := runPrompt(t, m, prompt, 1)
					wall := time.Since(start)
					if spec == "off" {
						base = got
					} else if !slices.Equal(got, base) {
						t.Fatalf("%s %s: logits differ from prefetch off", mode.name, spec)
					}
					s := subStats(m.experts.Stats(), before)
					p := s.PrefetchStats
					ms := float64(wall.Microseconds()) / 1e3 / float64(len(prompt))
					if spec == "off" {
						offMs = ms
					}
					rc, rm := p.recall(recallQueued)
					t.Logf("%-22s %-9s %6.2f ms/token (%+5.1f%%), read wait %5.2f ms/token, misses read %5.2f/token, prefetch reads %5.2f, staged %4.2f + in flight %4.2f + taken over %4.2f, wasted %4.2f, recall %.2f (mass %.2f)",
						mode.name, spec, ms, 100*(ms/offMs-1), s.PerToken(float64(s.ReadWait.Microseconds())/1e3), s.PerToken(float64(s.Loads)),
						s.PerToken(float64(p.Reads)), s.PerToken(float64(p.StagedHits)), s.PerToken(float64(p.InflightHit)), s.PerToken(float64(p.Takeovers)),
						s.PerToken(float64(p.Wasted)), rc, rm)
				}
			}
		})
	})
}

func TestPrefetchNFollowsExpertSize(t *testing.T) {
	for _, tc := range []struct {
		bytes float64
		want  int
	}{{2.5e6, 8}, {3.5e6, 8}, {4.48e6, 4}} {
		if got := prefetchNFor(tc.bytes); got != tc.want {
			t.Errorf("prefetchNFor(%g) = %d, want %d", tc.bytes, got, tc.want)
		}
	}
	t.Setenv(envExpertBudget, "100")
	t.Setenv(envPrefetchN, "")
	if cfg, _, err := loadExpertCacheConfig(nil); err != nil || cfg.Prefetch.NSet {
		t.Fatalf("unset N: NSet %v, %v", cfg.Prefetch.NSet, err)
	}
	t.Setenv(envPrefetchN, "6")
	if cfg, _, err := loadExpertCacheConfig(nil); err != nil || !cfg.Prefetch.NSet || cfg.Prefetch.N != 6 {
		t.Fatalf("N=6: %+v, %v", cfg.Prefetch, err)
	}
	if s, err := ParsePrefetchSetting("router", 0, 0); err != nil || s.cfg.NSet {
		t.Fatalf("router: %+v, %v", s.cfg, err)
	}
	if s, err := ParsePrefetchSetting("router:4", 0, 0); err != nil || !s.cfg.NSet || s.cfg.N != 4 {
		t.Fatalf("router:4: %+v, %v", s.cfg, err)
	}
}
