package qwen4_exp

import (
	"fmt"
	"slices"
	"testing"
	"time"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

// The tiny model: 160 experts so that a 64-token prefill takes MLX's sorted
// qmv path (512 routes / 160 < 4) and a 96-token prefill gather_qmm_rhs
// (768 / 160 = 4); top-8, hidden 128, intermediate 64, and 24 slots per layer
// so decode evicts and prefills run in segments.
const (
	tinyLayers, tinyExperts, tinyTopK, tinyHidden, tinyInter = 3, 160, 8, 128, 64
	tinySlots                                                = 24
)

// tinySteps are the forwards each test runs, in order: decode rows, a
// five-row verify, both prefill kernels, then decode again.
var tinySteps = []int{1, 1, 5, 96, 1, 64, 1, 1, 5, 1}

func tinyFixture(t *mlxtest.T, dir string) *expertFixture {
	return newExpertFixture(t, dir, tinyLayers, tinyExperts, tinyTopK, tinyHidden, tinyInter, 11)
}

func tinyCacheConfig(f *expertFixture, mode expertMode, slots int) expertCacheConfig {
	cfg := defaultExpertCacheConfig()
	cfg.Mode = mode
	cfg.Readers = 3
	cfg.ReadChunkKB = 4 // several chunks per 1.4 KB part list
	cfg.BudgetBytes = int64(slots*f.layers) * f.perExpert()
	return cfg
}

func TestExpertCacheExactMatchesResident(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		f := tinyFixture(t, dir)
		ref := f.model(t, nil)
		var want [][]float32
		for i, rows := range tinySteps {
			mlx.Scoped(func() { want = append(want, bitsOf(f.forward(ref, f.input(rows, uint64(i))))) })
		}
		for _, tc := range []struct {
			slots                     int
			direct, overlap, skip     bool
			wantOverlap, wantSegments bool
			prefetch                  prefetchPredictor
			delay                     time.Duration // per read: a slow disk leaves prefetches running or queued
		}{
			{tinySlots, true, true, true, true, true, prefetchTau, 0},
			{tinySlots, true, true, true, true, true, prefetchOff, 0},
			{tinySlots, true, true, true, true, true, prefetchRouter, 0},
			{tinySlots, true, true, true, true, true, prefetchTau, 2 * time.Millisecond},
			{tinySlots, true, false, false, false, true, prefetchTau, 0},
			{tinySlots, true, true, false, true, true, prefetchTau, 0},
			{tinySlots, false, false, true, false, true, prefetchTau, 0}, // no direct slots: no prefetch
			{tinyTopK, true, true, true, true, true, prefetchTau, 0},
			{tinyExperts, true, true, true, false, false, prefetchTau, 0},
		} {
			name := fmt.Sprintf("slots=%d/direct=%v/overlap=%v/skip=%v/prefetch=%v/delay=%v", tc.slots, tc.direct, tc.overlap, tc.skip, tc.prefetch, tc.delay)
			cfg := tinyCacheConfig(f, expertModeExact, tc.slots)
			cfg.DirectSlots, cfg.Overlap, cfg.SkipDropped = tc.direct, tc.overlap, tc.skip
			cfg.Prefetch.Predictor = tc.prefetch
			m := f.model(t, &cfg)
			m.experts.store.readDelay = tc.delay
			for l, layer := range m.Layers {
				if s := layer.MoE.Slots; s == nil || s.slots != tc.slots || layer.MoE.GateUp.Weight.Dim(0) != tc.slots {
					t.Fatalf("%s: layer %d slot bank is not %d experts", name, l, tc.slots)
				}
			}
			for i, rows := range tinySteps {
				var got []float32
				mlx.Scoped(func() { got = bitsOf(f.forward(m, f.input(rows, uint64(i)))) })
				if !slices.Equal(got, want[i]) {
					t.Fatalf("%s: step %d (%d rows) differs from the resident model", name, i, rows)
				}
			}
			st := m.experts.Stats()
			if tc.slots < tinyExperts && st.Loads == 0 {
				t.Fatalf("%s: no expert was loaded: %+v", name, st)
			}
			if (st.OverlapVisits > 0) != tc.wantOverlap || (st.Segmented > 0) != tc.wantSegments {
				t.Fatalf("%s: overlap visits %d, segmented %d", name, st.OverlapVisits, st.Segmented)
			}
			if st.Dropped != 0 || st.Tokens != uint64(sum(tinySteps)) {
				t.Fatalf("%s: dropped %d, tokens %d", name, st.Dropped, st.Tokens)
			}
			if tc.direct && st.DirectLoads != st.Loads || !tc.direct && st.DirectLoads != 0 {
				t.Fatalf("%s: direct loads %d of %d", name, st.DirectLoads, st.Loads)
			}
			prefetching := tc.prefetch != prefetchOff && tc.direct && tc.slots < tinyExperts
			if prefetching != (st.PrefetchQueued > 0) || prefetching != (st.PrefetchLoaded > 0) ||
				st.PrefetchLoaded+st.PrefetchLate+st.PrefetchFailed != st.PrefetchQueued ||
				st.PrefetchUsed+st.PrefetchWasted != st.PrefetchLoaded || st.PrefetchFailed != 0 {
				t.Fatalf("%s: prefetch counters %+v", name, st)
			}
			if tc.delay > 0 && (st.PrefetchLate == 0 || st.PrefetchWait == 0) {
				t.Fatalf("%s: a slow disk left no prefetch read late or running: %+v", name, st)
			}
			if prefetching && st.PrefetchUsed == 0 {
				t.Fatalf("%s: no prefetched expert was used: %+v", name, st)
			}
			checkSlotTables(t, name, m)
			t.Logf("%s: %+v", name, st)
		}
	})
}

// maskedForward is the resident forward with each visit's routes that the
// threshold dropped weighted 0 (renormalized when renorm is set).
func maskedForward(f *expertFixture, m *Model, x *mlx.Array, keeps [][]bool, renorm bool) *mlx.Array {
	cfg := m.Config
	for l, layer := range m.Layers {
		moe := layer.MoE
		x = m.layerScope(func() *mlx.Array {
			indices, scores := moe.route(x, cfg)
			rows, k := x.Dim(0)*x.Dim(1), int(cfg.NumExpertsPerTok)
			xFlat := mlx.Reshape(x, int32(rows), cfg.HiddenSize)
			down := routeDown(moe.GateUp, moe.Down, xFlat, mlx.Reshape(indices, int32(rows), int32(k)), rows >= 64)
			mask := make([]float32, rows*k)
			for p, kept := range keeps[l] {
				if kept {
					mask[p] = 1
				}
			}
			flatScores := mlx.Reshape(scores, int32(rows), int32(k))
			kept := mlx.Mul(flatScores, mlx.FromValues(mask, rows, k).AsType(scores.DType()))
			if renorm {
				total := mlx.Sum(flatScores, -1, true)
				left := mlx.Maximum(mlx.Sum(kept, -1, true), mlx.MulScalar(total, 1e-3))
				kept = mlx.Mul(kept, mlx.Div(total, left))
			}
			return mlx.Add(x, moe.weightRoutes(x, down, kept, nil, nil, cfg))
		})
	}
	return x
}

func TestExpertCacheThresholdMatchesMaskedReference(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		f := tinyFixture(t, dir)
		ref := f.model(t, nil)
		for _, tc := range []struct {
			tau                   float64
			overlap, skip, renorm bool
		}{
			{0.15, true, true, false},
			{0.15, false, false, false},
			{0.15, true, false, false},
			{0.15, false, true, false},
			{0.15, true, true, true},
			{1, true, true, false}, // reads nothing: only resident routes run
		} {
			name := fmt.Sprintf("tau=%g/overlap=%v/skip=%v/renorm=%v", tc.tau, tc.overlap, tc.skip, tc.renorm)
			cfg := tinyCacheConfig(f, expertModeThreshold, tinySlots)
			cfg.Tau, cfg.Overlap, cfg.SkipDropped, cfg.Renorm = tc.tau, tc.overlap, tc.skip, tc.renorm
			m := f.model(t, &cfg)
			var keeps [][]bool
			m.experts.hook = func(v expertVisit) {
				keeps = append(keeps, slices.Clone(v.keep))
				for p := range v.keep {
					norm := float64(v.weights[p]) / rowSum(v.weights, p, tinyTopK)
					if v.keep[p] != (v.resident[p] || (tc.tau < 1 && norm >= tc.tau)) {
						t.Errorf("%s: layer %d route %d keep %v resident %v weight %g", name, v.layer, p, v.keep[p], v.resident[p], norm)
					}
				}
			}
			for i, rows := range tinySteps {
				keeps = nil
				var got, want []float32
				mlx.Scoped(func() {
					x := f.input(rows, uint64(100+i))
					got = bitsOf(f.forward(m, x))
					want = bitsOf(maskedForward(f, ref, x, keeps, tc.renorm))
				})
				if len(keeps) != tinyLayers {
					t.Fatalf("%s: step %d saw %d visits", name, i, len(keeps))
				}
				if !slices.Equal(got, want) {
					t.Fatalf("%s: step %d (%d rows) differs from the masked reference", name, i, rows)
				}
			}
			st := m.experts.Stats()
			if st.Dropped == 0 {
				t.Fatalf("%s: nothing was dropped", name)
			}
			if tc.tau >= 1 && st.Loads != 0 {
				t.Fatalf("%s: loaded %d experts", name, st.Loads)
			}
			if tc.tau < 1 && (st.PrefetchLoaded == 0 || st.PrefetchUsed == 0) || tc.tau >= 1 && st.PrefetchQueued != 0 {
				t.Fatalf("%s: prefetch counters %+v", name, st)
			}
			checkSlotTables(t, name, m)
			t.Logf("%s: %+v", name, st)
		}
	})
}

// checkSlotTables checks that each bank's slot and expert maps agree and
// that no prefetch read is outstanding.
func checkSlotTables(t *mlxtest.T, name string, m *Model) {
	t.Helper()
	for l, s := range m.experts.layers {
		n := 0
		for slot, e := range s.slotExpert {
			if e >= 0 {
				n++
				if s.expertSlot[e] != slot {
					t.Fatalf("%s: layer %d slot %d holds expert %d, which maps to slot %d", name, l, slot, e, s.expertSlot[e])
				}
			}
		}
		for e, slot := range s.expertSlot {
			if slot >= 0 && s.slotExpert[slot] != e {
				t.Fatalf("%s: layer %d expert %d maps to slot %d, which holds %d", name, l, e, slot, s.slotExpert[slot])
			}
		}
		if n != s.resident {
			t.Fatalf("%s: layer %d has %d resident experts, counts %d", name, l, n, s.resident)
		}
		if len(m.experts.pf.jobs[l]) != 0 {
			t.Fatalf("%s: layer %d has %d unsettled prefetch reads", name, l, len(m.experts.pf.jobs[l]))
		}
	}
}

func rowSum(w []float32, p, k int) float64 {
	row := p / k
	var s float64
	for _, v := range w[row*k : (row+1)*k] {
		s += float64(v)
	}
	return s
}

func sum(v []int) int {
	n := 0
	for _, x := range v {
		n += x
	}
	return n
}

func TestExpertCacheSkipsOnlyMainBanks(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		f := newExpertFixture(t, dir, 2, 16, 2, 128, 64, 4)
		cfg := tinyCacheConfig(f, expertModeExact, 4)
		m := f.model(t, &cfg)
		skipped := m.SkippedTensorNames()
		for l := range 2 {
			for _, bank := range []string{"gate_proj", "up_proj", "down_proj"} {
				base := fmt.Sprintf("model.layers.%d.mlp.switch_mlp.%s.weight", l, bank)
				for _, n := range []string{base, base + ".scale", base + ".bias"} {
					if !slices.Contains(skipped, n) {
						t.Fatalf("%s is not skipped: %v", n, skipped)
					}
				}
			}
		}
		for _, n := range skipped {
			if len(n) >= 3 && n[:3] == "mtp" {
				t.Fatalf("MTP tensor %s skipped", n)
			}
		}
		// Host-backed Engram names stay in the list next to the banks.
		m.hostPLE = map[string]*hostPLETable{"x": {skipped: []string{"engram.0"}}}
		if s := m.SkippedTensorNames(); !slices.Contains(s, "engram.0") || len(s) != len(skipped)+1 {
			t.Fatalf("merged skip list %v", s)
		}
		m.hostPLE = nil
	})
}

func TestAllocateSlotsEdges(t *testing.T) {
	per := []int64{100, 100, 100}
	even := []float64{1, 1, 1}
	if _, err := allocateSlots(per, even, 100*3*8-1, 160, 8); err == nil {
		t.Fatal("a budget below top-k slots per layer was accepted")
	}
	if s, err := allocateSlots(per, even, 100*3*8, 160, 8); err != nil || !slices.Equal(s, []int{8, 8, 8}) {
		t.Fatalf("minimum budget: %v %v", s, err)
	}
	if s, err := allocateSlots(per, even, 1e9, 160, 8); err != nil || !slices.Equal(s, []int{160, 160, 160}) {
		t.Fatalf("budget above every expert: %v %v", s, err)
	}
	s, err := allocateSlots(per, even, 100*(24*3+2), 160, 8)
	if err != nil || sum(s) != 74 || slices.Min(s) < 24 || slices.Max(s) > 25 {
		t.Fatalf("uneven remainder: %v %v", s, err)
	}
	s, err = allocateSlots([]int64{100, 200}, []float64{1, 1}, 100*20+200*20, 160, 8)
	if err != nil || s[0]*100+s[1]*200 > 100*20+200*20 || s[0] < 20 || s[1] < 19 {
		t.Fatalf("mixed expert sizes: %v %v", s, err)
	}
}

// The real checkpoint: 40 layers of 256 experts of ~1.9 MB. The auto
// budget's floor holds ~26 slots per layer, above top-8.
func TestExpertBudgetRealShape(t *testing.T) {
	const perExpert = 2*(512*256*4+2*512*32*2) + (2048*80*4 + 2*2048*8*2)
	if perExpert != 1900544 {
		t.Fatalf("per expert %d", perExpert)
	}
	per := slices.Repeat([]int64{perExpert}, 40)
	w := slices.Repeat([]float64{1}, 40)
	s, err := allocateSlots(per, w, defaultAutoBudgetMinMB*1e6, 256, 8)
	if err != nil || slices.Min(s) != 26 || slices.Max(s) != 27 {
		t.Fatalf("2000 MB: %v %v", s, err)
	}
	if _, err := allocateSlots(per, w, 600e6, 256, 8); err == nil {
		t.Fatal("600 MB (< 8 slots x 40 layers) was accepted")
	}
}
