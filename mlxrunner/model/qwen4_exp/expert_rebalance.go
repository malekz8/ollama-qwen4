package qwen4_exp

import (
	"cmp"
	"fmt"
	"log/slog"
	"slices"

	"github.com/ollama/ollama/mlx"
)

// Adaptive slot rebalance (OLLAMA_QWEN4_SLOT_REBALANCE=on[:N], off by
// default). At a request boundary (the first beginForward after
// LogRequestStats, never inside a forward) the decode reuse histograms
// gathered since the last move, decayed by half per move, are fitted as in
// a stats plan (fitSlots, bounded around the load-time plan), and at most N
// slots move toward that fit, each from the layer that loses the fewest
// expected misses to the one that gains the most, only while the gain
// exceeds the loss. Bank bytes never exceed the uniform split's. Only
// residency changes, so exact mode stays bit identical to resident.
const (
	// rebalanceMinVisits: decode visits per layer needed before a move.
	rebalanceMinVisits = 16
	rebalanceDecay     = 0.5
)

type rebalanceState struct {
	last   []layerCounters // counters at the last look
	cold   []float64
	reuse  [][]float64
	visits uint64 // decode visits gathered since the last move
	moved  uint64 // slots moved in all
	steps  uint64 // boundaries that moved slots
}

func (r *rebalanceState) reset(c *expertCache) {
	r.last = c.layerSnapshot()
	r.cold = make([]float64, len(c.layers))
	r.reuse = make([][]float64, len(c.layers))
	for l := range r.reuse {
		r.reuse[l] = make([]float64, c.experts)
	}
	r.visits = 0
}

// rebalance runs at a request boundary, after settleAll.
func (c *expertCache) rebalance() {
	if !c.cfg.Rebalance.On || len(c.layers) < 2 {
		return
	}
	r := &c.rebal
	now := c.layerSnapshot()
	delta := subLayers(now, r.last)
	r.last = now
	for l, d := range delta {
		r.cold[l] += float64(d.Cold)
		for i, v := range d.Reuse {
			r.reuse[l][i] += float64(v)
		}
		r.visits += d.DecodeVisits
	}
	if r.visits < rebalanceMinVisits*uint64(len(c.layers)) {
		return
	}
	next := c.rebalanceTarget()
	r.visits = 0
	for l := range r.cold {
		r.cold[l] *= rebalanceDecay
		for i := range r.reuse[l] {
			r.reuse[l][i] *= rebalanceDecay
		}
	}
	cur := c.slotCounts()
	if slices.Equal(next, cur) {
		return
	}
	if err := c.resizeLayers(next); err != nil {
		slog.Warn("Qwen expert slot rebalance failed", "error", err)
		return
	}
	moved := 0
	for l := range next {
		moved += max(0, next[l]-cur[l])
	}
	r.moved += uint64(moved)
	r.steps++
	slog.Info("Qwen expert slots rebalanced", "moved", moved, "slots", next, "slot_mb", float64(c.slotBytes())/1e6,
		"budget_mb", float64(c.slotBudget)/1e6, "moved_total", r.moved, "steps", r.steps)
}

// rebalanceTarget returns the slots after at most Step one-slot moves toward
// the fit of the gathered histograms.
func (c *expertCache) rebalanceTarget() []int {
	r := &c.rebal
	curves := make([]missCurve, len(c.layers))
	for l := range curves {
		curves[l] = newMissCurve(r.cold[l], r.reuse[l])
	}
	perExpert := c.perExpertBytes()
	target := fitSlots(curves, perExpert, c.baseSlots, c.slotBudget, c.experts, c.topK)
	next := c.slotCounts()
	used := slotTotal(next, perExpert)
	for range c.cfg.Rebalance.Step {
		donor, recv := -1, -1
		var loss, gain float64
		for l := range next {
			if next[l] > target[l] {
				if v := (curves[l].at(next[l]-1) - curves[l].at(next[l])) / float64(perExpert[l]); donor < 0 || v < loss {
					donor, loss = l, v
				}
			}
		}
		if donor < 0 {
			break
		}
		for l := range next {
			if next[l] < target[l] && used-perExpert[donor]+perExpert[l] <= c.slotBudget {
				if v := (curves[l].at(next[l]) - curves[l].at(next[l]+1)) / float64(perExpert[l]); recv < 0 || v > gain {
					recv, gain = l, v
				}
			}
		}
		if recv < 0 || gain <= loss {
			break
		}
		next[donor]--
		next[recv]++
		used += perExpert[recv] - perExpert[donor]
	}
	return next
}

// resizeLayers gives each layer next[l] slots: shrinking banks first, so the
// bank bytes never exceed the slot budget (beyond one layer's copy while it
// is resized). Prefetch reads must be settled.
func (c *expertCache) resizeLayers(next []int) error {
	perExpert := c.perExpertBytes()
	if len(next) != len(c.layers) {
		return fmt.Errorf("Qwen slot plan has %d layers, the cache %d", len(next), len(c.layers))
	}
	if total := slotTotal(next, perExpert); total > c.slotBudget {
		return fmt.Errorf("Qwen slot plan needs %d bytes, the slot budget is %d", total, c.slotBudget)
	}
	for l, n := range next {
		if n < c.topK || n > c.experts {
			return fmt.Errorf("Qwen slot plan gives layer %d %d slots (want %d..%d)", l, n, c.topK, c.experts)
		}
	}
	for _, grow := range []bool{false, true} {
		for l, s := range c.layers {
			if (next[l] > s.slots) == grow && next[l] != s.slots {
				if err := s.resize(next[l]); err != nil {
					return err
				}
			}
		}
	}
	all := 0
	for _, n := range next {
		all += n
	}
	c.statsMu.Lock()
	c.stats.Slots, c.stats.SlotBytes = all, c.slotBytes()
	c.slotsNow = slices.Clone(next)
	c.statsMu.Unlock()
	return nil
}

// resize gives the bank n slots. Shrinking keeps the n most recently used
// experts (filled slots first); growing adds empty slots. The kept slots'
// bytes are copied by a gather (bitwise), new slots repeat a kept slot's
// bytes and hold no expert.
func (s *expertSlots) resize(n int) error {
	c := s.cache
	if n == s.slots {
		return nil
	}
	if len(c.pf.jobs[s.layer]) != 0 {
		return fmt.Errorf("Qwen expert cache layer %d: resize with prefetch reads outstanding", s.layer)
	}
	s.waitIdle()
	order := make([]int, s.slots)
	for i := range order {
		order[i] = i
	}
	slices.SortStableFunc(order, func(a, b int) int {
		if (s.slotExpert[a] < 0) != (s.slotExpert[b] < 0) {
			if s.slotExpert[a] >= 0 {
				return -1
			}
			return 1
		}
		return cmp.Compare(s.lastUse[b], s.lastUse[a])
	})
	keep := order[:min(n, s.slots)]
	slices.Sort(keep)
	idx := make([]int32, n)
	for i := range idx {
		idx[i] = int32(keep[0])
		if i < len(keep) {
			idx[i] = int32(keep[i])
		}
	}
	idxArr := mlx.FromValues(idx, n)
	for _, arr := range s.arrays() {
		mlx.Scoped(func() {
			arr.Set(mlx.Take(arr, idxArr, 0))
		})
		mlx.Eval(arr)
	}
	s.resizeLoRABanks(idxArr)
	slotExpert := make([]int, n)
	lastUse := make([]uint64, n)
	for i := range s.expertSlot {
		s.expertSlot[i] = -1
	}
	s.resident = 0
	for i := range slotExpert {
		slotExpert[i] = -1
		if i < len(keep) {
			e := s.slotExpert[keep[i]]
			slotExpert[i], lastUse[i] = e, s.lastUse[keep[i]]
			if e >= 0 {
				s.expertSlot[e] = i
				s.resident++
			}
		}
	}
	s.slotExpert, s.lastUse, s.slots = slotExpert, lastUse, n
	s.hasCachedViews = false
	s.cachedViews = [expertParts][]byte{}
	return nil
}
