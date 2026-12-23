package qwen4_exp

import (
	"encoding/json"
	"fmt"
	"log/slog"
	"os"
	"slices"
	"strings"
	"time"
)

// Per-layer expert cache statistics (OLLAMA_QWEN4_LAYER_STATS).
//
// Each MoE layer counts its routes, hits, misses and loads. Decode visits
// (at most decodeVisitRows token rows: plain decode and MTP verify forwards)
// also record the LRU stack position of every expert they need: position d
// means d other experts of the layer were needed since this one was last
// needed. An LRU bank of s slots would have held the expert iff d < s, so
// the histogram gives each layer's expected decode misses for any slot count
// (missCurve). The slot plan (expert_plan.go) and the rebalance share slots
// by it.
const (
	envLayerStats = "OLLAMA_QWEN4_LAYER_STATS"

	// decodeVisitRows: visits with at most this many rows record reuse
	// positions (prefill visits update the recency but are not recorded).
	decodeVisitRows = 8
	// layerStatsKind tags a dump line.
	layerStatsKind = "qwen4-layer-stats"
)

// layerCounters are one MoE layer's cache counters. Routes, Hits and
// Misses count routed (token, expert) pairs as ExpertCacheStats does; Loads
// counts experts read on demand, PrefetchLoads experts the look-ahead
// prefetch made resident. DecodeVisits counts decode visits, Needs their
// needed experts (once per visit), Cold the needs of experts the layer never
// needed before, Reuse[d] the needs at LRU stack position d.
type layerCounters struct {
	Routes, Hits, Misses uint64
	Loads, PrefetchLoads uint64
	DecodeVisits, Needs  uint64
	Cold                 uint64
	Reuse                []uint64
}

func (a layerCounters) clone() layerCounters {
	a.Reuse = slices.Clone(a.Reuse)
	return a
}

// sub returns the counters gained since o.
func (a layerCounters) sub(o layerCounters) layerCounters {
	a = a.clone()
	a.Routes -= o.Routes
	a.Hits -= o.Hits
	a.Misses -= o.Misses
	a.Loads -= o.Loads
	a.PrefetchLoads -= o.PrefetchLoads
	a.DecodeVisits -= o.DecodeVisits
	a.Needs -= o.Needs
	a.Cold -= o.Cold
	for i := range min(len(a.Reuse), len(o.Reuse)) {
		a.Reuse[i] -= o.Reuse[i]
	}
	return a
}

// recency tracks one layer's LRU order of needed experts (forward goroutine
// only): last[e] is the stamp of the visit that last needed e, 0 if none.
type recency struct {
	stamp uint64
	last  []uint64
}

// observe records a visit's needed experts and, when positions is set,
// returns their LRU stack positions before the visit (-1: never needed).
// Experts needed by the same earlier visit share a stamp; each counts only
// those needed strictly later.
func (r *recency) observe(need []int32, positions bool) []int {
	var pos []int
	if positions {
		pos = make([]int, len(need))
		for i, e := range need {
			t := r.last[e]
			if t == 0 {
				pos[i] = -1
				continue
			}
			n := 0
			for _, u := range r.last {
				if u > t {
					n++
				}
			}
			pos[i] = n
		}
	}
	r.stamp++
	for _, e := range need {
		r.last[e] = r.stamp
	}
	return pos
}

func (r *recency) reset() {
	r.stamp = 0
	clear(r.last)
}

// observeVisit counts a visit's routes and, when layer stats or slot
// rebalancing is active, records decode reuse stack positions.
func (s *expertSlots) observeVisit(rows, routes, misses int, need []int32) {
	c := s.cache
	lc := &c.fwdLayerStats[s.layer]
	lc.Routes += uint64(routes)
	lc.Misses += uint64(misses)
	lc.Hits += uint64(routes - misses)
	if c.cfg.LayerStatsPath == "" && !c.cfg.Rebalance.On {
		return
	}
	decode := rows <= decodeVisitRows
	pos := s.recency.observe(need, decode)
	if !decode {
		return
	}
	lc.DecodeVisits++
	lc.Needs += uint64(len(need))
	if len(lc.Reuse) == 0 {
		lc.Reuse = make([]uint64, c.experts)
	}
	for _, d := range pos {
		if d < 0 {
			lc.Cold++
		} else {
			lc.Reuse[d]++
		}
	}
}

// layerSnapshot copies the per-layer counters.
func (c *expertCache) layerSnapshot() []layerCounters {
	c.statsMu.Lock()
	defer c.statsMu.Unlock()
	out := make([]layerCounters, len(c.layerStats))
	for i, lc := range c.layerStats {
		out[i] = lc.clone()
	}
	return out
}

func subLayers(a, b []layerCounters) []layerCounters {
	out := make([]layerCounters, len(a))
	for i := range a {
		if i < len(b) {
			out[i] = a[i].sub(b[i])
		} else {
			out[i] = a[i].clone()
		}
	}
	return out
}

// topLayerMisses formats the n layers with the most misses as
// "L<layer>:<misses per token>/<slots>", most first.
func topLayerMisses(layers []layerCounters, slots []int, tokens uint64, n int) string {
	idx := make([]int, len(layers))
	for i := range idx {
		idx[i] = i
	}
	slices.SortStableFunc(idx, func(a, b int) int {
		switch {
		case layers[a].Misses > layers[b].Misses:
			return -1
		case layers[a].Misses < layers[b].Misses:
			return 1
		}
		return 0
	})
	var b strings.Builder
	for i, l := range idx[:min(n, len(idx))] {
		if layers[l].Misses == 0 {
			break
		}
		if i > 0 {
			b.WriteByte(' ')
		}
		per := float64(layers[l].Misses)
		if tokens > 0 {
			per /= float64(tokens)
		}
		fmt.Fprintf(&b, "L%d:%.2f/%d", l, per, slots[l])
	}
	return b.String()
}

// layerStatsDump is one request's line in the OLLAMA_QWEN4_LAYER_STATS file
// (JSON Lines, appended).
type layerStatsDump struct {
	Kind      string            `json:"kind"`
	Version   int               `json:"version"`
	Time      string            `json:"time"`
	Mode      string            `json:"mode"`
	Tau       float64           `json:"tau"`
	Prefetch  string            `json:"prefetch"`
	Plan      string            `json:"plan"`
	Rebalance string            `json:"rebalance"`
	BudgetMB  float64           `json:"budget_mb"`
	Budget    int64             `json:"budget_bytes"`
	SlotBytes int64             `json:"slot_bytes"`
	Experts   int               `json:"experts"`
	TopK      int               `json:"top_k"`
	Tokens    uint64            `json:"tokens"`
	Forwards  uint64            `json:"forwards"`
	Layers    []layerStatsEntry `json:"layers"`
}

type layerStatsEntry struct {
	Layer         int      `json:"layer"`
	Slots         int      `json:"slots"`
	ExpertBytes   int64    `json:"expert_bytes"`
	Routes        uint64   `json:"routes"`
	Hits          uint64   `json:"hits"`
	Misses        uint64   `json:"misses"`
	Loads         uint64   `json:"loads"`
	PrefetchLoads uint64   `json:"prefetch_loads"`
	DecodeVisits  uint64   `json:"decode_visits"`
	Needs         uint64   `json:"needs"`
	Cold          uint64   `json:"cold"`
	Reuse         []uint64 `json:"reuse"` // by LRU stack position, trailing zeros cut
}

// dumpLayerStats appends one request's per-layer counters to path.
func (c *expertCache) dumpLayerStats(path string, d ExpertCacheStats, layers []layerCounters, slots []int) error {
	out := layerStatsDump{
		Kind: layerStatsKind, Version: 1, Time: time.Now().UTC().Format(time.RFC3339),
		Mode: c.cfg.Mode.String(), Tau: c.cfg.Tau, Prefetch: c.cfg.Prefetch.String(),
		Plan: c.cfg.SlotPlan.String(), Rebalance: c.cfg.Rebalance.String(),
		BudgetMB: float64(c.cfg.BudgetBytes) / 1e6, Budget: c.cfg.BudgetBytes, SlotBytes: d.SlotBytes,
		Experts: c.experts, TopK: c.topK, Tokens: d.Tokens, Forwards: d.Forwards,
	}
	for l, lc := range layers {
		reuse := lc.Reuse
		for len(reuse) > 0 && reuse[len(reuse)-1] == 0 {
			reuse = reuse[:len(reuse)-1]
		}
		out.Layers = append(out.Layers, layerStatsEntry{
			Layer: l, Slots: slots[l], ExpertBytes: c.store.layers[l].bytes(),
			Routes: lc.Routes, Hits: lc.Hits, Misses: lc.Misses, Loads: lc.Loads, PrefetchLoads: lc.PrefetchLoads,
			DecodeVisits: lc.DecodeVisits, Needs: lc.Needs, Cold: lc.Cold, Reuse: slices.Clone(reuse),
		})
	}
	line, err := json.Marshal(out)
	if err != nil {
		return err
	}
	f, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return err
	}
	if _, err := f.Write(append(line, '\n')); err != nil {
		f.Close()
		return err
	}
	return f.Close()
}

// readLayerStats reads the dump lines of a layer-stats file.
func readLayerStats(path string) ([]layerStatsDump, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var out []layerStatsDump
	for i, line := range strings.Split(string(data), "\n") {
		if line = strings.TrimSpace(line); line == "" {
			continue
		}
		var d layerStatsDump
		if err := json.Unmarshal([]byte(line), &d); err != nil {
			return nil, fmt.Errorf("%s line %d: %w", path, i+1, err)
		}
		if d.Kind != layerStatsKind || d.Version != 1 {
			return nil, fmt.Errorf("%s line %d: not a %s v1 line", path, i+1, layerStatsKind)
		}
		out = append(out, d)
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("%s: no layer stats", path)
	}
	return out, nil
}

// slotCounts lists each layer's slot count (forward goroutine; slotsNow is
// the copy other goroutines read).
func (c *expertCache) slotCounts() []int {
	out := make([]int, len(c.layers))
	for l, s := range c.layers {
		out[l] = s.slots
	}
	return out
}

// slotBytes is the bytes of every slot bank.
func (c *expertCache) slotBytes() int64 {
	var n int64
	for l, s := range c.layers {
		n += int64(s.slots) * c.store.layers[l].bytes()
	}
	return n
}

// requestLayerStats returns the request's top layers by misses for its log
// line and its per-layer counters, and writes the dump when
// OLLAMA_QWEN4_LAYER_STATS is set.
func (c *expertCache) requestLayerStats(d ExpertCacheStats) (string, []layerCounters) {
	now := c.layerSnapshot()
	delta := subLayers(now, c.loggedLayers)
	c.loggedLayers = now
	c.statsMu.Lock()
	slots := slices.Clone(c.slotsNow)
	c.statsMu.Unlock()
	top := topLayerMisses(delta, slots, d.Tokens, 8)
	if path := c.cfg.LayerStatsPath; path != "" {
		if err := c.dumpLayerStats(path, d, delta, slots); err != nil {
			slog.Warn("Qwen expert cache layer stats dump failed", "path", path, "error", err)
		}
	}
	return top, delta
}
