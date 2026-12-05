package qwen4_exp

import (
	"cmp"
	"fmt"
	"math"
	"strconv"
	"strings"
)

// OLLAMA_QWEN4_EVICT picks which resident expert a layer's bank gives up for
// a read (on-demand loads and prefetch victims):
//
//   - lru: the least recently used expert;
//   - lfu[:DECAY] (default DECAY 0.9): the expert with the lowest decayed use
//     count; each visit of the layer multiplies every count by DECAY and adds 1
//     for each expert the visit needs. Ties go to the least recently used.
//
// On a route trace of a 200-token chat at 2000 MB (runs/qwen4/trace_sim.py),
// lfu:0.9 needed 6% fewer reads than lru (Belady's optimum: 29% fewer).
// Residency never changes results: exact mode stays bit identical, threshold
// mode keeps every resident route.
const envEvict = "OLLAMA_QWEN4_EVICT"

type evictPolicy struct {
	LFU   bool
	Decay float64
}

func (p evictPolicy) String() string {
	if !p.LFU {
		return "lru"
	}
	return fmt.Sprintf("lfu:%g", p.Decay)
}

func parseEvict(v string) (evictPolicy, error) {
	v = strings.ToLower(strings.TrimSpace(v))
	switch {
	case v == "" || v == "lru":
		return evictPolicy{}, nil
	case v == "lfu":
		return evictPolicy{LFU: true, Decay: 0.9}, nil
	case strings.HasPrefix(v, "lfu:"):
		d, err := strconv.ParseFloat(v[4:], 64)
		if err != nil || !(d > 0 && d <= 1) {
			return evictPolicy{}, fmt.Errorf("%s=%q: want lfu:DECAY with 0 < DECAY <= 1", envEvict, v)
		}
		return evictPolicy{LFU: true, Decay: d}, nil
	}
	return evictPolicy{}, fmt.Errorf("%s=%q: want lru, lfu or lfu:DECAY", envEvict, v)
}

// useCounts are a layer's decayed per-expert use counts, decayed lazily:
// count[e] was last brought up to date at visit at[e].
type useCounts struct {
	count  []float64
	at     []uint64
	visits uint64
}

func newUseCounts(experts int) useCounts {
	return useCounts{count: make([]float64, experts), at: make([]uint64, experts)}
}

func (u *useCounts) value(e int, decay float64) float64 {
	if u.count[e] == 0 {
		return 0
	}
	return u.count[e] * math.Pow(decay, float64(u.visits-u.at[e]))
}

// visit counts one visit of the layer that needs the experts of need.
func (u *useCounts) visit(need []int32, decay float64) {
	u.visits++
	for _, e := range need {
		u.count[e] = u.value(int(e), decay) + 1
		u.at[e] = u.visits
	}
}

func (u *useCounts) reset() {
	clear(u.count)
	clear(u.at)
	u.visits = 0
}

// victimOrder returns the eviction order of s's slots: empty slots first,
// then by the eviction policy (each slot's decayed count computed once, not
// per comparison).
func (s *expertSlots) victimOrder() func(a, b int) int {
	p := s.cache.cfg.Evict
	var counts []float64
	if p.LFU {
		counts = make([]float64, len(s.slotExpert))
		for slot, e := range s.slotExpert {
			if e >= 0 {
				counts[slot] = s.uses.value(e, p.Decay)
			}
		}
	}
	return func(a, b int) int {
		ea, eb := s.slotExpert[a], s.slotExpert[b]
		if (ea < 0) != (eb < 0) {
			if ea < 0 {
				return -1
			}
			return 1
		}
		if counts != nil && ea >= 0 {
			if c := cmp.Compare(counts[a], counts[b]); c != 0 {
				return c
			}
		}
		return cmp.Compare(s.lastUse[a], s.lastUse[b])
	}
}
