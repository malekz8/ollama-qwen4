package qwen4_exp

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"regexp"
	"slices"
	"strconv"
	"strings"
)

// Uneven slot allocation (OLLAMA_QWEN4_SLOT_PLAN), after inkling2's expert
// plans: the expert budget is shared among layers unevenly, by explicit
// weights or by an expected-miss model fitted from per-layer stats
// (expert_layer_stats.go). Every plan holds exactly the uniform split's slot
// bytes (with equal expert sizes, the same total slot count), so memory is
// unchanged. Only residency changes: exact mode stays bit identical to the
// resident model under any plan.
//
//	uniform (default, also "" / off)  the even split
//	l0-5=2+l30-39=0.5                 relative weights per layer (others 1);
//	                                  items joined by '+', ';' or ' ', the l optional
//	auto[:PATH]                       PATH is a layer-stats dump (fit here) or a
//	PATH                              plan written by runs/qwen4/slot_plan.py;
//	                                  bare auto reads OLLAMA_QWEN4_LAYER_STATS
const (
	envSlotPlan      = "OLLAMA_QWEN4_SLOT_PLAN"
	envSlotRebalance = "OLLAMA_QWEN4_SLOT_REBALANCE"

	slotPlanFileKind = "qwen4-slot-plan"

	// A fitted plan keeps each layer within [planMinFrac, planMaxFrac] of
	// its uniform share (and within [top-k, experts]): a short stats run
	// must not starve a layer it barely saw.
	planMinFrac = 0.5
	planMaxFrac = 3.0
	// planTieBreak prefers the uniform share among fits of equal misses.
	planTieBreak = 1e-6
)

type slotPlanKind int

const (
	planUniform slotPlanKind = iota
	planWeights
	planFile  // slot_plan.py output: slots per layer as weights
	planStats // layer-stats dump: fitted here
)

type slotPlan struct {
	kind    slotPlanKind
	spec    string
	weights map[int]float64 // planWeights, planFile
	experts int             // planFile: the model it was made for (0: any)
	stats   []layerStatsDump
}

func (p slotPlan) String() string {
	if p.kind == planUniform {
		return "uniform"
	}
	return p.spec
}

var weightItem = regexp.MustCompile(`^[lL]?(\d+)(?:-(\d+))?=(.+)$`)

func parseSlotPlan(v string, getenv func(string) string) (slotPlan, error) {
	v = strings.TrimSpace(v)
	p := slotPlan{spec: v}
	switch strings.ToLower(v) {
	case "", "uniform", "off", "even":
		return slotPlan{}, nil
	}
	items := strings.FieldsFunc(v, func(r rune) bool { return r == '+' || r == ';' || r == ' ' })
	if len(items) > 0 && weightItem.MatchString(items[0]) {
		p.kind, p.weights = planWeights, map[int]float64{}
		for _, item := range items {
			m := weightItem.FindStringSubmatch(item)
			if m == nil {
				return p, fmt.Errorf("%s item %q: want lA-B=weight", envSlotPlan, item)
			}
			from, err1 := strconv.Atoi(m[1])
			to, err2 := from, error(nil)
			if m[2] != "" {
				to, err2 = strconv.Atoi(m[2])
			}
			w, err3 := strconv.ParseFloat(m[3], 64)
			if err1 != nil || err2 != nil || to < from || to >= 1024 {
				return p, fmt.Errorf("%s item %q: want layers A-B with A <= B", envSlotPlan, item)
			}
			if err3 != nil || math.IsNaN(w) || math.IsInf(w, 0) || w <= 0 {
				return p, fmt.Errorf("%s item %q: want a weight > 0", envSlotPlan, item)
			}
			for l := from; l <= to; l++ {
				p.weights[l] = w
			}
		}
		return p, nil
	}
	path := v
	if rest, ok := strings.CutPrefix(v, "auto"); ok && (rest == "" || rest[0] == ':') {
		path = strings.TrimPrefix(rest, ":")
		if path == "" {
			if path = strings.TrimSpace(getenv(envLayerStats)); path == "" {
				return p, fmt.Errorf("%s=auto reads the layer stats of %s, which is not set (or give auto:PATH)", envSlotPlan, envLayerStats)
			}
		}
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return p, fmt.Errorf("%s: %w", envSlotPlan, &slotPlanReadError{err: err})
	}
	var head struct {
		Kind string `json:"kind"`
	}
	first, _, _ := strings.Cut(strings.TrimSpace(string(data)), "\n")
	if json.Unmarshal([]byte(first), &head) == nil && head.Kind == layerStatsKind {
		p.kind = planStats
		if p.stats, err = readLayerStats(path); err != nil {
			return p, fmt.Errorf("%s: %w", envSlotPlan, err)
		}
		return p, nil
	}
	var file struct {
		Kind    string `json:"kind"`
		Version int    `json:"version"`
		Experts int    `json:"experts"`
		Layers  []struct {
			Layer int     `json:"layer"`
			Slots float64 `json:"slots"`
		} `json:"layers"`
	}
	if err := json.Unmarshal(data, &file); err != nil || file.Kind != slotPlanFileKind || file.Version != 1 {
		return p, fmt.Errorf("%s: %s is neither a %s v1 plan nor a %s dump", envSlotPlan, path, slotPlanFileKind, layerStatsKind)
	}
	p.kind, p.weights, p.experts = planFile, map[int]float64{}, file.Experts
	for _, l := range file.Layers {
		if l.Layer < 0 || !(l.Slots > 0) || math.IsInf(l.Slots, 0) {
			return p, fmt.Errorf("%s: %s layer %d: want slots > 0", envSlotPlan, path, l.Layer)
		}
		p.weights[l.Layer] = l.Slots
	}
	return p, nil
}

type slotPlanReadError struct{ err error }

func (e *slotPlanReadError) Error() string { return e.err.Error() }
func (e *slotPlanReadError) Unwrap() error { return e.err }

func isSlotPlanReadError(err error) bool {
	var re *slotPlanReadError
	return errors.As(err, &re)
}

// rebalanceConfig is OLLAMA_QWEN4_SLOT_REBALANCE: off (default), on, or the
// most slots moved per request boundary (on = defaultRebalanceStep).
type rebalanceConfig struct {
	On   bool
	Step int
}

const defaultRebalanceStep = 8

func (r rebalanceConfig) String() string {
	if !r.On {
		return "off"
	}
	return "on:" + strconv.Itoa(r.Step)
}

func parseRebalance(v string) (rebalanceConfig, error) {
	v = strings.ToLower(strings.TrimSpace(v))
	switch v {
	case "", "0", "off", "false":
		return rebalanceConfig{}, nil
	case "1", "on", "true":
		return rebalanceConfig{On: true, Step: defaultRebalanceStep}, nil
	}
	n, err := strconv.Atoi(strings.TrimPrefix(v, "on:"))
	if err != nil || n < 1 || n > 1024 {
		return rebalanceConfig{}, fmt.Errorf("%s=%q: want off, on or on:N (slots moved per request, 1..1024)", envSlotRebalance, v)
	}
	return rebalanceConfig{On: true, Step: n}, nil
}

func (c *expertCache) perExpertBytes() []int64 {
	out := make([]int64, len(c.store.layers))
	for l := range out {
		out[l] = c.store.layers[l].bytes()
	}
	return out
}

func slotTotal(slots []int, perExpert []int64) int64 {
	var n int64
	for l, s := range slots {
		n += int64(s) * perExpert[l]
	}
	return n
}

// planSlots returns a plan's slots per layer and the bytes no plan may
// exceed: the uniform split's.
func (c *expertCache) planSlots(p slotPlan) ([]int, int64, error) {
	perExpert := c.perExpertBytes()
	n := len(perExpert)
	ones := slices.Repeat([]float64{1}, n)
	uniform, err := allocateSlots(perExpert, ones, c.cfg.BudgetBytes, c.experts, c.topK)
	if err != nil {
		return nil, 0, err
	}
	budget := slotTotal(uniform, perExpert)
	var slots []int
	switch p.kind {
	case planUniform:
		slots = uniform
	case planWeights, planFile:
		if p.experts != 0 && p.experts != c.experts {
			return nil, 0, fmt.Errorf("Qwen slot plan %s is for %d experts, the model has %d", p.spec, p.experts, c.experts)
		}
		w := make([]float64, n)
		for l := range w {
			w[l] = 1
			if p.kind == planFile {
				w[l] = float64(uniform[l]) // absolute slot counts; missing layers keep their share
			}
			if v, ok := p.weights[l]; ok {
				w[l] = v
			}
		}
		if slots, err = allocateSlots(perExpert, w, budget, c.experts, c.topK); err != nil {
			return nil, 0, err
		}
	case planStats:
		curves, err := statsCurves(p.stats, n, c.experts)
		if err != nil {
			return nil, 0, fmt.Errorf("Qwen slot plan %s: %w", p.spec, err)
		}
		slots = fitSlots(curves, perExpert, uniform, budget, c.experts, c.topK)
	}
	if slotTotal(slots, perExpert) > budget {
		return nil, 0, fmt.Errorf("Qwen slot plan %s exceeds the slot budget", p)
	}
	return slots, budget, nil
}

// missCurve is a layer's expected decode misses by slot count: cold misses
// plus the needs at LRU positions >= s.
type missCurve struct {
	cold  float64
	reuse []float64 // by position
	tail  []float64 // tail[s] = sum reuse[s:], len(reuse)+1
}

func newMissCurve(cold float64, reuse []float64) missCurve {
	c := missCurve{cold: cold, reuse: reuse, tail: make([]float64, len(reuse)+1)}
	for d := len(reuse) - 1; d >= 0; d-- {
		c.tail[d] = c.tail[d+1] + reuse[d]
	}
	return c
}

func (c missCurve) at(s int) float64 {
	if s >= len(c.tail) {
		return c.cold
	}
	return c.cold + c.tail[max(s, 0)]
}

// statsCurves sums the dump lines' reuse histograms per layer.
func statsCurves(dumps []layerStatsDump, layers, experts int) ([]missCurve, error) {
	cold := make([]float64, layers)
	reuse := make([][]float64, layers)
	for l := range reuse {
		reuse[l] = make([]float64, experts)
	}
	for _, d := range dumps {
		if d.Experts != experts || len(d.Layers) != layers {
			return nil, fmt.Errorf("layer stats are for %d layers of %d experts, the model has %d of %d", len(d.Layers), d.Experts, layers, experts)
		}
		for _, e := range d.Layers {
			if e.Layer < 0 || e.Layer >= layers || len(e.Reuse) > experts {
				return nil, errors.New("layer stats: bad layer entry")
			}
			cold[e.Layer] += float64(e.Cold)
			for i, v := range e.Reuse {
				reuse[e.Layer][i] += float64(v)
			}
		}
	}
	out := make([]missCurve, layers)
	for l := range out {
		out[l] = newMissCurve(cold[l], reuse[l])
	}
	return out, nil
}

// fitSlots shares the budget to minimize the expected misses: each layer
// between planMinFrac and planMaxFrac of base (and top-k .. experts). With
// equal expert sizes it is exact (dynamic program over the total slot count,
// which it keeps); otherwise greedy by misses saved per byte. The same
// program is runs/qwen4/slot_plan.py's.
func fitSlots(curves []missCurve, perExpert []int64, base []int, budget int64, experts, minSlots int) []int {
	n := len(curves)
	lo, hi := make([]int, n), make([]int, n)
	for l := range n {
		lo[l] = min(base[l], max(minSlots, int(math.Floor(float64(base[l])*planMinFrac))))
		hi[l] = max(base[l], min(experts, int(math.Ceil(float64(base[l])*planMaxFrac))))
	}
	cost := func(l, s int) float64 {
		return curves[l].at(s) + planTieBreak*math.Abs(float64(s-base[l]))
	}
	equal := true
	for _, b := range perExpert {
		equal = equal && b == perExpert[0]
	}
	if !equal {
		return greedySlots(curves, perExpert, base, lo, hi, budget)
	}
	total := 0
	for _, b := range base {
		total += b
	}
	// best[j] is the least cost of the layers so far holding j slots.
	inf := math.Inf(1)
	best := make([]float64, total+1)
	for j := range best {
		best[j] = inf
	}
	best[0] = 0
	choice := make([][]int, n)
	for l := range n {
		next := make([]float64, total+1)
		choice[l] = make([]int, total+1)
		for j := range next {
			next[j] = inf
			for s := lo[l]; s <= hi[l] && s <= j; s++ {
				if prev := best[j-s]; prev < inf {
					if v := prev + cost(l, s); v < next[j] {
						next[j], choice[l][j] = v, s
					}
				}
			}
		}
		best = next
	}
	if math.IsInf(best[total], 1) {
		return slices.Clone(base)
	}
	out := make([]int, n)
	for l, j := n-1, total; l >= 0; l-- {
		out[l] = choice[l][j]
		j -= out[l]
	}
	return out
}

// greedySlots starts every layer at its floor and adds the slot with the
// largest expected-miss reduction per byte (ties toward base) while one fits
// the budget.
func greedySlots(curves []missCurve, perExpert []int64, base, lo, hi []int, budget int64) []int {
	s := slices.Clone(lo)
	used := slotTotal(s, perExpert)
	for {
		best, bestGain := -1, 0.0
		for l := range s {
			if s[l] >= hi[l] || used+perExpert[l] > budget {
				continue
			}
			g := curves[l].at(s[l]) - curves[l].at(s[l]+1) +
				planTieBreak*(math.Abs(float64(s[l]-base[l]))-math.Abs(float64(s[l]+1-base[l])))
			if g /= float64(perExpert[l]); best < 0 || g > bestGain {
				best, bestGain = l, g
			}
		}
		if best < 0 {
			return s
		}
		s[best]++
		used += perExpert[best]
	}
}
