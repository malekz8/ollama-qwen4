package qwen4_exp

import (
	"cmp"
	"fmt"
	"log/slog"
	"math"
	"os"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/ollama/ollama/mlx"
)

// Router look-ahead prefetch (stage B, after inkling2's expert_prefetch.go).
//
// At MoE layer L's routing read, layer L+1's router is applied to an
// estimate of L+1's MoE input and evaluated together with L's routing (no
// extra sync). The predicted experts that L+1's bank misses are read at low
// priority (store.submitLow, behind L's own reads) straight into victim
// slots of L+1's bank while L runs: slots that hold no predicted expert,
// empty ones first, then least recently used. L+1's visit settles them
// right after its own routing read: finished reads become resident, queued
// reads are cancelled (the victim gets its expert back, untouched) and
// running reads are waited for. After that the prefetched slots are
// ordinary slots: nothing pins them, and the visit evicts them like any
// other when it needs room.
//
// The input estimate. Qwen 4 keeps 4 hyper-connection streams; layer L+1's
// MoE input is L+1's MLP connection Prepare of the residual after L+1's
// attention. The look-ahead runs L+1's MLP connection Prepare (its own
// stream norm and stream mix) on L's residual before L's MLP connection,
// i.e. it leaves out L's MoE update and L+1's attention update: the
// analogue of inkling2's "visit v's FFN input with visit v+1's norm". The
// cost per row is one stream norm, the two low-rank mix matmuls and one
// router matmul. Without hyper-connections (the MoE-only test stacks) it is
// L's MoE input through L+1's router.
//
// Numerics. Prefetch changes only which experts are resident when L+1
// routes. Exact mode computes every route on the same bytes whatever the
// residency, so it stays bit identical to the resident model. Threshold
// mode keeps every resident route, so a prefetched expert is kept instead
// of being weighed against tau (closer to exact, never further).
//
// Writes go straight into the bank's unified memory (needs direct slots);
// no GPU kernel reads a reserved slot: L+1's bank is idle when L predicts
// (checked), and L+1 queues gathers only after it settled.
type prefetchPredictor int

const (
	prefetchOff prefetchPredictor = iota
	// prefetchRouter: each row's top N experts by look-ahead probability.
	prefetchRouter
	// prefetchTau: each row's predicted top-k, normalized as the router
	// normalizes them; only the experts whose predicted weight passes the
	// target visit's fetch rule are read (threshold mode: tau, and the
	// draft-row tau for a verify forward's draft rows; exact mode: all).
	// At most N per row, by weight.
	prefetchTau
)

func (p prefetchPredictor) String() string {
	switch p {
	case prefetchRouter:
		return "router"
	case prefetchTau:
		return "tau"
	}
	return "off"
}

const (
	envPrefetch       = "OLLAMA_QWEN4_PREFETCH"
	envPrefetchN      = "OLLAMA_QWEN4_PREFETCH_N"
	envPrefetchMargin = "OLLAMA_QWEN4_PREFETCH_MARGIN"
)

func parsePrefetchPredictor(s string) (prefetchPredictor, error) {
	switch strings.ToLower(strings.TrimSpace(s)) {
	case "off", "0", "none", "false":
		return prefetchOff, nil
	case "router":
		return prefetchRouter, nil
	case "", "on", "1", "true", "tau":
		return prefetchTau, nil
	}
	return prefetchOff, fmt.Errorf("%s=%q: want off, router or tau", envPrefetch, s)
}

type prefetchConfig struct {
	Predictor prefetchPredictor
	// N bounds the experts predicted per row.
	N int
	// Margin scales the prefetch threshold (tau * Margin) in prefetchTau mode
	// (default 1.0). Values > 1.0 filter out borderline predicted experts to
	// reduce wasted SSD reads under tighter expert cache budgets.
	Margin float64
	// MaxRows: forwards with more token rows than this do not predict
	// (prefill reads most experts anyway); decode and verify forwards do.
	MaxRows int
}

// inkling2's shipped default: the per-row tau look-ahead, 8 experts per row
// for experts under 4 MB (Qwen 4's are 1.9 MB). MaxRows=12 keeps deep MTP
// verify rounds (up to 11 drafts) prefetching instead of silently dropping out.
func defaultPrefetchConfig() prefetchConfig {
	return prefetchConfig{Predictor: prefetchTau, N: 8, Margin: 1.0, MaxRows: 12}
}

func (p prefetchConfig) String() string {
	if p.Predictor == prefetchOff {
		return "off"
	}
	if p.Margin > 0 && p.Margin != 1.0 {
		return fmt.Sprintf("%s:%d:m%g", p.Predictor, p.N, p.Margin)
	}
	return fmt.Sprintf("%s:%d", p.Predictor, p.N)
}

func prefetchConfigFromEnv() (prefetchConfig, error) {
	return prefetchConfigFrom(os.Getenv)
}

func prefetchConfigFrom(getenv func(string) string) (prefetchConfig, error) {
	cfg := defaultPrefetchConfig()
	var err error
	if cfg.Predictor, err = parsePrefetchPredictor(getenv(envPrefetch)); err != nil {
		return cfg, err
	}
	if v := strings.TrimSpace(getenv(envPrefetchN)); v != "" {
		n, err := strconv.Atoi(v)
		if err != nil || n < 1 {
			return cfg, fmt.Errorf("%s=%q: want an integer >= 1", envPrefetchN, v)
		}
		cfg.N = n
	}
	if v := strings.TrimSpace(getenv(envPrefetchMargin)); v != "" && !strings.EqualFold(v, "off") {
		m, err := strconv.ParseFloat(v, 64)
		if err != nil || math.IsNaN(m) || math.IsInf(m, 0) || m <= 0 {
			return cfg, fmt.Errorf("%s=%q: want a number > 0", envPrefetchMargin, v)
		}
		cfg.Margin = m
	}
	return cfg, nil
}

type prefetchState int

const (
	prefetchQueued prefetchState = iota
	prefetchReading
	prefetchDone
	prefetchCancelled
)

// slotPrefetch is one expert read into a reserved slot of its layer's bank.
// prev is the expert the slot held (-1: empty); it is unmapped while the
// read is outstanding and mapped back when the read is cancelled.
type slotPrefetch struct {
	layer, expert, slot, prev int
	state                     prefetchState
	err                       error
	done                      chan struct{}
	job                       *expertLowJob
}

type prefetcher struct {
	c   *expertCache
	cfg prefetchConfig

	// residual is the running layer's hyper-connection residual before its
	// MLP connection (Layer.Forward sets it, the layer's visit clears it).
	residual *mlx.Array

	mu sync.Mutex // job states
	// jobs holds each target layer's reads that are not settled yet;
	// predicted marks the target layers whose next visit was predicted.
	jobs      [][]*slotPrefetch
	predicted []bool
	// installed and queued are the experts the last settle made resident
	// and the ones it had queued (the expert event feed reads them).
	installed, queued []int
	// queue holds reads predicted by the running visit and not yet
	// submitted: they go to the store after the visit's own reads.
	queue []*slotPrefetch

	// hook (tests) sees each prediction: target layer, the predicted
	// experts best first, and the ones queued.
	hook func(target int, ranked, queued []int)
}

func newPrefetcher(c *expertCache, cfg prefetchConfig, layers int) *prefetcher {
	return &prefetcher{c: c, cfg: cfg, jobs: make([][]*slotPrefetch, layers), predicted: make([]bool, layers)}
}

func (p *prefetcher) active() bool {
	return p.cfg.Predictor != prefetchOff && p.c.model != nil
}

// setResidual hands the look-ahead the running layer's residual.
func (p *prefetcher) setResidual(x *mlx.Array) {
	if p.active() {
		p.residual = x
	}
}

// scores builds the look-ahead probabilities [rows, experts] (float32) of
// the layer after s for a visit of rows token rows whose MoE input is
// xFlat; nil when that layer is not predicted. The caller evaluates them
// with the visit's routing.
func (p *prefetcher) scores(s *expertSlots, xFlat *mlx.Array, rows int) *mlx.Array {
	residual := p.residual
	p.residual = nil
	if !p.active() || rows > p.cfg.MaxRows {
		return nil
	}
	t := s.layer + 1
	if t >= len(p.c.layers) || p.c.layers[t].resident >= p.c.experts {
		return nil
	}
	m := p.c.model
	next := m.Layers[t]
	in := xFlat
	if residual != nil && next.MLPConnection != nil {
		branch, _ := next.MLPConnection.Prepare(residual, m.Config)
		in = branch.Reshape(rows, int(m.HiddenSize))
	}
	logits := next.MoE.Gate.Forward(in).AsType(mlx.DTypeFloat32)
	return mlx.SoftmaxAxis(logits, -1, true)
}

// rank turns the look-ahead probabilities of target layer t into the
// experts to read, best first (want), and every expert the prediction
// expects routed (protect: the per-row top max(k, N), which prefetch never
// evicts).
func (p *prefetcher) rank(probs []float32, rows, t int) (want []int, protect []bool) {
	c := p.c
	e, k := c.experts, c.topK
	protect = make([]bool, e)
	if rows < 1 || len(probs) != rows*e {
		return nil, protect
	}
	best := map[int]float64{}
	top := min(e, max(k, p.cfg.N))
	order := make([]int, 0, top)
	for row := range rows {
		prob := probs[row*e : (row+1)*e]
		order = topIndices(prob, top, order[:0])
		for _, x := range order[:top] {
			protect[x] = true
		}
		if p.cfg.Predictor == prefetchRouter {
			for _, x := range order[:min(p.cfg.N, e)] {
				best[x] = max(best[x], float64(prob[x]))
			}
			continue
		}
		var sum float64
		for _, x := range order[:k] {
			sum += float64(prob[x])
		}
		tau := c.fetchTau(row)
		effTau := tau
		if tau > 0 && tau < 1 && p.cfg.Margin > 0 {
			effTau = min(1.0, tau*p.cfg.Margin)
		}
		n := 0
		for _, x := range order[:k] {
			if n == p.cfg.N {
				break
			}
			w := float64(prob[x]) / max(sum, 1e-30)
			if effTau > 0 && (effTau >= 1 || w < effTau) {
				continue
			}
			best[x] = max(best[x], w)
			n++
		}
	}
	for x := range best {
		want = append(want, x)
	}
	slices.SortFunc(want, func(a, b int) int {
		if c := cmp.Compare(best[b], best[a]); c != 0 {
			return c
		}
		return cmp.Compare(a, b)
	})
	return want, protect
}

// topIndices returns the n indices of prob with the largest values, largest
// first and ties by index: the first n of a stable descending sort of all
// indices (cmp.Compare order, so NaN sorts last), in O(len(prob) * n).
func topIndices(prob []float32, n int, out []int) []int {
	out = out[:0]
	for x := range prob {
		if len(out) == n && cmp.Compare(prob[x], prob[out[n-1]]) <= 0 {
			continue
		}
		j := len(out)
		for j > 0 && cmp.Compare(prob[x], prob[out[j-1]]) > 0 {
			j--
		}
		if len(out) < n {
			out = append(out, 0)
		}
		copy(out[j+1:], out[j:len(out)-1])
		out[j] = x
	}
	return out
}

// predict reserves victim slots of the layer after s for the predicted
// misses and queues their reads (submitted by flush). scores are the
// evaluated look-ahead probabilities.
func (p *prefetcher) predict(s *expertSlots, scores *mlx.Array, rows int) {
	if scores == nil {
		return
	}
	c := p.c
	t := s.layer + 1
	ts := c.layers[t]
	if len(p.jobs[t]) != 0 {
		return
	}
	views, ok := ts.slotViews()
	if !ok || !ts.idle() {
		return
	}
	ranked, protect := p.rank(scores.Floats(), rows, t)
	var want []int
	for _, x := range ranked {
		if ts.expertSlot[x] < 0 {
			want = append(want, x)
		}
	}
	p.predicted[t] = true
	var victims []int
	for slot, x := range ts.slotExpert {
		if x < 0 || !protect[x] {
			victims = append(victims, slot)
		}
	}
	slices.SortStableFunc(victims, ts.victimOrder())
	n := min(len(want), len(victims))
	parts := c.store.layers[t].parts
	for i, x := range want[:n] {
		slot := victims[i]
		j := &slotPrefetch{layer: t, expert: x, slot: slot, prev: ts.slotExpert[slot], done: make(chan struct{})}
		if j.prev >= 0 {
			ts.expertSlot[j.prev] = -1
			ts.resident--
		}
		ts.slotExpert[slot] = -1
		var dst [expertParts][]byte
		for part := range views {
			dst[part] = slotPart(views[part], slot, parts[part].stride)
		}
		j.job = &expertLowJob{
			expertReadJob: expertReadJob{layer: t, expert: x, dst: dst, done: func(err error) { p.readDone(j, err) }},
			start:         func() bool { return p.start(j) },
		}
		p.jobs[t] = append(p.jobs[t], j)
		p.queue = append(p.queue, j)
	}
	c.fwdStats.PrefetchVisits++
	c.fwdStats.PrefetchPredicted += uint64(len(want))
	c.fwdStats.PrefetchQueued += uint64(n)
	if p.hook != nil {
		p.hook(t, ranked, want[:n])
	}
}

func (p *prefetcher) start(j *slotPrefetch) bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	if j.state != prefetchQueued {
		return false
	}
	j.state = prefetchReading
	return true
}

func (p *prefetcher) readDone(j *slotPrefetch, err error) {
	p.mu.Lock()
	j.state, j.err = prefetchDone, err
	p.mu.Unlock()
	close(j.done)
}

// flush submits the queued reads, behind every on-demand read.
func (p *prefetcher) flush() {
	for _, j := range p.queue {
		p.c.store.submitLow(j.job)
	}
	clear(p.queue)
	p.queue = p.queue[:0]
}

// settle resolves the reads into s's bank before its visit uses the slots
// and counts them against the visit's routed experts ids (nil: not a
// visit). It reports whether the visit was predicted.
func (p *prefetcher) settle(s *expertSlots, ids []int32) bool {
	predicted := p.predicted[s.layer]
	p.predicted[s.layer] = false
	jobs := p.jobs[s.layer]
	p.installed, p.queued = p.installed[:0], p.queued[:0]
	if len(jobs) == 0 {
		return predicted
	}
	p.jobs[s.layer] = nil
	c := p.c
	// Every read of this layer was submitted by now (flush runs before the
	// predicting visit returns).
	cancelled := make([]bool, len(jobs))
	var dequeue []*expertLowJob
	p.mu.Lock()
	for i, j := range jobs {
		if j.state == prefetchQueued {
			j.state = prefetchCancelled
			cancelled[i] = true
			dequeue = append(dequeue, j.job)
		}
	}
	p.mu.Unlock()
	for _, job := range dequeue {
		c.store.removeLow(job)
	}
	start := time.Now()
	var late, loaded, used, wasted, failed uint64
	for _, j := range jobs {
		p.queued = append(p.queued, j.expert)
	}
	for i, j := range jobs {
		if cancelled[i] {
			if j.prev >= 0 {
				s.slotExpert[j.slot], s.expertSlot[j.prev] = j.prev, j.slot
				s.resident++
			}
			late++
			continue
		}
		<-j.done
		if j.err != nil {
			// The slot's bytes are unknown: it stays empty.
			slog.Warn("Qwen expert prefetch read failed", "layer", j.layer, "expert", j.expert, "error", j.err)
			failed++
			continue
		}
		s.adopt(j.slot, j.expert)
		s.lastUse[j.slot] = c.clock
		p.installed = append(p.installed, j.expert)
		loaded++
		if ids == nil {
			continue
		}
		if slices.Contains(ids, int32(j.expert)) {
			used++
		} else {
			wasted++
		}
	}
	wait := time.Since(start)
	c.loadSpent += wait
	c.fwdStats.PrefetchLate += late
	c.fwdStats.PrefetchLoaded += loaded
	c.fwdLayerStats[s.layer].PrefetchLoads += loaded
	c.fwdStats.PrefetchUsed += used
	c.fwdStats.PrefetchWasted += wasted
	c.fwdStats.PrefetchFailed += failed
	c.fwdStats.PrefetchWait += wait
	return predicted
}

// settleAll resolves every outstanding read (a forward that stopped before
// its target visits, and Close).
func (p *prefetcher) settleAll() {
	p.flush()
	p.residual = nil
	settled := false
	for l, jobs := range p.jobs {
		if len(jobs) != 0 {
			p.settle(p.c.layers[l], nil)
			settled = true
		}
		p.predicted[l] = false
	}
	if settled {
		p.c.flushStats()
	}
}
