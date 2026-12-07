package inkling2

import (
	"encoding/json"
	"fmt"
	"log/slog"
	"math"
	"os"
	"slices"
	"strconv"
	"sync"
	"time"

	"github.com/ollama/ollama/mlx"
)

// ExpertCacheStats are the SSD expert cache counters. Routes counts routed
// (token, expert) pairs; a hit is a pair whose expert (the model's choice in
// exact routing, its true top-k in fast routing) was resident.
type ExpertCacheStats struct {
	Mode      string
	Slots     int   // resident expert slots across layers
	Experts   int   // experts across layers
	SlotBytes int64 // bytes of the slot banks
	Tokens    uint64
	Forwards  uint64
	Routes    uint64
	Hits      uint64
	Misses    uint64
	// MissMass and RouteMass sum the true routing weight of missed and of
	// all routed pairs of fast-routed visits.
	MissMass  float64
	RouteMass float64
	Loads     uint64 // experts written into slots
	Syncs     uint64 // fast-mode stream syncs to install experts
	BytesRead int64  // bytes read from the blob files
	Reads     int64
	// TokenVisits counts (token row, MoE visit) pairs routed through slot
	// banks. Dropped and DroppedMass count the threshold mode's dropped
	// routes and their normalized routing weight (a token's top-k weights
	// sum to 1 per visit, before route_scale).
	TokenVisits uint64
	Dropped     uint64
	DroppedMass float64
	// ReadWait is the time visits waited for missing experts' bytes (reads
	// or prefetches in flight) before their slot writes.
	ReadWait time.Duration
	// Decode profile: RoutingSyncs counts the visits' routing reads (GPU to
	// CPU), SyncWait the time they waited for the GPU, InstallTime the time
	// load spent after the reads (the stream sync and the slot writes), and
	// HostTime the CPU work between a routing read and the visit's combine,
	// without reads and installs. VisitSync splits SyncWait by plan visit.
	RoutingSyncs uint64
	SyncWait     time.Duration
	InstallTime  time.Duration
	HostTime     time.Duration
	VisitSync    []time.Duration
	// Segmented counts decode visits whose experts did not fit the slots
	// (expertSlots.segmented) and Segments their segments (each one a sync).
	Segmented, Segments uint64
	// Per plan visit: read wait, experts loaded, and loaded experts the
	// prefetch had staged or had in flight.
	VisitReadWait   []time.Duration
	VisitLoads      []int64
	VisitPrefetched []int64
	// Prefetch is the prefetch setting and PrefetchStats its counters.
	Prefetch      string
	PrefetchStats prefetchStats
}

// PerToken divides a counter by the tokens forwarded.
func (s ExpertCacheStats) PerToken(v float64) float64 {
	if s.Tokens == 0 {
		return 0
	}
	return v / float64(s.Tokens)
}

func (s ExpertCacheStats) HitRate() float64 {
	if s.Routes == 0 {
		return 1
	}
	return float64(s.Hits) / float64(s.Routes)
}

func (s ExpertCacheStats) LogValue() slog.Value {
	missesPerToken := 0.0
	if s.Tokens > 0 {
		missesPerToken = float64(s.Misses) / float64(s.Tokens)
	}
	return slog.GroupValue(
		slog.String("mode", s.Mode),
		slog.Float64("loads_per_token", s.PerToken(float64(s.Loads))),
		slog.Float64("dropped_per_token", s.PerToken(float64(s.Dropped))),
		slog.Float64("dropped_mass_per_token", s.PerToken(s.DroppedMass)),
		slog.Float64("hit_rate", s.HitRate()),
		slog.Float64("misses_per_token", missesPerToken),
		slog.Float64("miss_mass", s.MissMass),
		slog.Float64("route_mass", s.RouteMass),
		slog.Float64("read_mb", float64(s.BytesRead)/1e6),
		slog.Float64("read_wait_ms_per_token", s.PerToken(float64(s.ReadWait.Microseconds())/1e3)),
		slog.String("prefetch", s.Prefetch),
		slog.Float64("prefetch_reads_per_token", s.PerToken(float64(s.PrefetchStats.Reads))),
		slog.Float64("staged_hits_per_token", s.PerToken(float64(s.PrefetchStats.StagedHits+s.PrefetchStats.InflightHit+s.PrefetchStats.Takeovers))),
		slog.Float64("wasted_reads_per_token", s.PerToken(float64(s.PrefetchStats.Wasted))),
		slog.Uint64("loads", s.Loads),
		slog.Int("slots", s.Slots),
		slog.Float64("slot_mb", float64(s.SlotBytes)/1e6),
		slog.Uint64("tokens", s.Tokens),
	)
}

// routeEvent describes one routed layer visit to a test hook.
type routeEvent struct {
	layer, pass int
	fast        bool
	logits      *mlx.Array // [rows, experts] router logits
	selection   *mlx.Array // [rows, experts] unmasked selection scores
	chosen      *mlx.Array // [rows, topK] experts the visit used
	resident    []bool     // residency when the visit was routed
}

// visitDelta holds one visit's routing statistics as a [4, experts] array:
// true-route counts, true-route mass, miss counts and miss mass.
type visitDelta struct {
	layer, pass int
	fast        bool
	delta       *mlx.Array
}

type expertInstall struct {
	layer, expert, slot int
	buf                 []byte
	err                 error
	submitted           uint64 // forward that started the read
}

type expertCache struct {
	cfg     expertCacheConfig
	store   *expertStore
	experts int
	topK    int
	passes  int
	layers  []*expertSlots
	scope   *mlx.Scope

	clock    uint64
	forwards uint64
	fast     bool // the current forward routes among resident experts

	cur     []visitDelta
	pending [][]visitDelta

	mu        sync.Mutex
	completed []expertInstall
	inflight  int

	statsMu sync.Mutex
	stats   ExpertCacheStats

	// model and visit (the plan index of the running visit) serve the
	// prefetcher.
	model *targetModel
	visit int
	pf    *prefetcher

	log    *routeLog
	trace  *routeTrace
	events *expertEvents // live expert event feed (expert_events.go), nil when off
	verify verifyState   // speculative verify bookkeeping (expert_draft_rows.go)
	hook   func(routeEvent)

	// checkInPlace (tests) counts slot writes that moved a bank's buffer.
	checkInPlace  bool
	bankCopies    int
	directLoads   int // experts written straight into slot memory
	overlapVisits int // visits whose resident routes ran during the reads

	buffers map[int64]*sync.Pool

	// loadSpent is the time the running visit spent in load (reads and
	// installs), taken out of its host time.
	loadSpent time.Duration
}

func newExpertCache(cfg expertCacheConfig, store *expertStore, c textConfig) *expertCache {
	passes := 1
	if c.Loop != nil {
		passes = c.Loop.Passes
	}
	cache := &expertCache{
		cfg: cfg, store: store, experts: c.Experts, topK: c.TopK, passes: passes,
		scope: mlx.NewScope(), buffers: map[int64]*sync.Pool{},
	}
	cache.stats.Mode = cfg.Mode.String()
	if !cfg.Prefetch.NSet && len(store.layers) > 0 {
		var total int64
		for _, l := range store.layers {
			total += l.bytes()
		}
		cfg.Prefetch.N = prefetchNFor(float64(total) / float64(len(store.layers)))
		cache.cfg.Prefetch.N = cfg.Prefetch.N
	}
	cache.pf = newPrefetcher(cache, cfg.Prefetch)
	if cfg.Events {
		cache.events = newExpertEvents(cache)
	}
	// Every slot fill allocates host-to-GPU buffers. Without a cap the
	// allocator keeps the freed buffers, and over a long run they pushed macOS
	// to critical memory pressure. Cap the pool (OLLAMA_INKLING_MLX_CACHE_MB).
	limit := mlxCacheLimitMB()
	previous := mlx.SetCacheLimit(limit * 1 << 20)
	slog.Info("Inkling2 capped the MLX buffer cache", "mb", limit, "previous_mb", previous>>20)
	if cfg.RouteLog != "" {
		cache.log = newRouteLog(cfg.RouteLog, cfg.RouteLogEvery, c.NumLayers, passes, c.Experts, cfg.Mode)
	}
	return cache
}

// openTrace starts the route trace once the per-layer expert sizes are
// known. A trace that cannot be opened is reported and left off.
func (c *expertCache) openTrace(m *targetModel) {
	if c.cfg.RouteTrace == "" {
		return
	}
	perExpert := make([]int64, len(c.store.layers))
	for l := range c.store.layers {
		perExpert[l] = c.store.layers[l].bytes()
	}
	t, err := openRouteTrace(c.cfg.RouteTrace, m.config, c.passes, c.cfg.Mode, perExpert)
	if err != nil {
		slog.Warn("Inkling2 route trace disabled", "path", c.cfg.RouteTrace, "error", err)
		return
	}
	c.trace = t
}

// attach allocates the slot banks of every layer, fills them with the pinned
// and warm experts and points the layers' expert banks at them.
func (c *expertCache) attach(m *targetModel) error {
	n := len(m.Layers)
	perExpert := make([]int64, n)
	weights := make([]float64, n)
	// budgetBytes is what one slot counts against the budget: the expert and
	// its LoRA slices (OLLAMA_INKLING_LORA_EXPERT_BUDGET=shared), or the expert
	// alone when the LoRA banks come on top (the default).
	budgetBytes := make([]int64, n)
	loraExtra := expertLoRABudgetExtra()
	for l := range n {
		perExpert[l] = c.store.layers[l].bytes()
		budgetBytes[l] = perExpert[l]
		if loraExtra {
			budgetBytes[l] -= c.store.layers[l].loraBytes()
		}
		for _, visit := range m.plan {
			if visit.layer == l {
				weights[l]++
			}
		}
		if weights[l] == 1 && c.cfg.EdgeSlots > 0 {
			// Layers visited once (prelude and coda) take whole verify
			// batches in one visit; EdgeSlots scales their share.
			weights[l] *= c.cfg.EdgeSlots
		}
		if p := c.cfg.Plan.layer(l); p != nil && p.Slots > 0 {
			weights[l] = float64(p.Slots)
		}
	}
	if p := c.cfg.Plan; p != nil && p.Experts != 0 && p.Experts != c.experts {
		return fmt.Errorf("Inkling2 expert plan is for %d experts, the model has %d", p.Experts, c.experts)
	}
	slots, err := allocateSlots(budgetBytes, weights, c.cfg.BudgetBytes, c.experts, c.topK)
	if err != nil {
		return err
	}
	weightOnly, err := nvfp4WeightOnly()
	if err != nil {
		return err
	}
	var hosts [expertParts][]byte
	var total, loraTotal int64
	for l := range n {
		order, pinned := slotOrder(c.cfg.Plan.layer(l), c.experts, slots[l])
		src := c.store.layers[l]
		tensors := src.tensors()
		var parts [expertParts][]byte
		for i, t := range tensors {
			size := int(t.stride) * slots[l]
			if cap(hosts[i]) < size {
				hosts[i] = make([]byte, size)
			}
			parts[i] = hosts[i][:size]
		}
		dsts := make([][expertParts][]byte, len(order))
		for slot := range order {
			for i, t := range tensors {
				dsts[slot][i] = parts[i][int64(slot)*t.stride : int64(slot+1)*t.stride]
			}
		}
		if err := c.store.readAll(l, order, dsts); err != nil {
			return err
		}
		arrays := make([]*mlx.Array, expertParts)
		live := []*mlx.Array{}
		for i, t := range tensors {
			if t.stride == 0 {
				continue
			}
			arrays[i] = mlx.FromBytes(parts[i], t.dtype, append([]int{slots[l]}, t.dims...)...)
			live = append(live, arrays[i])
		}
		s := newExpertSlots(c, l, slots[l], order, pinned)
		s.gateUp = slotBank(src.gateUp, arrays[0:3], weightOnly)
		s.down = slotBank(src.down, arrays[3:6], weightOnly)
		s.loraNarrow, s.loraWide = arrays[6], arrays[7]
		ffn := &m.Layers[l].FeedForward
		ffn.GateUp, ffn.Down, ffn.Slots = s.gateUp, s.down, s
		c.layers = append(c.layers, s)
		total += int64(slots[l]) * perExpert[l]
		loraTotal += int64(slots[l]) * src.loraBytes()
		// Materialize each layer before the next reuses the host buffers.
		mlx.Eval(append(live, s.Map, s.Mask, s.Absent)...)
	}
	all := 0
	for l := range n {
		all += slots[l]
	}
	c.stats.Slots, c.stats.Experts, c.stats.SlotBytes = all, n*c.experts, total
	c.model = m
	if err := c.pf.attach(m); err != nil {
		return err
	}
	var full int64
	for _, b := range perExpert {
		full += b * int64(c.experts)
	}
	c.openTrace(m)
	if loraTotal > 0 {
		budget := "shared"
		if loraExtra {
			budget = "extra"
		}
		slog.Info("Inkling2 expert LoRA slot banks", "budget", budget, "lora_mb", float64(loraTotal)/1e6,
			"expert_mb", float64(total-loraTotal)/1e6, "resident_mb", float64(total)/1e6,
			"budget_mb", float64(c.cfg.BudgetBytes)/1e6, "slots", all)
	}
	slog.Info("Inkling2 SSD expert cache", "mode", c.cfg.Mode.String(), "slots", slots,
		"resident_mb", float64(total)/1e6, "all_experts_mb", float64(full)/1e6,
		"budget_mb", float64(c.cfg.BudgetBytes)/1e6, "route_log", c.cfg.RouteLog,
		"threshold", c.cfg.Threshold.String(), "route_trace", c.cfg.RouteTrace,
		"prefetch", c.pf.cfg.String(), "prefetch_mb", float64(c.pf.cfg.PoolBytes)/1e6, "prefetch_cooc", c.pf.cfg.CoocPath)
	return nil
}

// beginForward runs between tokens: it folds finished routing statistics into
// the counters and the route log and, in fast mode, installs experts whose
// reads finished and starts reading new ones.
func (c *expertCache) beginForward(tokensPerSeq int) {
	c.forwards++
	c.events.beginForward(c.forwards, tokensPerSeq)
	c.pf.beginForward()
	c.drain(false)
	if c.cfg.Mode == expertModeFast {
		c.applyInstalls()
		c.promote()
	}
	c.fast = c.cfg.Mode == expertModeFast && tokensPerSeq <= c.cfg.FastTokens
	if c.forwards%64 == 0 {
		slog.Debug("Inkling2 expert cache", "stats", c.Stats())
	}
}

// endForward ties this forward's statistics to its output, so evaluating the
// output computes them without a separate sync.
func (c *expertCache) endForward(hidden *mlx.Array, tokens int) *mlx.Array {
	c.statsMu.Lock()
	c.stats.Tokens += uint64(tokens)
	c.stats.Forwards++
	c.statsMu.Unlock()
	c.pf.endForward(tokens)
	c.events.endForward(tokens)
	if c.log != nil {
		c.log.tokens += tokens
		c.log.forwards++
	}
	if c.trace != nil {
		if err := c.trace.flush(); err != nil {
			slog.Warn("Inkling2 route trace", "path", c.trace.path, "error", err)
		}
	}
	if len(c.cur) == 0 {
		return hidden
	}
	deps := make([]*mlx.Array, len(c.cur))
	for i, v := range c.cur {
		deps[i] = v.delta
	}
	out := mlx.Depends([]*mlx.Array{hidden}, deps)[0]
	c.pending = append(c.pending, c.cur)
	c.cur = nil
	return out
}

// drain aggregates the statistics of finished forwards. A forward that is
// never evaluated (a shape probe) is evaluated once a few newer ones queue.
func (c *expertCache) drain(force bool) {
	keep := c.pending[:0]
	for i, visits := range c.pending {
		ready := true
		for _, v := range visits {
			ready = ready && v.delta.Available()
		}
		if !ready && (force || len(c.pending)-i > 4) {
			arrays := make([]*mlx.Array, len(visits))
			for j, v := range visits {
				arrays[j] = v.delta
			}
			mlx.Eval(arrays...)
			ready = true
		}
		if !ready {
			keep = append(keep, visits)
			continue
		}
		c.aggregate(visits)
	}
	clear(c.pending[len(keep):])
	c.pending = keep
	if c.log != nil && (force || c.log.tokens >= c.log.every) {
		if err := c.log.flush(); err != nil {
			slog.Warn("Inkling2 route log", "path", c.log.path, "error", err)
		}
	}
}

const expertValueDecay = 0.9

func (c *expertCache) aggregate(visits []visitDelta) {
	e := c.experts
	decayed := map[int]bool{}
	var routes, misses float64
	var missMass, routeMass float64
	for _, v := range visits {
		d := v.delta.Floats()
		c.scope.Discard(v.delta)
		count, mass, missCount, missWeight := d[:e], d[e:2*e], d[2*e:3*e], d[3*e:4*e]
		s := c.layers[v.layer]
		if !decayed[v.layer] {
			decayed[v.layer] = true
			for i := range s.value {
				s.value[i] *= expertValueDecay
			}
		}
		for i := range e {
			s.value[i] += float64(mass[i])
			if v.fast {
				routes += float64(count[i])
				misses += float64(missCount[i])
				missMass += float64(missWeight[i])
				routeMass += float64(mass[i])
			}
		}
		if c.log != nil {
			c.log.add(v.layer, v.pass, count, mass)
		}
	}
	c.statsMu.Lock()
	c.stats.Routes += uint64(math.Round(routes))
	c.stats.Misses += uint64(math.Round(misses))
	c.stats.Hits += uint64(math.Round(routes - misses))
	c.stats.MissMass += missMass
	c.stats.RouteMass += routeMass
	c.statsMu.Unlock()
}

// Stats returns a copy of the counters.
func (c *expertCache) Stats() ExpertCacheStats {
	c.statsMu.Lock()
	s := c.stats
	s.VisitSync = slices.Clone(c.stats.VisitSync)
	s.VisitReadWait = slices.Clone(c.stats.VisitReadWait)
	s.VisitLoads = slices.Clone(c.stats.VisitLoads)
	s.VisitPrefetched = slices.Clone(c.stats.VisitPrefetched)
	c.statsMu.Unlock()
	s.BytesRead, s.Reads = c.store.bytesRead.Load(), c.store.reads.Load()
	s.Prefetch, s.PrefetchStats = c.pf.cfg.String(), c.pf.pool.snapshot()
	return s
}

// syncDone records a routing read that started at start and returns the
// time it finished, where the visit's host work starts.
func (c *expertCache) syncDone(start time.Time) time.Time {
	now := time.Now()
	d := now.Sub(start)
	c.statsMu.Lock()
	c.stats.RoutingSyncs++
	c.stats.SyncWait += d
	if c.visit >= 0 {
		for len(c.stats.VisitSync) <= c.visit {
			c.stats.VisitSync = append(c.stats.VisitSync, 0)
		}
		c.stats.VisitSync[c.visit] += d
	}
	c.statsMu.Unlock()
	c.loadSpent = 0
	return now
}

// hostDone records the visit's host work since start, without load's time.
func (c *expertCache) hostDone(start time.Time) {
	d := time.Since(start) - c.loadSpent
	c.loadSpent = 0
	c.statsMu.Lock()
	c.stats.HostTime += max(d, 0)
	c.statsMu.Unlock()
}

func (c *expertCache) addInstall(d time.Duration) {
	c.statsMu.Lock()
	c.stats.InstallTime += d
	c.statsMu.Unlock()
}

func (c *expertCache) addReadWait(d time.Duration) {
	c.statsMu.Lock()
	c.stats.ReadWait += d
	c.statsMu.Unlock()
}

func (c *expertCache) countRoutes(routes, misses int) {
	c.statsMu.Lock()
	c.stats.Routes += uint64(routes)
	c.stats.Misses += uint64(misses)
	c.stats.Hits += uint64(routes - misses)
	c.statsMu.Unlock()
}

func (c *expertCache) countDropped(routes int, mass float64) {
	c.statsMu.Lock()
	c.stats.Dropped += uint64(routes)
	c.stats.DroppedMass += mass
	c.statsMu.Unlock()
}

func (c *expertCache) countVisit(rows int) {
	c.statsMu.Lock()
	c.stats.TokenVisits += uint64(rows)
	c.statsMu.Unlock()
}

// visitLoaded adds one load's read wait and counts to the current visit.
func (c *expertCache) visitLoaded(wait time.Duration, fetched []fetchedExpert) {
	if c.visit < 0 {
		return
	}
	pre := int64(0)
	for _, f := range fetched {
		if f.staged != nil || f.prefetched {
			pre++
		}
	}
	c.statsMu.Lock()
	grow := func(n int) {
		for len(c.stats.VisitReadWait) < n {
			c.stats.VisitReadWait = append(c.stats.VisitReadWait, 0)
		}
		for len(c.stats.VisitLoads) < n {
			c.stats.VisitLoads = append(c.stats.VisitLoads, 0)
		}
		for len(c.stats.VisitPrefetched) < n {
			c.stats.VisitPrefetched = append(c.stats.VisitPrefetched, 0)
		}
	}
	grow(c.visit + 1)
	c.stats.VisitReadWait[c.visit] += wait
	c.stats.VisitLoads[c.visit] += int64(len(fetched))
	c.stats.VisitPrefetched[c.visit] += pre
	c.statsMu.Unlock()
}

func (c *expertCache) countLoads(n int) {
	c.statsMu.Lock()
	c.stats.Loads += uint64(n)
	c.statsMu.Unlock()
}

// wantDelta reports whether routed visits record statistics on the GPU: for
// the route log and for the fast mode's promotion scores.
func (c *expertCache) wantDelta() bool {
	return c.log != nil || c.cfg.Mode == expertModeFast
}

func (c *expertCache) addDelta(s *expertSlots, pass int, fast bool, indices, weights, absent *mlx.Array) {
	// Held from creation: each visit builds in its own function scope, and
	// the delta is read after the forward ends.
	delta := routeDelta(indices, weights, absent, c.experts)
	c.scope.Attach(delta)
	c.cur = append(c.cur, visitDelta{layer: s.layer, pass: pass, fast: fast, delta: delta})
}

// routeDelta counts routes and routing mass per expert, and the part of both
// on absent experts ([experts] of 0 or 1; nil when every expert is present).
func routeDelta(indices, weights, absent *mlx.Array, experts int) *mlx.Array {
	ids := indices.Reshape(-1).AsType(mlx.DTypeInt32)
	oneHot := ids.ExpandDims(1).Equal(mlx.Arange(0, float64(experts), 1, mlx.DTypeInt32)).AsType(mlx.DTypeFloat32)
	w := weights.Reshape(-1, 1).AsType(mlx.DTypeFloat32)
	count := mlx.Sum(oneHot, 0, false)
	mass := mlx.Sum(mlx.Mul(oneHot, w), 0, false)
	missCount, missMass := mlx.Zeros(mlx.DTypeFloat32, experts), mlx.Zeros(mlx.DTypeFloat32, experts)
	if absent != nil {
		miss := mlx.Take(absent, ids, 0).Reshape(-1, 1)
		missed := mlx.Mul(oneHot, miss)
		missCount = mlx.Sum(missed, 0, false)
		missMass = mlx.Sum(mlx.Mul(missed, w), 0, false)
	}
	return mlx.Stack([]*mlx.Array{count, mass, missCount, missMass}, 0)
}

func (c *expertCache) buffer(size int64) []byte {
	pool, ok := c.buffers[size]
	if !ok {
		pool = &sync.Pool{New: func() any { return make([]byte, size) }}
		c.buffers[size] = pool
	}
	return pool.Get().([]byte)
}

func (c *expertCache) release(buf []byte) {
	if pool, ok := c.buffers[int64(len(buf))]; ok {
		pool.Put(buf) //nolint:staticcheck // byte slices of a fixed size
	}
}

// promote starts reads for the non-resident experts with the highest recent
// routing mass that beat the weakest evictable resident expert of their
// layer. Reads run on the store's readers; applyInstalls places them.
func (c *expertCache) promote() {
	c.mu.Lock()
	room := 2*c.cfg.Promote - c.inflight
	c.mu.Unlock()
	for range min(room, c.cfg.Promote) {
		best, bestGain := -1, 0.0
		var cand, victim int
		for l, s := range c.layers {
			if s.resident == c.experts {
				continue
			}
			e, v := s.promotion()
			if e < 0 {
				continue
			}
			if gain := s.value[e] - s.victimValue(v); gain > bestGain {
				best, bestGain, cand, victim = l, gain, e, v
			}
		}
		if best < 0 {
			return
		}
		s := c.layers[best]
		s.reserved[victim], s.fetching[cand] = true, true
		buf := c.buffer(c.store.layers[best].bytes())
		c.mu.Lock()
		c.inflight++
		c.mu.Unlock()
		layer, expert, slot, submitted := best, cand, victim, c.forwards
		c.store.submit(layer, expert, c.store.split(layer, buf), func(err error) {
			c.mu.Lock()
			c.completed = append(c.completed, expertInstall{layer: layer, expert: expert, slot: slot, buf: buf, err: err, submitted: submitted})
			c.inflight--
			c.mu.Unlock()
		})
	}
}

// installAge is the number of forwards a finished read may wait for more
// reads to batch with.
const installAge = 8

// applyInstalls writes finished reads into their slots. A write must find
// its bank idle or MLX copies the whole bank, and the previous token is
// usually still running when the next forward starts, so the installs wait
// for a batch (Promote reads, or one read installAge forwards old) and then
// synchronize the stream once for all of them.
func (c *expertCache) applyInstalls() {
	c.mu.Lock()
	done := c.completed
	due := len(done) != 0 && len(done) >= c.cfg.Promote
	for _, in := range done {
		due = due || c.forwards-in.submitted >= installAge
	}
	if !due {
		c.mu.Unlock()
		return
	}
	c.completed = nil
	c.mu.Unlock()

	var pending []*mlx.Array
	for _, in := range done {
		if s := c.layers[in.layer]; !s.idle() {
			pending = append(pending, s.marker)
		}
	}
	if len(pending) != 0 {
		mlx.Eval(pending...)
	}
	mlx.DefaultStream().Synchronize()
	touched := map[*expertSlots]bool{}
	loads := 0
	for _, in := range done {
		s := c.layers[in.layer]
		switch {
		case in.err != nil:
			slog.Warn("Inkling2 expert read failed", "layer", in.layer, "expert", in.expert, "error", in.err)
		case s.expertSlot[in.expert] >= 0 || s.pinned[in.slot]:
			// Loaded meanwhile by an exact visit, or the slot became pinned.
		default:
			s.install(in.slot, in.expert, c.store.split(in.layer, in.buf))
			touched[s] = true
			loads++
		}
		s.reserved[in.slot], s.fetching[in.expert] = false, false
		c.release(in.buf)
	}
	for s := range touched {
		s.syncMaps()
	}
	c.statsMu.Lock()
	c.stats.Loads += uint64(loads)
	c.stats.Syncs++
	c.statsMu.Unlock()
}

// Close flushes the route log, waits for reads and closes the blob files.
func (c *expertCache) Close() {
	c.drain(true)
	for {
		c.mu.Lock()
		n := c.inflight
		c.mu.Unlock()
		if n == 0 {
			break
		}
		time.Sleep(time.Millisecond)
	}
	c.pf.close()
	if c.trace != nil {
		if err := c.trace.close(); err != nil {
			slog.Warn("Inkling2 route trace", "path", c.trace.path, "error", err)
		}
		c.trace = nil
	}
	c.store.Close()
	c.scope.Close()
}

// waitReads waits for the fast mode's reads in flight and drops finished
// ones without installing them.
func (c *expertCache) waitReads() {
	for {
		c.mu.Lock()
		n := c.inflight
		c.mu.Unlock()
		if n == 0 {
			break
		}
		time.Sleep(time.Millisecond)
	}
	c.mu.Lock()
	done := c.completed
	c.completed = nil
	c.mu.Unlock()
	for _, in := range done {
		c.release(in.buf)
	}
}

// setPolicy switches the routing policy and puts every slot bank back into
// its load-time state (plan order), with the counters cleared, so policies
// can be compared from the same start.
func (c *expertCache) setPolicy(mode expertMode, fast fastPolicy, threshold thresholdPolicy) error {
	c.drain(true)
	c.waitReads()
	c.cfg.Mode = mode
	c.pf.reset()
	for _, s := range c.layers {
		order, pinned := slotOrder(c.cfg.Plan.layer(s.layer), c.experts, s.slots)
		if err := s.reset(order, pinned); err != nil {
			return err
		}
	}
	c.cfg.Mode, c.cfg.FastPolicy, c.cfg.Threshold = mode, fast, threshold
	c.fast = false
	c.statsMu.Lock()
	c.stats = ExpertCacheStats{Mode: mode.String(), Slots: c.stats.Slots, Experts: c.stats.Experts, SlotBytes: c.stats.SlotBytes}
	c.statsMu.Unlock()
	c.store.bytesRead.Store(0)
	c.store.reads.Store(0)
	c.events.reset()
	if c.trace != nil {
		c.trace.mode = mode
	}
	return nil
}

// routeLog aggregates routing counts and mass per (layer, pass, expert) and
// appends them as one JSON line per flush.
type routeLog struct {
	path     string
	every    int
	mode     expertMode
	count    [][][]float64
	mass     [][][]float64
	tokens   int
	forwards int
}

func newRouteLog(path string, every, layers, passes, experts int, mode expertMode) *routeLog {
	l := &routeLog{path: path, every: every, mode: mode}
	l.count, l.mass = make([][][]float64, layers), make([][][]float64, layers)
	for i := range layers {
		l.count[i], l.mass[i] = make([][]float64, passes), make([][]float64, passes)
		for p := range passes {
			l.count[i][p], l.mass[i][p] = make([]float64, experts), make([]float64, experts)
		}
	}
	return l
}

func (l *routeLog) add(layer, pass int, count, mass []float32) {
	for i := range count {
		l.count[layer][pass][i] += float64(count[i])
		l.mass[layer][pass][i] += float64(mass[i])
	}
}

type routeLogVisit struct {
	Layer int       `json:"layer"`
	Pass  int       `json:"pass"`
	Count []int64   `json:"count"`
	Mass  []float64 `json:"mass"`
}

type routeLogLine struct {
	Time     string          `json:"time"`
	Mode     string          `json:"mode"`
	Tokens   int             `json:"tokens"`
	Forwards int             `json:"forwards"`
	Visits   []routeLogVisit `json:"visits"`
}

func (l *routeLog) flush() error {
	line := routeLogLine{Time: time.Now().UTC().Format(time.RFC3339Nano), Mode: l.mode.String(), Tokens: l.tokens, Forwards: l.forwards}
	for layer := range l.count {
		for pass := range l.count[layer] {
			counts := l.count[layer][pass]
			if !slices.ContainsFunc(counts, func(v float64) bool { return v != 0 }) {
				continue
			}
			v := routeLogVisit{Layer: layer, Pass: pass, Count: make([]int64, len(counts)), Mass: slices.Clone(l.mass[layer][pass])}
			for i, n := range counts {
				v.Count[i] = int64(math.Round(n))
			}
			line.Visits = append(line.Visits, v)
			clear(counts)
			clear(l.mass[layer][pass])
		}
	}
	l.tokens, l.forwards = 0, 0
	if len(line.Visits) == 0 {
		return nil
	}
	data, err := json.Marshal(line)
	if err != nil {
		return err
	}
	f, err := os.OpenFile(l.path, os.O_WRONLY|os.O_APPEND|os.O_CREATE, 0o644)
	if err != nil {
		return err
	}
	if _, err := f.Write(append(data, '\n')); err != nil {
		f.Close()
		return err
	}
	return f.Close()
}

// defaultMLXCacheMB caps MLX's buffer cache while the expert cache runs.
const defaultMLXCacheMB = 512

// mlxCacheLimitMB is OLLAMA_INKLING_MLX_CACHE_MB, else defaultMLXCacheMB.
func mlxCacheLimitMB() int {
	if v, err := strconv.Atoi(os.Getenv(envMLXCacheMB)); err == nil && v >= 0 {
		return v
	}
	return defaultMLXCacheMB
}

// slotBank wraps the three slot arrays of one bank: codes, scales and biases
// (affine) or the per-expert global scale (NVFP4).
func slotBank(src expertBankSource, parts []*mlx.Array, weightOnly bool) expertBank {
	if src.nvfp4 {
		return expertBank{
			Weight: parts[0], BlockScales: parts[1], Maxima: parts[2],
			Denominator: oqNVFP4DenominatorArray(), WeightOnly: weightOnly,
		}
	}
	return expertBank{Weight: parts[0], BlockScales: parts[1], Biases: parts[2], Bits: src.bits, GroupSize: src.groupSize}
}
