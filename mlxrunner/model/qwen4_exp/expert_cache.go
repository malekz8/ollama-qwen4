package qwen4_exp

import (
	"errors"
	"fmt"
	"log/slog"
	"slices"
	"sync"
	"sync/atomic"
	"time"

	"github.com/ollama/ollama/mlx"
)

// ExpertCacheStats are the SSD expert cache counters. Routes counts routed
// (token, expert) pairs; a hit is a pair whose expert was resident when the
// visit was routed.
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
	Loads     uint64 // experts written into slots
	BytesRead int64  // bytes read from the blob files
	Reads     int64
	// TokenVisits counts (token row, MoE layer) pairs routed through slot
	// banks. Dropped and DroppedMass count the threshold mode's dropped
	// routes and their normalized routing weight.
	TokenVisits uint64
	Dropped     uint64
	DroppedMass float64
	// ReadWait is the time visits waited for missing experts' bytes.
	ReadWait time.Duration
	// RoutingSyncs counts the visits' routing reads (GPU to CPU), SyncWait
	// the time they waited for the GPU, InstallTime the stream syncs and
	// slice updates after staged reads, and HostTime the CPU work between a
	// routing read and the visit's gathers, without reads and installs.
	RoutingSyncs uint64
	SyncWait     time.Duration
	InstallTime  time.Duration
	HostTime     time.Duration
	// Segmented counts visits whose experts did not fit the slots and
	// Segments their segments (each one a sync); OverlapVisits the visits
	// whose resident routes ran during their reads; DirectLoads the experts
	// read straight into slot memory.
	Segmented, Segments uint64
	OverlapVisits       uint64
	DirectLoads         uint64

	// Router look-ahead prefetch (expert_prefetch.go). PrefetchVisits counts
	// the visits that were predicted, PrefetchPredicted their predicted
	// experts that were not resident, PrefetchQueued the reads queued into
	// victim slots. When the target visit came, PrefetchLate reads had not
	// started (cancelled; the visit read them on demand if it needed them),
	// PrefetchLoaded had finished or were waited for (PrefetchWait), and of
	// those PrefetchUsed were routed by the visit (hits) and PrefetchWasted
	// were not. PrefetchMisses counts the predicted visits' misses after
	// settling (the experts prefetch did not cover).
	Prefetch                                     string
	PrefetchVisits, PrefetchPredicted            uint64
	PrefetchQueued, PrefetchLate, PrefetchLoaded uint64
	PrefetchUsed, PrefetchWasted, PrefetchFailed uint64
	PrefetchMisses                               uint64
	PrefetchWait                                 time.Duration
}

// PrefetchHitRate is the share of prefetched experts the target visit
// routed (NaN-free: 0 without prefetches).
func (s ExpertCacheStats) PrefetchHitRate() float64 {
	if s.PrefetchLoaded == 0 {
		return 0
	}
	return float64(s.PrefetchUsed) / float64(s.PrefetchLoaded)
}

// PrefetchRecall is the share of the predicted visits' would-be misses that
// prefetch made resident in time.
func (s ExpertCacheStats) PrefetchRecall() float64 {
	if n := s.PrefetchUsed + s.PrefetchMisses; n > 0 {
		return float64(s.PrefetchUsed) / float64(n)
	}
	return 0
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
	return slog.GroupValue(
		slog.String("mode", s.Mode),
		slog.Uint64("tokens", s.Tokens),
		slog.Float64("hit_rate", s.HitRate()),
		slog.Float64("misses_per_token", s.PerToken(float64(s.Misses))),
		slog.Float64("loads_per_token", s.PerToken(float64(s.Loads))),
		slog.Float64("dropped_per_token", s.PerToken(float64(s.Dropped))),
		slog.Float64("dropped_mass_per_token", s.PerToken(s.DroppedMass)),
		slog.Float64("read_mb", float64(s.BytesRead)/1e6),
		slog.Float64("read_wait_ms_per_token", s.PerToken(float64(s.ReadWait.Microseconds())/1e3)),
		slog.Float64("sync_wait_ms_per_token", s.PerToken(float64(s.SyncWait.Microseconds())/1e3)),
		slog.Float64("host_ms_per_token", s.PerToken(float64(s.HostTime.Microseconds())/1e3)),
		slog.Uint64("segmented", s.Segmented),
		slog.Uint64("overlap_visits", s.OverlapVisits),
		slog.String("prefetch", s.Prefetch),
		slog.Float64("prefetch_queued_per_token", s.PerToken(float64(s.PrefetchQueued))),
		slog.Float64("prefetch_used_per_token", s.PerToken(float64(s.PrefetchUsed))),
		slog.Float64("prefetch_wasted_per_token", s.PerToken(float64(s.PrefetchWasted))),
		slog.Float64("prefetch_late_per_token", s.PerToken(float64(s.PrefetchLate))),
		slog.Float64("prefetch_hit_rate", s.PrefetchHitRate()),
		slog.Float64("prefetch_recall", s.PrefetchRecall()),
		slog.Float64("prefetch_wait_ms_per_token", s.PerToken(float64(s.PrefetchWait.Microseconds())/1e3)),
		slog.Int("slots", s.Slots),
		slog.Float64("slot_mb", float64(s.SlotBytes)/1e6),
	)
}

// sub returns the counters gained since an earlier snapshot.
func (s ExpertCacheStats) sub(o ExpertCacheStats) ExpertCacheStats {
	s.Tokens -= o.Tokens
	s.Forwards -= o.Forwards
	s.Routes -= o.Routes
	s.Hits -= o.Hits
	s.Misses -= o.Misses
	s.Loads -= o.Loads
	s.BytesRead -= o.BytesRead
	s.Reads -= o.Reads
	s.TokenVisits -= o.TokenVisits
	s.Dropped -= o.Dropped
	s.DroppedMass -= o.DroppedMass
	s.ReadWait -= o.ReadWait
	s.RoutingSyncs -= o.RoutingSyncs
	s.SyncWait -= o.SyncWait
	s.InstallTime -= o.InstallTime
	s.HostTime -= o.HostTime
	s.Segmented -= o.Segmented
	s.Segments -= o.Segments
	s.OverlapVisits -= o.OverlapVisits
	s.DirectLoads -= o.DirectLoads
	s.PrefetchVisits -= o.PrefetchVisits
	s.PrefetchPredicted -= o.PrefetchPredicted
	s.PrefetchQueued -= o.PrefetchQueued
	s.PrefetchLate -= o.PrefetchLate
	s.PrefetchLoaded -= o.PrefetchLoaded
	s.PrefetchUsed -= o.PrefetchUsed
	s.PrefetchWasted -= o.PrefetchWasted
	s.PrefetchFailed -= o.PrefetchFailed
	s.PrefetchMisses -= o.PrefetchMisses
	s.PrefetchWait -= o.PrefetchWait
	return s
}

type expertCache struct {
	cfg     expertCacheConfig
	store   *expertStore
	experts int
	topK    int
	layers  []*expertSlots
	scope   *mlx.Scope
	model   *Model

	pf *prefetcher // router look-ahead (expert_prefetch.go)
	// whileReading (set by a visit) runs once, right after the visit's first
	// on-demand reads are submitted, or after the visit when it reads nothing.
	whileReading func()
	events       *expertEvents // live feed for the studio (expert_events.go)
	verify       verifyState   // speculative verify bookkeeping (expert_draft_rows.go)

	clock    uint64
	forwards uint64

	// fwdStats and fwdLayerStats accumulate counters on the forward goroutine
	// without locking and are flushed into stats/layerStats under statsMu once
	// per forward (endForward / flushStats).
	fwdStats      ExpertCacheStats
	fwdLayerStats []layerCounters

	statsMu sync.Mutex
	stats   ExpertCacheStats
	// logged is the snapshot of the last LogRequestStats.
	logged ExpertCacheStats
	// layerStats are the per-layer counters (statsMu), loggedLayers their
	// snapshot at the last LogRequestStats.
	layerStats   []layerCounters
	loggedLayers []layerCounters
	slotsNow     []int // slots per layer (statsMu)

	// baseSlots is the load-time slot plan, slotBudget its bank bytes: the
	// uniform split's bytes, which no plan or rebalance exceeds.
	baseSlots  []int
	slotBudget int64
	// boundary is set between requests; the next beginForward rebalances.
	boundary atomic.Bool
	rebal    rebalanceState

	// hook (tests) sees every visit after its routing read.
	hook func(expertVisit)

	// checkInPlace (tests) counts slice-update slot writes that moved a
	// bank's buffer.
	checkInPlace bool
	bankCopies   int

	buffers map[int64]*sync.Pool

	// loadSpent is the time the running visit spent in load (reads and
	// installs), taken out of its host time.
	loadSpent time.Duration
	closeOnce sync.Once
}

func newExpertCache(cfg expertCacheConfig, store *expertStore, experts, topK int) *expertCache {
	c := &expertCache{
		cfg: cfg, store: store, experts: experts, topK: topK,
		scope: mlx.NewScope(), buffers: map[int64]*sync.Pool{},
	}
	c.stats.Mode = cfg.Mode.String()
	c.layerStats = make([]layerCounters, len(store.layers))
	c.fwdLayerStats = make([]layerCounters, len(store.layers))
	trackReuse := cfg.LayerStatsPath != "" || cfg.Rebalance.On
	for l := range c.layerStats {
		c.layerStats[l].Reuse = make([]uint64, experts)
		if trackReuse {
			c.fwdLayerStats[l].Reuse = make([]uint64, experts)
		}
	}
	c.pf = newPrefetcher(c, cfg.Prefetch, len(store.layers))
	c.stats.Prefetch = cfg.Prefetch.String()
	c.events = newExpertEvents(c)
	// Every slot fill allocates host-to-GPU buffers; without a cap the
	// allocator keeps the freed ones (OLLAMA_QWEN4_MLX_CACHE_MB).
	previous := mlx.SetCacheLimit(cfg.MLXCacheMB << 20)
	slog.Info("Qwen expert cache capped the MLX buffer cache", "mb", cfg.MLXCacheMB, "previous_mb", previous>>20)
	return c
}

// attach allocates the slot banks of every main layer, fills them with the
// first experts and points the layers' routed banks at them.
func (c *expertCache) attach(m *Model) error {
	n := len(c.store.layers)
	if n != len(m.Layers) {
		return fmt.Errorf("Qwen expert store has %d layers, the model %d", n, len(m.Layers))
	}
	perExpert := c.perExpertBytes()
	slots, budget, err := c.planSlots(c.cfg.SlotPlan)
	if err != nil {
		return err
	}
	c.baseSlots, c.slotBudget = slices.Clone(slots), budget
	var hosts [expertParts][]byte
	var total int64
	all := 0
	for l := range n {
		moe := m.Layers[l].MoE
		if moe == nil {
			return fmt.Errorf("Qwen layer %d has no MoE block", l)
		}
		if moe.GateUp != nil || moe.Down != nil {
			return fmt.Errorf("Qwen layer %d loaded its routed banks although the expert cache serves them", l)
		}
		order := make([]int, slots[l])
		for i := range order {
			order[i] = i
		}
		src := c.store.layers[l]
		var parts [expertParts][]byte
		for i, p := range src.parts {
			size := int(p.stride) * slots[l]
			if cap(hosts[i]) < size {
				hosts[i] = make([]byte, size)
			}
			parts[i] = hosts[i][:size]
		}
		dsts := make([][expertParts][]byte, len(order))
		for slot := range order {
			for i, p := range src.parts {
				dsts[slot][i] = parts[i][int64(slot)*p.stride : int64(slot+1)*p.stride]
			}
		}
		if err := c.store.readAll(l, order, dsts); err != nil {
			return err
		}
		arrays := make([]*mlx.Array, expertParts)
		for i, p := range src.parts {
			arrays[i] = mlx.FromBytes(parts[i], p.dtype, append([]int{slots[l]}, p.dims...)...)
		}
		s := newExpertSlots(c, l, slots[l], order)
		s.gateUp = &expertProjection{Weight: arrays[0], Scales: arrays[1], Biases: arrays[2], GroupSize: src.gateUp.groupSize, Bits: src.gateUp.bits, Mode: "affine"}
		s.down = &expertProjection{Weight: arrays[3], Scales: arrays[4], Biases: arrays[5], GroupSize: src.down.groupSize, Bits: src.down.bits, Mode: "affine"}
		moe.GateUp, moe.Down, moe.Slots = s.gateUp, s.down, s
		c.layers = append(c.layers, s)
		total += int64(slots[l]) * perExpert[l]
		all += slots[l]
		// Materialize each layer before the next reuses the host buffers.
		mlx.Eval(arrays...)
	}
	c.model = m
	if c.cfg.Prefetch.Predictor != prefetchOff && !c.cfg.DirectSlots {
		slog.Warn("Qwen expert prefetch needs direct slot writes; it is off", "setting", envDirectSlots)
		c.cfg.Prefetch.Predictor = prefetchOff
		c.pf.cfg = c.cfg.Prefetch
		c.stats.Prefetch = c.cfg.Prefetch.String()
	}
	c.stats.Slots, c.stats.Experts, c.stats.SlotBytes = all, n*c.experts, total
	c.slotsNow = slices.Clone(slots)
	var full int64
	for _, b := range perExpert {
		full += b * int64(c.experts)
	}
	slog.Info("Qwen SSD expert cache", "mode", c.cfg.Mode.String(), "slots", slots,
		"resident_mb", float64(total)/1e6, "all_experts_mb", float64(full)/1e6,
		"budget_mb", float64(c.cfg.BudgetBytes)/1e6, "auto_budget", c.cfg.AutoBudget.on, "tau", c.cfg.Tau,
		"renorm", c.cfg.Renorm, "readers", c.cfg.Readers, "read_chunk_kb", c.cfg.ReadChunkKB,
		"direct_slots", c.cfg.DirectSlots, "overlap", c.cfg.Overlap, "skip_dropped", c.cfg.SkipDropped,
		"prefetch", c.cfg.Prefetch.String(), "draft_rows", c.cfg.DraftRows.String(),
		"slot_plan", c.cfg.SlotPlan.String(), "evict", c.cfg.Evict.String(), "rebalance", c.cfg.Rebalance.String(), "slot_budget_mb", float64(budget)/1e6)
	c.rebal.reset(c)
	return nil
}

// beginForward runs before each target forward of seqs sequences of rows
// token rows. Prefetch reads a stopped forward left are settled.
func (c *expertCache) beginForward(seqs, rows int) {
	c.pf.settleAll()
	if c.boundary.Swap(false) {
		c.rebalance()
	}
	c.verify.beginForward(c.cfg.DraftRows, c.cfg.Mode, seqs, rows)
	c.forwards++
	c.events.beginForward(c.forwards, rows)
	if c.forwards%256 == 0 {
		slog.Debug("Qwen expert cache", "stats", c.Stats())
	}
}

// endForward counts the forward's tokens, flushes batched stats under statsMu
// once, and returns hidden unchanged.
func (c *expertCache) endForward(hidden *mlx.Array, tokens int) *mlx.Array {
	c.pf.residual = nil
	c.fwdStats.Tokens += uint64(tokens)
	c.fwdStats.Forwards++
	c.flushStats()
	c.events.endForward(tokens)
	return hidden
}

// flushStats merges the forward-goroutine accumulators into stats/layerStats
// under a single statsMu acquisition.
func (c *expertCache) flushStats() {
	d := c.fwdStats
	c.fwdStats = ExpertCacheStats{}
	c.statsMu.Lock()
	s := &c.stats
	s.Tokens += d.Tokens
	s.Forwards += d.Forwards
	s.Routes += d.Routes
	s.Hits += d.Hits
	s.Misses += d.Misses
	s.Loads += d.Loads
	s.TokenVisits += d.TokenVisits
	s.Dropped += d.Dropped
	s.DroppedMass += d.DroppedMass
	s.ReadWait += d.ReadWait
	s.RoutingSyncs += d.RoutingSyncs
	s.SyncWait += d.SyncWait
	s.InstallTime += d.InstallTime
	s.HostTime += d.HostTime
	s.Segmented += d.Segmented
	s.Segments += d.Segments
	s.OverlapVisits += d.OverlapVisits
	s.DirectLoads += d.DirectLoads
	s.PrefetchVisits += d.PrefetchVisits
	s.PrefetchPredicted += d.PrefetchPredicted
	s.PrefetchQueued += d.PrefetchQueued
	s.PrefetchLate += d.PrefetchLate
	s.PrefetchLoaded += d.PrefetchLoaded
	s.PrefetchUsed += d.PrefetchUsed
	s.PrefetchWasted += d.PrefetchWasted
	s.PrefetchFailed += d.PrefetchFailed
	s.PrefetchMisses += d.PrefetchMisses
	s.PrefetchWait += d.PrefetchWait
	for l := range c.fwdLayerStats {
		fl := &c.fwdLayerStats[l]
		if fl.Routes|fl.Misses|fl.Hits|fl.Loads|fl.PrefetchLoads|fl.DecodeVisits|fl.Needs|fl.Cold == 0 {
			continue
		}
		lc := &c.layerStats[l]
		lc.Routes += fl.Routes
		lc.Hits += fl.Hits
		lc.Misses += fl.Misses
		lc.Loads += fl.Loads
		lc.PrefetchLoads += fl.PrefetchLoads
		lc.DecodeVisits += fl.DecodeVisits
		lc.Needs += fl.Needs
		lc.Cold += fl.Cold
		for i, v := range fl.Reuse {
			if v != 0 {
				lc.Reuse[i] += v
				fl.Reuse[i] = 0
			}
		}
		fl.Routes, fl.Hits, fl.Misses, fl.Loads, fl.PrefetchLoads, fl.DecodeVisits, fl.Needs, fl.Cold = 0, 0, 0, 0, 0, 0, 0, 0
	}
	c.statsMu.Unlock()
}

// Stats returns a copy of the counters.
func (c *expertCache) Stats() ExpertCacheStats {
	c.statsMu.Lock()
	s := c.stats
	c.statsMu.Unlock()
	s.BytesRead, s.Reads = c.store.bytesRead.Load(), c.store.reads.Load()
	return s
}

// logRequest logs the counters gained since the last call.
func (c *expertCache) logRequest() {
	s := c.Stats()
	d := s.sub(c.logged)
	c.logged = s
	if d.Tokens == 0 && d.Routes == 0 {
		return
	}
	top, _ := c.requestLayerStats(d)
	slog.Info("Qwen expert cache request", "stats", d, "layer_misses", top)
	if d.Tokens > 0 {
		per := func(ns int64) float64 { return float64(ns) / 1e6 / float64(d.Tokens) }
		slog.Info("Qwen forward wall", "forward_wall_ms_per_token", per(forwardWall.Swap(0)),
			"ple_ids_sync_ms_per_token", per(pleIDTime.Swap(0)), "ple_rows_ms_per_token", per(pleLookupTime.Swap(0)),
			"install_ms_per_token", per(d.InstallTime.Nanoseconds()), "read_wait_ms_per_token", per(d.ReadWait.Nanoseconds()),
			"sync_wait_ms_per_token", per(d.SyncWait.Nanoseconds()), "host_ms_per_token", per(d.HostTime.Nanoseconds()),
			"prefetch_wait_ms_per_token", per(d.PrefetchWait.Nanoseconds()), "forwards", d.Forwards)
	}
	if splitProfiling {
		slog.Info("Qwen split profile (ms/token)", "stages", takeSplitProfile().logValue(d.Tokens))
	}
	c.markBoundary()
}

// markBoundary marks a request boundary: the next forward may rebalance the
// slots (OLLAMA_QWEN4_SLOT_REBALANCE) before it starts.
func (c *expertCache) markBoundary() {
	if c.cfg.Rebalance.On {
		c.boundary.Store(true)
	}
}

func (c *expertCache) syncDone(start time.Time) time.Time {
	now := time.Now()
	c.fwdStats.RoutingSyncs++
	c.fwdStats.SyncWait += now.Sub(start)
	c.loadSpent = 0
	return now
}

func (c *expertCache) hostDone(start time.Time) {
	d := time.Since(start) - c.loadSpent
	c.loadSpent = 0
	c.fwdStats.HostTime += max(d, 0)
}

func (c *expertCache) addInstall(d time.Duration) {
	c.fwdStats.InstallTime += d
}

func (c *expertCache) addReadWait(d time.Duration) {
	c.fwdStats.ReadWait += d
	c.events.addWait(d)
}

func (c *expertCache) countRoutes(routes, misses int) {
	c.fwdStats.Routes += uint64(routes)
	c.fwdStats.Misses += uint64(misses)
	c.fwdStats.Hits += uint64(routes - misses)
}

func (c *expertCache) countDropped(routes int, mass float64) {
	c.fwdStats.Dropped += uint64(routes)
	c.fwdStats.DroppedMass += mass
}

func (c *expertCache) countVisit(rows int) {
	c.fwdStats.TokenVisits += uint64(rows)
}

func (c *expertCache) countLoads(layer, n int) {
	c.fwdStats.Loads += uint64(n)
	c.fwdLayerStats[layer].Loads += uint64(n)
	c.events.addLoads(n)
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

// fetchExperts reads missing experts of a layer into staging buffers (the
// slice-update path, OLLAMA_QWEN4_DIRECT_SLOTS=off).
func (c *expertCache) fetchExperts(layer int, missing []int) (bufs [][]byte, parts [][expertParts][]byte, err error) {
	size := c.store.layers[layer].bytes()
	bufs = make([][]byte, len(missing))
	parts = make([][expertParts][]byte, len(missing))
	for i := range missing {
		bufs[i] = c.buffer(size)
		parts[i] = c.store.split(layer, bufs[i])
	}
	if err := c.readAll(layer, missing, parts); err != nil {
		for _, b := range bufs {
			c.release(b)
		}
		return nil, nil, err
	}
	return bufs, parts, nil
}

// readAll reads experts of a layer in parallel and waits for them; the
// running visit's prefetch reads are queued right behind them.
func (c *expertCache) readAll(layer int, experts []int, dsts [][expertParts][]byte) error {
	var wg sync.WaitGroup
	errs := make([]error, len(experts))
	for i, e := range experts {
		wg.Add(1)
		c.store.submit(layer, e, dsts[i], func(err error) {
			errs[i] = err
			wg.Done()
		})
	}
	// The visit's work that does not depend on these bytes (next-layer
	// prediction, counters) runs while the SSD reads.
	if f := c.whileReading; f != nil {
		c.whileReading = nil
		f()
	}
	c.pf.flush()
	wg.Wait()
	return errors.Join(errs...)
}

// Close waits for queued reads, closes the blob files and frees the markers.
func (c *expertCache) Close() {
	c.closeOnce.Do(func() {
		c.pf.settleAll()
		c.store.Close()
		c.scope.Close()
	})
}
