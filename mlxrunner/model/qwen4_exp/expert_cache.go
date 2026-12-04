package qwen4_exp

import (
	"fmt"
	"log/slog"
	"sync"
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
	return s
}

type expertCache struct {
	cfg     expertCacheConfig
	store   *expertStore
	experts int
	topK    int
	layers  []*expertSlots
	scope   *mlx.Scope

	clock    uint64
	forwards uint64

	statsMu sync.Mutex
	stats   ExpertCacheStats
	// logged is the snapshot of the last LogRequestStats.
	logged ExpertCacheStats

	// hook sees every visit after its routing read (tests; the stage B
	// router look-ahead and draft-row policy hang off the same point).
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
	perExpert := make([]int64, n)
	weights := make([]float64, n)
	for l := range n {
		perExpert[l] = c.store.layers[l].bytes()
		weights[l] = 1
	}
	slots, err := allocateSlots(perExpert, weights, c.cfg.BudgetBytes, c.experts, c.topK)
	if err != nil {
		return err
	}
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
	c.stats.Slots, c.stats.Experts, c.stats.SlotBytes = all, n*c.experts, total
	var full int64
	for _, b := range perExpert {
		full += b * int64(c.experts)
	}
	slog.Info("Qwen SSD expert cache", "mode", c.cfg.Mode.String(), "slots", slots,
		"resident_mb", float64(total)/1e6, "all_experts_mb", float64(full)/1e6,
		"budget_mb", float64(c.cfg.BudgetBytes)/1e6, "auto_budget", c.cfg.AutoBudget.on, "tau", c.cfg.Tau,
		"renorm", c.cfg.Renorm, "readers", c.cfg.Readers, "read_chunk_kb", c.cfg.ReadChunkKB,
		"direct_slots", c.cfg.DirectSlots, "overlap", c.cfg.Overlap, "skip_dropped", c.cfg.SkipDropped)
	return nil
}

// beginForward runs before each target forward of tokens rows per sequence.
// Stage B prefetch starts its look-ahead here.
func (c *expertCache) beginForward(tokens int) {
	c.forwards++
	if c.forwards%256 == 0 {
		slog.Debug("Qwen expert cache", "stats", c.Stats())
	}
}

// endForward counts the forward's tokens and returns hidden unchanged.
func (c *expertCache) endForward(hidden *mlx.Array, tokens int) *mlx.Array {
	c.statsMu.Lock()
	c.stats.Tokens += uint64(tokens)
	c.stats.Forwards++
	c.statsMu.Unlock()
	return hidden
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
	slog.Info("Qwen expert cache request", "stats", d)
}

func (c *expertCache) syncDone(start time.Time) time.Time {
	now := time.Now()
	c.statsMu.Lock()
	c.stats.RoutingSyncs++
	c.stats.SyncWait += now.Sub(start)
	c.statsMu.Unlock()
	c.loadSpent = 0
	return now
}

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

func (c *expertCache) countLoads(n int) {
	c.statsMu.Lock()
	c.stats.Loads += uint64(n)
	c.statsMu.Unlock()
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
	if err := c.store.readAll(layer, missing, parts); err != nil {
		for _, b := range bufs {
			c.release(b)
		}
		return nil, nil, err
	}
	return bufs, parts, nil
}

// Close waits for queued reads, closes the blob files and frees the markers.
func (c *expertCache) Close() {
	c.closeOnce.Do(func() {
		c.store.Close()
		c.scope.Close()
	})
}
