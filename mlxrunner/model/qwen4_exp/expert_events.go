package qwen4_exp

import (
	"cmp"
	"log/slog"
	"math/bits"
	"os"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/ollama/ollama/api"
)

// The expert event feed (OLLAMA_QWEN4_EXPERT_EVENTS, on by default) keeps
// what the SSD expert cache did at every MoE visit of the last
// expertEventsForwards decode forwards, for the qwenara studio's Experts
// panel: GET /v1/inkling/experts on the runner, /api/inkling/experts on the
// server, in Inkling's schema (EXPERT-EVENTS.md) with 40 layers, 256
// experts, top-8 and one pass.
//
// Qwen 4's prefetcher installs a layer's look-ahead reads when the visit
// starts (prefetcher.settle), before the visit looks at its slots; the
// experts it installed are reported as prefetched, not as resident hits.
//
// Nobody watching, nothing recorded: decode visits are recorded only while a
// reader asked for the feed within the last expertEventsIdle; otherwise a
// forward only adds to the totals. Recording uses only what the visit reads
// back anyway (every Qwen 4 visit syncs its routing), so outputs do not
// change (TestExpertEventsBitIdentical).
const (
	envExpertEvents      = "OLLAMA_QWEN4_EXPERT_EVENTS"
	expertEventsForwards = 1024
	// eventDecodeTokens is the largest token rows per sequence of a forward
	// recorded as decode (single steps and MTP verify steps).
	eventDecodeTokens = 8
	eventMaxExperts   = 256
)

var expertEventsIdle = 10 * time.Second

func expertEventsEnabled() (on, always bool) {
	return parseExpertEvents(os.Getenv(envExpertEvents))
}

// parseExpertEvents reads OLLAMA_QWEN4_EXPERT_EVENTS: off (0, false, off,
// no), always (records without readers), anything else on.
func parseExpertEvents(v string) (on, always bool) {
	switch strings.ToLower(strings.TrimSpace(v)) {
	case "0", "false", "off", "no":
		return false, false
	case "always":
		return true, true
	}
	return true, false
}

// expertMask is a set of expert ids below eventMaxExperts.
type expertMask [eventMaxExperts / 64]uint64

func (m *expertMask) set(e int) { m[e>>6] |= 1 << (uint(e) & 63) }

func (m expertMask) and(o expertMask) expertMask {
	for i := range m {
		m[i] &= o[i]
	}
	return m
}

func (m expertMask) or(o expertMask) expertMask {
	for i := range m {
		m[i] |= o[i]
	}
	return m
}

func (m expertMask) andNot(o expertMask) expertMask {
	for i := range m {
		m[i] &^= o[i]
	}
	return m
}

func (m expertMask) count() int {
	n := 0
	for _, w := range m {
		n += bits.OnesCount64(w)
	}
	return n
}

func (m expertMask) ids() []int {
	out := make([]int, 0, m.count())
	for i, w := range m {
		for w != 0 {
			b := bits.TrailingZeros64(w)
			out = append(out, i*64+b)
			w &^= 1 << uint(b)
		}
	}
	return out
}

func maskOf[T int | int32](ids []T) expertMask {
	var m expertMask
	for _, e := range ids {
		m.set(int(e))
	}
	return m
}

// expertEvent is one decode MoE visit.
type expertEvent struct {
	forward    uint64
	layer      int
	rows       int
	ids        []int32   // row 0's top-k, heaviest first
	w          []float32 // row 0's normalized weights (sum 1)
	chosen     expertMask
	resident   expertMask // residency when the visit looked at its slots, minus prefetched
	prefetched expertMask // installed by the prefetcher for this visit and chosen
	predicted  expertMask // experts the prefetcher queued for this visit
	used       expertMask // experts the visit ran
	waited     expertMask // read on demand by the visit
	routes     int
	misses     int
	dropped    int
	loads      int
	readWait   time.Duration
}

type eventForward struct {
	forward uint64
	tokens  int
	visits  []expertEvent
}

type eventTotals struct {
	forwards, tokens               uint64
	routes, misses, dropped, loads uint64
	readWait                       time.Duration
}

func (t eventTotals) api() api.InklingExpertTotals {
	return api.InklingExpertTotals{
		Forwards: t.forwards, Tokens: t.tokens, Routes: t.routes, Hits: t.routes - t.misses, Misses: t.misses,
		Dropped: t.dropped, Loads: t.loads, ReadWaitUS: t.readWait.Microseconds(),
	}
}

type expertEvents struct {
	c *expertCache

	// Model goroutine only.
	idle    time.Duration // 0 means always record (OLLAMA_QWEN4_EXPERT_EVENTS=always)
	decode  bool
	record  bool
	cur     eventForward
	open    *expertEvent
	pending eventTotals

	watchedAt atomic.Int64

	mu       sync.Mutex
	ring     []eventForward
	head     int
	held     int
	evicted  uint64
	latest   uint64
	totals   [2]eventTotals // decode, prefill
	resident []expertMask
	stats    ExpertCacheStats
	statsAt  uint64
}

func newExpertEvents(c *expertCache) *expertEvents {
	on, always := expertEventsEnabled()
	if !on {
		return nil
	}
	if c.experts > eventMaxExperts {
		slog.Warn("Qwen expert events off: too many experts", "experts", c.experts, "max", eventMaxExperts)
		return nil
	}
	idle := expertEventsIdle
	if always {
		idle = 0
	}
	return &expertEvents{c: c, idle: idle, ring: make([]eventForward, expertEventsForwards)}
}

func (ev *expertEvents) beginForward(forward uint64, rowsPerSeq int) {
	if ev == nil {
		return
	}
	ev.decode = rowsPerSeq <= eventDecodeTokens
	ev.record = ev.decode && ev.watched()
	ev.cur = eventForward{forward: forward}
	ev.open, ev.pending = nil, eventTotals{}
}

func (ev *expertEvents) watched() bool {
	if ev.idle <= 0 {
		return true
	}
	return time.Since(time.Unix(0, ev.watchedAt.Load())) < ev.idle
}

// visit records a visit after its routing read and keep decisions: ids and
// w the top-k of every row, keep the routes that run, need the experts the
// visit uses, installed the experts the prefetcher made resident at its
// start and queued those it had predicted for it.
func (ev *expertEvents) visit(s *expertSlots, rows int, ids []int32, w []float32, keep, resident []bool,
	need []int32, misses, dropped int, installed, queued []int) {
	if ev == nil {
		return
	}
	ev.pending.routes += uint64(len(ids))
	ev.pending.misses += uint64(misses)
	ev.pending.dropped += uint64(dropped)
	ev.open = nil
	if !ev.record {
		return
	}
	k := len(ids) / max(rows, 1)
	e := expertEvent{
		forward: ev.cur.forward, layer: s.layer, rows: rows,
		ids: slices.Clone(ids[:k]), w: make([]float32, k),
		chosen: maskOf(ids), used: maskOf(need), routes: len(ids), misses: misses, dropped: dropped,
		predicted: maskOf(queued),
	}
	var sum float64
	for j := range k {
		sum += float64(w[j])
	}
	for j := range k {
		e.w[j] = float32(float64(w[j]) / max(sum, 1e-30))
	}
	order := make([]int, k)
	for j := range order {
		order[j] = j
	}
	slices.SortStableFunc(order, func(a, b int) int { return cmp.Compare(e.w[b], e.w[a]) })
	ids0, w0 := slices.Clone(e.ids), slices.Clone(e.w)
	for j, o := range order {
		e.ids[j], e.w[j] = ids0[o], w0[o]
	}
	var res expertMask
	for x, slot := range s.expertSlot {
		if slot >= 0 {
			res.set(x)
		}
	}
	inst := maskOf(installed)
	e.prefetched = inst.and(e.used)
	e.resident = res.andNot(inst)
	for p, id := range ids {
		if keep[p] && !resident[p] {
			e.waited.set(int(id))
		}
	}
	e.loads = e.waited.count()
	ev.cur.visits = append(ev.cur.visits, e)
	ev.open = &ev.cur.visits[len(ev.cur.visits)-1]
}

// addWait adds read wait to the running visit and the forward's totals.
func (ev *expertEvents) addWait(d time.Duration) {
	if ev == nil {
		return
	}
	ev.pending.readWait += d
	if ev.open != nil {
		ev.open.readWait += d
	}
}

// addLoads counts experts written into slots by on-demand reads.
func (ev *expertEvents) addLoads(n int) {
	if ev != nil {
		ev.pending.loads += uint64(n)
	}
}

func (ev *expertEvents) closeVisit() {
	if ev != nil {
		ev.open = nil
	}
}

func (ev *expertEvents) endForward(tokens int) {
	if ev == nil {
		return
	}
	c := ev.c
	ev.open = nil
	ev.cur.tokens = tokens
	var resident []expertMask
	var stats ExpertCacheStats
	watched := ev.record || ev.watched()
	if watched {
		resident = make([]expertMask, len(c.layers))
		for l, s := range c.layers {
			for x, slot := range s.expertSlot {
				if slot >= 0 {
					resident[l].set(x)
				}
			}
		}
		if c.store != nil {
			stats = c.Stats()
		}
	}
	kind := 1
	if ev.decode {
		kind = 0
	}
	ev.mu.Lock()
	defer ev.mu.Unlock()
	t := &ev.totals[kind]
	t.forwards++
	t.tokens += uint64(tokens)
	t.routes += ev.pending.routes
	t.misses += ev.pending.misses
	t.dropped += ev.pending.dropped
	t.loads += ev.pending.loads
	t.readWait += ev.pending.readWait
	if ev.record {
		if ev.held == len(ev.ring) {
			ev.evicted = ev.ring[ev.head].forward
		}
		ev.ring[ev.head] = ev.cur
		ev.head = (ev.head + 1) % len(ev.ring)
		ev.held = min(ev.held+1, len(ev.ring))
	}
	ev.latest = ev.cur.forward
	if watched {
		ev.resident = resident
		ev.stats, ev.statsAt = stats, ev.cur.forward
	}
	ev.cur = eventForward{}
}

const (
	defaultEventsLimit = 64
	maxEventsLimit     = expertEventsForwards
)

func (ev *expertEvents) snapshot(since uint64, limit int, withResident bool) api.InklingExpertsResponse {
	ev.watchedAt.Store(time.Now().UnixNano())
	c := ev.c
	if limit <= 0 {
		limit = defaultEventsLimit
	}
	limit = min(limit, maxEventsLimit)
	resp := api.InklingExpertsResponse{
		Available: true, Layers: len(c.layers), Experts: c.experts, TopK: c.topK, Passes: 1,
		Mode: c.cfg.Mode.String(), Prefetch: c.cfg.Prefetch.String(), Capacity: len(ev.ring), Since: since,
		Records: []api.InklingExpertRecord{},
	}
	if c.cfg.Mode == expertModeThreshold {
		resp.Threshold = "weight:" + strconv.FormatFloat(c.cfg.Tau, 'g', -1, 64)
	}
	for l, s := range c.layers {
		resp.Plan = append(resp.Plan, api.InklingExpertVisit{Layer: l, Pass: 0})
		resp.Slots = append(resp.Slots, s.slots)
	}
	slotBytes := c.Stats().SlotBytes
	resp.SlotBytes = slotBytes
	resp.SlotMB = float64(slotBytes) / 1e6

	ev.mu.Lock()
	var forwards []eventForward
	for i := range ev.held {
		f := ev.ring[(ev.head-ev.held+i+len(ev.ring))%len(ev.ring)]
		if i == 0 {
			resp.Oldest = f.forward
		}
		if f.forward > since {
			forwards = append(forwards, f)
		}
	}
	resp.Forward = ev.latest
	resp.Decode, resp.Prefill = ev.totals[0].api(), ev.totals[1].api()
	resident := ev.resident
	stats, statsAt := ev.stats, ev.statsAt
	evicted := ev.evicted
	ev.mu.Unlock()

	resp.PrefillTokens = resp.Prefill.Tokens
	resp.Truncated = len(forwards) > limit || evicted > since
	if len(forwards) > limit {
		forwards = forwards[len(forwards)-limit:]
	}
	for _, f := range forwards {
		for i := range f.visits {
			resp.Records = append(resp.Records, f.visits[i].api(f.tokens, withResident))
		}
	}
	for _, m := range resident {
		resp.Resident = append(resp.Resident, m.ids())
		resp.ResidentCount = append(resp.ResidentCount, m.count())
	}
	if statsAt != 0 || stats.Forwards != 0 {
		resp.Stats = statsAPI(stats, statsAt)
	}
	return resp
}

func (e *expertEvent) api(tokens int, withResident bool) api.InklingExpertRecord {
	ids := make([]int, len(e.ids))
	for i, x := range e.ids {
		ids[i] = int(x)
	}
	r := api.InklingExpertRecord{
		Forward: e.forward, Tokens: tokens, Visit: e.layer, Layer: e.layer, Pass: 0, Rows: e.rows,
		IDs: ids, W: e.w,
		ChosenIDs:     e.chosen.ids(),
		HitIDs:        e.chosen.and(e.resident).ids(),
		LoadedIDs:     e.prefetched.or(e.waited).ids(),
		PrefetchedIDs: e.prefetched.ids(),
		WaitedIDs:     e.waited.ids(),
		SkippedIDs:    e.chosen.andNot(e.used).ids(),
		PredictedIDs:  e.predicted.ids(),
		WastedIDs:     e.predicted.andNot(e.used).ids(),
		Routes:        e.routes, Hits: e.routes - e.misses, Misses: e.misses, Dropped: e.dropped, Loads: e.loads,
		ReadWaitUS: e.readWait.Microseconds(),
	}
	if withResident {
		r.ResidentIDs = e.resident.ids()
	}
	return r
}

func statsAPI(s ExpertCacheStats, at uint64) *api.InklingExpertStats {
	return &api.InklingExpertStats{
		AtForward: at, Mode: s.Mode, Tokens: s.Tokens, Forwards: s.Forwards,
		Routes: s.Routes, Hits: s.Hits, Misses: s.Misses, HitRate: s.HitRate(),
		Loads: s.Loads, Dropped: s.Dropped, DroppedMass: s.DroppedMass, TokenVisits: s.TokenVisits,
		Reads: s.Reads, BytesRead: s.BytesRead, ReadWaitUS: s.ReadWait.Microseconds(),
		Slots: s.Slots, SlotBytes: s.SlotBytes,
		PrefetchReads: s.PrefetchQueued, PrefetchServed: s.PrefetchUsed,
		PrefetchWasted: s.PrefetchWasted, PrefetchCancelled: s.PrefetchLate,
	}
}

// ExpertEvents returns the expert event feed after forward since; false when
// the model has no SSD expert cache or the feed is off.
func (m *Model) ExpertEvents(since uint64, limit int, withResident bool) (api.InklingExpertsResponse, bool) {
	if m.experts == nil || m.experts.events == nil {
		return api.InklingExpertsResponse{}, false
	}
	return m.experts.events.snapshot(since, limit, withResident), true
}
