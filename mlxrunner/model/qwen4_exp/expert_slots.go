package qwen4_exp

import (
	"cmp"
	"fmt"
	"slices"
	"time"

	"github.com/ollama/ollama/mlx"
)

// expertSlots is one layer's slot bank: its gate|up and down banks hold
// `slots` experts, and expertSlot sends an expert id to its slot.
type expertSlots struct {
	cache        *expertCache
	layer, slots int
	gateUp, down *expertProjection

	slotExpert []int // expert in each slot, -1 if empty
	expertSlot []int // slot of each expert, -1 if not resident
	lastUse    []uint64
	resident   int
	recency    recency   // LRU order of needed experts (expert_layer_stats.go)
	uses       useCounts // decayed use counts (OLLAMA_QWEN4_EVICT=lfu)
	// afterSync (set by sparseMoE.Forward for one visit) queues GPU work
	// that does not depend on the routing right after the routing read, so
	// it runs while the visit's host work and SSD reads proceed.
	afterSync func()

	// marker is the last expert output built from the bank. Slot writes
	// wait for it and then synchronize the stream: no queued or running
	// kernel may read a slot while it is written (direct writes), and a
	// slice update inside the window where MLX still holds the bank copies
	// the whole bank.
	marker *mlx.Array

	// cachedViews memoizes the direct-slot HostView slices (invalidated on
	// resize), avoiding 6 CGO HostView() calls per visit/prefetch.
	cachedViews    [expertParts][]byte
	hasCachedViews bool

	// loraBanks holds paired BF16 routed-expert LoRA slot banks kept in lockstep
	// with slotExpert; activeLoRA is set for the duration of one forward visit.
	loraBanks  []*expertLoRA
	activeLoRA []activeExpertLoRA
}

func newExpertSlots(c *expertCache, layer, slots int, order []int) *expertSlots {
	s := &expertSlots{
		cache: c, layer: layer, slots: slots,
		slotExpert: make([]int, slots), expertSlot: make([]int, c.experts), lastUse: make([]uint64, slots),
		recency: recency{last: make([]uint64, c.experts)}, uses: newUseCounts(c.experts),
	}
	for i := range s.expertSlot {
		s.expertSlot[i] = -1
	}
	for slot := range s.slotExpert {
		s.slotExpert[slot] = -1
	}
	for slot, e := range order {
		s.slotExpert[slot], s.expertSlot[e] = e, slot
	}
	s.resident = len(order)
	return s
}

func (s *expertSlots) arrays() [expertParts]*mlx.Array {
	return [expertParts]*mlx.Array{s.gateUp.Weight, s.gateUp.Scales, s.gateUp.Biases, s.down.Weight, s.down.Scales, s.down.Biases}
}

func (s *expertSlots) idle() bool {
	return s.marker == nil || s.marker.Available()
}

func (s *expertSlots) setMarker(out *mlx.Array) {
	marker := out.Clone()
	s.cache.scope.Attach(marker)
	if s.marker != nil {
		s.cache.scope.Discard(s.marker)
	}
	s.marker = marker
}

// waitIdle waits until no queued or running kernel reads the bank.
func (s *expertSlots) waitIdle() {
	if s.idle() {
		return
	}
	mlx.Eval(s.marker)
	mlx.DefaultStream().Synchronize()
}

// grouped reports whether the resident model would run this visit's
// gathers on gather_qmm_rhs: the sorted gather (rows >= 64) with at least
// 16 routes and four routes per bank matrix of the full bank (MLX's
// B / E >= 4, integer division). The slot path must make the same kernel
// choice or exact would not match resident.
func (c *expertCache) grouped(rows int) bool {
	return rows >= 64 && rows*c.topK >= 16 && rows*c.topK/c.experts >= 4
}

// expertVisit is one routed layer visit after its routing read: the true
// top-k ids and normalized weights per route (rows*topK), which routes run
// (keep) and the experts they need. Tests and the stage B look-ahead read it.
type expertVisit struct {
	layer, rows int
	ids         []int32
	weights     []float32
	resident    []bool
	keep        []bool
	need        []int32
}

// forward runs one visit's routed experts through the slot bank: the routing
// is read back, the experts the visit keeps are made resident (or run in
// segments when they do not fit) and the down projections [rows, topK, H]
// are returned in routing order with the scores to weight them by (scores
// with dropped routes zeroed in threshold mode).
func (s *expertSlots) forward(m *sparseMoE, xFlat, indices, scores *mlx.Array, activeExp []activeExpertLoRA, cfg *Config) (*mlx.Array, *mlx.Array) {
	s.activeLoRA = activeExp
	defer func() { s.activeLoRA = nil }()
	c := s.cache
	rows, k := indices.Dim(0), indices.Dim(1)
	c.countVisit(rows)
	grouped := c.grouped(rows)

	idArray, weightArray := indices.AsType(mlx.DTypeInt32), scores.AsType(mlx.DTypeFloat32)
	look := c.pf.scores(s, xFlat, rows)
	syncStart := time.Now()
	evals := []*mlx.Array{idArray, weightArray}
	if look != nil {
		evals = append(evals, look)
	}
	mlx.Eval(evals...)
	defer c.hostDone(c.syncDone(syncStart))
	if s.afterSync != nil {
		s.afterSync()
	}
	ids, w := idArray.Ints(), weightArray.Floats()
	// Prefetch reads into this bank become resident (or are cancelled)
	// before the visit looks at its slots; the next layer's reads are
	// queued behind this visit's own.
	predicted := c.pf.settle(s, ids)
	defer c.pf.flush()

	keep := make([]bool, len(ids))
	resident := make([]bool, len(ids))
	norm := make([]float64, k)
	misses, dropped := 0, 0
	var droppedMass float64
	threshold := c.cfg.Mode == expertModeThreshold
	// Protect the first N and last M boundary layers (e.g. "2" -> L0, L1, L38,
	// L39; "1:0" -> L0 only) on row 0 (real committed tokens) when the model has
	// interior layers left (N+M < L), while still letting speculative draft rows
	// 1..k use DRAFT_TAU so verify forwards don't thrash SSD on throwaway drafts.
	boundaryExact := false
	if firstB, lastB := c.cfg.ExactBoundaryLayers, c.cfg.ExactBoundaryTail; (firstB > 0 || lastB > 0) && firstB+lastB < len(c.layers) {
		if s.layer < firstB || s.layer >= len(c.layers)-lastB {
			boundaryExact = true
		}
	}
	tau := c.cfg.Tau
	// A verify forward's draft rows reuse what earlier rows read
	// (expert_draft_rows.go).
	verify := threshold && c.verify.on && len(c.verify.extra) == rows
	var loaded, used map[int32]bool
	var base []bool
	if verify {
		c.verify.visits++
		loaded, used = map[int32]bool{}, map[int32]bool{}
		base = make([]bool, k)
	}
	for row := range rows {
		rowTau := tau
		if boundaryExact && (!verify || row == 0) {
			rowTau = 0
		}
		var sum float64
		for j := range k {
			sum += float64(w[row*k+j])
		}
		for j := range k {
			p := row*k + j
			resident[p] = s.expertSlot[ids[p]] >= 0
			// The weight rule on the token's normalized top-k weights: a
			// missing expert is read when its weight is >= rowTau (0 reads
			// every one; >= 1 reads none). Exact keeps every route.
			norm[j] = float64(w[p]) / max(sum, 1e-30)
			keep[p] = !threshold || resident[p] || rowTau <= 0 || (rowTau < 1 && norm[j] >= rowTau)
		}
		if verify && row > 0 {
			r := keep[row*k : (row+1)*k]
			copy(base, r)
			c.verify.extra[row] += draftKeep(c.verify.rowPolicy(c.cfg.DraftRows, row), ids[row*k:(row+1)*k], norm, resident[row*k:(row+1)*k], base, loaded, used, r)
		}
		for j := range k {
			p := row*k + j
			if verify && keep[p] {
				used[ids[p]] = true
				if !resident[p] {
					loaded[ids[p]] = true
				}
			}
			if !resident[p] {
				misses++
			}
			if !keep[p] {
				dropped++
				droppedMass += norm[j]
			}
		}
	}
	c.countRoutes(len(ids), misses)
	c.countDropped(dropped, droppedMass)
	if predicted {
		c.fwdStats.PrefetchMisses += uint64(misses)
	}
	c.clock++

	var need []int32
	for p, id := range ids {
		if keep[p] {
			need = append(need, id)
		}
	}
	slices.Sort(need)
	need = slices.Compact(need)
	c.events.visit(s, rows, ids, w, keep, resident, need, misses, dropped, c.pf.installed, c.pf.queued)
	defer c.events.closeVisit()
	// Bookkeeping that does not change this visit's reads or victims runs
	// while its reads proceed (readAll). The LFU update may move after the
	// victim choice: a visit decays every count by the same factor and only
	// raises the counts of need, which are never victims, so the victim
	// order is the same.
	c.whileReading = func() {
		s.observeVisit(rows, len(ids), misses, need)
		if c.cfg.Evict.LFU {
			s.uses.visit(need, c.cfg.Evict.Decay)
		}
		if c.hook != nil {
			c.hook(expertVisit{layer: s.layer, rows: rows, ids: ids, weights: w, resident: resident, keep: keep, need: need})
		}
		c.pf.predict(s, look, rows)
		// Submit L+1 prefetches immediately so readers pick them up the instant
		// L's high-priority on-demand chunks drain (high always preempts low).
		c.pf.flush()
	}
	defer func() {
		if f := c.whileReading; f != nil {
			c.whileReading = nil
			f()
		}
	}()
	// On a cache-hit visit (no on-demand reads), fire L+1 prefetches before
	// building/queuing L's GPU MoE so SSD I/O overlaps with L's GPU compute.
	if misses == 0 {
		f := c.whileReading
		c.whileReading = nil
		f()
	}

	kept := scores
	if dropped != 0 {
		mask := make([]float32, len(ids))
		for p := range keep {
			if keep[p] {
				mask[p] = 1
			}
		}
		kept = mlx.Mul(scores, mlx.FromValues(mask, rows, k).AsType(scores.DType()))
		if c.cfg.Renorm {
			total := mlx.Sum(scores, -1, true)
			left := mlx.Maximum(mlx.Sum(kept, -1, true), mlx.MulScalar(total, 1e-3))
			kept = mlx.Mul(kept, mlx.Div(total, left))
		}
	}
	down := s.run(xFlat, ids, keep, resident, need, rows, k, misses, dropped, grouped)
	s.setMarker(down)
	return down, kept
}

// run picks how a visit's kept routes run. Every path computes each kept
// route once with the kernel the resident model uses for the visit, so exact
// mode is bit identical to resident; dropped routes come out as zeros or,
// on paths that run every route, on a stand-in expert whose score is 0.
func (s *expertSlots) run(xFlat *mlx.Array, ids []int32, keep, resident []bool, need []int32, rows, k, misses, dropped int, grouped bool) *mlx.Array {
	c := s.cache
	if !grouped && c.cfg.Overlap && misses > 0 && s.fits(need) {
		if out := s.overlapped(xFlat, ids, keep, resident, need); out != nil {
			return out
		}
	}
	if len(need) == 0 {
		// Every route was dropped.
		return mlx.Zeros(xFlat.DType(), rows, k, xFlat.Dim(1))
	}
	if dropped == 0 {
		if s.fits(need) {
			s.load(need)
			if !grouped && c.cfg.Mode == expertModeThreshold && rows <= 16 && len(ids) >= 8 {
				all := make([]int32, len(ids))
				for i := range all {
					all[i] = int32(i)
				}
				out, order := s.routeOutputs(xFlat, ids, all, false)
				return assembleRoutes([]*mlx.Array{out}, [][]int32{order}, nil, rows, k, xFlat.Dim(1))
			}
			return routeDownWithLoRA(s.gateUp, s.down, xFlat, s.slotArray(ids, rows, k, nil), grouped, s.activeLoRA)
		}
		return s.segmentedRoutes(xFlat, ids, nil, need, grouped)
	}
	if !grouped && c.cfg.SkipDropped {
		if s.fits(need) {
			s.load(need)
			return s.keptOutputs(xFlat, ids, keep)
		}
		return s.segmentedRoutes(xFlat, ids, keep, need, false)
	}
	if s.fits(need) {
		s.load(need)
		return routeDownWithLoRA(s.gateUp, s.down, xFlat, s.slotArray(ids, rows, k, keep), grouped, s.activeLoRA)
	}
	// A dropped route joins a kept expert's segment with score 0.
	routed := slices.Clone(ids)
	for p := range routed {
		if !keep[p] {
			routed[p] = need[0]
		}
	}
	return s.segmentedRoutes(xFlat, routed, nil, need, grouped)
}

// slotArray maps routed experts to their slots; routes that keep marks false
// go to slot 0 (their score is 0).
func (s *expertSlots) slotArray(ids []int32, rows, k int, keep []bool) *mlx.Array {
	slotIDs := make([]uint32, len(ids))
	for p, id := range ids {
		if keep == nil || keep[p] {
			slotIDs[p] = uint32(s.expertSlot[id])
		}
	}
	return mlx.FromValues(slotIDs, rows, k)
}

// fits reports whether the missing experts of need fit the slots that do
// not hold an expert of need.
func (s *expertSlots) fits(need []int32) bool {
	missing, free := 0, 0
	var needBits [256]bool
	useBits := s.cache.experts <= len(needBits)
	for _, e := range need {
		if useBits {
			needBits[e] = true
		}
		if s.expertSlot[e] < 0 {
			missing++
		}
	}
	for _, e := range s.slotExpert {
		if e < 0 {
			free++
		} else if useBits {
			if !needBits[e] {
				free++
			}
		} else if !slices.Contains(need, int32(e)) {
			free++
		}
	}
	return missing <= free
}

// overlapped runs a decode visit with misses in two gathers so the GPU works
// while the SSD reads (OLLAMA_QWEN4_OVERLAP): the routes on resident experts
// (and dropped routes that are not skipped, score 0, on a resident expert)
// are queued first, then the missing experts are read straight into victim
// slots, which no queued route uses, then their routes run. Each route is
// computed once by the same kernel as in routeDown, so the result is
// unchanged. nil when the visit cannot overlap (no direct slots, or no
// resident route to start with).
func (s *expertSlots) overlapped(xFlat *mlx.Array, ids []int32, keep, resident []bool, need []int32) *mlx.Array {
	views, ok := s.slotViews()
	if !ok {
		return nil
	}
	anchor := int32(-1)
	for p, id := range ids {
		if keep[p] && resident[p] {
			anchor = id
			break
		}
	}
	if anchor < 0 {
		return nil
	}
	fetching := false
	for p := range ids {
		if keep[p] && !resident[p] {
			fetching = true
			break
		}
	}
	if !fetching {
		return nil
	}
	routed := slices.Clone(ids)
	skip := s.cache.cfg.SkipDropped
	var first, second, dropped []int32
	for p := range ids {
		switch {
		case !keep[p] && skip:
			dropped = append(dropped, int32(p))
		case !keep[p]:
			routed[p] = anchor
			first = append(first, int32(p))
		case resident[p]:
			first = append(first, int32(p))
		default:
			second = append(second, int32(p))
		}
	}
	outA, orderA := s.routeOutputs(xFlat, routed, first, false)
	mlx.AsyncEval(outA)
	s.loadWith(need, views, true)
	outB, orderB := s.routeOutputs(xFlat, routed, second, false)
	c := s.cache
	c.fwdStats.OverlapVisits++
	k := len(ids) / xFlat.Dim(0)
	return assembleRoutes([]*mlx.Array{outA, outB}, [][]int32{orderA, orderB}, dropped, xFlat.Dim(0), k, xFlat.Dim(1))
}

// assembleRoutes puts route outputs computed in pieces back in routing order
// as [rows, topK, width]; dropped routes are zeros.
func assembleRoutes(outputs []*mlx.Array, orders [][]int32, dropped []int32, rows, k, width int) *mlx.Array {
	total := len(dropped)
	for _, order := range orders {
		total += len(order)
	}
	inverse := make([]uint32, total)
	n := 0
	var parts []*mlx.Array
	for i, order := range orders {
		if len(order) == 0 {
			continue
		}
		for _, p := range order {
			inverse[p] = uint32(n)
			n++
		}
		parts = append(parts, outputs[i])
	}
	if len(dropped) != 0 {
		for _, p := range dropped {
			inverse[p] = uint32(n)
		}
		parts = append(parts, mlx.Zeros(outputs[0].DType(), 1, width))
	}
	return mlx.Take(mlx.Concatenate(parts, 0), mlx.FromValues(inverse, len(inverse)), 0).Reshape(rows, k, width)
}

// keptOutputs runs only the kept routes of a visit whose experts are
// resident (ungrouped); dropped routes are zeros.
func (s *expertSlots) keptOutputs(xFlat *mlx.Array, ids []int32, keep []bool) *mlx.Array {
	var kept, dropped []int32
	for p := range ids {
		if keep[p] {
			kept = append(kept, int32(p))
		} else {
			dropped = append(dropped, int32(p))
		}
	}
	out, order := s.routeOutputs(xFlat, ids, kept, false)
	rows := xFlat.Dim(0)
	return assembleRoutes([]*mlx.Array{out}, [][]int32{order}, dropped, rows, len(ids)/rows, xFlat.Dim(1))
}

// segmentedRoutes runs a visit whose experts do not fit the slots in
// segments of experts that do, the routes keep marks (all when nil). Each
// route is computed once by the visit's kernel; dropped routes are zeros.
func (s *expertSlots) segmentedRoutes(xFlat *mlx.Array, ids []int32, keep []bool, need []int32, grouped bool) *mlx.Array {
	// Resident experts first, so the first segment needs the fewest reads.
	order := slices.Clone(need)
	slices.SortStableFunc(order, func(a, b int32) int {
		ra, rb := s.expertSlot[a] >= 0, s.expertSlot[b] >= 0
		if ra != rb {
			if ra {
				return -1
			}
			return 1
		}
		return 0
	})
	var segments [][]int32
	for len(order) > 0 {
		n := min(s.slots, len(order))
		segments = append(segments, order[:n])
		order = order[n:]
	}
	s.cache.fwdStats.Segmented++
	s.cache.fwdStats.Segments += uint64(len(segments))

	rows := xFlat.Dim(0)
	var outputs []*mlx.Array
	var orders [][]int32
	var dropped []int32
	if keep != nil {
		for p := range ids {
			if !keep[p] {
				dropped = append(dropped, int32(p))
			}
		}
	}
	for _, segment := range segments {
		segment = slices.Clone(segment)
		slices.Sort(segment)
		s.load(segment)
		var routes []int32
		for p, id := range ids {
			if keep != nil && !keep[p] {
				continue
			}
			if _, ok := slices.BinarySearch(segment, id); ok {
				routes = append(routes, int32(p))
			}
		}
		out, order := s.routeOutputs(xFlat, ids, routes, grouped)
		// The next segment's writes must find the bank idle.
		mlx.Eval(out)
		s.setMarker(out)
		outputs = append(outputs, out)
		orders = append(orders, order)
	}
	return assembleRoutes(outputs, orders, dropped, rows, len(ids)/rows, xFlat.Dim(1))
}

// routeOutputs computes the down projections [len(routes), H] of the given
// flat routes (token*topK + k), all resident. A grouped visit sorts its
// routes by slot and pads them (repeating the last route, whose output is
// dropped) to at least 16 routes and four per slot, so MLX runs
// gather_qmm_rhs as it does for the full visit; otherwise the routes run
// unsorted on the qmv kernel.
func (s *expertSlots) routeOutputs(xFlat *mlx.Array, ids, routes []int32, grouped bool) (*mlx.Array, []int32) {
	type route struct{ p, slot int32 }
	n := len(routes)
	if n == 0 {
		return nil, nil
	}
	k := len(ids) / xFlat.Dim(0)
	list := make([]route, n)
	for i, p := range routes {
		slot := s.expertSlot[ids[p]]
		if slot < 0 {
			panic(fmt.Sprintf("Qwen expert cache layer %d: route on expert %d, which is not resident", s.layer, ids[p]))
		}
		list[i] = route{p, int32(slot)}
	}
	// Sort routes by slot on CPU when grouped, multi-row verify, or threshold
	// decode/verify (rows <= 16, where GatherQMM sorted=true eliminates
	// duplicate expert DRAM reads while staying bitwise identical to qmv).
	usePresorted := !grouped && s.cache.cfg.Mode == expertModeThreshold && xFlat.Dim(0) <= 16 && n >= 8
	if grouped || usePresorted || xFlat.Dim(0) > 1 {
		slices.SortStableFunc(list, func(a, b route) int { return cmp.Compare(a.slot, b.slot) })
	}
	if grouped {
		for target := max(16, 4*s.slots); len(list) < target; {
			list = append(list, list[n-1])
		}
	}
	b := len(list)
	tokenRows := make([]uint32, b)
	slotIDs := make([]uint32, b)
	order := make([]int32, n)
	for i, r := range list {
		tokenRows[i], slotIDs[i] = uint32(int(r.p)/k), uint32(r.slot)
		if i < n {
			order[i] = r.p
		}
	}
	x := mlx.Take(xFlat, mlx.FromValues(tokenRows, b), 0)
	var down *mlx.Array
	if usePresorted {
		down = routeDownPresorted(s.gateUp, s.down, x, mlx.FromValues(slotIDs, b, 1), s.activeLoRA)
	} else {
		down = routeDownWithLoRA(s.gateUp, s.down, x, mlx.FromValues(slotIDs, b, 1), grouped, s.activeLoRA).Reshape(b, xFlat.Dim(1))
	}
	if b > n {
		down = down.Slice(mlx.Slice(0, n), mlx.Slice())
	}
	return down, order
}

// load makes every expert of need resident, evicting the least recently used
// experts outside need. The caller checked that they fit.
func (s *expertSlots) load(need []int32) {
	s.loadWith(need, [expertParts][]byte{}, false)
}

// loadWith is load; with overlap, the reads land in the victims' slots
// (views) without waiting for queued work on the bank, which reads only
// slots of need.
func (s *expertSlots) loadWith(need []int32, overlapViews [expertParts][]byte, overlap bool) {
	c := s.cache
	var missing []int
	for _, e := range need {
		if s.expertSlot[e] < 0 {
			missing = append(missing, int(e))
		}
	}
	defer func() {
		for _, e := range need {
			s.lastUse[s.expertSlot[e]] = c.clock
		}
	}()
	if len(missing) == 0 {
		return
	}
	loadStart := time.Now()
	defer func() { c.loadSpent += time.Since(loadStart) }()
	var needBits [256]bool
	useBits := c.experts <= len(needBits)
	if useBits {
		for _, e := range need {
			needBits[e] = true
		}
	}
	victims := make([]int, 0, len(s.slotExpert))
	for slot, e := range s.slotExpert {
		if e < 0 || (useBits && !needBits[e]) || (!useBits && !slices.Contains(need, int32(e))) {
			victims = append(victims, slot)
		}
	}
	if len(victims) < len(missing) {
		panic(fmt.Sprintf("Qwen expert cache layer %d: %d missing experts for %d free slots", s.layer, len(missing), len(victims)))
	}
	// Partial stable selection when only a few victims are needed (typical decode: 1-4 of ~50 slots).
	less := s.victimOrder()
	kNeed := len(missing)
	if kNeed*4 < len(victims) {
		for i := range kNeed {
			best := i
			for j := i + 1; j < len(victims); j++ {
				if c := less(victims[j], victims[best]); c < 0 || (c == 0 && victims[j] < victims[best]) {
					best = j
				}
			}
			victims[i], victims[best] = victims[best], victims[i]
		}
		victims = victims[:kNeed]
	} else {
		slices.SortStableFunc(victims, less)
	}
	if overlap {
		s.loadDirect(missing, victims, overlapViews, false)
		return
	}
	if views, ok := s.slotViews(); ok {
		s.loadDirect(missing, victims, views, true)
		return
	}
	start := time.Now()
	bufs, parts, err := c.fetchExperts(s.layer, missing)
	c.addReadWait(time.Since(start))
	if err != nil {
		panic(fmt.Sprintf("Qwen expert cache: %v", err))
	}
	installStart := time.Now()
	defer func() { c.addInstall(time.Since(installStart)) }()
	// Nothing queued may still read the bank, or the writes would copy it.
	// The routing just synchronized, so this wait is short.
	s.waitIdle()
	for i, e := range missing {
		s.writeSlot(victims[i], parts[i])
		s.adopt(victims[i], e)
		c.release(bufs[i])
	}
	c.countLoads(s.layer, len(missing))
}

// slotViews returns host views of the slot banks' buffers when slot writes
// may go straight into them (OLLAMA_QWEN4_DIRECT_SLOTS, on by default):
// every bank array row-contiguous with one stride per slot.
func (s *expertSlots) slotViews() ([expertParts][]byte, bool) {
	if !s.cache.cfg.DirectSlots {
		return [expertParts][]byte{}, false
	}
	if s.hasCachedViews {
		return s.cachedViews, true
	}
	var views [expertParts][]byte
	parts := s.cache.store.layers[s.layer].parts
	for i, arr := range s.arrays() {
		v := arr.HostView()
		if v == nil || int64(len(v)) != int64(s.slots)*parts[i].stride {
			return views, false
		}
		views[i] = v
	}
	s.cachedViews = views
	s.hasCachedViews = true
	return views, true
}

// slotPart returns one slot's bytes of a bank view.
func slotPart(view []byte, slot int, stride int64) []byte {
	at := int64(slot) * stride
	return view[at : at+stride : at+stride]
}

// loadDirect reads missing experts straight into the victims' slots of
// host-writable banks: no staging buffer and no MLX update, the same bytes
// as the slice updates write. waitIdle false skips waiting for the bank to
// go idle (overlapped visits, whose queued routes never read a victim slot).
func (s *expertSlots) loadDirect(missing, victims []int, views [expertParts][]byte, waitIdle bool) {
	c := s.cache
	start := time.Now()
	if waitIdle {
		s.waitIdle()
	}
	parts := c.store.layers[s.layer].parts
	dsts := make([][expertParts][]byte, len(missing))
	for i := range missing {
		for p := range views {
			dsts[i][p] = slotPart(views[p], victims[i], parts[p].stride)
		}
	}
	err := c.readAll(s.layer, missing, dsts)
	c.addReadWait(time.Since(start))
	if err != nil {
		panic(fmt.Sprintf("Qwen expert cache: %v", err))
	}
	for i, e := range missing {
		s.adopt(victims[i], e)
	}
	c.fwdStats.DirectLoads += uint64(len(missing))
	c.countLoads(s.layer, len(missing))
}

// writeSlot replaces each bank array by its slice update; an array that
// nothing else references is donated, so the write touches only the slot.
func (s *expertSlots) writeSlot(slot int, data [expertParts][]byte) {
	parts := s.cache.store.layers[s.layer].parts
	mlx.Scoped(func() {
		for i, arr := range s.arrays() {
			p := parts[i]
			var before uintptr
			if s.cache.checkInPlace {
				before = arr.DataPointer()
			}
			update := mlx.FromBytes(data[i], p.dtype, append([]int{1}, p.dims...)...)
			arr.Set(arr.SliceUpdate(update, mlx.Slice(slot, slot+1), mlx.Slice(), mlx.Slice()))
			if s.cache.checkInPlace {
				mlx.Eval(arr)
				if arr.DataPointer() != before {
					s.cache.bankCopies++
				}
			}
		}
	})
}

// adopt maps expert to slot after its bytes were written there.
func (s *expertSlots) adopt(slot, expert int) {
	if old := s.slotExpert[slot]; old >= 0 {
		s.expertSlot[old] = -1
		s.resident--
	}
	s.slotExpert[slot], s.expertSlot[expert] = expert, slot
	s.resident++
	if len(s.loraBanks) > 0 {
		s.syncLoRASlots(slot, expert)
	}
}
