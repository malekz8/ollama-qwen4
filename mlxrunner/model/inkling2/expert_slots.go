package inkling2

import (
	"cmp"
	"fmt"
	"math"
	"slices"
	"time"

	"github.com/ollama/ollama/mlx"
)

// expertSlots is one layer's slot bank: its expert banks hold `slots`
// experts, and Map sends an expert id to its slot. A core layer's bank serves
// all passes of the loop.
type expertSlots struct {
	Map    *mlx.Array // uint32 [experts]: slot of each resident expert, 0 otherwise
	Mask   *mlx.Array // float32 [experts]: 0 for resident experts, -inf otherwise
	Absent *mlx.Array // float32 [experts]: 1 for experts that are not resident

	cache        *expertCache
	layer, slots int
	gateUp, down expertBank
	// loraNarrow and loraWide are the expert LoRA slot banks (nil without an
	// expert-covering adapter), [slots, units*rank, width or hidden] BF16;
	// a slot holds the LoRA slice of the expert in it.
	loraNarrow, loraWide *mlx.Array

	slotExpert []int // expert in each slot, -1 if empty
	expertSlot []int // slot of each expert, -1 if not resident
	pinned     []bool
	reserved   []bool // slot is the target of a pending fast-mode read
	fetching   []bool // expert has a pending fast-mode read
	lastUse    []uint64
	value      []float64 // recent routing mass per expert (fast mode)
	resident   int
	dirty      bool

	// marker is the last expert output built from the bank. Slot writes
	// wait for it and then synchronize the stream: MLX releases a finished
	// command buffer's hold on the bank shortly after its outputs become
	// available, and a write inside that window copies the whole bank.
	marker *mlx.Array
}

func newExpertSlots(c *expertCache, layer, slots int, order []int, pinned int) *expertSlots {
	s := &expertSlots{
		cache: c, layer: layer, slots: slots,
		slotExpert: make([]int, slots), expertSlot: make([]int, c.experts),
		pinned: make([]bool, slots), reserved: make([]bool, slots),
		fetching: make([]bool, c.experts), lastUse: make([]uint64, slots), value: make([]float64, c.experts),
	}
	for i := range s.expertSlot {
		s.expertSlot[i] = -1
	}
	for slot := range s.slotExpert {
		s.slotExpert[slot] = -1
	}
	for slot, e := range order {
		s.slotExpert[slot], s.expertSlot[e] = e, slot
		s.pinned[slot] = slot < pinned
	}
	s.resident = len(order)
	s.Map, s.Mask, s.Absent = s.mapArrays()
	return s
}

func (s *expertSlots) mapArrays() (slotMap, mask, absent *mlx.Array) {
	m := make([]uint32, len(s.expertSlot))
	k := make([]float32, len(s.expertSlot))
	a := make([]float32, len(s.expertSlot))
	for e, slot := range s.expertSlot {
		if slot >= 0 {
			m[e] = uint32(slot)
		} else {
			k[e], a[e] = float32(math.Inf(-1)), 1
		}
	}
	n := len(s.expertSlot)
	return mlx.FromValues(m, n), mlx.FromValues(k, n), mlx.FromValues(a, n)
}

// syncMaps uploads the residency after slot writes.
func (s *expertSlots) syncMaps() {
	if !s.dirty {
		return
	}
	s.dirty = false
	mlx.Scoped(func() {
		m, k, a := s.mapArrays()
		s.Map.Set(m)
		s.Mask.Set(k)
		s.Absent.Set(a)
	})
}

// arrays lists the slot banks in part order; absent LoRA parts are nil.
func (s *expertSlots) arrays() [expertParts]*mlx.Array {
	return [expertParts]*mlx.Array{s.gateUp.Weight, s.gateUp.BlockScales, s.gateUp.tail(), s.down.Weight, s.down.BlockScales, s.down.tail(), s.loraNarrow, s.loraWide}
}

func (s *expertSlots) idle() bool {
	return s.marker == nil || s.marker.Available()
}

// install writes one expert's bytes into a slot and maps the expert to it.
func (s *expertSlots) install(slot, expert int, parts [expertParts][]byte) {
	s.writeSlot(slot, parts)
	s.adopt(slot, expert)
}

// writeSlot replaces each bank array by its slice update; an array that
// nothing else references is donated, so the write touches only the slot.
func (s *expertSlots) writeSlot(slot int, parts [expertParts][]byte) {
	tensors := s.cache.store.layers[s.layer].tensors()
	mlx.Scoped(func() {
		for i, arr := range s.arrays() {
			t := tensors[i]
			if arr == nil || t.stride == 0 {
				continue
			}
			var before uintptr
			if s.cache.checkInPlace {
				before = arr.DataPointer()
			}
			update := mlx.FromBytes(parts[i], t.dtype, append([]int{1}, t.dims...)...)
			if len(t.dims) == 0 { // per-expert NVFP4 global scale
				arr.Set(arr.SliceUpdate(update, mlx.Slice(slot, slot+1)))
			} else {
				arr.Set(arr.SliceUpdate(update, mlx.Slice(slot, slot+1), mlx.Slice(), mlx.Slice()))
			}
			if s.cache.checkInPlace && arr.DataPointer() != before {
				s.cache.bankCopies++
			}
		}
	})
}

// reset puts the layer back into its load-time state: the experts of order
// in their slots (the first pinned of them pinned) and no use history. Only
// slots holding another expert are read.
func (s *expertSlots) reset(order []int, pinned int) error {
	c := s.cache
	var slots, experts []int
	for slot := range s.slotExpert {
		want := -1
		if slot < len(order) {
			want = order[slot]
		}
		if s.slotExpert[slot] != want && want >= 0 {
			slots, experts = append(slots, slot), append(experts, want)
		}
	}
	if len(slots) != 0 {
		size := c.store.layers[s.layer].bytes()
		bufs := make([][]byte, len(slots))
		dsts := make([][expertParts][]byte, len(slots))
		for i := range slots {
			bufs[i] = c.buffer(size)
			dsts[i] = c.store.split(s.layer, bufs[i])
		}
		if err := c.store.readAll(s.layer, experts, dsts); err != nil {
			return err
		}
		if !s.idle() {
			mlx.Eval(s.marker)
		}
		mlx.DefaultStream().Synchronize()
		for i, slot := range slots {
			s.writeSlot(slot, dsts[i])
			c.release(bufs[i])
		}
	}
	for e := range s.expertSlot {
		s.expertSlot[e] = -1
	}
	for slot := range s.slotExpert {
		s.slotExpert[slot] = -1
		if slot < len(order) {
			s.slotExpert[slot], s.expertSlot[order[slot]] = order[slot], slot
		}
		s.pinned[slot] = slot < pinned
	}
	clear(s.reserved)
	clear(s.fetching)
	clear(s.lastUse)
	clear(s.value)
	s.resident = len(order)
	s.dirty = true
	s.syncMaps()
	return nil
}

func (s *expertSlots) setMarker(out *mlx.Array) {
	marker := out.Clone()
	s.cache.scope.Attach(marker)
	if s.marker != nil {
		s.cache.scope.Discard(s.marker)
	}
	s.marker = marker
}

func (s *expertSlots) residency() []bool {
	r := make([]bool, len(s.expertSlot))
	for e, slot := range s.expertSlot {
		r[e] = slot >= 0
	}
	return r
}

// promotion returns the non-resident expert with the highest recent routing
// mass and the evictable slot holding the lowest, or -1.
func (s *expertSlots) promotion() (expert, slot int) {
	expert, slot = -1, -1
	for e, at := range s.expertSlot {
		if at < 0 && !s.fetching[e] && s.value[e] > 0 && (expert < 0 || s.value[e] > s.value[expert]) {
			expert = e
		}
	}
	for at := range s.slotExpert {
		if s.pinned[at] || s.reserved[at] {
			continue
		}
		if slot < 0 || s.victimValue(at) < s.victimValue(slot) {
			slot = at
		}
	}
	if expert < 0 || slot < 0 || s.value[expert] <= 1.25*s.victimValue(slot)+1e-6 {
		return -1, -1
	}
	return expert, slot
}

func (s *expertSlots) victimValue(slot int) float64 {
	if e := s.slotExpert[slot]; e >= 0 {
		return s.value[e]
	}
	return -1
}

// forward routes the layer visit through the resident experts.
func (s *expertSlots) forward(e routedExperts, flat, logits *mlx.Array, pass, tokens int, grouped bool) *mlx.Array {
	c := s.cache
	rows := flat.Dim(0)
	c.countVisit(rows)
	selection := routerSelection(logits, e.Bias)
	var out *mlx.Array
	switch {
	case s.resident == c.experts:
		indices, weights := routeFromSelection(selection, logits, e.topK, e.routeScale)
		s.event(pass, c.fast, logits, selection, indices)
		if c.wantDelta() {
			c.addDelta(s, pass, false, indices, weights, nil)
		}
		c.countRoutes(rows*e.topK, 0)
		s.traceRoutes(pass, c.fast, indices, weights, nil)
		if !c.fast {
			c.events.fullyResident(s, pass, rows, func() ([]int32, []float32) {
				idArray, weightArray := indices.AsType(mlx.DTypeInt32), weights.AsType(mlx.DTypeFloat32)
				mlx.Eval(idArray, weightArray)
				return idArray.Ints(), weightArray.Floats()
			})
		}
		out = e.combine(flat, mlx.Take(s.Map, indices, 0), weights, grouped)
	case c.fast && c.cfg.FastPolicy != fastSubstitute:
		// The true top-k with absent experts weighted 0. Their slot id is a
		// resident slot, so the gather stays valid and adds nothing.
		indices, weights := routeFromSelection(selection, logits, e.topK, e.routeScale)
		s.event(pass, true, logits, selection, indices)
		c.addDelta(s, pass, true, indices, weights, s.Absent)
		s.traceRoutes(pass, true, indices, weights, s.residency())
		absent := mlx.Take(s.Absent, indices, 0).AsType(weights.DType())
		kept := mlx.Mul(weights, mlx.AddScalar(mlx.MulScalar(absent, -1), 1))
		if c.cfg.FastPolicy == fastDropRenorm {
			total := mlx.Sum(weights, -1, true)
			left := mlx.Maximum(mlx.Sum(kept, -1, true), mlx.MulScalar(total, 1e-3))
			kept = mlx.Mul(kept, mlx.Div(total, left))
		}
		out = e.combine(flat, mlx.Take(s.Map, indices, 0), kept, grouped)
	case c.fast:
		// Top-k among the resident experts; the true top-k only feeds the
		// miss counters and the promotion scores.
		indices, weights := routeFromSelection(selection.Add(s.Mask), logits, e.topK, e.routeScale)
		s.event(pass, true, logits, selection, indices)
		trueIndices, trueWeights := routeFromSelection(selection, logits, e.topK, e.routeScale)
		c.addDelta(s, pass, true, trueIndices, trueWeights, s.Absent)
		s.traceRoutes(pass, true, trueIndices, trueWeights, s.residency())
		out = e.combine(flat, mlx.Take(s.Map, indices, 0), weights, grouped)
	case c.cfg.Mode == expertModeThreshold:
		out = s.thresholdForward(e, flat, selection, logits, pass, grouped)
	default:
		out = s.exactForward(e, flat, selection, logits, pass, grouped)
	}
	c.pf.flush()
	c.events.closeVisit()
	s.setMarker(out)
	return out
}

// traceRoutes writes a visit's true routes to the route trace. It reads them
// on the CPU, which synchronizes visits that otherwise would not. resident is
// the residency at routing time (nil: all resident); a route is kept (run on
// its own expert) when its expert is resident.
func (s *expertSlots) traceRoutes(pass int, fast bool, indices, weights *mlx.Array, resident []bool) {
	t := s.cache.trace
	if t == nil {
		return
	}
	idArray, weightArray := indices.AsType(mlx.DTypeInt32), weights.AsType(mlx.DTypeFloat32)
	mlx.Eval(idArray, weightArray)
	ids, w := idArray.Ints(), weightArray.Floats()
	routeResident := make([]bool, len(ids))
	for p, id := range ids {
		routeResident[p] = resident == nil || resident[id]
	}
	t.add(s.layer, pass, fast, ids, w, routeResident, routeResident)
}

func (s *expertSlots) event(pass int, fast bool, logits, selection, chosen *mlx.Array) {
	if s.cache.hook != nil {
		s.cache.hook(routeEvent{layer: s.layer, pass: pass, fast: fast, logits: logits, selection: selection, chosen: chosen, resident: s.residency()})
	}
}

// exactForward keeps the model's routing: it reads the chosen experts on the
// CPU, loads the missing ones and runs the gathers on slot ids. When a visit
// needs more experts than the evictable slots hold, its routes run in
// segments that each fit.
func (s *expertSlots) exactForward(e routedExperts, flat, selection, logits *mlx.Array, pass int, grouped bool) *mlx.Array {
	c := s.cache
	indices, weights := routeFromSelection(selection, logits, e.topK, e.routeScale)
	s.event(pass, false, logits, selection, indices)
	if c.wantDelta() {
		c.addDelta(s, pass, false, indices, weights, nil)
	}
	// The prefetch look-ahead scores and the weights it needs ride on the
	// routing sync.
	idArray := indices.AsType(mlx.DTypeInt32)
	scores := c.pf.routerScores(c.visit)
	var weightArray *mlx.Array
	if c.pf.active() || c.events.decoding() {
		weightArray = weights.AsType(mlx.DTypeFloat32)
	}
	syncStart := time.Now()
	evalWith([]*mlx.Array{idArray}, append(scores, weightArray))
	defer c.hostDone(c.syncDone(syncStart))
	ids := idArray.Ints()
	rows := flat.Dim(0)
	need := slices.Compact(sortedCopy(ids))
	misses := 0
	for _, id := range ids {
		if s.expertSlot[id] < 0 {
			misses++
		}
	}
	c.countRoutes(len(ids), misses)
	c.clock++
	if c.trace != nil {
		w := weights.AsType(mlx.DTypeFloat32).Floats()
		resident := make([]bool, len(ids))
		keep := make([]bool, len(ids))
		for p, id := range ids {
			resident[p], keep[p] = s.expertSlot[id] >= 0, true
		}
		c.trace.add(s.layer, pass, false, ids, w, resident, keep)
	}
	if weightArray != nil {
		w := weightArray.Floats()
		c.events.visit(s, pass, rows, ids, w, nil, need, misses, 0)
		c.pf.observe(s, ids, w, rows, need, scores)
	} else {
		c.events.visit(s, pass, rows, ids, nil, nil, need, misses, 0)
	}
	if s.fits(need) {
		s.load(need)
		slotIDs := make([]uint32, len(ids))
		for i, id := range ids {
			slotIDs[i] = uint32(s.expertSlot[id])
		}
		return e.combine(flat, mlx.FromValues(slotIDs, rows, e.topK), weights, grouped)
	}
	return s.segmented(e, flat, weights, ids, need, grouped)
}

// evictable counts the slots that may take a missing expert of need.
func (s *expertSlots) fits(need []int32) bool {
	missing, free := 0, 0
	for _, e := range need {
		if s.expertSlot[e] < 0 {
			missing++
		}
	}
	for slot, e := range s.slotExpert {
		if !s.pinned[slot] && (e < 0 || !slices.Contains(need, int32(e))) {
			free++
		}
	}
	return missing <= free
}

// overlapped runs a decode visit with misses in two gathers so the GPU works
// while the SSD reads (OLLAMA_INKLING_OVERLAP): the routes on resident experts
// (and the dropped routes, weight 0, on a resident expert) are queued first,
// then the missing experts are read straight into victim slots, which no
// queued route uses, then their routes run. Each route is computed once by
// the same kernels as in segmented, and the routes are summed per token in
// their original order, so the result is unchanged. nil when the visit
// cannot overlap (no direct slots, or no resident route to start with).
func (s *expertSlots) overlapped(e routedExperts, flat, weights *mlx.Array, ids []int32, keep, resident []bool, need []int32) *mlx.Array {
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
	outA, orderA := s.routeOutputs(e, flat, weights, routed, first, false)
	mlx.AsyncEval(outA)
	s.loadWith(need, views, true)
	outB, orderB := s.routeOutputs(e, flat, weights, routed, second, false)
	rows, width := flat.Dim(0), flat.Dim(1)
	c := s.cache
	c.overlapVisits++
	return assembleRoutes(e, flat, []*mlx.Array{outA, outB}, [][]int32{orderA, orderB}, dropped, rows, width)
}

// assembleRoutes puts route outputs computed in pieces back in routing order
// ([rows, topK, width]; dropped routes are zeros) and sums each token's
// routes, as combine does.
func assembleRoutes(e routedExperts, flat *mlx.Array, outputs []*mlx.Array, orders [][]int32, dropped []int32, rows, width int) *mlx.Array {
	total := len(dropped)
	for _, order := range orders {
		total += len(order)
	}
	inverse := make([]uint32, total)
	n := 0
	for _, order := range orders {
		for _, p := range order {
			inverse[p] = uint32(n)
			n++
		}
	}
	parts := slices.Clone(outputs)
	if len(dropped) != 0 {
		for _, p := range dropped {
			inverse[p] = uint32(n)
		}
		parts = append(parts, mlx.Zeros(outputs[0].DType(), 1, width))
	}
	down := mlx.Take(mlx.Concatenate(parts, 0), mlx.FromValues(inverse, len(inverse)), 0).Reshape(rows, e.topK, width)
	return mlx.Sum(down, 1, false).AsType(flat.DType())
}

// keptOutputs runs only the kept routes of a visit whose experts are
// resident (ungrouped decode); dropped routes add zeros. Each kept route uses
// the same kernels as combine, so the sum is unchanged.
func (s *expertSlots) keptOutputs(e routedExperts, flat, weights *mlx.Array, ids []int32, keep []bool) *mlx.Array {
	var kept, dropped []int32
	for p := range ids {
		if keep[p] {
			kept = append(kept, int32(p))
		} else {
			dropped = append(dropped, int32(p))
		}
	}
	out, order := s.routeOutputs(e, flat, weights, ids, kept, false)
	return assembleRoutes(e, flat, []*mlx.Array{out}, [][]int32{order}, dropped, flat.Dim(0), flat.Dim(1))
}

// load makes every expert of need resident, evicting the least recently used
// unpinned experts outside need. The caller checked that they fit.
func (s *expertSlots) load(need []int32) {
	s.loadWith(need, [expertParts][]byte{}, false)
}

// loadWith is load; with overlap, the reads land in the victims' slots (views)
// without waiting for queued work on the bank, which reads only slots of need.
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
		c.pf.flush()
		return
	}
	loadStart := time.Now()
	defer func() { c.loadSpent += time.Since(loadStart) }()
	var victims []int
	for slot, e := range s.slotExpert {
		if !s.pinned[slot] && (e < 0 || !slices.Contains(need, int32(e))) {
			victims = append(victims, slot)
		}
	}
	slices.SortStableFunc(victims, func(a, b int) int {
		if (s.slotExpert[a] < 0) != (s.slotExpert[b] < 0) {
			if s.slotExpert[a] < 0 {
				return -1
			}
			return 1
		}
		return cmp.Compare(s.lastUse[a], s.lastUse[b])
	})
	if len(victims) < len(missing) {
		panic(fmt.Sprintf("Inkling2 expert cache layer %d: %d missing experts for %d free slots", s.layer, len(missing), len(victims)))
	}
	if overlap {
		s.loadDirectWith(missing, victims, overlapViews, false)
		return
	}
	if views, ok := s.slotViews(); ok {
		s.loadDirect(missing, victims, views)
		return
	}
	start := time.Now()
	fetched, err := c.fetchExperts(s.layer, missing)
	wait := time.Since(start)
	c.addReadWait(wait)
	if err != nil {
		panic(fmt.Sprintf("Inkling2 expert cache: %v", err))
	}
	c.events.loaded(missing, fetched, wait)
	c.visitLoaded(wait, fetched)
	installStart := time.Now()
	defer func() { c.addInstall(time.Since(installStart)) }()
	// Nothing queued may still read the bank, or the writes would copy it.
	// The routing just synchronized, so this wait is short.
	if !s.idle() {
		mlx.Eval(s.marker)
	}
	mlx.DefaultStream().Synchronize()
	for i, e := range missing {
		s.install(victims[i], e, fetched[i].parts)
		c.releaseFetched(fetched[i])
	}
	s.syncMaps()
	c.countLoads(len(missing))
}

// slotViews returns host views of the slot banks' buffers when slot writes
// may go straight into them (OLLAMA_INKLING_DIRECT_SLOTS, on by default):
// every bank array row-contiguous with one stride per slot. nil falls back to
// the MLX slice updates.
func (s *expertSlots) slotViews() ([expertParts][]byte, bool) {
	var views [expertParts][]byte
	if !s.cache.cfg.DirectSlots {
		return views, false
	}
	tensors := s.cache.store.layers[s.layer].tensors()
	for i, arr := range s.arrays() {
		if arr == nil || tensors[i].stride == 0 {
			continue
		}
		v := arr.HostView()
		if v == nil || int64(len(v)) != int64(len(s.slotExpert))*tensors[i].stride {
			return views, false
		}
		views[i] = v
	}
	return views, true
}

// slotPart returns one slot's bytes of a bank view.
func slotPart(view []byte, slot int, stride int64) []byte {
	at := int64(slot) * stride
	return view[at : at+stride : at+stride]
}

// loadDirect is load's tail for host-writable banks: once nothing queued
// reads the banks, on-demand reads land in the victims' slots and staged
// experts are copied there, with no staging buffer and no MLX update. The
// bytes are the same as the slice updates write.
func (s *expertSlots) loadDirect(missing, victims []int, views [expertParts][]byte) {
	s.loadDirectWith(missing, victims, views, true)
}

// loadDirectWith is loadDirect; waitIdle false skips waiting for the bank to go
// idle (overlapped visits, whose queued routes never read a victim slot).
func (s *expertSlots) loadDirectWith(missing, victims []int, views [expertParts][]byte, waitIdle bool) {
	c := s.cache
	start := time.Now()
	if waitIdle {
		if !s.idle() {
			mlx.Eval(s.marker)
		}
		mlx.DefaultStream().Synchronize()
	}
	tensors := c.store.layers[s.layer].tensors()
	dsts := make([][expertParts][]byte, len(missing))
	for i := range missing {
		for p := range views {
			dsts[i][p] = slotPart(views[p], victims[i], tensors[p].stride)
		}
	}
	fetched, err := c.fetchInto(s.layer, missing, dsts)
	wait := time.Since(start)
	c.addReadWait(wait)
	if err != nil {
		panic(fmt.Sprintf("Inkling2 expert cache: %v", err))
	}
	c.events.loaded(missing, fetched, wait)
	c.visitLoaded(wait, fetched)
	for i, e := range missing {
		s.adopt(victims[i], e)
	}
	c.directLoads += len(missing)
	s.syncMaps()
	c.countLoads(len(missing))
}

// adopt maps expert to slot after its bytes were written there directly.
func (s *expertSlots) adopt(slot, expert int) {
	if old := s.slotExpert[slot]; old >= 0 {
		s.expertSlot[old] = -1
		s.resident--
	}
	s.slotExpert[slot], s.expertSlot[expert] = expert, slot
	s.resident++
	s.dirty = true
}

// segmented runs a visit whose experts do not fit the evictable slots in
// segments of experts that do. Each (token, expert) route is computed once by
// the same kernels as in the full model, and the routes are summed per token
// in their original order, so the result is unchanged.
func (s *expertSlots) segmented(e routedExperts, flat, weights *mlx.Array, ids []int32, need []int32, grouped bool) *mlx.Array {
	return s.segmentedRoutes(e, flat, weights, ids, nil, need, grouped)
}

// segmentedKept is segmented for an ungrouped decode visit that runs only its
// kept routes; dropped routes add zeros.
func (s *expertSlots) segmentedKept(e routedExperts, flat, weights *mlx.Array, ids []int32, keep []bool, need []int32) *mlx.Array {
	return s.segmentedRoutes(e, flat, weights, ids, keep, need, false)
}

// segmentedRoutes runs the routes keep marks (all routes when keep is nil).
func (s *expertSlots) segmentedRoutes(e routedExperts, flat, weights *mlx.Array, ids []int32, keep []bool, need []int32, grouped bool) *mlx.Array {
	unpinned := 0
	for slot := range s.slots {
		if !s.pinned[slot] {
			unpinned++
		}
	}
	isPinned := func(expert int32) bool {
		slot := s.expertSlot[expert]
		return slot >= 0 && s.pinned[slot]
	}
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
	var current []int32
	used := 0
	for _, expert := range order {
		cost := 1
		if isPinned(expert) {
			cost = 0
		}
		if used+cost > unpinned && len(current) != 0 {
			segments = append(segments, current)
			current, used = nil, 0
		}
		current = append(current, expert)
		used += cost
	}
	segments = append(segments, current)
	s.cache.statsMu.Lock()
	s.cache.stats.Segmented++
	s.cache.stats.Segments += uint64(len(segments))
	s.cache.statsMu.Unlock()

	rows, width := flat.Dim(0), flat.Dim(1)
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
		out, order := s.routeOutputs(e, flat, weights, ids, routes, grouped)
		// The next segment's writes must find the bank idle.
		mlx.Eval(out)
		s.setMarker(out)
		outputs = append(outputs, out)
		orders = append(orders, order)
	}
	return assembleRoutes(e, flat, outputs, orders, dropped, rows, width)
}

// routeOutputs computes the down projections [len(routes), width] of the
// given flat routes (token*topK + k). Grouped gathers sort the routes by slot
// and pad them so the sorted kernel runs as it does for the full model.
func (s *expertSlots) routeOutputs(e routedExperts, flat, weights *mlx.Array, ids, routes []int32, grouped bool) (*mlx.Array, []int32) {
	type route struct{ p, slot int32 }
	list := make([]route, len(routes))
	for i, p := range routes {
		list[i] = route{p, int32(s.expertSlot[ids[p]])}
	}
	n := len(list)
	if grouped {
		slices.SortStableFunc(list, func(a, b route) int { return cmp.Compare(a.slot, b.slot) })
		// MLX takes the sorted gather when there are at least 16 routes and
		// four per bank matrix. Repeat the last route, whose output is dropped.
		for target := max(16, 4*s.slots); len(list) < target; {
			list = append(list, list[n-1])
		}
	}
	b := len(list)
	tokenRows := make([]uint32, b)
	slotIDs := make([]uint32, b)
	pairs := make([]uint32, b)
	order := make([]int32, n)
	for i, r := range list {
		tokenRows[i], slotIDs[i], pairs[i] = uint32(int(r.p)/e.topK), uint32(r.slot), uint32(r.p)
		if i < n {
			order[i] = r.p
		}
	}
	indices := mlx.FromValues(slotIDs, b, 1)
	inputRows := mlx.FromValues(tokenRows, b)
	scores := mlx.Take(weights.Reshape(-1), mlx.FromValues(pairs, b), 0).Reshape(b, 1)
	down := e.routes(flat, indices, inputRows, scores, grouped).Reshape(b, flat.Dim(1))
	if b > n {
		down = down.Slice(mlx.Slice(0, n), mlx.Slice())
	}
	return down, order
}
