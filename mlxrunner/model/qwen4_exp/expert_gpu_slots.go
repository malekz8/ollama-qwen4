package qwen4_exp

import (
	"os"
	"strings"

	"github.com/ollama/ollama/mlx"
)

// OLLAMA_QWEN4_GPU_SLOTS=on (default off; needs direct slots and overlap) starts a decode or verify visit's
// expert gathers right behind its router, before the routing read: the
// layer's expert -> slot table (as the visit finds it) is uploaded, the
// router's ids are mapped to slots on the GPU and every route runs on its
// slot (a route whose expert is not resident runs on slot 0 and is thrown
// away). The GPU then computes while the CPU reads the routing back, does the
// visit's host work and reads the missing experts. Afterwards only the kept
// routes whose expert was not resident in that table are computed again, on
// their slots, and dropped routes become zeros. Every route runs on the same
// per-route kernel as the CPU paths (a route's output depends only on its row
// and slot), so results are bit identical.
//
// Slot safety: the early gathers read the slots of resident routed experts,
// which are kept and so never victims of this visit's loads; a thrown-away
// route may read a slot being written, harmlessly. Loads that wait for the
// bank to be idle wait for the early gathers (they are the bank's marker).
//
// Measured on the 3290 MB stack (bench4, 2026-12-05): routing-sync wait fell
// ~2 ms per row but forward wall time per row did not change (the thrown-away
// routes and their recomputation cost what the early start saves), so it is
// off by default.
const envGPUSlots = "OLLAMA_QWEN4_GPU_SLOTS"

var gpuSlots = parseGPUSlots(os.Getenv(envGPUSlots))

// parseGPUSlots reads OLLAMA_QWEN4_GPU_SLOTS: only "on" turns it on.
func parseGPUSlots(v string) bool { return strings.EqualFold(strings.TrimSpace(v), "on") }

// earlyRoutes queues every route of a visit on the slots the table holds now
// and returns the outputs [rows, topK, H] and which experts were resident.
func (s *expertSlots) earlyRoutes(xFlat, idArray *mlx.Array) (*mlx.Array, []bool) {
	table := make([]uint32, len(s.expertSlot))
	resident := make([]bool, len(s.expertSlot))
	for e, slot := range s.expertSlot {
		if slot >= 0 {
			table[e], resident[e] = uint32(slot), true
		}
	}
	slots := mlx.FromValues(table, len(table)).TakeAxis(idArray, 0)
	return routeDown(s.gateUp, s.down, xFlat, slots, false), resident
}

// finishEarly completes a visit started by earlyRoutes: it loads the kept
// experts, recomputes the kept routes whose expert was not resident in the
// early table and zeroes dropped routes.
func (s *expertSlots) finishEarly(early *mlx.Array, earlyResident []bool, xFlat *mlx.Array, ids []int32, keep []bool, need []int32, rows, k int) *mlx.Array {
	views, ok := s.slotViews()
	if !ok {
		return nil
	}
	var again, dropped []int32
	for p, id := range ids {
		switch {
		case !keep[p]:
			dropped = append(dropped, int32(p))
		case !earlyResident[id]:
			again = append(again, int32(p))
		}
	}
	s.loadWith(need, views, true)
	if len(again) != 0 {
		// The resident routes ran during the reads, as an overlapped visit's.
		s.cache.statsMu.Lock()
		s.cache.stats.OverlapVisits++
		s.cache.statsMu.Unlock()
	}
	if len(again) == 0 && len(dropped) == 0 {
		return early
	}
	width := xFlat.Dim(1)
	parts := []*mlx.Array{early.Reshape(rows*k, width)}
	inverse := make([]uint32, rows*k)
	for p := range inverse {
		inverse[p] = uint32(p)
	}
	n := rows * k
	if len(again) != 0 {
		out, order := s.routeOutputs(xFlat, ids, again, false)
		for i, p := range order {
			inverse[p] = uint32(n + i)
		}
		n += len(order)
		parts = append(parts, out)
	}
	if len(dropped) != 0 {
		for _, p := range dropped {
			inverse[p] = uint32(n)
		}
		parts = append(parts, mlx.Zeros(early.DType(), 1, width))
	}
	return mlx.Take(mlx.Concatenate(parts, 0), mlx.FromValues(inverse, len(inverse)), 0).Reshape(rows, k, width)
}
