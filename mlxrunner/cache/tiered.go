package cache

import (
	"fmt"
	"slices"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// TierConfig sets the precision of a TieredKVCache's tokens by age. Tokens
// are grouped in Block-aligned blocks of positions; a block moves to a lower
// precision once its newest token is old enough:
//
//	age = offset - blockEnd (0 for a block that has just been completed)
//	age <  Recent       bf16
//	age <  Q8           8-bit
//	age <  Q4           4-bit
//	otherwise           FloorBits
//
// Quantization is MLX affine with groups of GroupSize along the head
// dimension, separately for keys and values, so every token is quantized on
// its own and a quantized range can be cut at any position.
type TierConfig struct {
	Recent, Q8, Q4 int
	FloorBits      int
	Block          int
	GroupSize      int
}

// DefaultTierConfig is the phase 1 default: 256 bf16, q8 to 4K, q4 to 12K,
// then 4-bit; 64-token blocks, groups of 64.
func DefaultTierConfig() TierConfig {
	return TierConfig{Recent: 256, Q8: 4096, Q4: 12288, FloorBits: 4, Block: 64, GroupSize: 64}
}

// Validate checks the thresholds and that the group size divides headDim
// (headDim 0 skips that check).
func (c TierConfig) Validate(headDim int) error {
	if c.Recent < 0 || c.Q8 < c.Recent || c.Q4 < c.Q8 {
		return fmt.Errorf("tiered KV: want 0 <= recent (%d) <= q8 (%d) <= q4 (%d)", c.Recent, c.Q8, c.Q4)
	}
	if !slices.Contains([]int{2, 3, 4}, c.FloorBits) {
		return fmt.Errorf("tiered KV: floor bits %d, want 2, 3 or 4", c.FloorBits)
	}
	if c.Block < 1 {
		return fmt.Errorf("tiered KV: block %d, want >= 1", c.Block)
	}
	if !slices.Contains([]int{32, 64, 128}, c.GroupSize) {
		return fmt.Errorf("tiered KV: group size %d, want 32, 64 or 128", c.GroupSize)
	}
	if headDim > 0 && headDim%c.GroupSize != 0 {
		return fmt.Errorf("tiered KV: group size %d does not divide head dim %d", c.GroupSize, headDim)
	}
	return nil
}

// cuts returns the positions below which tokens are at most 8-bit, at most
// 4-bit and at the floor for a cache holding offset tokens. Each is a
// multiple of Block, and floorCut <= q4Cut <= q8Cut.
func (c TierConfig) cuts(offset int) (q8Cut, q4Cut, floorCut int) {
	cut := func(age int) int {
		if offset-age <= 0 {
			return 0
		}
		return (offset - age) / c.Block * c.Block
	}
	return cut(c.Recent), cut(c.Q8), cut(c.Q4)
}

// TierCounts is the number of tokens per precision (16 = bf16) that a fresh
// cache would hold after offset tokens streamed one at a time.
func (c TierConfig) TierCounts(offset int) map[int]int {
	q8, q4, floor := c.cuts(offset)
	counts := map[int]int{16: offset - q8, 8: q8 - q4}
	counts[4] += q4 - floor
	counts[c.FloorBits] += floor
	for b, n := range counts {
		if n == 0 {
			delete(counts, b)
		}
	}
	return counts
}

// TokenBytes is the size of one token's keys and values (heads x headDim
// each) at bits (16 = bf16), with bf16 scales and biases per group.
func (c TierConfig) TokenBytes(bits, heads, headDim int) int64 {
	if bits >= 16 {
		return int64(2 * heads * headDim * 2)
	}
	return int64(2 * heads * (headDim*bits/8 + 2*2*headDim/c.GroupSize))
}

// tieredRun is a range [start, end) of keys and values: quantized (packed
// weights, scales and biases of shape [1, heads, end-start, ...]) or, for
// bits 16, pinned tokens kept bf16 (k[0], v[0] only).
//
// Runs are immutable once built and shared by the cache and its snapshots:
// refs counts the holders, and the arrays are freed when the last one
// releases the run.
type tieredRun struct {
	start, end, bits int
	k, v             [3]*mlx.Array
	scope            *mlx.Scope
	refs             int
}

func newTieredRun(start, end, bits int) *tieredRun {
	return &tieredRun{start: start, end: end, bits: bits, scope: mlx.NewScope(), refs: 1}
}

func (r *tieredRun) arrays() []*mlx.Array {
	var out []*mlx.Array
	for _, a := range []*mlx.Array{r.k[0], r.k[1], r.k[2], r.v[0], r.v[1], r.v[2]} {
		if a != nil {
			out = append(out, a)
		}
	}
	return out
}

func (r *tieredRun) bytes() int64 {
	var n int64
	for _, a := range r.arrays() {
		n += int64(a.NumBytes())
	}
	return n
}

func (r *tieredRun) retain() { r.refs++ }

func (r *tieredRun) release() {
	if r.refs--; r.refs == 0 {
		r.scope.Close()
	}
}

func retainRuns(runs []*tieredRun) []*tieredRun {
	for _, r := range runs {
		r.retain()
	}
	return slices.Clone(runs)
}

func releaseRuns(runs []*tieredRun) {
	for _, r := range runs {
		r.release()
	}
}

// slice returns the run's arrays for positions [lo, hi) (views).
func (r *tieredRun) slice(lo, hi int) (k, v [3]*mlx.Array) {
	for i := range 3 {
		if r.k[i] != nil {
			k[i] = sliceTokens(r.k[i], lo-r.start, hi-r.start)
			v[i] = sliceTokens(r.v[i], lo-r.start, hi-r.start)
		}
	}
	return k, v
}

func sliceTokens(a *mlx.Array, lo, hi int) *mlx.Array {
	return a.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(lo, hi), mlx.Slice())
}

// TieredKVCache is an append-only attention cache whose older tokens are kept
// at lower precision (see TierConfig). The newest tokens live in a bf16
// buffer that grows like KVCache's; older ones in quantized runs ordered by
// position. Every token keeps its absolute position (its index in the
// history), so position-dependent attention terms are unchanged.
//
// Attention reads a bf16 history: each quantized run is dequantized per
// forward and joined with the bf16 tail. With no quantized run the history
// is the bf16 buffer itself, laid out exactly as KVCache's, so the result is
// bit-identical to KVCache.
//
// Demotion is lazy: an Update first brings the cache to the tiers of its
// current offset (before the append), so the tokens a forward writes are
// bf16 for that forward, and a rewind to any offset at or after the start of
// the last Update restores exactly the state a run ending there has. A token
// is quantized once from bf16 into the tier it reaches first (a token that
// skips tiers in one step, as after a long prefill chunk, goes straight from
// bf16 to its tier); a token that later moves to a lower tier is requantized
// from its dequantized values (q8 -> q4 -> floor), which adds the higher
// tier's rounding to the lower tier's.
//
// Pinned positions (SetPins: the system and user messages of a chat) stay
// bf16 whatever their age: demotion splits at pin boundaries, so a pinned
// range older than the tail becomes a bf16 run between the quantized ones,
// while its unpinned neighbours in the same block are demoted as usual.
//
// A rewind below the bf16 tail truncates the quantized runs but does not
// return tokens to a higher precision: tiers only move down.
//
// Snapshots hold the whole cache state at their offset, like a sliding
// window's (see tieredSnapshot): the quantized runs, shared, the bf16 tail
// and the pin state. Restoring one gives exactly the cache a run that
// stopped at that offset had, so a resumed branch continues bit-identically.
type TieredKVCache struct {
	cfg TierConfig

	keys, values        *mlx.Array // bf16 tail buffer; index i holds position tailBase+i
	scope               *mlx.Scope
	tailBase, tailStart int // live tail is [tailStart, offset)
	offset              int
	step                int

	runs []*tieredRun // quantized [0, tailStart), ordered and contiguous

	heads, headDim int
	dtype          mlx.DType

	snapshots pendingSnapshots
	stats     TierStats

	// lazySnaps still read their bf16 tail from this cache's buffer; it
	// copies them out before overwriting, shifting or dropping those slots.
	lazySnaps []*tieredSnapshot

	// pins, when set, is the sequence's pinned positions, shared with its
	// other tiered caches.
	pins *Pins

	// hard, when set, tracks MTP-rejected generated tokens so hard blocks
	// stay at >= 8-bit instead of demoting to 4-bit.
	hard *HardBlocks

	// cls, when set (opt-in via SetBudgetBytes / SetCLSController), enforces
	// an O(1) memory budget with ambient noise gating, intrinsic salience
	// protection, and a 128-byte BLAKE2b whole-symbol SPILL boundary.
	// Nil by default: preserves exact existing TieredKVCache behavior.
	cls *CLSBudgetController
}

// TierStats counts demotion work since the cache was created.
type TierStats struct {
	// Quantized counts tokens quantized from bf16, Requantized tokens moved
	// from one quantized tier to a lower one, Pinned tokens that left the
	// bf16 tail but stayed bf16 (pinned).
	Quantized, Requantized, Pinned int
}

func NewTieredKVCache(cfg TierConfig) *TieredKVCache {
	return &TieredKVCache{cfg: cfg, step: 256, scope: mlx.NewScope()}
}

// SetPins attaches the sequence's pin set (nil: no pins).
func (c *TieredKVCache) SetPins(p *Pins) { c.pins = p }

// Pins returns the attached pin set, nil if none.
func (c *TieredKVCache) Pins() *Pins { return c.pins }

// SetHardBlocks attaches the sequence's MTP-rejection tracker (nil: off).
func (c *TieredKVCache) SetHardBlocks(h *HardBlocks) { c.hard = h }

// HardBlocks returns the attached MTP-rejection tracker, nil if none.
func (c *TieredKVCache) HardBlocks() *HardBlocks { return c.hard }

// SetBudgetBytes enables (when > 0) or disables (when <= 0) O(1) CLS-v2
// salience-bounded KV budget enforcement on this cache.
func (c *TieredKVCache) SetBudgetBytes(budgetBytes int64) {
	if budgetBytes <= 0 {
		c.cls = nil
		return
	}
	if c.cls == nil {
		c.cls = NewCLSBudgetController(budgetBytes, c.cfg.Block)
	} else {
		c.cls.BudgetBytes = budgetBytes
	}
}

// SetCLSController attaches a custom CLS-v2 controller (nil disables it).
func (c *TieredKVCache) SetCLSController(ctrl *CLSBudgetController) { c.cls = ctrl }

// CLSController returns the attached CLS-v2 controller, nil if disabled.
func (c *TieredKVCache) CLSController() *CLSBudgetController { return c.cls }

// TotalBytes returns the current stored byte footprint of quantized runs plus
// the allocated bf16 tail buffer.
func (c *TieredKVCache) TotalBytes() int64 {
	var total int64
	for _, r := range c.runs {
		total += r.bytes()
	}
	if c.keys != nil {
		total += int64(c.keys.NumBytes() + c.values.NumBytes())
	}
	return total
}

// CLSStats returns the current CLS-v2 spill/eviction/noise telemetry.
func (c *TieredKVCache) CLSStats() CLSSpillSummary {
	return c.cls.Summary(c.TotalBytes())
}

// Config returns the cache's tier settings.
func (c *TieredKVCache) Config() TierConfig { return c.cfg }

// Stats returns the demotion counters.
func (c *TieredKVCache) Stats() TierStats { return c.stats }

func (c *TieredKVCache) Offset() int { return c.offset }

// Assumes B = 1; heterogeneous batches use Batch.
func (c *TieredKVCache) Update(_ *batch.Batch, keys, values *mlx.Array) *nn.KVHistory {
	if keys.Dim(0) != 1 {
		panic("tiered KV: one sequence per cache")
	}
	if c.heads == 0 {
		c.heads, c.headDim, c.dtype = keys.Dim(1), keys.Dim(3), keys.DType()
		if err := c.cfg.Validate(c.headDim); err != nil {
			panic(err)
		}
	}
	c.demote()
	start := c.offset
	c.appendTail(keys, values)
	if c.cls != nil && c.cls.BudgetBytes > 0 {
		c.enforceBudget()
	}
	// The runs are final for this forward, so the state at a scheduled
	// offset inside it is the runs plus the tail up to that offset.
	for _, o := range c.snapshots.scheduledIn(start, c.offset) {
		c.snapshots.captureReached(o, func(o int) Snapshot { return c.lazySnapshot(o) })
	}
	return c.history()
}

func (c *TieredKVCache) View(_ *batch.Batch) *nn.KVHistory {
	if c.keys == nil && len(c.runs) == 0 {
		return nn.NewKVHistory(nil, nil, nil)
	}
	return c.history()
}

// appendTail writes [offset, offset+L) into the bf16 buffer, growing it the
// way KVCache does.
func (c *TieredKVCache) appendTail(keys, values *mlx.Array) {
	B, H, L, Dk, Dv := keys.Dim(0), keys.Dim(1), keys.Dim(2), keys.Dim(3), values.Dim(3)
	if c.keys == nil {
		c.tailBase, c.tailStart = c.offset, c.offset
	}
	// The write fills [offset, offset+L); only a write after a rewind finds
	// lazy snapshots there.
	c.copyOutLazy(func(s *tieredSnapshot) bool { return s.offset > c.offset })
	prev := c.offset - c.tailBase
	if c.keys == nil || prev+L > c.keys.Dim(2) {
		steps := (c.step + L - 1) / c.step
		newKeys := mlx.Zeros(keys.DType(), B, H, steps*c.step, Dk)
		newValues := mlx.Zeros(values.DType(), B, H, steps*c.step, Dv)
		if c.keys != nil {
			if prev%c.step != 0 {
				c.keys.Set(sliceTokens(c.keys, 0, prev))
				c.values.Set(sliceTokens(c.values, 0, prev))
			}
			c.keys.Set(c.keys.Concatenate(2, newKeys))
			c.values.Set(c.values.Concatenate(2, newValues))
		} else {
			c.keys, c.values = newKeys, newValues
			c.scope.Attach(c.keys, c.values)
		}
	}
	c.offset += L
	c.keys.Set(c.keys.SliceUpdate(keys, mlx.Slice(), mlx.Slice(), mlx.Slice(prev, prev+L), mlx.Slice()))
	c.values.Set(c.values.SliceUpdate(values, mlx.Slice(), mlx.Slice(), mlx.Slice(prev, prev+L), mlx.Slice()))
}

// history joins the dequantized runs and the live bf16 tail.
func (c *TieredKVCache) history() *nn.KVHistory {
	var tailK, tailV *mlx.Array
	if c.keys != nil && c.offset > c.tailStart {
		tailK = sliceTokens(c.keys, c.tailStart-c.tailBase, c.offset-c.tailBase)
		tailV = sliceTokens(c.values, c.tailStart-c.tailBase, c.offset-c.tailBase)
	}
	if len(c.runs) == 0 {
		return nn.NewKVHistory(tailK, tailV, nil)
	}
	ks := make([]*mlx.Array, 0, len(c.runs)+1)
	vs := make([]*mlx.Array, 0, len(c.runs)+1)
	for _, r := range c.runs {
		ks = append(ks, c.dequantize(r.k, r.bits))
		vs = append(vs, c.dequantize(r.v, r.bits))
	}
	if tailK != nil {
		ks, vs = append(ks, tailK), append(vs, tailV)
	}
	if len(ks) == 1 {
		return nn.NewKVHistory(ks[0], vs[0], nil)
	}
	return nn.NewKVHistory(mlx.Concatenate(ks, 2), mlx.Concatenate(vs, 2), nil)
}

// dequantize returns a run's bf16 values (bits 16: the stored array).
func (c *TieredKVCache) dequantize(q [3]*mlx.Array, bits int) *mlx.Array {
	if bits >= 16 {
		return q[0]
	}
	return mlx.Dequantize(q[0], q[1], q[2], c.cfg.GroupSize, bits, "affine", nil).AsType(c.dtype)
}

func (c *TieredKVCache) quantize(x *mlx.Array, bits int) [3]*mlx.Array {
	w, s, b := mlx.Quantize(x, c.cfg.GroupSize, bits, "affine")
	return [3]*mlx.Array{w, s, b}
}

// piece is a range of the new quantized history being assembled by demote:
// either an unchanged run (whole) or new arrays.
type piece struct {
	start, end, bits int
	run              *tieredRun // unchanged run, reused as is
	k, v             [3]*mlx.Array
}

// demote brings every token to min(its precision, the tier of its age at
// the current offset); pinned tokens target bf16 (16).
func (c *TieredKVCache) demote() {
	if c.offset == 0 {
		return
	}
	q8Cut, q4Cut, floorCut := c.cfg.cuts(c.offset)
	zones := []struct{ end, bits int }{{floorCut, c.cfg.FloorBits}, {q4Cut, 4}, {q8Cut, 8}}
	// tier is the age tier of position p (16 at or after q8Cut) and the end
	// of its zone. Tiers rise with p.
	tier := func(p int) (bits, zoneEnd int) {
		for _, z := range zones {
			if p < z.end {
				return z.bits, z.end
			}
		}
		return 16, c.offset
	}
	// target is the bits of position p and the end of the range from p
	// with the same tier and pin status.
	target := func(p int) (bits, end int) {
		bits, end = tier(p)
		if bits < 16 && c.pins != nil {
			pinned, pe := c.pins.Run(p, end)
			if pinned {
				return 16, pe
			}
			end = pe
		}
		if bits < 8 && c.hard != nil {
			keepQ8, he := c.hard.Run(p, end)
			if keepQ8 {
				return 8, he
			}
			end = he
		}
		if c.cls != nil {
			// Preserve attention sinks [0, SinkTokens) at bf16.
			if c.cls.SinkTokens > 0 && p < c.cls.SinkTokens {
				return 16, min(end, c.cls.SinkTokens)
			}
			// Ambient noise blocks demote immediately to FloorBits (once out of the recent tail).
			if bits < 16 {
				isNoise, ne := c.cls.RunNoise(p, end)
				if isNoise {
					return c.cfg.FloorBits, ne
				}
				end = ne
				// High-salience Hippocampus blocks stay at >= 8-bit.
				if bits < 8 {
					isHot, he := c.cls.RunHot(p, end)
					if isHot {
						return 8, he
					}
					end = he
				}
			}
		}
		return bits, end
	}
	// lowest is the smallest target in [lo, hi): scan runs because pinned
	// (16-bit) and hard-block (8-bit) regions can sit ahead of lower-tier ones.
	lowest := func(lo, hi int) int {
		best := 16
		for p := lo; p < hi; {
			bits, end := target(p)
			if bits < best {
				best = bits
				if best <= c.cfg.FloorBits {
					return best
				}
			}
			p = end
		}
		return best
	}

	work := c.tailStart < q8Cut
	for _, r := range c.runs {
		if !work && r.bits > c.cfg.FloorBits && lowest(r.start, r.end) < r.bits {
			work = true
		}
	}
	if !work {
		return
	}

	var pieces []piece
	for _, r := range c.runs {
		if r.bits <= c.cfg.FloorBits || lowest(r.start, r.end) >= r.bits {
			pieces = append(pieces, piece{start: r.start, end: r.end, bits: r.bits, run: r})
			continue
		}
		for p := r.start; p < r.end; {
			b, zoneEnd := target(p)
			b = min(b, r.bits)
			end := min(zoneEnd, r.end)
			for end < r.end {
				nb, ze := target(end)
				if min(nb, r.bits) != b {
					break
				}
				end = min(ze, r.end)
			}
			k, v := r.slice(p, end)
			if b < r.bits {
				// Requantize from the run (dequantized, or bf16 for a pinned
				// run past the pin budget): the only copy left.
				pieces = append(pieces, piece{start: p, end: end, bits: b,
					k: c.quantize(c.dequantize(k, r.bits), b), v: c.quantize(c.dequantize(v, r.bits), b)})
				if r.bits == 16 {
					c.stats.Quantized += end - p
				} else {
					c.stats.Requantized += end - p
				}
			} else {
				pieces = append(pieces, piece{start: p, end: end, bits: b, k: k, v: v})
			}
			p = end
		}
	}
	for p := c.tailStart; p < q8Cut; {
		b, zoneEnd := target(p)
		end := min(zoneEnd, q8Cut)
		k := sliceTokens(c.keys, p-c.tailBase, end-c.tailBase)
		v := sliceTokens(c.values, p-c.tailBase, end-c.tailBase)
		if b == 16 {
			pieces = append(pieces, piece{start: p, end: end, bits: 16, k: [3]*mlx.Array{k}, v: [3]*mlx.Array{v}})
			c.stats.Pinned += end - p
		} else {
			pieces = append(pieces, piece{start: p, end: end, bits: b, k: c.quantize(k, b), v: c.quantize(v, b)})
			c.stats.Quantized += end - p
		}
		p = end
	}
	if c.tailStart < q8Cut {
		c.tailStart = q8Cut
		c.compactTail()
	}

	// Join neighbours of equal precision so attention dequantizes one run
	// per tier between pinned ranges.
	var runs []*tieredRun
	var reused []*tieredRun
	for i := 0; i < len(pieces); {
		j := i + 1
		for j < len(pieces) && pieces[j].bits == pieces[i].bits {
			j++
		}
		if j == i+1 && pieces[i].run != nil {
			runs = append(runs, pieces[i].run)
			reused = append(reused, pieces[i].run)
			i = j
			continue
		}
		r := newTieredRun(pieces[i].start, pieces[j-1].end, pieces[i].bits)
		for a := range 3 {
			var ks, vs []*mlx.Array
			for _, p := range pieces[i:j] {
				pk, pv := p.k[a], p.v[a]
				if p.run != nil {
					pk, pv = p.run.k[a], p.run.v[a]
				}
				if pk != nil {
					ks, vs = append(ks, pk), append(vs, pv)
				}
			}
			switch len(ks) {
			case 0:
			case 1:
				r.k[a], r.v[a] = copyTokens(ks[0]), copyTokens(vs[0])
			default:
				r.k[a], r.v[a] = mlx.Concatenate(ks, 2), mlx.Concatenate(vs, 2)
			}
		}
		r.scope.Attach(r.arrays()...)
		runs = append(runs, r)
		i = j
	}
	for _, r := range c.runs {
		if !slices.Contains(reused, r) {
			r.release()
		}
	}
	c.runs = runs
}

// enforceBudget enforces an O(1) memory cap (c.cls.BudgetBytes) by first
// demoting older tail blocks if needed, then demoting non-sink/non-pinned runs
// to FloorBits, and finally evicting lowest-salience runs (ambient noise first)
// while preserving attention sinks [0, SinkTokens), pinned runs, and the recent
// bf16 tail. When c.cls == nil or BudgetBytes <= 0 this is never called.
func (c *TieredKVCache) enforceBudget() {
	if c.cls == nil || c.cls.BudgetBytes <= 0 || c.TotalBytes() <= c.cls.BudgetBytes {
		return
	}
	// Step 1: if the bf16 tail holds older complete blocks beyond Recent, push
	// them into quantized runs first (also flush any complete tail blocks when
	// tail alone exceeds budget).
	c.demote()
	if c.TotalBytes() <= c.cls.BudgetBytes {
		return
	}
	// If the bf16 tail still holds more than one Block of tokens and we are over
	// budget, quantize the head of the tail down to keep at most cfg.Block recent
	// tokens in bf16.
	keepTail := max(c.cfg.Block, 1)
	if c.keys != nil && c.offset-c.tailStart > keepTail {
		cut := ((c.offset - keepTail) / c.cfg.Block) * c.cfg.Block
		if cut > c.tailStart {
			k := sliceTokens(c.keys, 0, cut-c.tailBase)
			v := sliceTokens(c.values, 0, cut-c.tailBase)
			r := newTieredRun(c.tailStart, cut, c.cfg.FloorBits)
			r.k = c.quantize(k, c.cfg.FloorBits)
			r.v = c.quantize(v, c.cfg.FloorBits)
			r.scope.Attach(r.arrays()...)
			c.runs = append(c.runs, r)
			c.tailStart = cut
			c.compactTail()
		}
	}
	if c.TotalBytes() <= c.cls.BudgetBytes {
		return
	}
	// Step 2: aggressively demote non-sink, non-pinned runs above FloorBits down
	// to FloorBits (ambient-noise and lowest-salience first).
	sinkEnd := c.cls.SinkTokens
	for c.TotalBytes() > c.cls.BudgetBytes {
		victim := -1
		victimScore := 0.0
		for i, r := range c.runs {
			if r.bits <= c.cfg.FloorBits || r.end <= sinkEnd {
				continue
			}
			if r.bits == 16 && c.pins != nil {
				if pinned, _ := c.pins.Run(r.start, r.end); pinned {
					continue
				}
			}
			sc := c.cls.RangeSalience(r.start, r.end)
			if victim < 0 || sc < victimScore {
				victim, victimScore = i, sc
			}
		}
		if victim < 0 {
			break
		}
		r := c.runs[victim]
		// Preserve any leading sink tokens inside r.
		if r.start < sinkEnd && r.end > sinkEnd {
			sk, sv := r.slice(r.start, sinkEnd)
			sinkRun := newTieredRun(r.start, sinkEnd, r.bits)
			for a := range 3 {
				if sk[a] != nil {
					sinkRun.k[a], sinkRun.v[a] = copyTokens(sk[a]), copyTokens(sv[a])
				}
			}
			sinkRun.scope.Attach(sinkRun.arrays()...)

			rk, rv := r.slice(sinkEnd, r.end)
			dem := newTieredRun(sinkEnd, r.end, c.cfg.FloorBits)
			dem.k = c.quantize(c.dequantize(rk, r.bits), c.cfg.FloorBits)
			dem.v = c.quantize(c.dequantize(rv, r.bits), c.cfg.FloorBits)
			dem.scope.Attach(dem.arrays()...)
			c.stats.Requantized += r.end - sinkEnd
			r.release()
			c.runs = slices.Replace(c.runs, victim, victim+1, sinkRun, dem)
		} else {
			dem := newTieredRun(r.start, r.end, c.cfg.FloorBits)
			dem.k = c.quantize(c.dequantize(r.k, r.bits), c.cfg.FloorBits)
			dem.v = c.quantize(c.dequantize(r.v, r.bits), c.cfg.FloorBits)
			dem.scope.Attach(dem.arrays()...)
			c.stats.Requantized += r.end - r.start
			r.release()
			c.runs[victim] = dem
		}
	}
	if c.TotalBytes() <= c.cls.BudgetBytes {
		return
	}
	// Step 3: evict lowest-salience non-sink, non-pinned runs (splitting off
	// sink tokens or a single block if needed) until within budget.
	for c.TotalBytes() > c.cls.BudgetBytes {
		victim := -1
		victimScore := 0.0
		for i, r := range c.runs {
			if r.end <= sinkEnd {
				continue
			}
			if r.bits == 16 && c.pins != nil {
				if pinned, _ := c.pins.Run(r.start, r.end); pinned {
					continue
				}
			}
			sc := c.cls.RangeSalience(r.start, r.end)
			if victim < 0 || sc < victimScore {
				victim, victimScore = i, sc
			}
		}
		if victim < 0 {
			break
		}
		r := c.runs[victim]
		evictStart := max(r.start, sinkEnd)
		// Evict one block at a time from a large run so we don't drop more
		// history than required to meet the O(1) budget.
		evictEnd := min(r.end, evictStart+max(c.cfg.Block, 1))
		var repl []*tieredRun
		if evictStart > r.start {
			k, v := r.slice(r.start, evictStart)
			head := newTieredRun(r.start, evictStart, r.bits)
			for a := range 3 {
				if k[a] != nil {
					head.k[a], head.v[a] = copyTokens(k[a]), copyTokens(v[a])
				}
			}
			head.scope.Attach(head.arrays()...)
			repl = append(repl, head)
		}
		if evictEnd < r.end {
			k, v := r.slice(evictEnd, r.end)
			tail := newTieredRun(evictEnd, r.end, r.bits)
			for a := range 3 {
				if k[a] != nil {
					tail.k[a], tail.v[a] = copyTokens(k[a]), copyTokens(v[a])
				}
			}
			tail.scope.Attach(tail.arrays()...)
			repl = append(repl, tail)
		}
		c.cls.RecordEviction(evictStart, evictEnd)
		r.release()
		c.runs = slices.Replace(c.runs, victim, victim+1, repl...)
	}
}

// copyTokens makes a run's own copy of a (possibly sliced) array, so a run
// never keeps the buffer it was cut from alive.
func copyTokens(a *mlx.Array) *mlx.Array {
	if a.Dim(0) == 1 && a.Dim(1) == 1 {
		// A token slice of a single-head buffer is row contiguous, which
		// Contiguous would return as a view.
		return mlx.Concatenate([]*mlx.Array{a, sliceTokens(a, 0, 0)}, 2)
	}
	return mlx.Contiguous(a, false)
}

// compactTail drops the demoted head of the bf16 buffer.
func (c *TieredKVCache) compactTail() {
	shift := c.tailStart - c.tailBase
	if c.keys == nil || shift <= 0 {
		return
	}
	c.copyOutLazy(func(s *tieredSnapshot) bool { return s.tailStart < c.tailStart })
	if c.tailStart >= c.offset {
		c.scope.Close()
		c.keys, c.values = nil, nil
		c.tailBase = c.tailStart
		return
	}
	end := c.keys.Dim(2)
	c.keys.Set(mlx.Contiguous(sliceTokens(c.keys, shift, end), false))
	c.values.Set(mlx.Contiguous(sliceTokens(c.values, shift, end), false))
	c.tailBase = c.tailStart
}

func (c *TieredKVCache) State() []*mlx.Array {
	var state []*mlx.Array
	for _, r := range c.runs {
		state = append(state, r.arrays()...)
	}
	if c.keys != nil && c.offset > c.tailStart {
		state = append(state, sliceTokens(c.keys, c.tailStart-c.tailBase, c.offset-c.tailBase),
			sliceTokens(c.values, c.tailStart-c.tailBase, c.offset-c.tailBase))
	}
	return state
}

// TierBytes reports the stored tokens and bytes per precision (16 = bf16).
// The bf16 entry counts the allocated tail buffer, including its spare
// capacity.
func (c *TieredKVCache) TierBytes() map[int]TierUsage {
	out := map[int]TierUsage{}
	for _, r := range c.runs {
		u := out[r.bits]
		u.Tokens += r.end - r.start
		u.Bytes += r.bytes()
		out[r.bits] = u
	}
	if c.keys != nil {
		u := out[16]
		u.Tokens += c.offset - c.tailStart
		u.Bytes += int64(c.keys.NumBytes() + c.values.NumBytes())
		out[16] = u
	}
	return out
}

// TierUsage is one precision's share of a cache.
type TierUsage struct {
	Tokens int
	Bytes  int64
}

func (c *TieredKVCache) PrepareSnapshots(offsets []int) { c.snapshots.prepare(c.offset, offsets) }
func (c *TieredKVCache) TakeSnapshots() []Snapshot      { return c.snapshots.take() }

// Snapshot captures the whole state at the current offset; fromOffset only
// rules out an empty edge (see tieredSnapshot).
func (c *TieredKVCache) Snapshot(fromOffset int) Snapshot {
	if c.offset <= fromOffset {
		return nil
	}
	return c.lazySnapshot(c.offset)
}

// tieredSnapshot is the whole state of a TieredKVCache at offset: its
// quantized runs (shared with the cache, which never changes a run in
// place), the bf16 tail [tailStart, offset) and the pin state. Tiers depend
// on the whole history, so the state is not sliceable by position: like a
// sliding window's, a child snapshot supersedes its parent (Merge) and Split
// leaves the parent without one.
//
// The tail starts lazy: it is read from the issuing cache's buffer, which
// copies it out (copyOut) before it overwrites, shifts or drops those slots.
// Capturing therefore copies nothing, which keeps the per-token captures of
// speculative decoding cheap.
type tieredSnapshot struct {
	offset, tailStart int
	runs              []*tieredRun

	tailK, tailV *mlx.Array // owned copy of the tail once copied out
	scope        *mlx.Scope
	cache        *TieredKVCache // issuer while the tail is lazy

	pins *pinCheckpoint
	hard *hardCheckpoint

	heads, headDim int
	dtype          mlx.DType

	onMaterialize func(delta int)
}

// lazySnapshot captures the state at o, at or after the start of the latest
// update (runs final, tail live up to o).
func (c *TieredKVCache) lazySnapshot(o int) Snapshot {
	if o <= 0 || o < c.tailStart || o > c.offset {
		return nil
	}
	s := &tieredSnapshot{
		offset: o, tailStart: c.tailStart, runs: retainRuns(c.runs), scope: mlx.NewScope(),
		heads: c.heads, headDim: c.headDim, dtype: c.dtype,
	}
	if c.pins != nil {
		s.pins = c.pins.checkpoint(o)
	}
	if c.hard != nil {
		s.hard = c.hard.checkpoint(o)
	}
	if o > c.tailStart {
		s.cache = c
		c.lazySnaps = append(c.lazySnaps, s)
	}
	return s
}

// liveTail returns the snapshot's tail as views of its issuer's buffer.
func (s *tieredSnapshot) liveTail() (k, v *mlx.Array) {
	c := s.cache
	return sliceTokens(c.keys, s.tailStart-c.tailBase, s.offset-c.tailBase),
		sliceTokens(c.values, s.tailStart-c.tailBase, s.offset-c.tailBase)
}

func (s *tieredSnapshot) copyOut() {
	c := s.cache
	if c == nil {
		return
	}
	copies := mlx.ScopedAsyncEval(func() []*mlx.Array {
		k, v := s.liveTail()
		return []*mlx.Array{copyTokens(k), copyTokens(v)}
	})
	s.scope.Attach(copies...)
	s.tailK, s.tailV = copies[0], copies[1]
	c.dropLazy(s)
	s.cache = nil
	if s.onMaterialize != nil {
		s.onMaterialize(s.tailK.NumBytes() + s.tailV.NumBytes())
		s.onMaterialize = nil
	}
}

// Size charges the runs in full although the live cache may still share
// them (conservative), plus the owned tail.
func (s *tieredSnapshot) Size() int {
	n := 0
	for _, r := range s.runs {
		n += int(r.bytes())
	}
	if s.tailK != nil {
		n += s.tailK.NumBytes() + s.tailV.NumBytes()
	}
	return n
}

func (s *tieredSnapshot) pendingBytes() int {
	if s.cache == nil {
		return 0
	}
	return int(s.cache.cfg.TokenBytes(16, s.heads, s.headDim)) * (s.offset - s.tailStart)
}

func (s *tieredSnapshot) SetMaterializeHook(fn func(delta int)) { s.onMaterialize = fn }

// WholeState marks tieredSnapshot as a self-contained whole-state snapshot at
// its offset (not edge-local), so attachCapturedSnapshots keeps it directly
// without clipping [0, startOffset) via Split.
func (s *tieredSnapshot) WholeState() bool { return true }

func (s *tieredSnapshot) Close() {
	releaseRuns(s.runs)
	s.runs = nil
	s.scope.Close()
	s.tailK, s.tailV = nil, nil
	if s.cache != nil {
		s.cache.dropLazy(s)
		s.cache = nil
	}
	if s.pins != nil {
		s.pins.release()
		s.pins = nil
	}
	s.hard = nil
}

func (c *TieredKVCache) dropLazy(s *tieredSnapshot) {
	if i := slices.Index(c.lazySnaps, s); i >= 0 {
		c.lazySnaps = slices.Delete(c.lazySnaps, i, i+1)
	}
}

// copyOutLazy copies out the lazy snapshots that match (all for nil).
func (c *TieredKVCache) copyOutLazy(match func(*tieredSnapshot) bool) {
	for _, s := range slices.Clone(c.lazySnaps) {
		if match == nil || match(s) {
			s.copyOut()
		}
	}
}

// Restore brings the cache to target: from its live state (snapshot nil;
// tokens already demoted stay at their precision), or by replacing it with
// a snapshot's state and rewinding that to target.
func (c *TieredKVCache) Restore(snapshot Snapshot, target int) bool {
	if target < 0 {
		return false
	}
	if snapshot != nil {
		s, ok := snapshot.(*tieredSnapshot)
		if !ok || target > s.offset || (s.pins == nil) != (c.pins == nil) || (s.hard == nil) != (c.hard == nil) || (c.heads != 0 && c.heads != s.heads) {
			return false
		}
		c.restoreSnapshot(s)
		snapshot = nil
	}
	if target > c.offset {
		return false
	}
	if c.pins != nil {
		c.pins.Truncate(target)
	}
	if c.hard != nil {
		c.hard.Truncate(target)
	}
	if c.cls != nil {
		c.cls.Truncate(target)
	}
	if target >= c.tailStart {
		c.offset = target
		return true
	}
	// Cut the quantized runs at target and drop the bf16 tail.
	c.copyOutLazy(nil)
	var runs []*tieredRun
	for _, r := range c.runs {
		switch {
		case r.end <= target:
			runs = append(runs, r)
		case r.start >= target:
			r.release()
		default:
			k, v := r.slice(r.start, target)
			cut := newTieredRun(r.start, target, r.bits)
			for a := range 3 {
				if k[a] != nil {
					cut.k[a], cut.v[a] = copyTokens(k[a]), copyTokens(v[a])
				}
			}
			cut.scope.Attach(cut.arrays()...)
			mlx.AsyncEval(cut.arrays()...)
			r.release()
			runs = append(runs, cut)
		}
	}
	c.runs = runs
	c.scope.Close()
	c.keys, c.values = nil, nil
	c.offset, c.tailBase, c.tailStart = target, target, target
	return true
}

// restoreSnapshot replaces the cache's state with s's.
func (c *TieredKVCache) restoreSnapshot(s *tieredSnapshot) {
	if c.heads == 0 {
		c.heads, c.headDim, c.dtype = s.heads, s.headDim, s.dtype
	}
	runs := retainRuns(s.runs)
	releaseRuns(c.runs)
	c.runs = runs
	if c.pins != nil {
		c.pins.restore(s.pins)
	}
	if c.hard != nil {
		c.hard.restore(s.hard)
	}
	if s.cache == c {
		// The tail is still in the live buffer at [tailStart, offset), as
		// a lazy snapshot's slots are never overwritten or shifted.
		c.tailStart, c.offset = s.tailStart, s.offset
		return
	}
	c.copyOutLazy(nil)
	c.scope.Close()
	c.keys, c.values = nil, nil
	c.offset, c.tailBase, c.tailStart = s.tailStart, s.tailStart, s.tailStart
	if s.offset == s.tailStart {
		return
	}
	mlx.Scoped(func() {
		k, v := s.tailK, s.tailV
		if s.cache != nil {
			k, v = s.liveTail() // a peer's lazy snapshot
		}
		c.appendTail(k, v)
	})
}

// Merge keeps the child: it holds the whole state at the later offset.
func (c *TieredKVCache) Merge(parent, child Snapshot) Snapshot {
	if parent != nil {
		parent.Close()
	}
	return child
}

// Split divides a whole-state tiered snapshot at offset `at`, returning a
// valid parent snapshot for [0, at) while keeping the child snapshot for
// [0, s.offset). Runs are shared by reference where possible and at most one
// straddling quantized run is sliced. Preserving the parent snapshot prevents
// trie splits on multi-turn tool-call divergence from losing KV cache state.
func (c *TieredKVCache) Split(snapshot Snapshot, at int) (Snapshot, Snapshot) {
	if snapshot == nil {
		return nil, nil
	}
	s, ok := snapshot.(*tieredSnapshot)
	if !ok {
		return nil, snapshot
	}
	if at <= 0 {
		return nil, snapshot
	}
	if at >= s.offset {
		return snapshot, nil
	}
	parent := &tieredSnapshot{
		offset:  at,
		scope:   mlx.NewScope(),
		heads:   s.heads,
		headDim: s.headDim,
		dtype:   s.dtype,
		pins:    s.pins.clip(at),
		hard:    s.hard.clip(at),
	}
	if at >= s.tailStart {
		parent.tailStart = s.tailStart
		parent.runs = retainRuns(s.runs)
		if at > s.tailStart {
			if s.cache != nil {
				parent.cache = s.cache
				s.cache.lazySnaps = append(s.cache.lazySnaps, parent)
			} else if s.tailK != nil {
				n := at - s.tailStart
				copies := mlx.ScopedAsyncEval(func() []*mlx.Array {
					return []*mlx.Array{
						copyTokens(sliceTokens(s.tailK, 0, n)),
						copyTokens(sliceTokens(s.tailV, 0, n)),
					}
				})
				parent.scope.Attach(copies...)
				parent.tailK, parent.tailV = copies[0], copies[1]
			}
		}
		return parent, snapshot
	}
	parent.tailStart = at
	var runs []*tieredRun
	for _, r := range s.runs {
		switch {
		case r.end <= at:
			r.retain()
			runs = append(runs, r)
		case r.start >= at:
		default:
			cut := newTieredRun(r.start, at, r.bits)
			var idxs []int
			copies := mlx.ScopedAsyncEval(func() []*mlx.Array {
				k, v := r.slice(r.start, at)
				var out []*mlx.Array
				for a := range 3 {
					if k[a] != nil {
						idxs = append(idxs, a)
						out = append(out, copyTokens(k[a]), copyTokens(v[a]))
					}
				}
				return out
			})
			for i, a := range idxs {
				cut.k[a], cut.v[a] = copies[2*i], copies[2*i+1]
			}
			cut.scope.Attach(cut.arrays()...)
			runs = append(runs, cut)
		}
	}
	parent.runs = runs
	return parent, snapshot
}

func (c *TieredKVCache) Free() {
	c.copyOutLazy(nil)
	releaseRuns(c.runs)
	c.runs = nil
	c.scope.Close()
	c.keys, c.values = nil, nil
	c.offset, c.tailBase, c.tailStart = 0, 0, 0
	c.snapshots = pendingSnapshots{}
	if c.pins != nil {
		c.pins.Truncate(0)
	}
	if c.hard != nil {
		c.hard.Truncate(0)
	}
}

// Batch lets several requests' tiered caches share a forward; each row
// keeps its own tiers.
func (c *TieredKVCache) Batch(rows []Cache) (Layer, error) {
	for i, r := range rows {
		if _, ok := r.(*TieredKVCache); !ok {
			return nil, fmt.Errorf("tiered KV: row %d cache is %T", i, r)
		}
	}
	return &attentionBatch{batchedLayer{rows: rows}}, nil
}

// estimateBytes is the live size of a cache holding tokens tokens, streamed
// one at a time, plus a second bf16 tail for growth copies.
func (c *TieredKVCache) estimateBytes(tokens int) int64 {
	var n int64
	for bits, count := range c.cfg.TierCounts(tokens) {
		n += int64(count) * c.cfg.TokenBytes(bits, c.heads, c.headDim)
		if bits == 16 {
			n += int64(count+c.step) * c.cfg.TokenBytes(16, c.heads, c.headDim)
		}
	}
	if c.pins != nil {
		// Worst case: the pin budget (or every token) held at bf16.
		pinned := tokens
		if m := c.pins.Max(); m > 0 {
			pinned = min(m, tokens)
		}
		n += int64(pinned) * (c.cfg.TokenBytes(16, c.heads, c.headDim) - c.cfg.TokenBytes(c.cfg.FloorBits, c.heads, c.headDim))
	}
	return n
}
