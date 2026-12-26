package cache

// HardBlocks tracks generated token positions where the speculative drafter
// (MTP) was rejected by the target model. A TieredKVCache attached to a
// HardBlocks keeps any block whose MTP rejection rate meets or exceeds the
// configured threshold at >= 8-bit precision instead of demoting it to 4-bit
// (or FloorBits), while easy/accepted blocks demote normally.
//
// Storing 1 byte per token (0 = prompt/unscored, 1 = MTP-accepted, 2 = MTP-rejected)
// uses ~64 KB at 64K context, stays exact across arbitrary rewinds/snapshots,
// and keeps TieredKVCache demotion block-aligned so MLX run counts never fragment.
const (
	specUnscored uint8 = 0
	specAccepted uint8 = 1
	specRejected uint8 = 2
)

type HardBlocks struct {
	blockSize int
	threshold float64 // fraction in (0, 1]; block stays >= q8 when rejected/scored >= threshold
	tokens    []uint8
}

// NewHardBlocks creates a per-sequence MTP-rejection tracker shared across
// that sequence's TieredKVCache layers. Returns nil if threshold <= 0.
func NewHardBlocks(blockSize int, threshold float64) *HardBlocks {
	if blockSize < 1 || threshold <= 0 || threshold > 1 {
		return nil
	}
	return &HardBlocks{blockSize: blockSize, threshold: threshold}
}

// Threshold returns the configured rejection-rate threshold.
func (h *HardBlocks) Threshold() float64 {
	if h == nil {
		return 0
	}
	return h.threshold
}

// Record marks [start, start+accepted) as MTP-accepted tokens and, when
// hasNext is true, marks position start+accepted as either MTP-rejected
// (residual correction) or MTP-accepted (bonus/rough-cap token).
func (h *HardBlocks) Record(start, accepted int, hasNext, rejectedNext bool) {
	if h == nil || start < 0 {
		return
	}
	end := start + accepted
	if hasNext {
		end++
	}
	if end <= 0 {
		return
	}
	if len(h.tokens) < end {
		// Reallocate with growth headroom; never mutate a shared snapshot prefix
		// in place past its cap by detaching when cap > len.
		grown := make([]uint8, end, max(end, len(h.tokens)*2))
		copy(grown, h.tokens)
		h.tokens = grown
	} else {
		// Copy-on-write safety in case a snapshot shares the backing array.
		cp := make([]uint8, len(h.tokens))
		copy(cp, h.tokens)
		h.tokens = cp
	}
	for i := 0; i < accepted; i++ {
		h.tokens[start+i] = specAccepted
	}
	if hasNext {
		if rejectedNext {
			h.tokens[start+accepted] = specRejected
		} else {
			h.tokens[start+accepted] = specAccepted
		}
	}
}

// Truncate discards tracked token flags at or after offset.
func (h *HardBlocks) Truncate(offset int) {
	if h == nil {
		return
	}
	if offset < 0 {
		offset = 0
	}
	if offset < len(h.tokens) {
		h.tokens = h.tokens[:offset:offset]
	}
}

// isHardBlock reports whether block b ([b*blockSize, (b+1)*blockSize)) has an
// MTP rejection rate >= h.threshold. Prompt-only blocks (0 scored tokens) are
// not marked hard so system/user pinning and normal age tiers govern them.
func (h *HardBlocks) isHardBlock(b int) bool {
	if h == nil || b < 0 {
		return false
	}
	lo := b * h.blockSize
	if lo >= len(h.tokens) {
		return false
	}
	hi := min(lo+h.blockSize, len(h.tokens))
	var scored, rejected int
	for _, s := range h.tokens[lo:hi] {
		switch s {
		case specAccepted:
			scored++
		case specRejected:
			scored++
			rejected++
		}
	}
	if scored == 0 {
		return false
	}
	return float64(rejected) >= h.threshold*float64(scored)
}

// Run returns whether position p lies in a hard block (which should stay at
// >= 8-bit) and the end of the maximal contiguous range within [p, limit)
// sharing that status.
func (h *HardBlocks) Run(p, limit int) (keepQ8 bool, end int) {
	if h == nil || p >= limit {
		return false, limit
	}
	b := p / h.blockSize
	keepQ8 = h.isHardBlock(b)
	for {
		next := (b + 1) * h.blockSize
		if next >= limit {
			return keepQ8, limit
		}
		b++
		if h.isHardBlock(b) != keepQ8 {
			return keepQ8, next
		}
	}
}

// Stats returns counts of scored tokens, MTP-rejected tokens, and hard blocks.
func (h *HardBlocks) Stats() (scored, rejected, hardBlocks int) {
	if h == nil {
		return 0, 0, 0
	}
	for _, s := range h.tokens {
		switch s {
		case specAccepted:
			scored++
		case specRejected:
			scored++
			rejected++
		}
	}
	nBlocks := (len(h.tokens) + h.blockSize - 1) / h.blockSize
	for b := range nBlocks {
		if h.isHardBlock(b) {
			hardBlocks++
		}
	}
	return scored, rejected, hardBlocks
}

type hardCheckpoint struct {
	tokens []uint8
}

func (h *HardBlocks) checkpoint(offset int) *hardCheckpoint {
	if h == nil {
		return nil
	}
	n := min(len(h.tokens), max(offset, 0))
	// Seal capacity so later appends to h.tokens cannot overwrite the checkpoint.
	if n > 0 {
		h.tokens = h.tokens[:len(h.tokens):len(h.tokens)]
	}
	return &hardCheckpoint{tokens: h.tokens[:n:n]}
}

func (h *HardBlocks) restore(cp *hardCheckpoint) {
	if h == nil || cp == nil {
		return
	}
	cpTokens := make([]uint8, len(cp.tokens))
	copy(cpTokens, cp.tokens)
	h.tokens = cpTokens
}

func (cp *hardCheckpoint) clip(offset int) *hardCheckpoint {
	if cp == nil {
		return nil
	}
	n := min(len(cp.tokens), max(offset, 0))
	return &hardCheckpoint{tokens: cp.tokens[:n:n]}
}

// RecordSpeculation updates the shared HardBlocks tracker on a sequence's
// caches (if any layer is a TieredKVCache with HardBlocks attached).
func RecordSpeculation(caches []Cache, start, accepted int, hasNext, rejectedNext bool) {
	for _, c := range caches {
		t, ok := c.(*TieredKVCache)
		if !ok || t.hard == nil {
			continue
		}
		t.hard.Record(start, accepted, hasNext, rejectedNext)
		return
	}
}
