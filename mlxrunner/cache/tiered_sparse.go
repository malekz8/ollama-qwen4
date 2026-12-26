package cache

import (
	"math"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
)

// UpdateNoHistory advances the tiered cache (demote, append tail, snapshots)
// without eagerly materializing the full dequantized KV history. Sparse
// attention callers can then either call SparseAttendBlocks (which gathers and
// dequantizes only the selected blocks) or fall back to View().
func (c *TieredKVCache) UpdateNoHistory(_ *batch.Batch, keys, values *mlx.Array) {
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
	for _, o := range c.snapshots.scheduledIn(start, c.offset) {
		c.snapshots.captureReached(o, func(o int) Snapshot { return c.lazySnapshot(o) })
	}
}

// SparseAttendBlocks computes exact QSA block-sparse attention directly from
// tiered quantized runs by gathering only the selected blocks BEFORE
// dequantizing (inspired by FlashInfer PR #11147's expand+attend separation).
//
// Returns (out, true) when sparse gather-before-dequant is eligible and cheaper
// than full-history dequantization; otherwise returns (nil, false) so the
// caller falls back to full View() + IndexedBlockScaledDotProductAttention.
func (c *TieredKVCache) SparseAttendBlocks(
	q, blocks, queryEnds *mlx.Array,
	seqOffsets []int32,
	blockSize int,
	scale float32,
	force bool,
) (*mlx.Array, bool) {
	if len(c.runs) == 0 || c.keys == nil || blockSize <= 0 || (c.cls != nil && c.cls.evictedTokens > 0) {
		return nil, false
	}
	if q.Dim(0) != 1 || blocks.Dim(0) != 1 || len(seqOffsets) != 1 {
		return nil, false
	}
	L := q.Dim(2)
	S := blocks.Dim(2)
	if L <= 0 || S <= 0 || (!force && L > 8) {
		return nil, false
	}
	// Every run boundary must align to blockSize (true for Block=64, ratio=32).
	for _, r := range c.runs {
		if r.start%blockSize != 0 || r.end%blockSize != 0 {
			return nil, false
		}
	}
	if c.tailStart%blockSize != 0 {
		return nil, false
	}

	// Trailing incomplete blocks for all L queries must live inside the BF16 tail.
	minEnd := int(seqOffsets[0]) + 1
	minRemStart := (minEnd / blockSize) * blockSize
	if minRemStart < c.tailStart {
		return nil, false
	}

	// Count quantized tokens and distinct quantized tiers to verify cost savings.
	var hasQ8, hasQ4 bool
	quantToks := 0
	for _, r := range c.runs {
		switch r.bits {
		case 8:
			hasQ8 = true
			quantToks += r.end - r.start
		case 4:
			hasQ4 = true
			quantToks += r.end - r.start
		case 16:
		default:
			// Floor bits other than 4/8/16 (e.g. 2-bit): fall back cleanly.
			return nil, false
		}
	}
	quantTiers := 0
	if hasQ8 {
		quantTiers++
	}
	if hasQ4 {
		quantTiers++
	}
	if quantTiers == 0 {
		return nil, false
	}
	// Only take the sparse path when gathering+dequantizing selected blocks
	// touches strictly fewer tokens than dequantizing the whole quantized prefix.
	if !force && quantTiers*L*S*blockSize >= quantToks {
		return nil, false
	}

	totalBlocks := c.offset / blockSize
	if totalBlocks <= 0 {
		return nil, false
	}

	// Group all complete blocks [0, totalBlocks) into up to 3 tier banks:
	//   tier 0: BF16 (pinned runs + complete blocks in the live tail)
	//   tier 1: Q8
	//   tier 2: Q4
	type tierPieces struct {
		ks, vs [3][]*mlx.Array
		blocks int
	}
	var tiers [3]tierPieces
	blkTier := make([]int32, totalBlocks)
	blkLocal := make([]int32, totalBlocks)

	addRun := func(tid, startBlk, count int, k, v [3]*mlx.Array) {
		base := tiers[tid].blocks
		for i := range count {
			blkTier[startBlk+i] = int32(tid)
			blkLocal[startBlk+i] = int32(base + i)
		}
		tiers[tid].blocks += count
		tiers[tid].ks[0] = append(tiers[tid].ks[0], k[0])
		tiers[tid].vs[0] = append(tiers[tid].vs[0], v[0])
		if tid != 0 {
			tiers[tid].ks[1] = append(tiers[tid].ks[1], k[1])
			tiers[tid].ks[2] = append(tiers[tid].ks[2], k[2])
			tiers[tid].vs[1] = append(tiers[tid].vs[1], v[1])
			tiers[tid].vs[2] = append(tiers[tid].vs[2], v[2])
		}
	}

	for _, r := range c.runs {
		tid := 0
		if r.bits == 8 {
			tid = 1
		} else if r.bits == 4 {
			tid = 2
		}
		addRun(tid, r.start/blockSize, (r.end-r.start)/blockSize, r.k, r.v)
	}
	completeEnd := totalBlocks * blockSize
	if completeEnd > c.tailStart {
		tk := sliceTokens(c.keys, c.tailStart-c.tailBase, completeEnd-c.tailBase)
		tv := sliceTokens(c.values, c.tailStart-c.tailBase, completeEnd-c.tailBase)
		addRun(0, c.tailStart/blockSize, (completeEnd-c.tailStart)/blockSize, [3]*mlx.Array{tk}, [3]*mlx.Array{tv})
	}

	concatAxis2 := func(arrs []*mlx.Array) *mlx.Array {
		if len(arrs) == 1 {
			return arrs[0]
		}
		return mlx.Concatenate(arrs, 2)
	}

	// Flatten blocks [1, L, S] -> [LS] and map each block to (tier, localIdx).
	ls := L * S
	flatBlocks := blocks.Reshape(ls)
	zeroI := mlx.FromValue(0).AsType(mlx.DTypeInt32)
	negOneI := mlx.FromValue(-1).AsType(mlx.DTypeInt32)
	validBlk := flatBlocks.Greater(negOneI)
	safeBlocks := mlx.Where(validBlk, flatBlocks, zeroI)

	tierLUT := mlx.NewArrayInt32(blkTier, []int32{int32(totalBlocks)})
	localLUT := mlx.NewArrayInt32(blkLocal, []int32{int32(totalBlocks)})
	selTier := tierLUT.TakeAxis(safeBlocks, 0)   // [LS]
	selLocal := localLUT.TakeAxis(safeBlocks, 0) // [LS]

	H, D := c.heads, c.headDim
	var kSel, vSel *mlx.Array

	gatherAndDequant := func(tid int, bits int) (*mlx.Array, *mlx.Array) {
		tb := tiers[tid].blocks
		if tb == 0 {
			return nil, nil
		}
		inTier := selTier.Equal(mlx.FromValue(tid).AsType(mlx.DTypeInt32))
		mask := mlx.Where(validBlk, inTier, mlx.FromValue(false))
		safeLocal := mlx.Where(mask, selLocal, zeroI)

		gatherPart := func(arrs []*mlx.Array) *mlx.Array {
			full := concatAxis2(arrs) // [1, H, tb*blockSize, Dp]
			dp := full.Dim(3)
			blocked := full.Reshape(H, tb, blockSize, dp)
			taken := blocked.TakeAxis(safeLocal, 1) // [H, LS, blockSize, dp]
			return taken.Reshape(1, H, ls*blockSize, dp)
		}

		var kBF, vBF *mlx.Array
		if tid == 0 {
			kBF = gatherPart(tiers[0].ks[0])
			vBF = gatherPart(tiers[0].vs[0])
		} else {
			kw := gatherPart(tiers[tid].ks[0])
			ks := gatherPart(tiers[tid].ks[1])
			kb := gatherPart(tiers[tid].ks[2])
			kBF = mlx.Dequantize(kw, ks, kb, c.cfg.GroupSize, bits, "affine", nil).AsType(c.dtype)

			vw := gatherPart(tiers[tid].vs[0])
			vs := gatherPart(tiers[tid].vs[1])
			vb := gatherPart(tiers[tid].vs[2])
			vBF = mlx.Dequantize(vw, vs, vb, c.cfg.GroupSize, bits, "affine", nil).AsType(c.dtype)
		}
		// Apply [1, 1, LS, 1, 1] mask -> [1, H, LS*blockSize, D]
		m4 := mask.Reshape(1, 1, ls, 1, 1)
		zero := mlx.Zeros(c.dtype, 1)
		kMasked := mlx.Where(m4, kBF.Reshape(1, H, ls, blockSize, D), zero).Reshape(1, H, ls*blockSize, D)
		vMasked := mlx.Where(m4, vBF.Reshape(1, H, ls, blockSize, D), zero).Reshape(1, H, ls*blockSize, D)
		return kMasked, vMasked
	}

	for _, spec := range []struct{ tid, bits int }{{0, 16}, {1, 8}, {2, 4}} {
		kt, vt := gatherAndDequant(spec.tid, spec.bits)
		if kt == nil {
			continue
		}
		if kSel == nil {
			kSel, vSel = kt, vt
		} else {
			kSel = kSel.Add(kt)
			vSel = vSel.Add(vt)
		}
	}

	// Reshape gathered selected blocks to [L, H, S*blockSize, D].
	selLen := S * blockSize
	kRows := kSel.Reshape(H, L, selLen, D).Transpose(1, 0, 2, 3)
	vRows := vSel.Reshape(H, L, selLen, D).Transpose(1, 0, 2, 3)

	// Build additive attention mask for the S*blockSize selected tokens:
	// 0 where blocks[0, i, s] >= 0, -inf otherwise.
	negInf := float32(math.Inf(-1))
	blkValidTile := mlx.BroadcastTo(
		blocks.Reshape(L, 1, S, 1).Greater(negOneI),
		int32(L), 1, int32(S), int32(blockSize),
	).Reshape(L, 1, 1, selLen)
	mask := mlx.Where(blkValidTile, mlx.FromValue(float32(0)), mlx.FromValue(negInf))

	// Append the trailing incomplete block window [minRemStart, c.offset) from
	// the live BF16 tail. Each query i attends only to its own incomplete block
	// [floor(qEnd_i / blockSize) * blockSize, qEnd_i).
	remLen := c.offset - minRemStart
	if remLen > 0 {
		remK := sliceTokens(c.keys, minRemStart-c.tailBase, c.offset-c.tailBase)   // [1, H, remLen, D]
		remV := sliceTokens(c.values, minRemStart-c.tailBase, c.offset-c.tailBase) // [1, H, remLen, D]
		if L > 1 {
			remK = mlx.BroadcastTo(remK, int32(L), int32(H), int32(remLen), int32(D))
			remV = mlx.BroadcastTo(remV, int32(L), int32(H), int32(remLen), int32(D))
		}
		kRows = mlx.Concatenate([]*mlx.Array{kRows, remK}, 2)
		vRows = mlx.Concatenate([]*mlx.Array{vRows, remV}, 2)

		// Per-row trailing mask built on host (L <= 8, remLen <= 40 -> tiny).
		remMask := make([]float32, L*remLen)
		base := int(seqOffsets[0])
		for i := range L {
			qEnd := base + i + 1
			remStart := (qEnd / blockSize) * blockSize
			for j := range remLen {
				pos := minRemStart + j
				if pos >= remStart && pos < qEnd {
					remMask[i*remLen+j] = 0
				} else {
					remMask[i*remLen+j] = negInf
				}
			}
		}
		remMaskArr := mlx.FromValues(remMask, L, 1, 1, remLen)
		mask = mlx.Concatenate([]*mlx.Array{mask, remMaskArr}, 3)
	}

	// MLX's sdpa_vector kernel expects B=1 with an array mask; dispatch one
	// B=1 FastSDPA per query row (L=1 is a single call, L<=8 reuses the
	// already-gathered kRows/vRows without re-dequantizing).
	if L == 1 {
		return mlx.FastScaledDotProductAttention(q, kRows, vRows, scale, mlx.FastSDPANoWindow, "array", mask.AsType(q.DType())), true
	}
	outs := make([]*mlx.Array, L)
	for i := range L {
		qi := q.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(i, i+1), mlx.Slice())
		ki := kRows.Slice(mlx.Slice(i, i+1), mlx.Slice(), mlx.Slice(), mlx.Slice())
		vi := vRows.Slice(mlx.Slice(i, i+1), mlx.Slice(), mlx.Slice(), mlx.Slice())
		mi := mask.Slice(mlx.Slice(i, i+1), mlx.Slice(), mlx.Slice(), mlx.Slice()).AsType(q.DType())
		outs[i] = mlx.FastScaledDotProductAttention(qi, ki, vi, scale, mlx.FastSDPANoWindow, "array", mi)
	}
	return mlx.Concatenate(outs, 2), true
}
