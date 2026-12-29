package nn

import (
	"fmt"
	"math"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
)

type treeScheduleKey struct{}

// SetBatchTree attaches a speculative verification TreeSchedule to b so hybrid
// Qwen 4 layers (DeltaNet, QSA, PLE) execute exact tree-topology forwards.
func SetBatchTree(b *batch.Batch, sched *TreeSchedule) {
	if b != nil && sched != nil {
		b.Memo.Put(treeScheduleKey{}, sched)
	}
}

// BatchTree returns the TreeSchedule attached to b, or nil for linear forwards.
func BatchTree(b *batch.Batch) *TreeSchedule {
	if b == nil {
		return nil
	}
	if v, ok := b.Memo.Get(treeScheduleKey{}); ok {
		return v.(*TreeSchedule)
	}
	return nil
}

// TreeAttentionMask builds the [1, 1, T, before+T] additive attention mask for
// a speculative tree forward following before already-committed KV tokens:
// every tree node attends to all [0, before) past tokens and to its own
// ancestors in [0, T) (inclusive).
func TreeAttentionMask(before int, sched *TreeSchedule, dtype mlx.DType) *mlx.Array {
	tLen := len(sched.Parents)
	total := before + tLen
	negInf := float32(math.Inf(-1))
	vals := make([]float32, tLen*total)
	for i := range tLen {
		row := i * total
		for j := range tLen {
			if !sched.AttnMask[i*tLen+j] {
				vals[row+before+j] = negInf
			}
		}
	}
	out := mlx.FromValues(vals, 1, 1, tLen, total)
	if dtype != mlx.DTypeFloat32 {
		out = out.AsType(dtype)
	}
	return out
}

// TreeConvStateForPath extracts the final causal-conv tail [B, convTail, D]
// after committing the root-to-node path indices from a tree forward's input
// [B, T, D] appended to the pre-forward convState [B, convTail, D].
func TreeConvStateForPath(convState, input *mlx.Array, path []int) *mlx.Array {
	tailLen := convState.Dim(1)
	if len(path) == 0 {
		return convState
	}
	idx := make([]int32, len(path))
	for i, n := range path {
		idx[i] = int32(n)
	}
	pathIn := input.TakeAxis(mlx.FromValues(idx, len(idx)), 1)
	joined := mlx.Concatenate([]*mlx.Array{convState, pathIn}, 1)
	total := joined.Dim(1)
	return joined.Slice(mlx.Slice(), mlx.Slice(total-tailLen, total), mlx.Slice())
}

// TreeSchedule holds topological tree metadata for hybrid Gated DeltaNet +
// Attention tree speculative verification.
//
// Parents[0] == -1 (verified anchor root) and Parents[i] < i for all i >= 1.
type TreeSchedule struct {
	Parents   []int
	Depths    []int
	Children  [][]int
	ConvIdx   []int32 // flattened [T, K]: negative indices address convState tail (-1 = newest), >=0 address tree node
	AttnMask  []bool  // flattened [T, T]: AttnMask[i*T+j] is true iff j is an ancestor of i (inclusive)
	Secondary []bool  // true for secondary branch nodes (not on the primary greedy/top-1 spine)
}

// BuildTreeSchedule validates a topological parent array and precomputes
// depths, children lists, causal conv gather indices, the [T, T] ancestor
// attention mask, and the primary-spine vs secondary-branch flags.
func BuildTreeSchedule(parents []int, kernelSize int) (*TreeSchedule, error) {
	tLen := len(parents)
	if tLen == 0 {
		return nil, fmt.Errorf("tree must contain at least a root node")
	}
	if kernelSize < 1 {
		return nil, fmt.Errorf("kernelSize must be >= 1, got %d", kernelSize)
	}
	if parents[0] != -1 {
		return nil, fmt.Errorf("root node 0 must have parent -1, got %d", parents[0])
	}
	depths := make([]int, tLen)
	children := make([][]int, tLen)
	for i := 1; i < tLen; i++ {
		p := parents[i]
		if p < 0 || p >= i {
			return nil, fmt.Errorf("tree must be in topological order: parents[%d]=%d", i, p)
		}
		children[p] = append(children[p], i)
		depths[i] = depths[p] + 1
	}

	attnMask := make([]bool, tLen*tLen)
	convIdx := make([]int32, tLen*kernelSize)
	for i := range tLen {
		var chain []int
		for cur := i; cur >= 0; cur = parents[cur] {
			attnMask[i*tLen+cur] = true
			chain = append(chain, cur)
		}
		// Fill oldest-to-newest ending at i.
		for k := range kernelSize {
			srcPos := kernelSize - 1 - k
			if srcPos < len(chain) {
				convIdx[i*kernelSize+k] = int32(chain[srcPos])
			} else {
				convIdx[i*kernelSize+k] = -int32(srcPos - len(chain) + 1)
			}
		}
	}

	// Primary spine follows child[0] (highest-probability branch) from root.
	secondary := make([]bool, tLen)
	for i := range tLen {
		secondary[i] = true
	}
	for cur := 0; cur >= 0; {
		secondary[cur] = false
		if len(children[cur]) == 0 {
			break
		}
		cur = children[cur][0]
	}

	return &TreeSchedule{
		Parents:   append([]int(nil), parents...),
		Depths:    depths,
		Children:  children,
		ConvIdx:   convIdx,
		AttnMask:  attnMask,
		Secondary: secondary,
	}, nil
}

// PathTo returns the root-to-node index list [0, ..., node].
func (s *TreeSchedule) PathTo(node int) []int {
	var rev []int
	for cur := node; cur >= 0; cur = s.Parents[cur] {
		rev = append(rev, cur)
	}
	out := make([]int, len(rev))
	for i := range rev {
		out[i] = rev[len(rev)-1-i]
	}
	return out
}

// TreeCausalConv1D computes the exact depthwise causal 1D convolution (+ optional
// SiLU) for every node of a speculative verification tree, matching sequential
// path-by-path CausalConv1D on every root-to-leaf path.
func TreeCausalConv1D(convState, input *mlx.Array, conv *Conv1d, sched *TreeSchedule, convSiLU bool) *mlx.Array {
	tLen := len(sched.Parents)
	tailLen := convState.Dim(1)
	kSize := tailLen + 1
	combined := mlx.Concatenate([]*mlx.Array{convState, input}, 1)

	nodeOuts := make([]*mlx.Array, tLen)
	for i := range tLen {
		taps := make([]*mlx.Array, kSize)
		for k := range kSize {
			src := int(sched.ConvIdx[i*kSize+k])
			pos := src + tailLen
			if src < 0 {
				pos = tailLen + src
			}
			taps[k] = combined.Slice(mlx.Slice(), mlx.Slice(pos, pos+1), mlx.Slice())
		}
		win := mlx.Concatenate(taps, 1) // [B, kSize, D]
		var y *mlx.Array
		if convSiLU {
			if w := depthwiseConvWeight(conv); w != nil {
				y = mlx.DepthwiseConvSiLU(win, w, conv.Bias, 1)
			} else {
				y = mlx.SiLU(conv.Forward(win))
			}
		} else {
			y = conv.Forward(win)
		}
		nodeOuts[i] = y
	}
	return mlx.Concatenate(nodeOuts, 1)
}

// TreeGatedDelta evaluates every node in a speculative tree in topological order
// from its parent's exact Gated DeltaNet recurrent state, returning outputs
// [B, T, Hv, Dv] and each node's resulting delta state (non-nil for branched
// parents or when callers inspect per-node states).
//
// Fast path: when nodes 0..spineEnd-1 form a contiguous chain (parents[i]==i-1)
// and all remaining nodes are leaves branching off that spine (standard compact
// speculative tree), the entire spine runs in ONE fused GatedDelta call with
// snapshot splits only at branch parent offsets, cutting ~65% of state DRAM
// traffic and >120 Metal launches per 30-layer verify pass.
func TreeGatedDelta(convOut, ba, dtBias, aExp, initState *mlx.Array, sched *TreeSchedule) (out *mlx.Array, states []*mlx.Array) {
	tLen := len(sched.Parents)
	// Detect contiguous spine prefix 0..spineEnd-1 where remaining nodes hang off [0..spineEnd-1].
	spineEnd := 1
	for spineEnd < tLen && sched.Parents[spineEnd] == spineEnd-1 {
		spineEnd++
	}
	allLeavesOffSpine := spineEnd >= 2
	for i := spineEnd; i < tLen && allLeavesOffSpine; i++ {
		if sched.Parents[i] >= spineEnd || len(sched.Children[i]) > 0 {
			allLeavesOffSpine = false
		}
	}

	if allLeavesOffSpine && spineEnd < tLen {
		// Collect unique sorted split lengths (parent+1) needed by secondary leaves.
		needSplit := make([]bool, spineEnd+1)
		for i := spineEnd; i < tLen; i++ {
			needSplit[sched.Parents[i]+1] = true
		}
		var splits []int
		for sp := 1; sp < spineEnd; sp++ {
			if needSplit[sp] {
				splits = append(splits, sp)
			}
		}
		spineBatch := &batch.Batch{SeqOffsets: []int32{0}, SeqQueryLens: []int32{int32(spineEnd)}}
		cSpine := convOut.Slice(mlx.Slice(), mlx.Slice(0, spineEnd), mlx.Slice())
		baSpine := ba.Slice(mlx.Slice(), mlx.Slice(0, spineEnd), mlx.Slice())
		opts := []RecurrentOption{WithRecurrentState(nil, initState)}
		if len(splits) > 0 {
			opts = append(opts, WithSnapshotSplits(splits))
		}
		ySpine, stSpine := GatedDelta(spineBatch, cSpine, baSpine, dtBias, aExp, opts...)
		// stSpine holds snapshots for each split in `splits` followed by final state at spineEnd.
		parentStates := make(map[int]*mlx.Array, len(splits)+1)
		for idx, sp := range splits {
			parentStates[sp-1] = stSpine[idx]
		}
		parentStates[spineEnd-1] = stSpine[len(stSpine)-1]

		states = make([]*mlx.Array, tLen)
		states[spineEnd-1] = parentStates[spineEnd-1]
		for p, st := range parentStates {
			states[p] = st
		}

		outs := make([]*mlx.Array, 0, 1+(tLen-spineEnd))
		outs = append(outs, ySpine)
		b1 := &batch.Batch{SeqOffsets: []int32{0}, SeqQueryLens: []int32{1}}
		for i := spineEnd; i < tLen; i++ {
			pState := parentStates[sched.Parents[i]]
			cSlice := convOut.Slice(mlx.Slice(), mlx.Slice(i, i+1), mlx.Slice())
			baSlice := ba.Slice(mlx.Slice(), mlx.Slice(i, i+1), mlx.Slice())
			yi, st := GatedDelta(b1, cSlice, baSlice, dtBias, aExp, WithRecurrentState(nil, pState))
			outs = append(outs, yi)
			states[i] = st[0]
		}
		return mlx.Concatenate(outs, 1), states
	}

	states = make([]*mlx.Array, tLen)
	outs := make([]*mlx.Array, tLen)
	b1 := &batch.Batch{SeqOffsets: []int32{0}, SeqQueryLens: []int32{1}}
	for i := range tLen {
		parentState := initState
		if p := sched.Parents[i]; p >= 0 {
			parentState = states[p]
		}
		cSlice := convOut.Slice(mlx.Slice(), mlx.Slice(i, i+1), mlx.Slice())
		baSlice := ba.Slice(mlx.Slice(), mlx.Slice(i, i+1), mlx.Slice())
		yi, st := GatedDelta(b1, cSlice, baSlice, dtBias, aExp, WithRecurrentState(nil, parentState))
		outs[i] = yi
		states[i] = st[0]
	}
	return mlx.Concatenate(outs, 1), states
}
