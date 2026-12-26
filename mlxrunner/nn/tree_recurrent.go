package nn

import (
	"fmt"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
)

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
// [B, T, Hv, Dv] and each node's resulting delta state (for zero-copy commit of
// the accepted path without replay when desired).
func TreeGatedDelta(convOut, ba, dtBias, aExp, initState *mlx.Array, sched *TreeSchedule) (out *mlx.Array, states []*mlx.Array) {
	tLen := len(sched.Parents)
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
		// Call existing exact 1-step GatedDelta kernel with parent's state.
		yi, st := GatedDelta(b1, cSlice, baSlice, dtBias, aExp, WithRecurrentState(nil, parentState))
		outs[i] = yi
		states[i] = st[0]
	}
	return mlx.Concatenate(outs, 1), states
}
