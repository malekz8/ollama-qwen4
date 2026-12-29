package qwen4_exp

import (
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// treePendingCommit retains per-layer tree node tensors produced during a
// read-only tree verification forward so CommitTreePath can commit only the
// accepted root-to-leaf path without mutating caches during verification.
type treePendingCommit struct {
	scope *mlx.Scope
	delta []treeDeltaEntry
	attn  []treeAttnEntry
	ple   []treePLEEntry
}

type treeDeltaEntry struct {
	initConv  *mlx.Array
	initDelta *mlx.Array
	qkv       *mlx.Array
	convOut   *mlx.Array
	ba        *mlx.Array
}

type treeAttnEntry struct {
	k, v       *mlx.Array
	rawIndexK  *mlx.Array
	ropePos    *mlx.Array
	hasEntries bool
}

type treePLEEntry struct {
	inputIDs  *mlx.Array
	convInput *mlx.Array
}

func newTreePendingCommit(layers int) *treePendingCommit {
	return &treePendingCommit{
		scope: mlx.NewScope(),
		delta: make([]treeDeltaEntry, layers),
		attn:  make([]treeAttnEntry, layers),
		ple:   make([]treePLEEntry, layers),
	}
}

func (p *treePendingCommit) retain(a *mlx.Array) *mlx.Array {
	if a == nil {
		return nil
	}
	c := a.Clone()
	p.scope.Attach(c)
	return c
}

// recordDelta retains only the tiny per-node inputs (convOut, ba, qkv: ~6 MB across 30 layers)
// instead of all T full [32, 128, 128] FP32 DeltaNet state matrices (~440 MB), and replays
// only the accepted path once in CommitTreePath.
func (p *treePendingCommit) recordDelta(layer int, initConv, initDelta, qkv, convOut, ba *mlx.Array) {
	p.delta[layer] = treeDeltaEntry{
		initConv:  p.retain(initConv),
		initDelta: p.retain(initDelta),
		qkv:       p.retain(qkv),
		convOut:   p.retain(convOut),
		ba:        p.retain(ba),
	}
}

func (p *treePendingCommit) recordAttn(layer int, k, v, rawIndexK, ropePos *mlx.Array) {
	p.attn[layer] = treeAttnEntry{
		k:          p.retain(k),
		v:          p.retain(v),
		rawIndexK:  p.retain(rawIndexK),
		ropePos:    p.retain(ropePos),
		hasEntries: true,
	}
}

func (p *treePendingCommit) recordPLE(layer int, inputIDs, convInput *mlx.Array) {
	p.ple[layer] = treePLEEntry{
		inputIDs:  p.retain(inputIDs),
		convInput: p.retain(convInput),
	}
}

func (p *treePendingCommit) close() {
	if p == nil {
		return
	}
	p.scope.Close()
}

// TreeVerifySupported reports whether this model can execute an exact
// compact-tree verify forward of treeNodes tokens starting at offset before.
// Keeps full-attention tree verification within IndexerBudget so dense tree
// attention stays exact and fast without dequantizing long tiered histories.
func (m *Model) TreeVerifySupported(before, treeNodes int) bool {
	if treeNodes < 2 {
		return false
	}
	return int32(before+treeNodes) <= m.IndexerBudget
}

// TreeConvKernelSize returns the causal conv kernel size for DeltaNet layers.
func (m *Model) TreeConvKernelSize() int {
	return int(m.LinearConvKernelDim)
}

// DiscardTreeVerify releases any uncommitted tree verification tensors.
func (m *Model) DiscardTreeVerify() {
	if m.treePending != nil {
		m.treePending.close()
		m.treePending = nil
	}
}

// CommitTreePath commits only the accepted root-to-leaf path (indices into the
// last tree verify forward's [0..T-1] nodes) into every target layer cache
// (RecurrentCache, KVCache/TieredKVCache, indexer KVCache, and PLE engramCache).
func (m *Model) CommitTreePath(path []int, tokens []int32, before int, caches []cache.Layer) {
	pending := m.treePending
	m.treePending = nil
	if pending == nil {
		return
	}
	defer pending.close()
	if len(path) == 0 || len(caches) == 0 {
		return
	}

	idxVals := make([]int32, len(path))
	for i, n := range path {
		idxVals[i] = int32(n)
	}
	mlx.Scoped(func() {
		pathIdx := mlx.FromValues(idxVals, len(idxVals))
		pathBatch := &batch.Batch{
			InputIDs:     mlx.FromValues(tokens, 1, len(tokens)),
			SeqOffsets:   []int32{int32(before)},
			SeqQueryLens: []int32{int32(len(path))},
		}
		m.observePins(pathBatch, caches)

		for i, layer := range m.Layers {
			if layer.PLE != nil {
				if pe := pending.ple[i]; pe.inputIDs != nil {
					idPath := pe.inputIDs.TakeAxis(pathIdx, 1)
					convPath := pe.convInput.TakeAxis(pathIdx, 1)
					caches[layer.pleCache].(engramState).put(pathBatch, idPath, convPath)
				}
			}
			if layer.Linear != nil {
				if de := pending.delta[i]; de.initConv != nil {
					if rec, ok := caches[i].(*cache.RecurrentCache); ok {
						finalConv := nn.TreeConvStateForPath(de.initConv, de.qkv, path)
						convPath := de.convOut.TakeAxis(pathIdx, 1)
						baPath := de.ba.TakeAxis(pathIdx, 1)
						_, st := nn.GatedDelta(
							pathBatch, convPath, baPath,
							layer.Linear.DtBias, layer.Linear.AExp,
							nn.WithRecurrentState(nil, de.initDelta),
						)
						rec.CommitTree(finalConv, st[0], len(path))
					}
				}
			} else if layer.Attention != nil {
				if ae := pending.attn[i]; ae.hasEntries {
					kPath := ae.k.TakeAxis(pathIdx, 2)
					vPath := ae.v.TakeAxis(pathIdx, 2)
					caches[i].(cache.Attention).Update(pathBatch, kPath, vPath)
					idxKPath := ae.rawIndexK.TakeAxis(pathIdx, 2)
					posPath := ae.ropePos.TakeAxis(pathIdx, 2)
					caches[layer.indexerCache].(cache.Attention).Update(pathBatch, idxKPath, posPath)
				}
			}
		}
	})
}
