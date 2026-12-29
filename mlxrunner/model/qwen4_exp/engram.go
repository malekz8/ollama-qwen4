package qwen4_exp

import (
	"encoding/binary"
	"fmt"
	"math"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// PLE is the model's n-gram embedding block. The checkpoint stores one logical
// table in split vocabulary shards.
type PLE struct {
	Conv      *nn.Conv1d
	KeyProj   nn.LinearLayer
	ValueProj nn.LinearLayer
	NormConv  *streamRMSNorm
	NormKey   *streamRMSNorm
	NormQuery *streamRMSNorm

	LayerMultipliers *mlx.Array
	HeadOffsets      *mlx.Array
	HeadVocabSizes   *mlx.Array
	EmbeddingShards  []nn.EmbeddingLayer
	ShardRows        int
	hostEmbedding    *hostPLETable

	// Host-cached hash constants for zero-GPU-sync CPU n-gram hashing.
	hostMultipliers []int64
	hostHeadOffsets []int64
	hostHeadVocabs  []int64
}

func arrayInt64s(a *mlx.Array) []int64 {
	arr := a.AsType(mlx.DTypeInt64)
	mlx.Eval(arr)
	raw := arr.HostView()
	if raw == nil || len(raw) != arr.Size()*8 {
		return nil
	}
	out := make([]int64, arr.Size())
	for i := range out {
		out[i] = int64(binary.LittleEndian.Uint64(raw[i*8 : (i+1)*8]))
	}
	return out
}

func (m *Model) loadPLE(linears model.LinearFactory, tensors map[string]*mlx.Array, prefix string) (*PLE, error) {
	p := &PLE{}
	var err error
	convWeight, err := requiredArray(tensors, prefix+".conv1d.weight", prefix+".conv1d")
	if err != nil {
		return nil, err
	}
	switch {
	case convWeight.NumDims() == 3 && convWeight.Dim(1) == 1 && convWeight.Dim(2) == int(m.PLEConvKernelSize):
		convWeight = mlx.Transpose(convWeight, 0, 2, 1)
	case convWeight.NumDims() == 3 && convWeight.Dim(1) == int(m.PLEConvKernelSize) && convWeight.Dim(2) == 1:
		// mlx-lm export: already in MLX [C, K, 1] layout.
	default:
		return nil, fmt.Errorf("%s.conv1d has shape %v, want [%d, 1, %d]", prefix, convWeight.Dims(), m.HCCount*m.HiddenSize, m.PLEConvKernelSize)
	}
	p.Conv = nn.NewConv1d(convWeight, nil, 1, 0, m.NGramSize, m.HCCount*m.HiddenSize)
	if p.KeyProj, err = requiredLinear(linears, prefix+".key_proj"); err != nil {
		return nil, err
	}
	if p.ValueProj, err = requiredLinear(linears, prefix+".value_proj"); err != nil {
		return nil, err
	}
	if p.NormConv, err = loadStreamNorm(tensors, prefix+".norm_conv", m.Config); err != nil {
		return nil, err
	}
	if p.NormKey, err = loadStreamNorm(tensors, prefix+".norm_key", m.Config); err != nil {
		return nil, err
	}
	if p.NormQuery, err = loadStreamNorm(tensors, prefix+".norm_query", m.Config); err != nil {
		return nil, err
	}
	if p.LayerMultipliers, err = requiredArray(tensors, prefix+".ple_embedding.layer_multipliers"); err != nil {
		return nil, err
	}
	if p.HeadOffsets, err = requiredArray(tensors, prefix+".ple_embedding.ngram_heads_offsets"); err != nil {
		return nil, err
	}
	if p.HeadVocabSizes, err = requiredArray(tensors, prefix+".ple_embedding.ngram_heads_vocab_sizes"); err != nil {
		return nil, err
	}

	if table := m.hostPLE[prefix]; table != nil {
		if table.affine {
			// Per-head tables are addressed as one table through the
			// publisher's head offsets; they must line up exactly.
			offsets := p.HeadOffsets.AsType(mlx.DTypeInt32).Ints()
			if len(offsets) != len(table.shards) {
				return nil, fmt.Errorf("%s: %d head offsets for %d per-head tables", prefix, len(offsets), len(table.shards))
			}
			for i, offset := range offsets {
				if int64(offset) != table.shards[i].rowStart {
					return nil, fmt.Errorf("%s: head %d offset %d, table starts at row %d", prefix, i, offset, table.shards[i].rowStart)
				}
			}
		}
		p.hostEmbedding = table
		p.ShardRows = table.rows
		p.hostMultipliers = arrayInt64s(p.LayerMultipliers)
		p.hostHeadOffsets = arrayInt64s(p.HeadOffsets)
		p.hostHeadVocabs = arrayInt64s(p.HeadVocabSizes)
		return p, nil
	}

	p.EmbeddingShards = make([]nn.EmbeddingLayer, m.SplitNGramParts)
	for i := range m.SplitNGramParts {
		path := fmt.Sprintf("%s.ple_embedding.ngram_embedding.shard_%d", prefix, i)
		weight, err := requiredArray(tensors, path+".weight")
		if err != nil {
			return nil, err
		}
		if i == 0 {
			p.ShardRows = weight.Dim(0)
		} else if weight.Dim(0) != p.ShardRows {
			return nil, fmt.Errorf("%s has %d rows, want %d", path, weight.Dim(0), p.ShardRows)
		}
		p.EmbeddingShards[i] = model.MakeEmbeddingLayer(tensors, path, m.quantGroup, m.quantBits, m.quantMode, m.tensorQuant)
		if p.EmbeddingShards[i] == nil {
			return nil, fmt.Errorf("missing embedding %q", path)
		}
	}
	return p, nil
}

func (p *PLE) NewCache(cfg *Config) *engramCache {
	return newEngramCache(int(cfg.NGramSize-1), int((cfg.PLEConvKernelSize-1)*cfg.NGramSize), int(cfg.HCCount*cfg.HiddenSize), cfg.EOSTokenID)
}

func (p *PLE) hashes(b *batch.Batch, history *mlx.Array, cfg *Config) (*mlx.Array, *mlx.Array) {
	tokens := b.InputIDs.AsType(mlx.DTypeInt64)
	joined := mlx.Concatenate([]*mlx.Array{history, tokens}, 1)
	length := b.InputIDs.Dim(1)
	shifts := make([]*mlx.Array, cfg.NGramSize)
	eos := mlx.FromValues([]int64{cfg.EOSTokenID}, 1)
	for k := range cfg.NGramSize {
		start := int(cfg.NGramSize - 1 - k)
		shifts[k] = joined.Slice(mlx.Slice(), mlx.Slice(start, start+length))
		for previous := int32(1); previous <= k; previous++ {
			start := int(cfg.NGramSize - 1 - previous)
			boundary := joined.Slice(mlx.Slice(), mlx.Slice(start, start+length))
			shifts[k] = mlx.Where(boundary.Equal(eos), eos, shifts[k])
		}
	}

	hashes := make([]*mlx.Array, 0, (cfg.NGramSize-1)*cfg.HeadsPerNGram)
	head := 0
	for ngram := int32(2); ngram <= cfg.NGramSize; ngram++ {
		multiplier := mlx.Take(p.LayerMultipliers, mlx.FromValue(0), 0)
		mix := mlx.Mul(shifts[0], multiplier)
		for k := int32(1); k < ngram; k++ {
			multiplier = mlx.Take(p.LayerMultipliers, mlx.FromValue(int(k)), 0)
			mix = mix.BitwiseXor(mlx.Mul(shifts[k], multiplier))
		}
		for range cfg.HeadsPerNGram {
			modulus := mlx.Take(p.HeadVocabSizes, mlx.FromValue(head), 0)
			hashes = append(hashes, mix.Remainder(modulus))
			head++
		}
	}
	return mlx.Add(mlx.Stack(hashes, 2), p.HeadOffsets), tokens
}

func (p *PLE) lookup(globalIDs *mlx.Array) *mlx.Array {
	if p.hostEmbedding != nil {
		return p.hostEmbedding.lookup(globalIDs)
	}

	rows := mlx.FromValues([]int64{int64(p.ShardRows)}, 1)
	shardIDs := globalIDs.FloorDivide(rows)
	localIDs := globalIDs.Remainder(rows)
	zeroID := mlx.FromValues([]int64{0}, 1)

	// The checkpoint partitions one logical table into equal contiguous row
	// shards. Non-NVFP4 tables remain resident: gather each shard and mask out
	// rows belonging to the others. NVFP4 tables use the host-backed path above.
	var result *mlx.Array
	for i, embedding := range p.EmbeddingShards {
		mask := shardIDs.Equal(mlx.FromValues([]int64{int64(i)}, 1))
		indices := mlx.Where(mask, localIDs, zeroID)
		values := embedding.Forward(indices)
		values = mlx.Mul(values, mlx.ExpandDims(mask, -1).AsType(values.DType()))
		if result == nil {
			result = values
		} else {
			result = mlx.Add(result, values)
		}
	}
	return result
}

// hashesCPU computes the exact same n-gram hash table row IDs as hashes() on
// CPU, eliminating ~40 MLX graph ops and a full GPU sync at Layer 1 when
// hostEmbedding is active.
func (p *PLE) hashesCPU(inputIDs []int32, history []int64, B, L int, cfg *Config) []int32 {
	width := int(cfg.NGramSize - 1)
	heads := int((cfg.NGramSize - 1) * cfg.HeadsPerNGram)
	eos := cfg.EOSTokenID
	out := make([]int32, B*L*heads)
	shifts := make([]int64, cfg.NGramSize)
	for r := range B {
		histRow := history[r*width : (r+1)*width]
		tokRow := inputIDs[r*L : (r+1)*L]
		getJoined := func(idx int) int64 {
			if idx < width {
				return histRow[idx]
			}
			return int64(tokRow[idx-width])
		}
		for pos := range L {
			hitEOS := false
			for k := range int(cfg.NGramSize) {
				v := getJoined(width - k + pos)
				if k > 0 {
					if v == eos {
						hitEOS = true
					}
					if hitEOS {
						v = eos
					}
				}
				shifts[k] = v
			}
			base := (r*L + pos) * heads
			head := 0
			for ngram := int32(2); ngram <= cfg.NGramSize; ngram++ {
				mix := shifts[0] * p.hostMultipliers[0]
				for k := int32(1); k < ngram; k++ {
					mix ^= shifts[k] * p.hostMultipliers[k]
				}
				for range cfg.HeadsPerNGram {
					mod := p.hostHeadVocabs[head]
					rem := mix % mod
					if rem < 0 {
						rem += mod
					}
					out[base+head] = int32(rem + p.hostHeadOffsets[head])
					head++
				}
			}
		}
	}
	return out
}

// Forward implements the published Engram dataflow against the checkpoint's
// fused four-stream projections and split embedding table.
func (p *PLE) Forward(hidden *mlx.Array, b *batch.Batch, tokens engramState, cfg *Config) *mlx.Array {
	return p.forwardTree(hidden, b, tokens, nil, nil, -1, cfg)
}

func (p *PLE) hashesTreeCPU(inputIDs []int32, history []int64, sched *nn.TreeSchedule, cfg *Config) []int32 {
	width := int(cfg.NGramSize - 1)
	heads := int((cfg.NGramSize - 1) * cfg.HeadsPerNGram)
	eos := cfg.EOSTokenID
	tLen := len(sched.Parents)
	out := make([]int32, tLen*heads)
	shifts := make([]int64, cfg.NGramSize)
	for node := range tLen {
		path := sched.PathTo(node)
		pLen := len(path)
		hitEOS := false
		for k := range int(cfg.NGramSize) {
			var v int64
			if k < pLen {
				v = int64(inputIDs[path[pLen-1-k]])
			} else {
				hIdx := width - (k - pLen + 1)
				if hIdx >= 0 && hIdx < len(history) {
					v = history[hIdx]
				} else {
					v = eos
				}
			}
			if k > 0 {
				if v == eos {
					hitEOS = true
				}
				if hitEOS {
					v = eos
				}
			}
			shifts[k] = v
		}
		base := node * heads
		head := 0
		for ngram := int32(2); ngram <= cfg.NGramSize; ngram++ {
			mix := shifts[0] * p.hostMultipliers[0]
			for k := int32(1); k < ngram; k++ {
				mix ^= shifts[k] * p.hostMultipliers[k]
			}
			for range cfg.HeadsPerNGram {
				mod := p.hostHeadVocabs[head]
				rem := mix % mod
				if rem < 0 {
					rem += mod
				}
				out[base+head] = int32(rem + p.hostHeadOffsets[head])
				head++
			}
		}
	}
	return out
}

func (p *PLE) hashesTree(b *batch.Batch, history *mlx.Array, sched *nn.TreeSchedule, cfg *Config) (*mlx.Array, *mlx.Array) {
	tokens := b.InputIDs.AsType(mlx.DTypeInt64)
	joined := mlx.Concatenate([]*mlx.Array{history, tokens}, 1) // [1, width+T]
	width := int(cfg.NGramSize - 1)
	tLen := len(sched.Parents)
	shifts := make([]*mlx.Array, cfg.NGramSize)
	eos := mlx.FromValues([]int64{cfg.EOSTokenID}, 1)
	for k := range int(cfg.NGramSize) {
		idx := make([]int32, tLen)
		for node := range tLen {
			path := sched.PathTo(node)
			if k < len(path) {
				idx[node] = int32(width + path[len(path)-1-k])
			} else {
				idx[node] = int32(width - (k - len(path) + 1))
			}
		}
		shifts[k] = joined.TakeAxis(mlx.FromValues(idx, tLen), 1)
		for prev := 1; prev <= k; prev++ {
			shifts[k] = mlx.Where(shifts[prev].Equal(eos), eos, shifts[k])
		}
	}
	hashes := make([]*mlx.Array, 0, (cfg.NGramSize-1)*cfg.HeadsPerNGram)
	head := 0
	for ngram := int32(2); ngram <= cfg.NGramSize; ngram++ {
		multiplier := mlx.Take(p.LayerMultipliers, mlx.FromValue(0), 0)
		mix := mlx.Mul(shifts[0], multiplier)
		for k := int32(1); k < ngram; k++ {
			multiplier = mlx.Take(p.LayerMultipliers, mlx.FromValue(int(k)), 0)
			mix = mix.BitwiseXor(mlx.Mul(shifts[k], multiplier))
		}
		for range cfg.HeadsPerNGram {
			modulus := mlx.Take(p.HeadVocabSizes, mlx.FromValue(head), 0)
			hashes = append(hashes, mix.Remainder(modulus))
			head++
		}
	}
	return mlx.Add(mlx.Stack(hashes, 2), p.HeadOffsets), tokens
}

func (p *PLE) treeConv(convHistory, convInput *mlx.Array, sched *nn.TreeSchedule, cfg *Config) *mlx.Array {
	tLen := len(sched.Parents)
	kSize := int(cfg.PLEConvKernelSize)
	dilation := int(cfg.NGramSize)
	tailLen := convHistory.Dim(1)
	combined := mlx.Concatenate([]*mlx.Array{convHistory, convInput}, 1) // [1, tailLen+T, C]
	// p.Conv.Weight is [C, K, 1] -> [1, K, C] for depthwise dot along axis 1.
	w := p.Conv.Weight.Squeeze(2).Transpose(1, 0).ExpandDims(0).AsType(convInput.DType())
	outs := make([]*mlx.Array, tLen)
	for node := range tLen {
		path := sched.PathTo(node)
		pLen := len(path)
		idx := make([]int32, kSize)
		for tap := range kSize {
			back := (kSize - 1 - tap) * dilation
			if back < pLen {
				idx[tap] = int32(tailLen + path[pLen-1-back])
			} else {
				idx[tap] = int32(tailLen - (back - pLen + 1))
			}
		}
		win := combined.TakeAxis(mlx.FromValues(idx, kSize), 1) // [1, K, C]
		outs[node] = mlx.Sum(mlx.Mul(win, w), 1, true)          // [1, 1, C]
	}
	return mlx.Concatenate(outs, 1) // [1, T, C]
}

func (p *PLE) forwardTree(hidden *mlx.Array, b *batch.Batch, tokens engramState, sched *nn.TreeSchedule, pending *treePendingCommit, layerIdx int, cfg *Config) *mlx.Array {
	dims := hidden.Dims()
	B, L := int32(dims[0]), int32(dims[1])
	streams := mlx.Reshape(hidden, B, L, cfg.HCCount, cfg.HiddenSize)

	var embeddings, inputIDs *mlx.Array
	if p.hostEmbedding != nil && len(p.hostMultipliers) >= int(cfg.NGramSize) && len(p.hostHeadOffsets) > 0 && len(p.hostHeadVocabs) > 0 {
		if histCPU := tokens.getCPU(b); len(histCPU) == int(B)*int(cfg.NGramSize-1) {
			inIDs := b.InputIDs.AsType(mlx.DTypeInt32).Ints()
			heads := int((cfg.NGramSize - 1) * cfg.HeadsPerNGram)
			var hashIDs []int32
			if sched != nil {
				hashIDs = p.hashesTreeCPU(inIDs, histCPU, sched, cfg)
			} else {
				hashIDs = p.hashesCPU(inIDs, histCPU, int(B), int(L), cfg)
			}
			embeddings = p.hostEmbedding.lookupIDs(hashIDs, []int{int(B), int(L), heads})
			inputIDs = b.InputIDs.AsType(mlx.DTypeInt64)
		}
	}
	if embeddings == nil {
		var hashes *mlx.Array
		if sched != nil {
			hashes, inputIDs = p.hashesTree(b, tokens.get(b), sched, cfg)
		} else {
			hashes, inputIDs = p.hashes(b, tokens.get(b), cfg)
		}
		embeddings = p.lookup(hashes)
	}
	embeddings = mlx.Reshape(embeddings, B, L, cfg.HiddenSize)

	key := mlx.Reshape(p.KeyProj.Forward(embeddings), B, L, cfg.HCCount, cfg.HiddenSize)
	key = p.NormKey.Forward(key, cfg.RMSNormEps)
	query := p.NormQuery.Forward(streams, cfg.RMSNormEps)
	gate := mlx.DivScalar(mlx.Sum(mlx.Mul(key, query), -1, false), float32(math.Sqrt(float64(cfg.HiddenSize))))
	gate = mlx.Mul(mlx.Maximum(gate.Abs(), mlx.NewScalarArray(1e-6)).Sqrt(), gate.Sign())
	gate = mlx.ExpandDims(mlx.Sigmoid(gate), -1)

	value := mlx.ExpandDims(p.ValueProj.Forward(embeddings), 2)
	value = mlx.Mul(gate, value)
	convInput := p.NormConv.Forward(value, cfg.RMSNormEps)
	convInput = mlx.Reshape(convInput, B, L, cfg.HCCount*cfg.HiddenSize)
	convHistory := tokens.getConvHistory(b, convInput.DType())
	var conv *mlx.Array
	if sched != nil {
		conv = p.treeConv(convHistory, convInput, sched, cfg)
	} else {
		conv = p.Conv.Forward(mlx.Concatenate([]*mlx.Array{convHistory, convInput}, 1))
	}
	conv = mlx.Reshape(mlx.SiLU(conv), B, L, cfg.HCCount, cfg.HiddenSize)

	if sched != nil {
		if pending != nil && layerIdx >= 0 {
			pending.recordPLE(layerIdx, inputIDs, convInput)
		}
	} else {
		tokens.put(b, inputIDs, convInput)
	}
	return mlx.Reshape(mlx.Add(value, conv), B, L, cfg.HCCount*cfg.HiddenSize).AsType(hidden.DType())
}
