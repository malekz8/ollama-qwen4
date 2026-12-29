package cache

import (
	"math"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
)

func TestTieredSparseAttendMatchesIndexedBlockSDPA(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		const (
			heads     = 2
			qHeads    = 4
			headDim   = 128
			blockSize = 32
			scale     = float32(1.0 / 11.3137085)
		)
		cfg := TierConfig{
			Recent:    128,
			Q8:        256,
			Q4:        512,
			FloorBits: 4,
			Block:     64,
			GroupSize: 64,
		}
		c := NewTieredKVCache(cfg)
		defer c.Free()
		// Pin first 64 tokens so all 3 tiers (bf16, q8, q4) are present.
		pins := NewPins(func(state uint8, id int32) (uint8, bool) {
			return state, id == 1
		}, 256)
		pinIDs := make([]int32, 650)
		for i := range 64 {
			pinIDs[i] = 1
		}
		pins.Observe(0, mlx.FromValues(pinIDs, 1, 650), 650)
		c.SetPins(pins)

		tok := newTieredTokens(700, heads, headDim, 17)
		// Prefill 640 tokens, then decode to 650 so trailing incomplete block is non-empty.
		k1, v1 := tok.chunk(0, 640)
		c.UpdateNoHistory(nil, k1, v1)
		k2, v2 := tok.chunk(640, 650)
		c.UpdateNoHistory(nil, k2, v2)

		// Test L=1 (decode) and L=2..8 (batched speculative verify), with blocks spanning
		// bf16 (block 0,1), q4 (blocks 2..7), q8 (blocks 8..13), tail bf16 (blocks 16..19),
		// plus an invalid -1 entry.
		for _, L := range []int{1, 2, 4, 6, 7, 8} {
			qVals := make([]float32, qHeads*L*headDim)
			for i := range qVals {
				qVals[i] = float32(math.Sin(float64(i+1)*0.19)) * 0.25
			}
			q := mlx.FromValues(qVals, 1, qHeads, L, headDim).AsType(mlx.DTypeBFloat16)

			// 6 selected blocks per query row.
			blkData := make([]int32, L*6)
			endData := make([]int32, L)
			seqOff := int32(650 - L)
			for i := range L {
				endData[i] = seqOff + int32(i) + 1
				copy(blkData[i*6:], []int32{0, 3, 9, 14, 18, -1})
				if i%2 == 1 {
					blkData[i*6+5] = 1
				}
			}
			blocks := mlx.NewArrayInt32(blkData, []int32{1, int32(L), 6})
			queryEnds := mlx.NewArrayInt32(endData, []int32{1, int32(L)})

			got, ok := c.SparseAttendBlocks(q, blocks, queryEnds, []int32{seqOff}, blockSize, scale, true)
			if !ok {
				t.Fatalf("L=%d: SparseAttendBlocks returned ok=false", L)
			}
			hist := c.View(&batch.Batch{})
			want := mlx.IndexedBlockScaledDotProductAttention(q, hist.K(), hist.V(), blocks, queryEnds, blockSize, scale)
			mlx.Eval(got, want)
			gf := got.AsType(mlx.DTypeFloat32).Floats()
			wf := want.AsType(mlx.DTypeFloat32).Floats()
			var maxDiff float64
			for i := range wf {
				if d := math.Abs(float64(gf[i] - wf[i])); d > maxDiff {
					maxDiff = d
				}
			}
			for r := range L {
				var rMax float64
				for h := range qHeads {
					for d := range headDim {
						idx := ((h * L) + r)*headDim + d
						if diff := math.Abs(float64(gf[idx] - wf[idx])); diff > rMax {
							rMax = diff
						}
					}
				}
				t.Logf("  L=%d row=%d maxDiff=%g", L, r, rMax)
			}
			if maxDiff > 5e-3 {
				t.Fatalf("L=%d: SparseAttendBlocks vs IndexedBlockSDPA maxDiff=%g (>5e-3)", L, maxDiff)
			}
			t.Logf("L=%d: maxDiff=%g (tiers=%v)", L, maxDiff, c.Stats())
		}
	})
}
