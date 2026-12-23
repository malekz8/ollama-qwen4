package cache

import (
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

func TestTieredKVCacheHardBlocksStayQ8WhileEasyDemotesToQ4(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		cfg := TierConfig{Recent: 8, Q8: 16, Q4: 32, FloorBits: 4, Block: 8, GroupSize: 32}
		c := NewTieredKVCache(cfg)
		hb := NewHardBlocks(cfg.Block, 0.25)
		c.SetHardBlocks(hb)
		defer c.Free()

		tok := newTieredTokens(48, 2, 64, 99)

		// - Block 0 [0..8):   prompt (unscored) -> demotes to q4
		// - Block 1 [8..16):  easy generated (1/8 = 12.5% rejected < 25%) -> demotes to q4
		// - Block 2 [16..24): hard generated (3/8 = 37.5% rejected >= 25%) -> STAYS q8!
		// - Block 3 [24..32): age-q8
		// - Block 4..5 [32..48): recent tail / bf16
		hb.Record(8, 7, true, true)  // block 1: 7 accepted, 1 rejected (12.5%)
		hb.Record(16, 1, true, true) // block 2: 16=acc, 17=rej
		hb.Record(18, 1, true, true) // 18=acc, 19=rej
		hb.Record(20, 1, true, true) // 20=acc, 21=rej
		hb.Record(22, 2, false, false)

		for off := 0; off < 48; off += 8 {
			k, v := tok.chunk(off, off+8)
			h := c.Update(newKVBatch(off, 8), k, v)
			mlx.Eval(h.K(), h.V())
		}

		// At the final update's demote(), offset=40 -> q8Cut=32, q4Cut=24.
		bitsAt := func(pos int) int {
			for _, r := range c.runs {
				if pos >= r.start && pos < r.end {
					return r.bits
				}
			}
			return 16
		}
		if got := bitsAt(0); got != 4 {
			t.Fatalf("prompt block [0..8) bits = %d, want 4", got)
		}
		if got := bitsAt(10); got != 4 {
			t.Fatalf("easy generated block [8..16) bits = %d, want 4", got)
		}
		if got := bitsAt(20); got != 8 {
			t.Fatalf("hard MTP-rejected block [16..24) bits = %d, want 8", got)
		}
		if got := bitsAt(44); got != 16 {
			t.Fatalf("recent tail bits = %d, want 16", got)
		}

		// Snapshot + restore preserves HardBlocks cleanly.
		snap := c.Snapshot(0)
		defer snap.Close()
		hb.Record(48, 0, true, true)
		if !c.Restore(snap, 32) {
			t.Fatal("Restore(snap, 32) returned false")
		}
		scored, rejected, hardBlocks := hb.Stats()
		if scored != 16 || rejected != 4 || hardBlocks != 1 {
			t.Fatalf("after restore: scored=%d rejected=%d hardBlocks=%d, want 16, 4, 1", scored, rejected, hardBlocks)
		}
	})
}
