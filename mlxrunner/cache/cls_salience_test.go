package cache

import (
	"crypto/rand"
	"encoding/base64"
	"fmt"
	"strings"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

func TestAmbientNoiseGateThreeRegimes(t *testing.T) {
	gate := NewAmbientNoiseGate(DefaultTauNoiseBPB)

	// Regime 0: trivial repetitive data -> low bpb, not shed.
	rep := []byte(strings.Repeat("aaaa ", 80))
	r0 := gate.Classify(rep)
	if r0.Regime != RegimeZero || r0.Shed {
		t.Fatalf("repetitive data: got regime=%v bpb=%.2f shed=%v, want zero/false", r0.Regime, r0.BPB, r0.Shed)
	}

	// Regime 1: clean prose & Go/Python code -> structured, 0% false shedding.
	cleanSamples := []string{
		`func computeAttention(q, k, v *Tensor, scale float32) *Tensor {
			// Standard scaled dot-product attention over the active sequence window.
			scores := matmul(q, transpose(k)).MulScalar(scale)
			probs := softmax(scores, -1)
			return matmul(probs, v)
		}`,
		`def verify_prefix_cache(turns, budget_bytes):
			"""Check that multi-turn conversations reuse the shared prefix cleanly."""
			total_hits = 0
			for prompt in turns:
				total_hits += len(prompt)
			return total_hits`,
		`The quick brown fox jumps over the lazy dog while explaining how Apple Silicon unified memory shares buffers between CPU and Metal GPU threads efficiently without copying.`,
	}
	for i, sample := range cleanSamples {
		res := gate.ObserveBlock(i, []byte(sample))
		if res.Shed || res.Regime == RegimeAmbientNoise {
			t.Fatalf("clean sample %d falsely shed: regime=%v bpb=%.2f (zlib=%.2f H0=%.2f)", i, res.Regime, res.BPB, res.ZlibBPB, res.ShannonH0)
		}
	}

	// Regime 2: random raw bytes & high-entropy base64 blobs -> 100% shed.
	for i := range 5 {
		raw := make([]byte, 256)
		if _, err := rand.Read(raw); err != nil {
			t.Fatal(err)
		}
		rRaw := gate.ObserveBlock(10+i, raw)
		if !rRaw.Shed || rRaw.Regime != RegimeAmbientNoise {
			t.Fatalf("random bytes %d not shed: regime=%v bpb=%.2f (zlib=%.2f H0=%.2f)", i, rRaw.Regime, rRaw.BPB, rRaw.ZlibBPB, rRaw.ShannonH0)
		}
		b64 := []byte(base64.StdEncoding.EncodeToString(raw))
		rB64 := gate.ObserveBlock(20+i, b64)
		if !rB64.Shed || rB64.Regime != RegimeAmbientNoise {
			t.Fatalf("random base64 %d not shed: regime=%v bpb=%.2f (zlib=%.2f H0=%.2f)", i, rB64.Regime, rB64.BPB, rB64.ZlibBPB, rB64.ShannonH0)
		}
	}

	if ratio := gate.NoiseShedRatio(); ratio <= 0.5 || ratio >= 1.0 {
		t.Fatalf("unexpected noise shed ratio %.3f", ratio)
	}
}

func TestIntrinsicSalienceScorer(t *testing.T) {
	sc := NewIntrinsicSalienceScorer(16)
	// Low-surprisal predictable block 0.
	for pos := range 16 {
		sc.ObserveToken(pos, 0.3, 0.05)
	}
	// High-surprisal decision-fork block 1.
	for pos := 16; pos < 32; pos++ {
		sc.ObserveToken(pos, 4.5, 0.85)
	}
	if sc.IsHotBlock(0) {
		t.Fatalf("predictable block 0 should not be hot (score=%.2f)", sc.Score(0))
	}
	if !sc.IsHotBlock(1) {
		t.Fatalf("high-surprisal block 1 should be hot (score=%.2f)", sc.Score(1))
	}
	if sc.Score(1) <= sc.Score(0) {
		t.Fatalf("block 1 score %.2f <= block 0 score %.2f", sc.Score(1), sc.Score(0))
	}
}

func TestWholeSymbolSpillBoundary(t *testing.T) {
	b := NewWholeSymbolSpillBoundary()
	if len(b.Bytes()) != 128 {
		t.Fatalf("bloom size = %d, want 128 bytes", len(b.Bytes()))
	}
	b.RecordEvictedText("func handleToolCallDivergence(cacheKey string) { return prefixHitRate }")
	if !b.MayContain("handleToolCallDivergence") || !b.MayContain("prefixHitRate") {
		t.Fatal("evicted symbols missing from BLAKE2b Bloom filter")
	}
	if !b.ShouldSpill([]string{"unrelatedName", "handleToolCallDivergence"}) {
		t.Fatal("ShouldSpill must trigger on evicted symbol match")
	}
	if b.ShouldSpill([]string{"completelyUnseenSymbolXYZ_999111"}) {
		t.Fatal("unexpected false positive on fresh Bloom filter")
	}
	// Saturate the 1,024-bit Bloom filter -> fail-closed SPILL.
	for i := range 350 {
		b.RecordEvictedSymbol(fmt.Sprintf("evicted_symbol_identifier_%04d", i))
	}
	if !b.Saturated() {
		t.Fatalf("expected BLOOM_SATURATED after 350 inserts (fill=%.2f)", b.FillRatio())
	}
	if !b.ShouldSpill([]string{"neverSeenBefore_ABC"}) {
		t.Fatal("saturated Bloom filter must fail closed (ShouldSpill == true)")
	}
}

func TestTieredKVCacheCLSO1BudgetAndSpill(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			cfg := TierConfig{Recent: 32, Q8: 64, Q4: 128, FloorBits: 4, Block: 16, GroupSize: 32}
			c := NewTieredKVCache(cfg)
			defer c.Free()
			// Cap the cache at 24 KiB (enough for sinks + recent tail + a few blocks,
			// far smaller than 512 unbudgeted tokens).
			const budget int64 = 24 * 1024
			c.SetBudgetBytes(budget)
			ctrl := c.CLSController()

			// Register block 1 as ambient noise and block 2 as clean salient code.
			rawNoise := make([]byte, 256)
			_, _ = rand.Read(rawNoise)
			ctrl.RegisterBlockText(1, string(rawNoise))
			ctrl.RegisterBlockText(2, "func importantSecretSymbol() { return exactValue }")
			ctrl.Salience.ObserveBlockScore(2, 5.0)
			for b := 3; b < 32; b++ {
				ctrl.RegisterBlockText(b, fmt.Sprintf("func helperBlock_%d(x int) int { return x + %d }", b, b))
			}

			tok := newTieredTokens(512, 2, 32, 42)
			for pos := 0; pos < 512; pos += 16 {
				k, v := tok.chunk(pos, pos+16)
				c.Update(newKVBatch(pos, 16), k, v)
				mlx.Eval(c.State()...)
			}

			stats := c.CLSStats()
			if stats.KVBytes > budget {
				t.Fatalf("KV bytes %d exceeded O(1) budget %d", stats.KVBytes, budget)
			}
			if !stats.Spill || stats.EvictedBlocks == 0 || stats.EvictedTokens == 0 {
				t.Fatalf("expected CLS spill/eviction under tight budget, got %+v", stats)
			}
			if stats.EvictedSymbols == 0 {
				t.Fatalf("expected evicted whole symbols in Bloom boundary, got %+v", stats)
			}
			if stats.NoiseShedRatio <= 0 {
				t.Fatalf("expected non-zero noise shed ratio, got %+v", stats)
			}
			// Verify attention sinks [0, 4) survived.
			hasSink := false
			for _, r := range c.runs {
				if r.start == 0 && r.end >= DefaultCLSSinkTokens {
					hasSink = true
					break
				}
			}
			if !hasSink {
				t.Fatalf("attention sinks [0, %d) were not preserved under budget eviction", DefaultCLSSinkTokens)
			}
			// Verify logical offset stays monotonic at 512 and View() succeeds cleanly.
			if c.Offset() != 512 {
				t.Fatalf("offset = %d, want 512", c.Offset())
			}
			h := c.View(nil)
			mlx.Eval(h.K(), h.V())
			if h.K().Dim(2) <= 0 || h.K().Dim(2) >= 512 {
				t.Fatalf("unexpected surviving KV length %d", h.K().Dim(2))
			}
		})
	})
}
