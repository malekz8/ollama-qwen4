package sample

import (
	"math"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

func TestParseDRYSpec(t *testing.T) {
	for _, tc := range []struct {
		spec    string
		off     bool
		mult    float32
		base    float32
		allowed int
		lastN   int
		wantErr bool
	}{
		{"", true, 0, 0, 0, 0, false},
		{"off", true, 0, 0, 0, 0, false},
		{"0", true, 0, 0, 0, 0, false},
		{"on", false, DefaultDRYMultiplier, DefaultDRYBase, DefaultDRYAllowedLength, DefaultDRYPenaltyLastN, false},
		{"0.8:1.75:2:512", false, 0.8, 1.75, 2, 512, false},
		{"1.2:2.0", false, 1.2, 2.0, DefaultDRYAllowedLength, DefaultDRYPenaltyLastN, false},
		{"0.8:1.0", false, 0, 0, 0, 0, true},
		{"-1", false, 0, 0, 0, 0, true},
		{"0.8:1.75:0", false, 0, 0, 0, 0, true},
		{"0.8:1.75:2:4", false, 0, 0, 0, 0, true},
	} {
		cfg, err := ParseDRYSpec(tc.spec)
		if (err != nil) != tc.wantErr {
			t.Fatalf("ParseDRYSpec(%q) err=%v wantErr=%v", tc.spec, err, tc.wantErr)
		}
		if tc.wantErr {
			continue
		}
		if tc.off {
			if cfg != nil {
				t.Fatalf("ParseDRYSpec(%q) = %+v, want nil", tc.spec, cfg)
			}
			continue
		}
		if cfg == nil || cfg.Multiplier != tc.mult || cfg.Base != tc.base || cfg.AllowedLength != tc.allowed || cfg.PenaltyLastN != tc.lastN {
			t.Fatalf("ParseDRYSpec(%q) = %+v", tc.spec, cfg)
		}
	}
}

func TestDRYPenalizesRepeatedNgram(t *testing.T) {
	cfg := &DRYConfig{
		Multiplier:    1.0,
		Base:          2.0,
		AllowedLength: 2,
		PenaltyLastN:  64,
		Breakers:      map[int32]bool{99: true},
	}
	// History ends with [1, 2, 3], which previously led to token 4.
	hist := []int32{1, 2, 3, 4, 5, 1, 2, 3}
	pen, n := dryRowPenalties(hist, cfg, 16)
	if n != 1 {
		t.Fatalf("got %d penalties (%v), want 1", n, pen)
	}
	// Match length = 3, allowed = 2 -> -1.0 * 2^(3-2) = -2.0.
	if math.Abs(float64(pen[4]-(-2.0))) > 1e-5 {
		t.Fatalf("pen[4] = %v, want -2.0", pen[4])
	}

	// Sequence breaker at tail suppresses matching.
	histBreak := []int32{1, 2, 99, 4, 1, 2, 99}
	if pen2, n2 := dryRowPenalties(histBreak, cfg, 16); n2 != 0 {
		t.Fatalf("expected breaker to suppress penalties, got %v", pen2)
	}

	// Sequence breaker inside match caps match length below AllowedLength.
	histInnerBreak := []int32{1, 99, 3, 4, 1, 99, 3}
	if pen3, n3 := dryRowPenalties(histInnerBreak, cfg, 16); n3 != 0 {
		t.Fatalf("expected inner breaker to limit matchLen to 1 (<2), got %v", pen3)
	}
}

func TestDRYBreaksLoopInSamplerAndSpeculation(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		s := New(64)
		defer s.Free()
		s.SetDRY(&DRYConfig{
			Multiplier:    2.0,
			Base:          2.0,
			AllowedLength: 2,
			PenaltyLastN:  64,
		})
		// Seed with loop prefix [1, 2, 3, 1, 2] -> token 3 would extend [1, 2] -> 3.
		s.Add(0, Options{Temperature: 0}, []int32{1, 2, 3, 1, 2})

		// Logits slightly prefer token 3 (5.0) over token 4 (4.0).
		// DRY subtracts 2.0 from token 3 -> 3.0 < 4.0, so token 4 wins.
		logits := mlx.FromValues([]float32{0, 0, 0, 5, 4, 0}, 1, 6)
		res := s.Sample([]int{0}, logits)
		got := res.Token.Ints()[0]
		if got != 4 {
			t.Fatalf("Sample picked %d, want 4 (DRY should penalize token 3)", got)
		}

		// Verify speculative Distribution over a 2-row chain:
		// slot.dryHist is now [1, 2, 3, 1, 2, 4].
		// Draft chain [1, 2]:
		//   row 0 sees [..., 4] -> no match
		//   row 1 sees [..., 4, 1] -> length 1 (<2), no match
		//   row 2 sees [..., 4, 1, 2] -> matches [1, 2] -> penalizes 3 AND 4!
		chainLogits := mlx.FromValues([]float32{
			0, 0, 0, 5, 4, 3,
			0, 0, 0, 5, 4, 3,
			0, 0, 0, 5, 4, 3.5,
		}, 3, 6)
		draft := mlx.FromValues([]int32{1, 2}, 1, 2)
		dist := s.Distribution(0, chainLogits, draft)
		ids := dist.IDs.Ints()
		if ids[0] != 3 || ids[1] != 3 || ids[2] != 5 {
			t.Fatalf("speculative DRY ids = %v, want [3 3 5]", ids)
		}
	})
}
