package inkling2

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/cache"
)

func TestParseDraftRowPolicy(t *testing.T) {
	for _, tc := range []struct {
		tau, rough string
		want       draftRowPolicy
		err        bool
	}{
		{"", "", defaultDraftRowPolicy, false},
		{"", "0.05", draftRowPolicy{On: true, Tau: defaultDraftTau, RoughMass: 0.05}, false},
		{"off", "0.5", draftRowPolicy{}, false},
		{"0.3", "", draftRowPolicy{On: true, Tau: 0.3, RoughMass: defaultDraftRough}, false},
		{"1", "0", draftRowPolicy{On: true, Tau: 1, RoughMass: 0}, false},
		{"-1", "", draftRowPolicy{}, true},
		{"0.2", "x", draftRowPolicy{}, true},
	} {
		got, err := parseDraftRowPolicy(tc.tau, tc.rough)
		if (err != nil) != tc.err || (!tc.err && got != tc.want) {
			t.Errorf("parse(%q, %q) = %+v, %v; want %+v, err %v", tc.tau, tc.rough, got, err, tc.want, tc.err)
		}
	}
}

func TestDraftKeep(t *testing.T) {
	ids := []int32{1, 2, 3, 4, 5}
	norm := []float64{0.4, 0.3, 0.15, 0.1, 0.05}
	resident := []bool{true, false, false, false, false}
	base := []bool{true, true, true, true, false} // the threshold rule drops expert 5
	loaded := map[int32]bool{3: true}             // an earlier row reads expert 3
	keep := make([]bool, len(ids))
	extra := draftKeep(draftRowPolicy{On: true, Tau: 0.2}, ids, norm, resident, base, loaded, nil, keep)
	// 1 resident, 2 >= tau, 3 loaded by an earlier row, 4 dropped (extra 0.1), 5 dropped by the rule itself
	if !slices.Equal(keep, []bool{true, true, true, false, false}) || extra != 0.1 {
		t.Fatalf("keep %v extra %v", keep, extra)
	}
	extra = draftKeep(draftRowPolicy{On: true, Tau: 1}, ids, norm, resident, base, loaded, nil, keep)
	if !slices.Equal(keep, []bool{true, false, true, false, false}) || extra < 0.3999 || extra > 0.4001 {
		t.Fatalf("tau 1: keep %v extra %v", keep, extra)
	}
	extra = draftKeep(draftRowPolicy{On: true, Tau: 0}, ids, norm, resident, base, loaded, nil, keep)
	if !slices.Equal(keep, base) || extra != 0 {
		t.Fatalf("tau 0 must keep what the rule keeps: %v extra %v", keep, extra)
	}
}

func TestVerifyStateRough(t *testing.T) {
	var v verifyState
	p := draftRowPolicy{On: true, Tau: 1, RoughMass: 0.05}
	v.beginForward(p, 1, 4) // not marked: no verify forward
	if v.on || v.rough(p) != nil {
		t.Fatal("unmarked forward counted as verify")
	}
	v.pending = true
	v.beginForward(p, 2, 4) // two sequences: not handled
	if v.on || v.pending {
		t.Fatal("multi-sequence forward counted as verify, or the mark survived")
	}
	v.pending = true
	v.beginForward(p, 1, 4)
	v.visits = 10
	v.extra[1], v.extra[2], v.extra[3] = 0.3, 0.6, 0.5 // means 0.03, 0.06, 0.05
	if got := v.rough(p); !slices.Equal(got, []bool{false, false, true, false}) {
		t.Fatalf("rough %v", got)
	}
}

// verifyLogits prefills ids[:prefill] and runs ids[prefill:] as one marked
// verify forward, returning its logits (rows x vocab) and rough rows.
func verifyLogits(t *mlxtest.T, m *targetModel, ids []int32, prefill int) ([]float32, []bool) {
	t.Helper()
	states := m.NewCaches()
	defer func() {
		for _, s := range states {
			s.Free()
		}
	}()
	layers := cache.Layers(states)
	mlx.Scoped(func() { tinyLogits(t, m, ids[:prefill], layers, 0) })
	var out []float32
	var rough []bool
	mlx.Scoped(func() {
		m.BeginVerify()
		out = tinyLogits(t, m, ids[prefill:], layers, int32(prefill))
		rough = m.RoughRows()
	})
	return out, rough
}

// The policy off and tau 0 leave a verify forward bit-identical; tau 1 never
// reads a draft-only expert: row 0 is unchanged, later rows drop routes and
// are reported.
func TestDraftRowsVerifyForward(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			c := tinyOQConfig()
			f := newCacheFixture(t, dir, c, 31)
			r := rand.New(rand.NewPCG(32, 1))
			ids := randomPrompt(r, 40, c.UnpaddedVocab)
			const prefill, rows = 32, 8
			policy := thresholdPolicy{Rule: thresholdWeight, Tau: 0.2}
			run := func(d draftRowPolicy) ([]float32, []bool, ExpertCacheStats) {
				cfg := thresholdConfig(f, 3, policy)
				cfg.DraftRows = d
				m := f.cached(t, cfg)
				got, rough := verifyLogits(t, m, ids, prefill)
				return got, rough, m.experts.Stats()
			}
			off, roughOff, sOff := run(draftRowPolicy{})
			if roughOff != nil {
				t.Fatalf("policy off reported rough rows %v", roughOff)
			}
			zero, roughZero, sZero := run(draftRowPolicy{On: true, Tau: 0, RoughMass: 0})
			if !slices.Equal(zero, off) || sZero.Loads != sOff.Loads || sZero.Dropped != sOff.Dropped {
				t.Fatalf("tau 0 differs from off (max |diff| %g, loads %d vs %d)", maxAbsDiff(zero, off), sZero.Loads, sOff.Loads)
			}
			if len(roughZero) != rows || slices.Contains(roughZero, true) {
				t.Fatalf("tau 0 rough rows %v", roughZero)
			}
			never, roughNever, sNever := run(draftRowPolicy{On: true, Tau: 1, RoughMass: 0})
			vocab := len(off) / rows
			if !slices.Equal(never[:vocab], off[:vocab]) {
				t.Fatalf("row 0 changed (max |diff| %g)", maxAbsDiff(never[:vocab], off[:vocab]))
			}
			if sNever.Loads >= sOff.Loads || sNever.Dropped <= sOff.Dropped {
				t.Fatalf("tau 1 read as much: loads %d vs %d, dropped %d vs %d", sNever.Loads, sOff.Loads, sNever.Dropped, sOff.Dropped)
			}
			if roughNever[0] || !slices.Contains(roughNever, true) {
				t.Fatalf("tau 1 rough rows %v", roughNever)
			}
			// A plain (unmarked) multi-token forward is untouched by the policy.
			cfg := thresholdConfig(f, 3, policy)
			cfg.DraftRows = draftRowPolicy{On: true, Tau: 1}
			m := f.cached(t, cfg)
			if got, want := runPrompt(t, m, ids, prefill), runPrompt(t, f.cached(t, thresholdConfig(f, 3, policy)), ids, prefill); !slices.Equal(got, want) {
				t.Fatalf("unmarked forwards changed (max |diff| %g)", maxAbsDiff(got, want))
			}
		})
	})
}

func TestParseExpertPolicyVerifyOptions(t *testing.T) {
	p, err := ParseExpertPolicy("weight:0.08+block7+draft0.3+rough0.02")
	if err != nil || p.block != 7 || !p.draft.On || p.draft.Tau != 0.3 || p.draft.RoughMass != 0.02 {
		t.Fatalf("%+v %v", p, err)
	}
	if s := p.String(); s != "threshold:weight:0.08+block7+draft0.3+rough0.02" {
		t.Fatalf("String %q", s)
	}
	if p, err := ParseExpertPolicy("weight:0.08+block3"); err != nil || p.block != 3 || p.draft.On {
		t.Fatalf("%+v %v", p, err)
	}
	for _, bad := range []string{"exact+draft0.3", "weight:0.08+draft0.3", "weight:0.08+block0", "weight:0.08+block2+rough0.1", "weight:0.08+nope"} {
		if _, err := ParseExpertPolicy(bad); err == nil {
			t.Errorf("%q parsed", bad)
		}
	}
}

// Share drops a draft row's resident expert that no earlier row uses when it
// weighs less than Share, and keeps shared or heavy ones.
func TestDraftKeepShare(t *testing.T) {
	ids := []int32{1, 2, 3, 4}
	norm := []float64{0.4, 0.3, 0.2, 0.1}
	resident := []bool{true, true, true, true}
	base := []bool{true, true, true, true}
	used := map[int32]bool{2: true}
	keep := make([]bool, 4)
	extra := draftKeep(draftRowPolicy{On: true, Tau: 0.15, Share: 0.25}, ids, norm, resident, base, map[int32]bool{}, used, keep)
	want := []bool{true, true, false, false}
	for j := range want {
		if keep[j] != want[j] {
			t.Fatalf("keep %v, want %v", keep, want)
		}
	}
	if math.Abs(extra-0.3) > 1e-12 {
		t.Fatalf("extra %g, want 0.3", extra)
	}
}

func TestParseExpertPolicyAdapter(t *testing.T) {
	p, err := ParseExpertPolicy("exact+lora=ft")
	if err != nil || p.adapter != "ft" || p.String() != "exact+lora=ft" {
		t.Fatalf("%+v %v %q", p, err, p.String())
	}
	if _, err := ParseExpertPolicy("exact+lora="); err == nil {
		t.Fatal("empty adapter accepted")
	}
}
