package qwen4_exp

import (
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx/mlxtest"
)

func TestParseDraftRowPolicy(t *testing.T) {
	for _, tc := range []struct {
		tau, rough, share string
		want              draftRowPolicy
		err               bool
	}{
		{"", "", "", defaultDraftRowPolicy, false},
		{"off", "0.5", "", draftRowPolicy{}, false},
		{"OFF", "", "", draftRowPolicy{}, false},
		{"0.3", "", "", draftRowPolicy{On: true, Tau: 0.3, RoughMass: defaultDraftRough}, false},
		{"", "0", "0.05", draftRowPolicy{On: true, Tau: defaultDraftTau, Share: 0.05}, false},
		{"", "", "off", defaultDraftRowPolicy, false},
		{"-1", "", "", draftRowPolicy{}, true},
		{"", "x", "", draftRowPolicy{}, true},
		{"", "", "2", draftRowPolicy{}, true},
	} {
		got, err := parseDraftRowPolicy(tc.tau, tc.rough, tc.share)
		if (err != nil) != tc.err || (!tc.err && got != tc.want) {
			t.Errorf("parse(%q, %q, %q) = %+v, %v", tc.tau, tc.rough, tc.share, got, err)
		}
	}
}

func TestDraftKeep(t *testing.T) {
	p := draftRowPolicy{On: true, Tau: 0.2, RoughMass: 0.1}
	ids := []int32{1, 2, 3, 4, 5}
	norm := []float64{0.4, 0.25, 0.15, 0.12, 0.08}
	resident := []bool{false, false, false, true, false}
	base := []bool{true, true, true, true, false} // the threshold rule drops expert 5
	loaded := map[int32]bool{3: true}             // an earlier row reads expert 3
	keep := make([]bool, 5)
	extra := draftKeep(p, ids, norm, resident, base, loaded, map[int32]bool{}, keep)
	// 1 and 2 weigh >= 0.2, 3 is read anyway, 4 is resident, 5 was dropped.
	if !slices.Equal(keep, []bool{true, true, true, true, false}) || extra != 0 {
		t.Fatalf("keep %v extra %g", keep, extra)
	}
	clear(loaded)
	extra = draftKeep(p, ids, norm, resident, base, loaded, map[int32]bool{}, keep)
	if !slices.Equal(keep, []bool{true, true, false, true, false}) || extra != 0.15 {
		t.Fatalf("keep %v extra %g", keep, extra)
	}
	// Share: a resident expert no earlier row uses is dropped below 0.2.
	p.Share = 0.2
	extra = draftKeep(p, ids, norm, resident, base, loaded, map[int32]bool{}, keep)
	if !slices.Equal(keep, []bool{true, true, false, false, false}) || extra != 0.15+0.12 {
		t.Fatalf("share: keep %v extra %g", keep, extra)
	}

	var v verifyState
	v.pending = true
	v.beginForward(defaultDraftRowPolicy, expertModeExact, 1, 3)
	if v.on || v.rough(defaultDraftRowPolicy) != nil {
		t.Fatal("exact mode applied the draft-row policy")
	}
	v.pending = true
	v.beginForward(defaultDraftRowPolicy, expertModeThreshold, 1, 3)
	if !v.on || v.pending {
		t.Fatal("threshold verify forward did not apply the policy")
	}
	v.visits, v.extra = 2, []float64{0, 0.3, 0.5}
	if got := v.rough(defaultDraftRowPolicy); !slices.Equal(got, []bool{false, false, true}) {
		t.Fatalf("rough %v", got)
	}
	v.beginForward(defaultDraftRowPolicy, expertModeThreshold, 1, 3) // not marked
	if v.on || v.rough(defaultDraftRowPolicy) != nil {
		t.Fatal("an unmarked forward applied the policy")
	}
}

// A verify forward in threshold mode: row 0 keeps the threshold rule, draft
// rows read a missing expert only at >= the draft tau or when an earlier
// row reads it, and RoughRows reports the rows whose extra dropped mass per
// visit passes the limit.
func TestExpertCacheDraftRowsVerifyForward(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		f := tinyFixture(t, dir)
		cfg := tinyCacheConfig(f, expertModeThreshold, tinySlots)
		cfg.Tau = 0.1
		cfg.DraftRows = draftRowPolicy{On: true, Tau: 0.2, RoughMass: 0.6}
		m := f.fullModel(t, &cfg)
		var visits []expertVisit
		m.experts.hook = func(v expertVisit) {
			v.keep, v.resident = slices.Clone(v.keep), slices.Clone(v.resident)
			visits = append(visits, v)
		}
		r := newLMRun(m)
		defer r.free()
		r.forward(tinyPrompt())
		if m.RoughRows() != nil {
			t.Fatal("rough rows after a plain forward")
		}
		const rows = 4
		var roughs, smooth int
		for round := range 3 {
			visits = nil
			m.BeginVerify()
			r.forward([]int32{int32(5 + round), 9, 33, 60})
			rough := m.RoughRows()
			if len(rough) != rows || rough[0] {
				t.Fatalf("round %d: rough rows %v", round, rough)
			}
			k := tinyTopK
			extra := make([]float64, rows)
			for _, v := range visits {
				loaded := map[int32]bool{}
				for row := range rows {
					for j := range k {
						p := row*k + j
						norm := float64(v.weights[p]) / rowSum(v.weights, p, k)
						base := v.resident[p] || norm >= cfg.Tau
						want := base
						if row > 0 && base && !v.resident[p] && !loaded[v.ids[p]] && norm < cfg.DraftRows.Tau {
							want = false
							extra[row] += norm
						}
						if v.keep[p] != want {
							t.Fatalf("round %d layer %d row %d route %d: keep %v, want %v (weight %.3f resident %v)",
								round, v.layer, row, j, v.keep[p], want, norm, v.resident[p])
						}
					}
					for j := range k {
						if p := row*k + j; v.keep[p] && !v.resident[p] {
							loaded[v.ids[p]] = true
						}
					}
				}
			}
			for row := 1; row < rows; row++ {
				if want := extra[row]/float64(len(visits)) > cfg.DraftRows.RoughMass; rough[row] != want {
					t.Fatalf("round %d row %d: rough %v, extra mass %.3f over %d visits", round, row, rough[row], extra[row], len(visits))
				}
			}
			for _, r := range rough[1:] {
				if r {
					roughs++
				} else {
					smooth++
				}
			}
			t.Logf("round %d: rough %v extra %v", round, rough, extra)
		}
		if roughs == 0 || smooth == 0 {
			t.Fatalf("%d rough and %d smooth draft rows: the test wants both", roughs, smooth)
		}
	})
}
