package qwen4_exp

import (
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

func noEnv(string) string { return "" }

func TestParseSlotPlan(t *testing.T) {
	for _, v := range []string{"", "uniform", "OFF", " even "} {
		p, err := parseSlotPlan(v, noEnv)
		if err != nil || p.kind != planUniform || p.String() != "uniform" {
			t.Fatalf("%q: %+v %v", v, p, err)
		}
	}
	p, err := parseSlotPlan("l0-5=2+l30-39=0.5;7=3 L8=1.5", noEnv)
	if err != nil || p.kind != planWeights {
		t.Fatalf("weights: %+v %v", p, err)
	}
	want := map[int]float64{7: 3, 8: 1.5}
	for l := 0; l <= 5; l++ {
		want[l] = 2
	}
	for l := 30; l <= 39; l++ {
		want[l] = 0.5
	}
	if len(p.weights) != len(want) {
		t.Fatalf("weights %v, want %v", p.weights, want)
	}
	for l, w := range want {
		if p.weights[l] != w {
			t.Fatalf("layer %d weight %v, want %v", l, p.weights[l], w)
		}
	}
	for _, bad := range []string{"l0-5=0", "l0-5=-1", "l5-0=1", "l0=x", "l0=1+nope", "l0=NaN", "l0=inf", "auto", "auto:/no/such/file", "/no/such/plan.json"} {
		if p, err := parseSlotPlan(bad, noEnv); err == nil {
			t.Fatalf("%q accepted: %+v", bad, p)
		}
	}
	dir := t.TempDir()
	write := func(name, s string) string {
		path := filepath.Join(dir, name)
		if err := os.WriteFile(path, []byte(s), 0o644); err != nil {
			t.Fatal(err)
		}
		return path
	}
	planPath := write("plan.json", `{"kind":"qwen4-slot-plan","version":1,"experts":160,"layers":[{"layer":0,"slots":30},{"layer":2,"slots":18}]}`)
	for _, v := range []string{planPath, "auto:" + planPath} {
		p, err := parseSlotPlan(v, noEnv)
		if err != nil || p.kind != planFile || p.experts != 160 || p.weights[0] != 30 || p.weights[2] != 18 || len(p.weights) != 2 {
			t.Fatalf("%q: %+v %v", v, p, err)
		}
	}
	dump := `{"kind":"qwen4-layer-stats","version":1,"experts":4,"top_k":1,"layers":[{"layer":0,"cold":1,"reuse":[2,1]}]}` + "\n"
	statsPath := write("stats.jsonl", dump+dump)
	p, err = parseSlotPlan("auto", func(name string) string {
		if name == envLayerStats {
			return statsPath
		}
		return ""
	})
	if err != nil || p.kind != planStats || len(p.stats) != 2 {
		t.Fatalf("auto from %s: %+v %v", envLayerStats, p, err)
	}
	for _, bad := range []string{
		write("v2.json", `{"kind":"qwen4-slot-plan","version":2,"layers":[]}`),
		write("zero.json", `{"kind":"qwen4-slot-plan","version":1,"layers":[{"layer":0,"slots":0}]}`),
		write("other.json", `{"layers":[]}`),
		write("badstats.jsonl", dump+"{not json\n"),
	} {
		if p, err := parseSlotPlan(bad, noEnv); err == nil {
			t.Fatalf("%s accepted: %+v", bad, p)
		}
	}
}

func TestParseRebalance(t *testing.T) {
	for v, want := range map[string]rebalanceConfig{
		"": {}, "off": {}, "0": {}, "on": {On: true, Step: defaultRebalanceStep}, "1": {On: true, Step: defaultRebalanceStep},
		"on:3": {On: true, Step: 3}, "12": {On: true, Step: 12},
	} {
		if got, err := parseRebalance(v); err != nil || got != want {
			t.Fatalf("%q: %+v %v", v, got, err)
		}
	}
	for _, bad := range []string{"maybe", "on:0", "-2", "on:x", "2000"} {
		if got, err := parseRebalance(bad); err == nil {
			t.Fatalf("%q accepted: %+v", bad, got)
		}
	}
}

// The policy parser takes plan:SPEC (';' between weight items, case kept)
// and rebalance[:on|off|N].
func TestParsePolicySlotPlan(t *testing.T) {
	for spec, want := range map[string][][2]string{
		"exact+plan:l0-5=2;l30-39=0.5":      {{envExpertMode, "exact"}, {envSlotPlan, "l0-5=2;l30-39=0.5"}},
		"thr:0.03+plan:uniform":             {{envExpertMode, "threshold"}, {envExpertTau, "0.03"}, {envSlotPlan, "uniform"}},
		"thr:0.03+rebalance":                {{envExpertMode, "threshold"}, {envExpertTau, "0.03"}, {envSlotRebalance, "on"}},
		"exact+rebalance:4":                 {{envExpertMode, "exact"}, {envSlotRebalance, "4"}},
		"exact+OLLAMA_QWEN4_SLOT_PLAN=l3=2": {{envExpertMode, "exact"}, {envSlotPlan, "l3=2"}},
	} {
		got, err := ParsePolicy(spec)
		if err != nil || !slices.Equal(got.Env, want) {
			t.Fatalf("%q: %+v %v", spec, got, err)
		}
	}
	for _, bad := range []string{"exact+plan:l0=0", "exact+plan:/no/such.json", "exact+rebalance:maybe", "exact+rebalance:on:2:3"} {
		if p, err := ParsePolicy(bad); err == nil {
			t.Fatalf("%q accepted: %+v", bad, p)
		}
	}
}

func TestFitSlots(t *testing.T) {
	const experts, topK = 64, 4
	base := []int{16, 16, 16, 16}
	per := slices.Repeat([]int64{100}, 4)
	reuse := func(f func(d int) float64) []float64 {
		r := make([]float64, experts)
		for d := range r {
			r[d] = f(d)
		}
		return r
	}
	curves := []missCurve{
		newMissCurve(5, reuse(func(d int) float64 { return 0 })),                                 // all needs hit at once
		newMissCurve(5, reuse(func(d int) float64 { return 100 / float64(d+1) })),                // long tail
		newMissCurve(5, reuse(func(d int) float64 { return map[bool]float64{true: 10}[d < 8] })), // short reuse
		newMissCurve(5, reuse(func(d int) float64 { return 50 / float64(d+1) })),
	}
	got := fitSlots(curves, per, base, 6400, experts, topK)
	if sum(got) != sum(base) {
		t.Fatalf("fit %v changes the total %d", got, sum(base))
	}
	if got[0] != 8 || got[2] != 8 || got[1] <= got[3] || got[1] > 48 {
		t.Fatalf("fit %v: want layers 0 and 2 at the 0.5 floor and layer 1 > layer 3", got)
	}
	expected := func(s []int) (m float64) {
		for l := range s {
			m += curves[l].at(s[l])
		}
		return m
	}
	if expected(got) >= expected(base) {
		t.Fatalf("fit %v expects %v misses, uniform %v", got, expected(got), expected(base))
	}
	// Flat curves: the tie break keeps the uniform split.
	flat := slices.Repeat([]missCurve{newMissCurve(1, make([]float64, experts))}, 4)
	if got := fitSlots(flat, per, base, 6400, experts, topK); !slices.Equal(got, base) {
		t.Fatalf("flat fit %v", got)
	}
	// Mixed sizes: the greedy exchange stays within the budget.
	mixed := []int64{100, 200, 100, 200}
	g := fitSlots(curves, mixed, base, slotTotal(base, mixed), experts, topK)
	if slotTotal(g, mixed) > slotTotal(base, mixed) || g[1] <= base[1] {
		t.Fatalf("mixed fit %v", g)
	}
}

// Every plan keeps the uniform split's bytes exactly on the real shape
// (40 layers x 256 experts of 1.9 MB at 2000 MB).
func TestSlotPlansRealShapeBudget(t *testing.T) {
	const perExpert = 1900544
	c := &expertCache{experts: 256, topK: 8, cfg: expertCacheConfig{BudgetBytes: 2000e6}}
	c.store = &expertStore{}
	for range 40 {
		c.store.layers = append(c.store.layers, fakeLayerBytes(perExpert))
	}
	uniform, budget, err := c.planSlots(slotPlan{})
	if err != nil || budget > 2000e6 || 2000e6-budget >= perExpert || sum(uniform) != 1052 {
		t.Fatalf("uniform %v %d %v", uniform, budget, err)
	}
	reuse := make([]uint64, 256)
	for d := range reuse {
		reuse[d] = uint64(1000 / (d + 1))
	}
	dump := layerStatsDump{Kind: layerStatsKind, Version: 1, Experts: 256, TopK: 8}
	for l := range 40 {
		r := slices.Clone(reuse)
		for d := range r {
			r[d] = r[d] * uint64(1+l%5)
		}
		dump.Layers = append(dump.Layers, layerStatsEntry{Layer: l, Cold: 3, Reuse: r})
	}
	for _, spec := range []string{"l0-5=2+l30-39=0.5", "l0=100", "l0-39=7", "l10-20=0.01"} {
		p, err := parseSlotPlan(spec, noEnv)
		if err != nil {
			t.Fatal(err)
		}
		checkPlanTotal(t, c, p, budget, 1052)
	}
	checkPlanTotal(t, c, slotPlan{kind: planStats, spec: "stats", stats: []layerStatsDump{dump}}, budget, 1052)
	file := slotPlan{kind: planFile, spec: "file", weights: map[int]float64{0: 60, 1: 13}, experts: 256}
	checkPlanTotal(t, c, file, budget, 1052)
	if _, _, err := c.planSlots(slotPlan{kind: planFile, spec: "wrong", weights: map[int]float64{0: 1}, experts: 128}); err == nil {
		t.Fatal("a plan for 128 experts was accepted")
	}
}

func checkPlanTotal(t *testing.T, c *expertCache, p slotPlan, budget int64, total int) []int {
	t.Helper()
	s, b, err := c.planSlots(p)
	if err != nil || b != budget || sum(s) != total || slotTotal(s, c.perExpertBytes()) != budget {
		t.Fatalf("plan %s: %v (sum %d) budget %d %v", p, s, sum(s), b, err)
	}
	for l, n := range s {
		if n < c.topK || n > c.experts {
			t.Fatalf("plan %s: layer %d has %d slots", p, l, n)
		}
	}
	return s
}

// fakeLayerBytes is a store layer whose experts take n bytes (one part).
func fakeLayerBytes(n int64) expertLayerSource {
	var l expertLayerSource
	l.parts[0].stride = n
	return l
}

// tinyDecodeSteps decode for a while between prefills, so the reuse
// histograms fill and the rebalance moves slots.
func tinyDecodeSteps() []int {
	steps := []int{64}
	for i := range 60 {
		steps = append(steps, 1+4*(i%7/6))
		if i == 30 {
			steps = append(steps, 96)
		}
	}
	return steps
}

func TestExpertCacheExactWithSlotPlans(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		f := tinyFixture(t, dir)
		ref := f.model(t, nil)
		steps := tinyDecodeSteps()
		var want [][]float32
		for i, rows := range steps {
			mlx.Scoped(func() { want = append(want, bitsOf(f.forward(ref, f.input(rows, uint64(i))))) })
		}
		statsPath := filepath.Join(dir, "layer-stats.jsonl")
		run := func(name string, cfg expertCacheConfig, every int) *Model {
			m := f.model(t, &cfg)
			c := m.experts
			if got := slotTotal(c.slotCounts(), c.perExpertBytes()); got != c.slotBudget || c.slotBudget > cfg.BudgetBytes {
				t.Fatalf("%s: banks hold %d bytes, slot budget %d, budget %d", name, got, c.slotBudget, cfg.BudgetBytes)
			}
			for i, rows := range steps {
				if every > 0 && i > 0 && i%every == 0 {
					c.logRequest()
				}
				var got []float32
				mlx.Scoped(func() { got = bitsOf(f.forward(m, f.input(rows, uint64(i)))) })
				if !slices.Equal(got, want[i]) {
					t.Fatalf("%s: step %d (%d rows) differs from the resident model (slots %v)", name, i, rows, c.slotCounts())
				}
				if b := c.slotBytes(); b > c.slotBudget {
					t.Fatalf("%s: step %d: banks hold %d bytes over the slot budget %d", name, i, b, c.slotBudget)
				}
				for l, s := range c.layers {
					if s.gateUp.Weight.Dim(0) != s.slots || s.down.Scales.Dim(0) != s.slots || len(s.slotExpert) != s.slots {
						t.Fatalf("%s: layer %d bank shape does not match %d slots", name, l, s.slots)
					}
				}
			}
			c.logRequest()
			checkSlotTables(t, name, m)
			st := c.Stats()
			if st.Loads == 0 || st.Slots != sum(c.slotCounts()) || st.SlotBytes != c.slotBytes() {
				t.Fatalf("%s: stats %+v", name, st)
			}
			t.Logf("%s: slots %v, %+v", name, c.slotCounts(), st)
			return m
		}

		// Uniform with the stats dump: the per-layer counters add up.
		cfg := tinyCacheConfig(f, expertModeExact, tinySlots)
		cfg.LayerStatsPath = statsPath
		m := run("uniform", cfg, 20)
		dumps, err := readLayerStats(statsPath)
		if err != nil || len(dumps) < 3 {
			t.Fatalf("dump: %d lines %v", len(dumps), err)
		}
		var routes, misses, loads, tokens uint64
		for _, d := range dumps {
			tokens += d.Tokens
			for _, e := range d.Layers {
				routes, misses, loads = routes+e.Routes, misses+e.Misses, loads+e.Loads+e.PrefetchLoads
				var reuse uint64
				for _, v := range e.Reuse {
					reuse += v
				}
				if e.Hits+e.Misses != e.Routes || reuse+e.Cold != e.Needs || e.Slots != tinySlots {
					t.Fatalf("dump layer %+v", e)
				}
			}
		}
		st := m.experts.Stats()
		if routes != st.Routes || misses != st.Misses || loads != st.Loads+st.PrefetchLoaded || tokens != st.Tokens {
			t.Fatalf("dump sums routes %d misses %d loads %d tokens %d, stats %+v", routes, misses, loads, tokens, st)
		}

		// Explicit weights, a fitted stats plan, the helper's plan file and
		// the rebalance (with and without a plan) all stay exact.
		plans := map[string]slotPlan{}
		for _, spec := range []string{"l0=2+l2=0.5", "auto:" + statsPath} {
			p, err := parseSlotPlan(spec, noEnv)
			if err != nil {
				t.Fatal(err)
			}
			plans[spec] = p
		}
		var fitted []int
		for _, spec := range []string{"l0=2+l2=0.5", "auto:" + statsPath} {
			cfg := tinyCacheConfig(f, expertModeExact, tinySlots)
			cfg.SlotPlan = plans[spec]
			m := run(spec, cfg, 0)
			if slices.Equal(m.experts.baseSlots, slices.Repeat([]int{tinySlots}, tinyLayers)) {
				t.Fatalf("%s: plan %v is uniform", spec, m.experts.baseSlots)
			}
			if strings.HasPrefix(spec, "auto") {
				fitted = m.experts.baseSlots
			}
		}
		if s := plans["l0=2+l2=0.5"]; true {
			c := m.experts
			got, _, _ := c.planSlots(s)
			if !(got[0] > got[1] && got[1] > got[2]) || sum(got) != tinySlots*tinyLayers {
				t.Fatalf("weights l0=2+l2=0.5: %v", got)
			}
		}
		if py, err := exec.LookPath("python3"); err == nil {
			planPath := filepath.Join(dir, "plan.json")
			out, err := exec.Command(py, "-I", filepath.Join("..", "..", "..", "runs", "qwen4", "slot_plan.py"), statsPath, "-o", planPath).CombinedOutput()
			if err != nil {
				t.Fatalf("slot_plan.py: %v\n%s", err, out)
			}
			t.Logf("slot_plan.py:\n%s", out)
			var file struct {
				TotalSlots int `json:"total_slots"`
				Layers     []struct{ Layer, Slots int }
			}
			data, _ := os.ReadFile(planPath)
			if err := json.Unmarshal(data, &file); err != nil {
				t.Fatal(err)
			}
			var helper []int
			for _, l := range file.Layers {
				helper = append(helper, l.Slots)
			}
			if !slices.Equal(helper, fitted) || file.TotalSlots != tinySlots*tinyLayers {
				t.Fatalf("slot_plan.py plan %v (total %d), Go fit %v", helper, file.TotalSlots, fitted)
			}
			p, err := parseSlotPlan(planPath, noEnv)
			if err != nil {
				t.Fatal(err)
			}
			cfg := tinyCacheConfig(f, expertModeExact, tinySlots)
			cfg.SlotPlan = p
			if m := run("plan file", cfg, 0); !slices.Equal(m.experts.baseSlots, fitted) {
				t.Fatalf("plan file allocates %v, written %v", m.experts.baseSlots, fitted)
			}
		} else {
			t.Log("python3 not found: slot_plan.py not run")
		}
		for _, tc := range []struct {
			name string
			plan slotPlan
			pf   prefetchPredictor
		}{
			{"rebalance", slotPlan{}, prefetchTau},
			{"rebalance/prefetch off", slotPlan{}, prefetchOff},
			{"rebalance/plan", plans["l0=2+l2=0.5"], prefetchTau},
		} {
			cfg := tinyCacheConfig(f, expertModeExact, tinySlots)
			cfg.SlotPlan, cfg.Prefetch.Predictor = tc.plan, tc.pf
			cfg.Rebalance = rebalanceConfig{On: true, Step: 3}
			m := run(tc.name, cfg, 6)
			if m.experts.rebal.moved == 0 {
				t.Fatalf("%s: the rebalance moved no slot", tc.name)
			}
			if slices.Equal(m.experts.slotCounts(), m.experts.baseSlots) {
				t.Fatalf("%s: slots %v are the load-time plan", tc.name, m.experts.slotCounts())
			}
			t.Logf("%s: moved %d in %d steps", tc.name, m.experts.rebal.moved, m.experts.rebal.steps)
		}
	})
}

// Threshold mode under a plan and the rebalance matches its masked
// reference (residency decides what is dropped; the mask is the visit's).
func TestExpertCacheThresholdWithSlotPlans(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		f := tinyFixture(t, dir)
		ref := f.model(t, nil)
		plan, err := parseSlotPlan("l0=0.5+l2=2", noEnv)
		if err != nil {
			t.Fatal(err)
		}
		cfg := tinyCacheConfig(f, expertModeThreshold, tinySlots)
		cfg.Tau, cfg.SlotPlan, cfg.Rebalance = 0.15, plan, rebalanceConfig{On: true, Step: 3}
		m := f.model(t, &cfg)
		var keeps [][]bool
		m.experts.hook = func(v expertVisit) { keeps = append(keeps, slices.Clone(v.keep)) }
		for i, rows := range tinyDecodeSteps() {
			if i > 0 && i%6 == 0 {
				m.experts.logRequest()
			}
			keeps = nil
			var got, want []float32
			mlx.Scoped(func() {
				x := f.input(rows, uint64(300+i))
				got = bitsOf(f.forward(m, x))
				want = bitsOf(maskedForward(f, ref, x, keeps, false))
			})
			if !slices.Equal(got, want) {
				t.Fatalf("step %d (%d rows) differs from the masked reference (slots %v)", i, rows, m.experts.slotCounts())
			}
			if m.experts.slotBytes() > m.experts.slotBudget {
				t.Fatalf("step %d: over the slot budget", i)
			}
		}
		checkSlotTables(t, "threshold", m)
		if st := m.experts.Stats(); st.Dropped == 0 || m.experts.rebal.moved == 0 {
			t.Fatalf("dropped %d, moved %d", st.Dropped, m.experts.rebal.moved)
		}
	})
}

// A policy's plan resizes the banks (reconfigure) and the next policy's
// uniform split puts them back, exact either way.
func TestReconfigureSlotPlan(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		f := tinyFixture(t, dir)
		ref := f.model(t, nil)
		cfg := tinyCacheConfig(f, expertModeExact, tinySlots)
		m := f.model(t, &cfg)
		for i, spec := range []string{"l1=3", "uniform", "l0=0.3+l2=4"} {
			p, err := parseSlotPlan(spec, noEnv)
			if err != nil {
				t.Fatal(err)
			}
			next := cfg
			next.SlotPlan = p
			if err := m.experts.reconfigure(next); err != nil {
				t.Fatal(err)
			}
			want, _, _ := m.experts.planSlots(p)
			if got := m.experts.slotCounts(); !slices.Equal(got, want) {
				t.Fatalf("%s: slots %v, want %v", spec, got, want)
			}
			for l, s := range m.experts.layers {
				for slot, e := range s.slotExpert {
					if e != slot {
						t.Fatalf("%s: layer %d slot %d holds %d after the reset", spec, l, slot, e)
					}
				}
			}
			for j, rows := range []int{1, 5, 64, 1} {
				var got, exp []float32
				mlx.Scoped(func() {
					x := f.input(rows, uint64(500+10*i+j))
					got, exp = bitsOf(f.forward(m, x)), bitsOf(f.forward(ref, x))
				})
				if !slices.Equal(got, exp) {
					t.Fatalf("%s: %d rows differ from the resident model", spec, rows)
				}
			}
			checkSlotTables(t, fmt.Sprint(spec), m)
		}
	})
}
