package qwen4_exp

import (
	"cmp"
	"math"
	"slices"
	"testing"
)

func TestParsePrefetchConfig(t *testing.T) {
	for in, want := range map[string]prefetchPredictor{"": prefetchTau, "tau": prefetchTau, "on": prefetchTau, "router": prefetchRouter, "off": prefetchOff, "0": prefetchOff} {
		if got, err := parsePrefetchPredictor(in); err != nil || got != want {
			t.Errorf("%q: %v %v", in, got, err)
		}
	}
	if _, err := parsePrefetchPredictor("cooc"); err == nil {
		t.Error("cooc was accepted")
	}
	t.Setenv(envPrefetch, "router")
	t.Setenv(envPrefetchN, "4")
	if cfg, err := prefetchConfigFromEnv(); err != nil || cfg.Predictor != prefetchRouter || cfg.N != 4 || cfg.String() != "router:4" {
		t.Fatalf("%+v %v", cfg, err)
	}
	t.Setenv(envPrefetchN, "0")
	if _, err := prefetchConfigFromEnv(); err == nil {
		t.Fatal("N 0 was accepted")
	}
	t.Setenv(envPrefetchN, "6")
	t.Setenv(envPrefetchMargin, "1.35")
	if cfg, err := prefetchConfigFromEnv(); err != nil || cfg.Margin != 1.35 || cfg.String() != "router:6:m1.35" {
		t.Fatalf("margin parse: %+v %v", cfg, err)
	}
	t.Setenv(envPrefetchMargin, "0")
	if _, err := prefetchConfigFromEnv(); err == nil {
		t.Fatal("margin 0 was accepted")
	}
}

func TestPrefetchMarginFilter(t *testing.T) {
	// Row 0 top-3 normalized weights: 0.556, 0.333, 0.111
	probs := []float32{0.5, 0.3, 0.1, 0.05, 0.03, 0.02}
	cfg := defaultExpertCacheConfig()
	cfg.Mode, cfg.Tau = expertModeThreshold, 0.25
	c := &expertCache{cfg: cfg, experts: 6, topK: 3}

	// Margin 1.0: effTau=0.25 -> keeps experts 0 (0.556) and 1 (0.333).
	p1 := newPrefetcher(c, prefetchConfig{Predictor: prefetchTau, N: 3, Margin: 1.0, MaxRows: 8}, 2)
	if got, _ := p1.rank(probs, 1, 1); !slices.Equal(got, []int{0, 1}) {
		t.Fatalf("margin 1.0: got %v, want [0 1]", got)
	}

	// Margin 1.5: effTau=0.375 -> trims borderline expert 1 (0.333), keeps only expert 0 (0.556).
	p2 := newPrefetcher(c, prefetchConfig{Predictor: prefetchTau, N: 3, Margin: 1.5, MaxRows: 8}, 2)
	if got, _ := p2.rank(probs, 1, 1); !slices.Equal(got, []int{0}) {
		t.Fatalf("margin 1.5: got %v, want [0]", got)
	}

	// Large margin caps effTau at 1.0 -> prefetches nothing.
	p3 := newPrefetcher(c, prefetchConfig{Predictor: prefetchTau, N: 3, Margin: 5.0, MaxRows: 8}, 2)
	if got, _ := p3.rank(probs, 1, 1); len(got) != 0 {
		t.Fatalf("margin 5.0: got %v, want empty", got)
	}
}

func TestParseExactBoundaryLayers(t *testing.T) {
	for _, tc := range []struct {
		in          string
		first, last int
		wantFmt     string
	}{
		{"0", 0, 0, "0"},
		{"off", 0, 0, "0"},
		{"1", 1, 1, "1"},
		{"2", 2, 2, "2"},
		{"1:0", 1, 0, "1:0"},
		{"2:1", 2, 1, "2:1"},
		{"0:2", 0, 2, "0:2"},
	} {
		f, l, err := parseExactBoundaryLayers(tc.in)
		if err != nil || f != tc.first || l != tc.last {
			t.Fatalf("%q: got (%d, %d, %v), want (%d, %d, nil)", tc.in, f, l, err, tc.first, tc.last)
		}
		if got := formatExactBoundaryLayers(f, l); got != tc.wantFmt {
			t.Fatalf("format(%d, %d) = %q, want %q", f, l, got, tc.wantFmt)
		}
	}
	for _, bad := range []string{"-1", "1:-1", "abc", "1:2:3"} {
		if _, _, err := parseExactBoundaryLayers(bad); err == nil {
			t.Fatalf("expected error for %q", bad)
		}
	}
}

// The look-ahead ranking: the tau predictor reads each row's predicted
// top-k whose normalized weight passes the target visit's fetch rule, the
// router predictor each row's top N by probability.
func TestPrefetchRank(t *testing.T) {
	probs := []float32{
		0.5, 0.3, 0.1, 0.05, 0.03, 0.02, // top-3 0, 1, 2: weights .556 .333 .111
		0.02, 0.03, 0.05, 0.6, 0.2, 0.1, // top-3 3, 4, 5: weights .667 .222 .111
	}
	rank := func(mode expertMode, predictor prefetchPredictor, n int, verify bool) ([]int, []bool) {
		cfg := defaultExpertCacheConfig()
		cfg.Mode, cfg.Tau, cfg.DraftRows.Tau = mode, 0.25, 0.7
		c := &expertCache{cfg: cfg, experts: 6, topK: 3}
		c.verify.on = verify
		p := newPrefetcher(c, prefetchConfig{Predictor: predictor, N: n, MaxRows: 8}, 2)
		return p.rank(probs, 2, 1)
	}
	for _, tc := range []struct {
		name      string
		mode      expertMode
		predictor prefetchPredictor
		n         int
		verify    bool
		want      []int
	}{
		{"threshold", expertModeThreshold, prefetchTau, 3, false, []int{3, 0, 1}},
		{"threshold N 1", expertModeThreshold, prefetchTau, 1, false, []int{3, 0}},
		{"threshold verify draft row", expertModeThreshold, prefetchTau, 3, true, []int{0, 1}},
		{"exact", expertModeExact, prefetchTau, 3, false, []int{3, 0, 1, 4, 2, 5}},
		{"router", expertModeThreshold, prefetchRouter, 2, false, []int{3, 0, 1, 4}},
	} {
		got, protect := rank(tc.mode, tc.predictor, tc.n, tc.verify)
		if !slices.Equal(got, tc.want) {
			t.Errorf("%s: %v, want %v", tc.name, got, tc.want)
		}
		if tc.n == 3 && !slices.Equal(protect, []bool{true, true, true, true, true, true}) {
			t.Errorf("%s: protect %v", tc.name, protect)
		}
	}
	// Protection covers each row's top max(k, N), whatever N.
	if _, protect := rank(expertModeThreshold, prefetchTau, 1, false); !slices.Equal(protect, []bool{true, true, true, true, true, true}) {
		t.Errorf("protect with N 1: %v (want the per-row top-k)", protect)
	}
}

// topIndices is the prefix of a stable descending sort, ties and NaN included.
func TestTopIndices(t *testing.T) {
	r := []float32{0.1, 0.5, 0.5, float32(math.NaN()), 0.9, 0.1, 0.5, 0, 0.9}
	for n := 1; n <= len(r); n++ {
		order := make([]int, len(r))
		for i := range order {
			order[i] = i
		}
		slices.SortStableFunc(order, func(a, b int) int { return cmp.Compare(r[b], r[a]) })
		if got := topIndices(r, n, nil); !slices.Equal(got, order[:n]) {
			t.Fatalf("n=%d: %v, want %v", n, got, order[:n])
		}
	}
}
