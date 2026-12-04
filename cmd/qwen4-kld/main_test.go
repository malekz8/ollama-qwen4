package main

import (
	"bytes"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/mlxrunner/model/qwen4_exp"
)

const sampleVMStat = `Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                               12345.
Pages active:                            200000.
Pages inactive:                          190000.
Pages wired down:                        150000.
"Translation faults":                 123456789.
Anonymous pages:                         250000.
Pages occupied by compressor:             50000.
`

func TestParseVMStat(t *testing.T) {
	used, err := parseVMStat(sampleVMStat)
	if err != nil {
		t.Fatal(err)
	}
	if want := int64(150000+250000+50000) * 16384; used != want {
		t.Fatalf("used %d, want %d", used, want)
	}
	if _, err := parseVMStat("Pages wired down: 1."); err == nil {
		t.Fatal("expected an error without a page size")
	}
}

// The gate for a first real run: dense 3.0 + MTP 0.96 + 2000 MB experts +
// 256 MB MLX cache + KV + 800 MB scratch + 2.5 GB margin.
func TestGate(t *testing.T) {
	g := gate{fixed: denseFloor + mtpFloor, budget: 2e9, mlxCache: 256 << 20, kv: 0.03e9, scratch: 0.8e9, margin: marginGate}
	want := int64(3.0e9 + 0.96e9 + 2e9 + float64(256<<20) + 0.03e9 + 0.8e9 + 2.5e9)
	if g.need() != want {
		t.Fatalf("need %d, want %d", g.need(), want)
	}
	g.reclaimable = want
	if !g.ok() {
		t.Fatal("gate should pass at exactly the need")
	}
	g.reclaimable = want - 1
	if g.ok() {
		t.Fatal("gate should refuse")
	}
}

func TestPressureWatch(t *testing.T) {
	t0 := time.Unix(1000, 0)
	at := func(ms int) time.Time { return t0.Add(time.Duration(ms) * time.Millisecond) }
	type step struct {
		ms    int
		level uint32
		abort bool
	}
	for name, steps := range map[string][]step{
		"normal never aborts": {{0, 1, false}, {5000, 1, false}, {60000, 1, false}},
		"warning for 2 s":     {{0, 2, false}, {1000, 2, false}, {1999, 2, false}, {2000, 2, true}},
		"warning that settles": {{0, 2, false}, {1500, 2, false}, {1750, 1, false}, {2000, 2, false},
			{3500, 2, false}, {4000, 2, true}},
		"critical for 1 s":          {{0, 4, false}, {500, 4, false}, {1000, 4, true}},
		"critical spike then warn":  {{0, 4, false}, {750, 2, false}, {1500, 2, false}, {2000, 2, true}},
		"critical spike then clear": {{0, 4, false}, {750, 1, false}, {1500, 4, false}, {2250, 1, false}, {10000, 1, false}},
	} {
		var w pressureWatch
		for _, s := range steps {
			if abort, why := w.observe(s.level, at(s.ms)); abort != s.abort {
				t.Fatalf("%s: at %d ms level %d: abort %v (%s), want %v", name, s.ms, s.level, abort, why, s.abort)
			}
		}
	}
	if warnHold != 2*time.Second || criticalHold != time.Second || watchEvery > time.Second/2 {
		t.Fatalf("holds %s / %s every %s", warnHold, criticalHold, watchEvery)
	}
}

func TestParsePolicies(t *testing.T) {
	ps, err := parsePolicies(" exact, thr:0.08 ,thr:0.12+prefetch:off,thr:0.08+block:2,,")
	if err != nil {
		t.Fatal(err)
	}
	var names []string
	for _, p := range ps {
		names = append(names, p.Name)
	}
	if strings.Join(names, ",") != "exact,thr:0.08,thr:0.12+prefetch:off,thr:0.08+block:2" || ps[3].Block != 2 {
		t.Fatalf("policies %+v", ps)
	}
	if got := ps[2].Env; len(got) != 3 || got[0] != [2]string{"OLLAMA_QWEN4_EXPERT_MODE", "threshold"} ||
		got[1] != [2]string{"OLLAMA_QWEN4_EXPERT_TAU", "0.12"} || got[2] != [2]string{"OLLAMA_QWEN4_PREFETCH", "off"} {
		t.Fatalf("env %v", got)
	}
	if ps, err := parsePolicies(""); err != nil || len(ps) != 0 {
		t.Fatalf("empty: %v %v", ps, err)
	}
	for _, bad := range []string{"thr:0.08,thr:0.08", "thr:abc", "fast", "OLLAMA_QWEN4_EXPERT_BUDGET_MB=1"} {
		if _, err := parsePolicies(bad); err == nil {
			t.Fatalf("%q accepted", bad)
		}
	}
}

func TestParseDeltas(t *testing.T) {
	d, err := parseDeltas("0, 0.05,0.1,0.2")
	if err != nil || len(d) != 4 || d[0] != 0 || d[3] != 0.2 {
		t.Fatalf("%v %v", d, err)
	}
	for _, bad := range []string{"-0.1", "1.5", "x", "NaN"} {
		if _, err := parseDeltas(bad); err == nil {
			t.Fatalf("%q accepted", bad)
		}
	}
}

func TestCapTokens(t *testing.T) {
	docs := capTokens([][]int32{{1, 2, 3}, {4, 5, 6}, {7}}, 4)
	if len(docs) != 2 || len(docs[1]) != 1 {
		t.Fatalf("capTokens: %v", docs)
	}
}

func TestSummary(t *testing.T) {
	var buf bytes.Buffer
	lenient := []qwen4_exp.LenientResult{{Delta: 0, KLDMean: 0.01, Accept: 0.6}, {Delta: 0.1, KLDMean: 0.05, Accept: 0.75}}
	printSummary(&buf, []qwen4_exp.PolicyResult{
		{Policy: "exact", Reference: true, Positions: 1000, RefTopK: 256, Lenient: lenient, Temperature: 1},
		{Policy: "thr:0.08", KLDMean: 0.01, Lenient: lenient, KLDTMean: 0.01, Temperature: 1},
		{Policy: "thr:0.08+block:2", KLDMean: 0.02, KLDKeptMean: 0.015, VerifyForwards: 334, Block: 2},
	}, 0.04)
	out := buf.String()
	for _, want := range []string{"exact (reference)", "≈ 0.05", "≈ 0.06", "ADDITIVE ESTIMATE", "verify-block policy", "kld_kept", "d=0.1 kld (accept)", "0.05 (0.750)"} {
		if !strings.Contains(out, want) {
			t.Fatalf("summary lacks %q:\n%s", want, out)
		}
	}
}
