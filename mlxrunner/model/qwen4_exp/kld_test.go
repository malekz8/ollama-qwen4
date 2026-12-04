package qwen4_exp

import (
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"

	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/cache"
)

// TestTeacherForcedKLD runs the KLD tool's engine end to end on the tiny
// whole model with the expert cache and its MTP head: the exact reference
// with chunked prefill, then policies (exact, threshold twice, verify
// blocks), lenient deltas, and reference reuse.
func TestTeacherForcedKLD(t *testing.T) {
	for _, name := range policyEnv {
		t.Setenv(name, "")
		os.Unsetenv(name)
	}
	t.Setenv(envReadChunkKB, "4")
	dir := t.TempDir()
	ref := filepath.Join(t.TempDir(), "ref.bin")
	mlxtest.Run(t, func(t *mlxtest.T) {
		f := tinyFixture(t, dir)
		cfg := tinyCacheConfig(f, expertModeExact, tinySlots)
		m := f.fullModel(t, &cfg)
		tf := newTeacherForced(m)
		c := m.Config
		tf.newDraftCaches = func() []cache.Cache {
			// The tiny MTP layer is linear attention (the real one is full
			// attention with two KV caches).
			convDim := 2*c.LinearNumKeyHeads*c.LinearKeyHeadDim + c.LinearNumValueHeads*c.LinearValueHeadDim
			return []cache.Cache{cache.NewRecurrentCache(c.LinearConvKernelDim-1, convDim, c.LinearNumValueHeads, c.LinearValueHeadDim, c.LinearKeyHeadDim)}
		}
		r := rand.New(rand.NewPCG(3, 4))
		doc := func(n int) []int32 {
			out := make([]int32, n)
			for i := range out {
				out[i] = int32(r.IntN(tinyVocab))
			}
			return out
		}
		var policies []Policy
		for _, spec := range []string{"exact", "thr:0.2+prefetch:off", "thr:0.2+prefetch:off", "thr:0.1+block:2+draft:0.5+rough:0", "exact+block:3"} {
			p, err := ParsePolicy(spec)
			if err != nil {
				t.Fatal(err)
			}
			policies = append(policies, p)
		}
		opts := TeacherForcedOptions{
			Docs: [][]int32{doc(40), doc(30)}, Context: 24, Prefill: 5, PrefillChunk: 2, TopK: 16, RefPath: ref,
			Policies: policies, Lenient: []float64{0, 0.1, 0.5}, Temperature: 1,
		}
		var results []PolicyResult
		if err := tf.Run(opts, func(r PolicyResult) error { results = append(results, r); return nil }); err != nil {
			t.Fatal(err)
		}
		if len(results) != 1+len(policies) || !results[0].Reference {
			t.Fatalf("results: %+v", results)
		}
		positions := opts.Positions()
		// windows of 24+16 and 24+6 tokens, 5 prefilled each
		if positions != (24-5)+(16-5)+(24-5)+(6-5) {
			t.Fatalf("positions %d", positions)
		}
		for i, r := range results {
			t.Logf("%-24s kld %.4g p99 %.4g top1 %.3f dNLL %+.4f miss/t %.1f drop/t %.1f hit %.2f kld_T %.4g lenient %+v verify %d kept/v %.2f rough %.2f kld_kept %.4g",
				r.Policy, r.KLDMean, r.KLDP99, r.Top1Agree, r.NLLDelta, r.MissesPerToken, r.DroppedPerToken, r.HitRate, r.KLDTMean, r.Lenient,
				r.VerifyForwards, r.KeptPerVerify, r.RoughRowFrac, r.KLDKeptMean)
			if r.Positions != positions || r.DraftPositions != positions {
				t.Fatalf("%d %s: positions %d, drafts %d, want %d", i, r.Policy, r.Positions, r.DraftPositions, positions)
			}
			if len(r.Lenient) != 3 {
				t.Fatalf("%s: lenient %+v", r.Policy, r.Lenient)
			}
			// delta 0 (standard speculative sampling) is lossless
			if d := math.Abs(r.Lenient[0].KLDMean - r.KLDTMean); d > 1e-6*(1+r.KLDTMean) || r.LosslessErr > 1e-5 {
				t.Fatalf("%s: delta-0 KLD %v, KLD at T %v, worst position %v", r.Policy, r.Lenient[0].KLDMean, r.KLDTMean, r.LosslessErr)
			}
			// at T = 1 KL_T is the main KLD up to float paths
			if !r.Reference && math.Abs(r.KLDTMean-r.KLDMean) > 1e-4+1e-3*r.KLDMean {
				t.Fatalf("%s: KLD at T=1 %v, KLD %v", r.Policy, r.KLDTMean, r.KLDMean)
			}
			if a := r.Lenient; a[1].Accept < a[2].Accept-1e-9 || a[2].Accept < a[0].Accept-1e-9 || a[0].Accept <= 0 {
				t.Fatalf("%s: acceptance not monotone in delta: %+v", r.Policy, a)
			}
		}
		exact, thr, thr2, block, exactBlock := results[1], results[2], results[3], results[4], results[5]
		if exact.KLDMean != 0 || exact.Top1Agree != 1 || exact.NLLDelta != 0 || exact.DroppedPerToken != 0 {
			t.Fatalf("exact vs reference: %+v", exact)
		}
		if exact.MissesPerToken == 0 || exact.HitRate >= 1 {
			t.Fatalf("exact: the tiny cache should miss: %+v", exact)
		}
		if thr.KLDMean <= 0 || thr.DroppedPerToken <= 0 || thr.Top1Agree >= 1 && thr.KLDMax == 0 {
			t.Fatalf("threshold: %+v", thr)
		}
		// Every policy starts from the load-time slot banks: the same
		// policy twice gives the same numbers.
		if thr.KLDMean != thr2.KLDMean || thr.MissesPerToken != thr2.MissesPerToken || thr.DroppedPerToken != thr2.DroppedPerToken {
			t.Fatalf("threshold twice: %+v vs %+v", thr, thr2)
		}
		// draft rows read fewer experts: some are rough, and the kept rows
		// are no worse than all rows
		if block.VerifyForwards == 0 || block.KeptPerVerify >= 3 || block.KeptPerVerify < 1 || block.RoughRowFrac <= 0 ||
			block.KLDKeptMean > block.KLDMean || block.Block != 2 {
			t.Fatalf("verify block: %+v", block)
		}
		if exactBlock.VerifyForwards == 0 || exactBlock.RoughRowFrac != 0 || exactBlock.KLDKeptMean != exactBlock.KLDMean || exactBlock.KLDMean > 1e-3 {
			t.Fatalf("exact verify block: %+v", exactBlock)
		}

		// The reference is reused when nothing changed.
		results = nil
		opts.Policies = policies[:1]
		if err := tf.Run(opts, func(r PolicyResult) error { results = append(results, r); return nil }); err != nil {
			t.Fatal(err)
		}
		if len(results) != 1 || results[0].Reference || results[0].KLDMean != 0 {
			t.Fatalf("rerun: %+v", results)
		}
		// The environment is restored.
		if v, ok := os.LookupEnv(envExpertMode); ok {
			t.Fatalf("%s left set to %q", envExpertMode, v)
		}
	})
}
