package qwen4_exp

import (
	"math"
	"path/filepath"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/nn"
)

func TestSecondaryTreeRowsZeroExtraFetchAndCleanup(t *testing.T) {
	p := draftRowPolicy{On: true, Tau: 0.15, TauStep: 0.05, RoughMass: 0.20}
	var vs verifyState
	vs.pending = true
	vs.pendingSecondary = []bool{false, false, true}
	vs.beginForward(p, expertModeThreshold, 1, 3)

	if !vs.on {
		t.Fatal("verifyState did not activate")
	}
	// Primary spine row 1 keeps policy Tau (0.15).
	if got := vs.rowPolicy(p, 1).Tau; got != 0.15 {
		t.Fatalf("primary row 1 tau = %g, want 0.15", got)
	}
	// Secondary branch row 2 must force Tau = 1.0 (zero extra SSD reads).
	secPolicy := vs.rowPolicy(p, 2)
	if secPolicy.Tau != 1.0 || secPolicy.TauStep != 0 {
		t.Fatalf("secondary row 2 policy = %+v, want Tau=1.0, TauStep=0", secPolicy)
	}

	// Verify draftKeep with secPolicy keeps resident + primary-loaded experts
	// and drops every other missing expert regardless of weight.
	ids := []int32{10, 20, 30}
	norm := []float64{0.50, 0.30, 0.20}
	resident := []bool{true, false, false}
	base := []bool{true, true, true}
	loaded := map[int32]bool{20: true}
	used := map[int32]bool{10: true, 20: true}
	keep := make([]bool, 3)

	extra := draftKeep(secPolicy, ids, norm, resident, base, loaded, used, keep)
	if !keep[0] || !keep[1] || keep[2] {
		t.Fatalf("secondary draftKeep = %v, want [true true false]", keep)
	}
	if math.Abs(extra-0.20) > 1e-9 {
		t.Fatalf("secondary extra dropped mass = %g, want 0.20", extra)
	}

	// Next non-tree verify forward must not inherit stale secondary flags.
	vs.pending = true
	vs.beginForward(p, expertModeThreshold, 1, 3)
	if vs.secondary != nil {
		t.Fatalf("stale secondary flags leaked to next forward: %v", vs.secondary)
	}
	if got := vs.rowPolicy(p, 2).Tau; math.Abs(got-0.20) > 1e-9 {
		t.Fatalf("non-tree row 2 tau = %g, want 0.20", got)
	}
}

func TestLowRAMSlotPlansParse(t *testing.T) {
	for _, tc := range []struct {
		file      string
		wantSlots int
	}{
		{"slot_plan_2800.json", 1473},
		{"slot_plan_3000.json", 1578},
	} {
		path := filepath.Join("..", "..", "..", "runs", "qwen4", tc.file)
		plan, err := parseSlotPlan(path, func(string) string { return "" })
		if err != nil {
			t.Fatalf("parseSlotPlan(%s): %v", tc.file, err)
		}
		if plan.kind != planFile || plan.experts != 256 || len(plan.weights) != 40 {
			t.Fatalf("%s: kind=%v experts=%d layers=%d", tc.file, plan.kind, plan.experts, len(plan.weights))
		}
		var sum float64
		for _, w := range plan.weights {
			sum += w
		}
		if int(sum) != tc.wantSlots {
			t.Fatalf("%s: total slots = %g, want %d", tc.file, sum, tc.wantSlots)
		}
	}
}

func TestHybridTreeLayersMatchLinearPaths(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		pattern := func(rows, cols, salt int) *mlx.Array {
			values := make([]float32, rows*cols)
			for i := range values {
				values[i] = float32(((i*37+salt)%113)-56) * 0.02
			}
			return mlx.FromValues(values, rows, cols).AsType(mlx.DTypeBFloat16)
		}

		// Tree: root 0 -> primary spine 1 -> 2, secondary branch 3 off root 0.
		parents := []int{-1, 0, 1, 0}
		sched, err := nn.BuildTreeSchedule(parents, 3)
		if err != nil {
			t.Fatalf("BuildTreeSchedule: %v", err)
		}

		// --- 1. LinearAttention (Gated DeltaNet) tree forward + CommitTree ---
		cfg := &Config{
			HiddenSize:          8,
			LinearNumKeyHeads:   2,
			LinearNumValueHeads: 4,
			LinearKeyHeadDim:    4,
			LinearValueHeadDim:  4,
			LinearConvKernelDim: 3,
			NumAttentionHeads:   2,
			NumKeyValueHeads:    2,
			HeadDim:             4,
			RopeDim:             4,
			Scale:               0.5,
			RMSNormEps:          1e-6,
			IndexerNumHeads:     1,
			IndexerKVHeads:      1,
			IndexerHeadDim:      4,
			IndexerBudget:       32,
			IndexerCompressRatio: 4,
			NGramSize:           3,
			HeadsPerNGram:       2,
			PLEConvKernelSize:   2,
			EOSTokenID:          9,
			HCCount:             1,
		}
		cfg.RopeParameters.RopeTheta = 10000

		const packed, value = 32, 16
		lin := &linearAttention{
			QKV:        nn.NewLinear(pattern(packed, 8, 1), nil),
			Z:          nn.NewLinear(pattern(value, 8, 2), nil),
			B:          nn.NewLinear(pattern(4, 8, 3), nil),
			A:          nn.NewLinear(pattern(4, 8, 4), nil),
			Out:        nn.NewLinear(pattern(8, value, 5), nil),
			Conv:       nn.NewConv1d(pattern(packed, 3, 6).ExpandDims(2), nil, 1, 0, 1, packed),
			NormWeight: mlx.AddScalar(mlx.Zeros(mlx.DTypeBFloat16, 4), 1),
			DtBias:     mlx.Zeros(mlx.DTypeFloat32, 4),
			AExp:       mlx.AddScalar(mlx.Zeros(mlx.DTypeFloat32, 4), 0.2),
		}
		tokVec := func(tok int32) *mlx.Array {
			vals := make([]float32, 8)
			for j := range vals {
				vals[j] = float32(((int(tok)*13+j*7)%29)-14) * 0.03
			}
			return mlx.FromValues(vals, 1, 1, 8).AsType(mlx.DTypeBFloat16)
		}
		seqVecs := func(toks ...int32) *mlx.Array {
			xs := make([]*mlx.Array, len(toks))
			for i, tok := range toks {
				xs[i] = tokVec(tok)
			}
			return mlx.Concatenate(xs, 1)
		}

		// Compare DeltaNet tree verify + CommitTree([0, 3]) + next token against linear [1,2] -> [4,7] -> [8].
		recT := cache.NewRecurrentCache(2, packed, 4, 4, 4)
		recR := cache.NewRecurrentCache(2, packed, 4, 4, 4)
		defer recT.Free()
		defer recR.Free()

		preB := &batch.Batch{InputIDs: mlx.FromValues([]int32{1, 2}, 1, 2), SeqOffsets: []int32{0}, SeqQueryLens: []int32{2}}
		lin.Forward(seqVecs(1, 2), preB, recT, cfg)
		lin.Forward(seqVecs(1, 2), preB, recR, cfg)

		pending := newTreePendingCommit(2)
		defer pending.close()
		treeB := &batch.Batch{InputIDs: mlx.FromValues([]int32{4, 5, 6, 7}, 1, 4), SeqOffsets: []int32{2}, SeqQueryLens: []int32{4}}
		nn.SetBatchTree(treeB, sched)
		gotDeltaTree := lin.forwardTree(seqVecs(4, 5, 6, 7), treeB, recT, sched, pending, 0, cfg)
		// Commit secondary branch [0, 3] (tokens [4, 7]).
		de := pending.delta[0]
		pathIdx := mlx.FromValues([]int32{0, 3}, 2)
		pathB := &batch.Batch{InputIDs: mlx.FromValues([]int32{4, 7}, 1, 2), SeqOffsets: []int32{2}, SeqQueryLens: []int32{2}}
		_, stPath := nn.GatedDelta(pathB, de.convOut.TakeAxis(pathIdx, 1), de.ba.TakeAxis(pathIdx, 1), lin.DtBias, lin.AExp, nn.WithRecurrentState(nil, de.initDelta))
		recT.CommitTree(nn.TreeConvStateForPath(de.initConv, de.qkv, []int{0, 3}), stPath[0], 2)
		nextB := &batch.Batch{InputIDs: mlx.FromValues([]int32{8}, 1, 1), SeqOffsets: []int32{4}, SeqQueryLens: []int32{1}}
		gotDeltaNext := lin.Forward(seqVecs(8), nextB, recT, cfg)

		refBranchB := &batch.Batch{InputIDs: mlx.FromValues([]int32{4, 7}, 1, 2), SeqOffsets: []int32{2}, SeqQueryLens: []int32{2}}
		wantDeltaBranch := lin.Forward(seqVecs(4, 7), refBranchB, recR, cfg)
		wantDeltaNext := lin.Forward(seqVecs(8), nextB, recR, cfg)

		mlx.Eval(gotDeltaTree, gotDeltaNext, wantDeltaBranch, wantDeltaNext)
		checkClose := func(name string, a, b *mlx.Array) {
			t.Helper()
			af := mlx.Contiguous(a, false).AsType(mlx.DTypeFloat32).Floats()
			bf := mlx.Contiguous(b, false).AsType(mlx.DTypeFloat32).Floats()
			var maxDiff float64
			for i := range bf {
				if d := math.Abs(float64(af[i] - bf[i])); d > maxDiff {
					maxDiff = d
				}
			}
			if maxDiff > 5e-3 {
				t.Fatalf("%s: maxDiff=%g (>5e-3)", name, maxDiff)
			}
		}
		checkClose("DeltaNet secondary branch node 3", gotDeltaTree.Slice(mlx.Slice(), mlx.Slice(3, 4), mlx.Slice()), wantDeltaBranch.Slice(mlx.Slice(), mlx.Slice(1, 2), mlx.Slice()))
		checkClose("DeltaNet post-CommitTree next token", gotDeltaNext, wantDeltaNext)

		// --- 2. QSA FullAttention tree forward matches linear secondary branch ---
		attn := &fullAttention{
			QProj: nn.NewLinear(pattern(16, 8, 10), nil),
			KProj: nn.NewLinear(pattern(8, 8, 11), nil),
			VProj: nn.NewLinear(pattern(8, 8, 12), nil),
			OProj: nn.NewLinear(pattern(8, 8, 13), nil),
			QNorm: nn.NewRMSNorm(mlx.AddScalar(mlx.Zeros(mlx.DTypeBFloat16, 4), 1), 1e-6),
			KNorm: nn.NewRMSNorm(mlx.AddScalar(mlx.Zeros(mlx.DTypeBFloat16, 4), 1), 1e-6),
			Indexer: &attentionIndexer{
				QKProj: nn.NewLinear(pattern(8, 8, 14), nil),
				QNorm:  nn.NewRMSNorm(mlx.AddScalar(mlx.Zeros(mlx.DTypeBFloat16, 4), 1), 1e-6),
				KNorm:  nn.NewRMSNorm(mlx.AddScalar(mlx.Zeros(mlx.DTypeBFloat16, 4), 1), 1e-6),
			},
		}
		kvT, idxT := cache.NewKVCache(), cache.NewKVCache()
		kvR, idxR := cache.NewKVCache(), cache.NewKVCache()
		defer kvT.Free()
		defer idxT.Free()
		defer kvR.Free()
		defer idxR.Free()

		prePos := canonicalRopePositionRows(preB, 2, nil)
		attn.Forward(seqVecs(1, 2), preB, kvT, idxT, prePos, nil, nil, cfg)
		attn.Forward(seqVecs(1, 2), preB, kvR, idxR, prePos, nil, nil, cfg)

		treePos := canonicalRopePositionRows(treeB, 4, nil)
		gotAttnTree := attn.forwardTree(seqVecs(4, 5, 6, 7), treeB, kvT, idxT, treePos, nil, nil, sched, pending, 1, cfg)

		refPos := canonicalRopePositionRows(refBranchB, 2, nil)
		wantAttnBranch := attn.Forward(seqVecs(4, 7), refBranchB, kvR, idxR, refPos, nil, nil, cfg)
		mlx.Eval(gotAttnTree, wantAttnBranch)
		checkClose("QSA secondary branch node 3", gotAttnTree.Slice(mlx.Slice(), mlx.Slice(3, 4), mlx.Slice()), wantAttnBranch.Slice(mlx.Slice(), mlx.Slice(1, 2), mlx.Slice()))

		// --- 3. PLE tree hashes match linear hashes along secondary branch [0, 3] ---
		ple := &PLE{
			LayerMultipliers: mlx.FromValues([]int64{3, 5, 7}, 3),
			HeadVocabSizes:   mlx.FromValues([]int64{11, 13, 17, 19}, 4),
			HeadOffsets:      mlx.FromValues([]int64{0, 11, 24, 41}, 4),
		}
		ple.hostMultipliers = arrayInt64s(ple.LayerMultipliers)
		ple.hostHeadOffsets = arrayInt64s(ple.HeadOffsets)
		ple.hostHeadVocabs = arrayInt64s(ple.HeadVocabSizes)
		hist := mlx.FromValues([]int64{1, 2}, 1, 2)

		treeHashes, _ := ple.hashesTree(treeB, hist, sched, cfg)
		refHashes, _ := ple.hashes(refBranchB, hist, cfg)
		mlx.Eval(treeHashes, refHashes)
		gotNode3Hash := treeHashes.AsType(mlx.DTypeInt32).Ints()[3*4 : 4*4]
		wantNode3Hash := refHashes.AsType(mlx.DTypeInt32).Ints()[1*4 : 2*4]
		if !slices.Equal(gotNode3Hash, wantNode3Hash) {
			t.Fatalf("PLE hashesTree node 3 = %v, want %v", gotNode3Hash, wantNode3Hash)
		}
		cpuHashes := ple.hashesTreeCPU([]int32{4, 5, 6, 7}, []int64{1, 2}, sched, cfg)
		if !slices.Equal(cpuHashes[3*4:4*4], wantNode3Hash) {
			t.Fatalf("PLE hashesTreeCPU node 3 = %v, want %v", cpuHashes[3*4:4*4], wantNode3Hash)
		}
	})
}
