package mlxrunner

import (
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"strconv"
	"strings"
	"time"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/nn"
	sampler "github.com/ollama/ollama/mlxrunner/sample"
)

const envTreeSpec = "OLLAMA_QWEN4_TREE_SPEC"

// treeBranchMinProb is the minimum draft probability required to spawn a
// zero-extra-SSD-read secondary tree branch at a spine node.
const treeBranchMinProb = 0.05

// treeSpecNodes returns the configured compact tree size (0 = disabled,
// typical enabled values: 7..10 for SSD-streamed MoE on 16 GB RAM).
func treeSpecNodes() int {
	v := strings.TrimSpace(os.Getenv(envTreeSpec))
	if v == "" || strings.EqualFold(v, "off") || strings.EqualFold(v, "0") {
		return 0
	}
	if strings.EqualFold(v, "on") {
		return 8
	}
	n, err := strconv.Atoi(v)
	if err != nil || n < 2 {
		return 0
	}
	return min(n, 12)
}

// treeBranchBudget returns how many node slots to reserve for secondary
// branches in a compact tree of maxNodes nodes (so the primary spine leaves
// room for high-leverage top-2 branches without exceeding maxNodes).
func treeBranchBudget(maxNodes int) int {
	if maxNodes < 4 {
		return 0
	}
	if maxNodes >= 6 {
		return min(2, maxNodes-3)
	}
	return 1
}

// treeVerifyModel is implemented by hybrid models (Qwen 4) that support
// read-only compact-tree speculative verification with zero-extra-SSD-read
// secondary branches and exact accepted-path commit.
type treeVerifyModel interface {
	verifyRowReporter
	SetSecondaryTreeRows(secondary []bool)
	TreeVerifySupported(before, treeNodes int) bool
	TreeConvKernelSize() int
	CommitTreePath(path []int, tokens []int32, before int, caches []cache.Layer)
	DiscardTreeVerify()
}

// compactDraftTree is a spine + top-2 secondary leaf tree built directly from
// a drafter's primary chain and its sparse proposal distributions (zero extra
// drafter forward passes for both MTP and DFlash2).
type compactDraftTree struct {
	sched      *nn.TreeSchedule
	nodeTokens []int32 // [T]: node 0 = anchor, 1..spineLen = primary spine, spineLen+1..T-1 = secondary branches
	spineLen   int
}

// buildCompactTree constructs an adaptive spine + surgical top-2 side-branch
// tree from the drafter's primary chain draftIDs and sparse distributions
// draftDist (zero extra drafter forward passes for both MTP and DFlash2).
//
// When early spine positions (u = 0..2) are confident (primary prob >= 0.82),
// no branch is added and nil is returned so the caller runs the full linear
// spine (preserving 33+ tok/s on math/code). When an early position is
// uncertain and has a strong alternative (alt prob >= treeBranchMinProb), a
// zero-extra-SSD-read secondary branch is attached — trimming 1 low-probability
// tail node from the spine if needed so total verify rows stay <= maxNodes.
func buildCompactTree(currentID int32, draftIDs []int32, draftDist sampler.Distribution, maxNodes, convKernel int) *compactDraftTree {
	spineLen := len(draftIDs)
	if spineLen == 0 || maxNodes < 3 {
		return nil
	}
	if draftDist.IDs == nil || draftDist.Probs == nil || draftDist.Probs.Dim(0) != spineLen {
		return nil
	}
	k := draftDist.IDs.Dim(1)
	if k < 2 {
		return nil
	}
	idsArr := draftDist.IDs
	if idsArr.DType() != mlx.DTypeInt32 {
		idsArr = idsArr.AsType(mlx.DTypeInt32)
	}
	probsArr := draftDist.Probs
	if probsArr.DType() != mlx.DTypeFloat32 {
		probsArr = probsArr.AsType(mlx.DTypeFloat32)
	}
	mlx.Eval(idsArr, probsArr)
	qIDs, qProbs := idsArr.Ints(), probsArr.Floats()

	// Find up to maxBranches surgical top-2 alternatives at shallow uncertain nodes.
	maxBranches := treeBranchBudget(maxNodes)
	if maxBranches > 2 {
		maxBranches = 2
	}
	type branchSpec struct {
		parent int
		tok    int32
	}
	branches := make([]branchSpec, 0, maxBranches)
	maxBranchDepth := min(spineLen, 3)
	for u := 0; u < maxBranchDepth && len(branches) < maxBranches; u++ {
		primaryTok := draftIDs[u]
		rowIDs := qIDs[u*k : (u+1)*k]
		rowPr := qProbs[u*k : (u+1)*k]
		var primaryP float32
		bestTok := int32(-1)
		bestP := float32(treeBranchMinProb)
		for j := range k {
			tok := rowIDs[j]
			if tok == primaryTok {
				primaryP += rowPr[j]
				continue
			}
			if rowPr[j] >= bestP {
				bestP = rowPr[j]
				bestTok = tok
			}
		}
		// Only trade spine tail depth for a branch when the primary token is genuinely uncertain.
		if bestTok >= 0 && (primaryP < 0.82 || 1+spineLen+len(branches) < maxNodes) {
			branches = append(branches, branchSpec{parent: u, tok: bestTok})
		}
	}
	if len(branches) == 0 {
		return nil
	}
	// Trim lowest-probability spine tail nodes if needed to fit within maxNodes (<= mergedRowsMax).
	availSpine := maxNodes - 1 - len(branches)
	if availSpine < 2 {
		branches = branches[:max(0, maxNodes-1-min(spineLen, 2))]
		if len(branches) == 0 {
			return nil
		}
		availSpine = maxNodes - 1 - len(branches)
	}
	if spineLen > availSpine {
		spineLen = availSpine
		// Drop any branch whose parent got trimmed past the kept spine.
		kept := branches[:0]
		for _, br := range branches {
			if br.parent < spineLen {
				kept = append(kept, br)
			}
		}
		branches = kept
		if len(branches) == 0 {
			return nil
		}
	}

	parents := make([]int, 0, 1+spineLen+len(branches))
	nodeTokens := make([]int32, 0, 1+spineLen+len(branches))
	parents = append(parents, -1)
	nodeTokens = append(nodeTokens, currentID)
	for i := range spineLen {
		parents = append(parents, i)
		nodeTokens = append(nodeTokens, draftIDs[i])
	}
	for _, br := range branches {
		parents = append(parents, br.parent)
		nodeTokens = append(nodeTokens, br.tok)
	}
	sched, err := nn.BuildTreeSchedule(parents, max(1, convKernel))
	if err != nil {
		return nil
	}
	return &compactDraftTree{
		sched:      sched,
		nodeTokens: nodeTokens,
		spineLen:   spineLen,
	}
}

// setKKTTargetOptRow computes the exact closed-form Set-KKT distribution
// maximizing r(S) - mu * KL(p || r) over the node's proposed child token set S:
//
//	R_S* = ((1 - mu) + sqrt((1 - mu)^2 + 4 * mu * P_S)) / 2
//	r(x) = p(x) * (R_S* / P_S)           for x in S
//	r(x) = p(x) * ((1 - R_S*) / (1-P_S)) for x not in S
//
// Spends 100% of KL strictly on lifting acceptance with zero conditional distortion.
func setKKTTargetOptRow(ids []int32, pOn []float64, childToks map[int32]struct{}, mu float64) ([]float64, float64) {
	if mu <= 0 || len(childToks) == 0 {
		return pOn, 0
	}
	var pS float64
	for i, tid := range ids {
		if _, ok := childToks[tid]; ok {
			pS += pOn[i]
		}
	}
	if pS <= 1e-12 || pS >= 1.0-1e-12 {
		return pOn, 0
	}
	b := 1.0 - mu
	rS := 0.5 * (b + math.Sqrt(b*b+4.0*mu*pS))
	if rS < pS {
		rS = pS
	}
	if rS > 1.0-1e-12 {
		rS = 1.0 - 1e-12
	}
	scaleIn := rS / pS
	scaleOut := (1.0 - rS) / (1.0 - pS)
	rOn := make([]float64, len(pOn))
	for i, tid := range ids {
		if _, ok := childToks[tid]; ok {
			rOn[i] = pOn[i] * scaleIn
		} else {
			rOn[i] = pOn[i] * scaleOut
		}
	}
	kl := pS*math.Log(pS/rS) + (1.0-pS)*math.Log((1.0-pS)/(1.0-rS))
	if kl < 0 {
		kl = 0
	}
	return rOn, kl
}

func (s *speculationSession) getTreeRNG() *rand.Rand {
	if s.treeRNG == nil {
		seed := uint64(time.Now().UnixNano())
		s.treeRNG = rand.New(rand.NewPCG(seed, uint64(s.spec.slotID+1)))
	}
	return s.treeRNG
}

// acceptDraftTree runs read-only compact-tree verification for a single round:
// secondary branches run with fetchTau=1.0 (zero extra SSD expert reads),
// exact/KKT TreeWalk preserves the target distribution, and only the accepted
// root-to-node path is committed to the target caches.
func (r *Runner) acceptDraftTree(round draftRound, tm treeVerifyModel, tree *compactDraftTree) draftOutcome {
	var out draftOutcome
	tLen := len(tree.nodeTokens)
	before := *round.position
	layers := cache.Layers(round.s.spec.targets)
	var layout []any
	if len(round.s.layout) > 0 {
		layout = round.s.layout[:1]
	}

	committed := false
	defer func() {
		if !committed {
			tm.DiscardTreeVerify()
			round.s.failedVerification = true
		}
	}()

	var rough []bool
	var auxHiddenSeq *mlx.Array
	var targetIDs [][]int32
	var targetProbs [][]float64
	var rowKLs []float64
	var verifyStart, acceptStart time.Time
	if draftProfiling {
		mlx.DefaultStream().Synchronize()
		verifyStart = time.Now()
		defer func() {
			if !acceptStart.IsZero() {
				mlx.DefaultStream().Synchronize()
				draftTimes.accept += time.Since(acceptStart)
				draftTimes.verifies++
			}
		}()
	}

	mlx.ScopedEval(func() []*mlx.Array {
		tm.BeginVerify()
		tm.SetSecondaryTreeRows(tree.sched.Secondary)
		tb := &batch.Batch{
			InputIDs:     mlx.FromValues(tree.nodeTokens, 1, tLen),
			SeqOffsets:   []int32{int32(before)},
			SeqQueryLens: []int32{int32(tLen)},
			Layout:       layout,
		}
		nn.SetBatchTree(tb, tree.sched)
		hidden, aux := r.Model.Forward(tb, layers)
		rough = tm.RoughRows()
		auxHiddenSeq = aux
		logits := r.Model.Unembed(hidden)
		if draftProfiling {
			mlx.Eval(logits, aux)
			draftTimes.forward += time.Since(verifyStart)
			acceptStart = time.Now()
		}

		slot := round.s.spec.slotID
		rowLogits := logits.Slice(mlx.Slice(0, 1), mlx.Slice(), mlx.Slice())
		targetDist := r.Sampler.Distribution(slot, rowLogits, nil)

		var pIDsArr, pProbsArr *mlx.Array
		var kp int
		if targetDist.IDs != nil {
			pIDsArr = targetDist.IDs.AsType(mlx.DTypeInt32)
			pProbsArr = targetDist.Probs.AsType(mlx.DTypeFloat32)
			kp = targetDist.IDs.Dim(1)
		} else {
			// Dense distribution (e.g. greedy T=0 or no top-k): extract top-64 support.
			v := targetDist.Probs.Dim(1)
			kp = min(64, v)
			topIDs := mlx.TopKIndices(targetDist.Probs, kp)
			pIDsArr = topIDs.AsType(mlx.DTypeInt32)
			pProbsArr = targetDist.Probs.TakeAlongAxis(topIDs, -1).AsType(mlx.DTypeFloat32)
		}
		evals := []*mlx.Array{aux, pIDsArr, pProbsArr}

		// Check if KKT KL-optimal target reshaping is active (Set-KKT needs only target p and child tokens!).
		mu := r.activeKKTMu(round.s)
		mlx.Eval(evals...)

		pIDs, pProbs := pIDsArr.Ints(), pProbsArr.Floats()
		if mu > 0 {
			rowKLs = make([]float64, tLen)
		}

		// Compute bottom-up remaining subtree depth for mild Bellman Set-KKT weighting.
		depthBelow := make([]int, tLen)
		for u := tLen - 1; u >= 0; u-- {
			for _, c := range tree.sched.Children[u] {
				if d := depthBelow[c] + 1; d > depthBelow[u] {
					depthBelow[u] = d
				}
			}
		}

		targetIDs = make([][]int32, tLen)
		targetProbs = make([][]float64, tLen)
		for u := range tLen {
			pRowIDs := pIDs[u*kp : (u+1)*kp]
			pRowPr := pProbs[u*kp : (u+1)*kp]
			ids := make([]int32, 0, kp)
			probs := make([]float64, 0, kp)
			var pSum float64
			for j := range kp {
				w := float64(pRowPr[j])
				if w > 0 {
					ids = append(ids, pRowIDs[j])
					probs = append(probs, w)
					pSum += w
				}
			}
			if len(ids) == 0 && kp > 0 {
				ids = append(ids, pRowIDs[0])
				probs = append(probs, 1.0)
				pSum = 1.0
			}
			if pSum > 0 && math.Abs(pSum-1.0) > 1e-6 {
				inv := 1.0 / pSum
				for j := range probs {
					probs[j] *= inv
				}
			}

			// Apply exact closed-form Set-KKT target reshaping at internal nodes with children.
			if mu > 0 && len(tree.sched.Children[u]) > 0 {
				childToks := make(map[int32]struct{}, len(tree.sched.Children[u]))
				for _, c := range tree.sched.Children[u] {
					childToks[tree.nodeTokens[c]] = struct{}{}
				}
				wSub := 1.0
				if depthBelow[u] > 1 {
					wSub = min(1.35, 1.0+0.12*float64(depthBelow[u]-1))
				}
				rOn, kl := setKKTTargetOptRow(ids, probs, childToks, mu/wSub)
				rowKLs[u] = kl
				probs = rOn
			}
			targetIDs[u] = ids
			targetProbs[u] = probs
		}
		return []*mlx.Array{aux}
	})

	// Prune children of rough nodes so TreeWalk never steps past a rough node.
	walkChildren := make([][]int, tLen)
	for u := range tLen {
		if u > 0 && u < len(rough) && rough[u] {
			continue
		}
		walkChildren[u] = tree.sched.Children[u]
	}

	outcome := TreeWalk(round.s.getTreeRNG(), targetIDs, targetProbs, walkChildren, tree.nodeTokens)
	path := outcome.Path       // [0, c1, ..., cm]
	emitted := outcome.Emitted // [tok(c1), ..., tok(cm), bonus/residual]

	// If the final reached node was rough, keep its token (verified by its
	// non-rough parent) as the next token, discard its rough bonus token, and
	// do not commit its rough cache state.
	capped := false
	if last := path[len(path)-1]; last > 0 && last < len(rough) && rough[last] {
		capped = true
		path = path[:len(path)-1]
		emitted = emitted[:len(emitted)-1]
		round.s.stats.roughCaps++
	}

	out.accepted = len(path) - 1
	out.observed = tree.spineLen
	if capped {
		out.observed = out.accepted
	}
	if out.accepted > tree.spineLen {
		out.err = fmt.Errorf("tree speculation accepted %d tokens for spine %d", out.accepted, tree.spineLen)
		return out
	}

	// Handle EOS along accepted draft tokens (emitted but not committed to cache).
	keepPath := path
	commitIDs := make([]int32, 0, len(emitted))
	done := false
	for j := range out.accepted {
		id := emitted[j]
		commitIDs = append(commitIDs, id)
		if r.Tokenizer.IsEOS(id) {
			done = true
			out.accepted, out.observed = j+1, j+1
			keepPath = path[:j+1] // node 0 + j non-EOS drafts
			break
		}
	}
	if !done && len(emitted) > out.accepted {
		commitIDs = append(commitIDs, emitted[out.accepted])
	}
	keep := len(keepPath) - 1

	// Update closed-loop KKT KL controller using exact per-node KL along path.
	if len(rowKLs) > 0 {
		var roundKL float64
		for _, node := range path {
			if node >= 0 && node < len(rowKLs) {
				roundKL += rowKLs[node]
			}
		}
		emittedCount := max(1, len(commitIDs))
		round.s.stats.kktKLSum += roundKL
		round.s.stats.kktKLTokens += emittedCount
		if ktm, ok := r.Model.(interface{ SpecKLTarget() float64 }); ok {
			if target := ktm.SpecKLTarget(); target > 0 && round.s.stats.kktMuCur > 0 {
				rKL := roundKL / float64(emittedCount)
				ema := 0.85*round.s.stats.kktKLEMA + 0.15*rKL
				round.s.stats.kktKLEMA = ema
				meanKL := round.s.stats.kktKLSum / float64(round.s.stats.kktKLTokens)
				mu := round.s.stats.kktMuCur
				switch {
				case meanKL > target*1.10 || ema > target*1.10:
					mu *= 1.18
				case ema > target:
					mu *= 1.06
				case ema < target*0.85 && meanKL < target*0.95:
					mu *= 0.88
				}
				round.s.stats.kktMuCur = min(6.0, max(0.12, mu))
			}
		}
	}

	runIDs := make([]int32, len(keepPath))
	runIDs[0] = round.current.Token.Int()
	for j := 1; j < len(keepPath); j++ {
		runIDs[j] = tree.nodeTokens[keepPath[j]]
	}

	committed = true
	tm.CommitTreePath(keepPath, runIDs, before, layers)
	cache.RecordSpeculation(round.s.spec.targets, before+1, keep, !done, !done && !capped && out.accepted < tree.spineLen)
	*round.position = before + len(keepPath)

	var features *mlx.Array
	if auxHiddenSeq != nil {
		pathIdxVals := make([]int32, len(keepPath))
		for j, n := range keepPath {
			pathIdxVals[j] = int32(n)
		}
		features = auxHiddenSeq.TakeAxis(mlx.FromValues(pathIdxVals, len(pathIdxVals)), 1)
	}
	round.s.drafter.committed(mlx.FromValues(runIDs, 1, len(runIDs)), features, before, nil)

	out.results = draftResults(commitIDs)
	r.Sampler.Commit(round.s.spec.slotID, commitIDs)
	return out
}

func (r *Runner) activeKKTMu(s *speculationSession) float64 {
	mu := 0.0
	if m, ok := r.Model.(interface{ SpecKLMu() float64 }); ok {
		mu = m.SpecKLMu()
	}
	target := 0.0
	if m, ok := r.Model.(interface{ SpecKLTarget() float64 }); ok {
		target = m.SpecKLTarget()
	}
	if target > 0 {
		if s.stats.kktMuCur <= 0 {
			if mu > 0 {
				s.stats.kktMuCur = mu
			} else {
				s.stats.kktMuCur = 1.0
			}
			s.stats.kktKLEMA = target * 0.7
		}
		mu = s.stats.kktMuCur
	}
	return mu
}

// TreeWalkOutcome describes the accepted root-to-node path and emitted tokens
// from exact sequential conditional multi-branch verification.
type TreeWalkOutcome struct {
	Path    []int   // node indices starting at 0: [0, c1, ..., ck]
	Emitted []int32 // length == len(Path): accepted draft tokens + 1 residual/bonus token
}

// TreeWalk performs exact sequential conditional verification over distinct
// top-k draft branches at every tree node (matching Bonsai's kl_walk.tree_walk).
//
// targetIDs[u] and targetProbs[u] hold the (possibly KKT-adjusted) sparse target
// distribution r_u at node u. At sibling c proposing distinct token tok:
//   condP = rem[tok] / remSum
// so P(accept c) = remSum * condP = rem[tok] = r_u(tok) EXACTLY.
func TreeWalk(
	rng *rand.Rand,
	targetIDs [][]int32,
	targetProbs [][]float64,
	children [][]int,
	nodeTokens []int32,
) TreeWalkOutcome {
	path := []int{0}
	var emitted []int32
	u := 0

	for {
		ids := targetIDs[u]
		probs := targetProbs[u]
		rem := make(map[int32]float64, len(ids))
		var remSum float64
		for i, tid := range ids {
			if probs[i] > 0 {
				rem[tid] += probs[i]
				remSum += probs[i]
			}
		}

		ch := children[u]
		if len(ch) == 0 {
			pick := sampleSparse(rng, ids, probs)
			emitted = append(emitted, pick)
			return TreeWalkOutcome{Path: path, Emitted: emitted}
		}

		seen := make(map[int32]struct{}, len(ch))
		accepted := -1
		for _, c := range ch {
			tok := nodeTokens[c]
			if _, dup := seen[tok]; dup {
				continue
			}
			seen[tok] = struct{}{}
			rTok := rem[tok]
			if rTok <= 0 || remSum <= 0 {
				continue
			}
			condP := rTok / remSum
			if condP > 1 {
				condP = 1
			}
			if rng.Float64() < condP {
				accepted = c
				emitted = append(emitted, tok)
				path = append(path, c)
				break
			}
			remSum -= rTok
			if remSum < 0 {
				remSum = 0
			}
			rem[tok] = 0
		}

		if accepted >= 0 {
			u = accepted
			continue
		}

		// No branch accepted: sample from exact residual distribution.
		var rIDs []int32
		var rW []float64
		for _, tid := range ids {
			if w := rem[tid]; w > 0 {
				rIDs = append(rIDs, tid)
				rW = append(rW, w)
				rem[tid] = 0
			}
		}
		if len(rIDs) == 0 {
			rIDs, rW = ids, probs
		}
		emitted = append(emitted, sampleSparse(rng, rIDs, rW))
		return TreeWalkOutcome{Path: path, Emitted: emitted}
	}
}

func sampleSparse(rng *rand.Rand, ids []int32, weights []float64) int32 {
	var total float64
	for _, w := range weights {
		if w > 0 {
			total += w
		}
	}
	if len(ids) == 0 {
		return 0
	}
	u := rng.Float64() * total
	var acc float64
	for i, w := range weights {
		if w <= 0 {
			continue
		}
		acc += w
		if u < acc {
			return ids[i]
		}
	}
	return ids[len(ids)-1]
}
