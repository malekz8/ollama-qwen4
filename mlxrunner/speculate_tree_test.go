package mlxrunner

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/nn"
	sampler "github.com/ollama/ollama/mlxrunner/sample"
)

func TestTreeWalkExactMarginalDistribution(t *testing.T) {
	// Root 0 has 3 distinct branch children proposing tokens 1, 2, 3.
	targetIDs := [][]int32{
		{1, 2, 3, 4, 5},
		{1}, {2}, {3},
	}
	want := map[int32]float64{1: 0.40, 2: 0.25, 3: 0.15, 4: 0.12, 5: 0.08}
	targetProbs := [][]float64{
		{0.40, 0.25, 0.15, 0.12, 0.08},
		{1.0}, {1.0}, {1.0},
	}
	children := [][]int{{1, 2, 3}, nil, nil, nil}
	nodeTokens := []int32{999, 1, 2, 3}

	const trials = 40000
	rng := rand.New(rand.NewPCG(7, 42))
	counts := make(map[int32]int)
	branchAcc := 0
	for range trials {
		out := TreeWalk(rng, targetIDs, targetProbs, children, nodeTokens)
		counts[out.Emitted[0]]++
		if len(out.Path) > 1 {
			branchAcc++
		}
	}

	var chi2 float64
	for tok, p := range want {
		exp := trials * p
		diff := float64(counts[tok]) - exp
		chi2 += (diff * diff) / exp
	}
	// dof = 4; mean 4, std sqrt(8)=2.83; allow generous 6*std bound
	if chi2 > 4+6*math.Sqrt(8) {
		t.Fatalf("TreeWalk marginal distribution failed chi2=%.2f counts=%v", chi2, counts)
	}
	gotAcc := float64(branchAcc) / trials
	wantAcc := 0.40 + 0.25 + 0.15
	if math.Abs(gotAcc-wantAcc) > 0.015 {
		t.Fatalf("unexpected branch acceptance %.4f vs %.4f", gotAcc, wantAcc)
	}
}

func TestTruncateDFlashByConfidence(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		ids := mlx.FromValues([]int32{
			10, 11,
			20, 21,
			30, 31,
			40, 41,
		}, 4, 2)
		probs := mlx.FromValues([]float32{
			0.80, 0.20, // pos 0: 0.80 >= 0.35
			0.60, 0.40, // pos 1: 0.60 >= 0.35
			0.25, 0.75, // pos 2: 0.25 < 0.35 -> cut here (keep 2)
			0.90, 0.10, // pos 3: dropped
		}, 4, 2)
		cand := &draftCandidates{
			tokens: mlx.FromValues([]int32{10, 20, 30, 40}, 1, 4),
			dist:   sampler.Distribution{IDs: ids, Probs: probs},
		}
		got := truncateDFlashByConfidence(cand, 0.35)
		if !slices.Equal(got.tokens.Ints(), []int32{10, 20}) || got.dist.Rows() != 2 {
			t.Fatalf("truncate(0.35): tokens=%v rows=%d, want [10 20] rows=2", got.tokens.Ints(), got.dist.Rows())
		}

		// Always keeps at least 1 token even if pos 0 is below threshold.
		got1 := truncateDFlashByConfidence(cand, 0.95)
		if !slices.Equal(got1.tokens.Ints(), []int32{10}) || got1.dist.Rows() != 1 {
			t.Fatalf("truncate(0.95): tokens=%v rows=%d, want [10] rows=1", got1.tokens.Ints(), got1.dist.Rows())
		}
	})
}

func TestBuildCompactTreeTop2Branches(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		draftIDs := []int32{10, 20, 30}
		ids := mlx.FromValues([]int32{
			10, 11, 12,
			20, 21, 22,
			30, 31, 32,
		}, 3, 3)
		probs := mlx.FromValues([]float32{
			0.60, 0.30, 0.10, // alt at node 0: 11 (p=0.30)
			0.70, 0.25, 0.05, // alt at node 1: 21 (p=0.25)
			0.98, 0.01, 0.01, // alt at node 2 below min prob 0.05
		}, 3, 3)
		tree := buildCompactTree(5, draftIDs, sampler.Distribution{IDs: ids, Probs: probs}, 6, 4)
		if tree == nil {
			t.Fatal("buildCompactTree returned nil")
		}
		// Nodes: 0(anchor=5), 1(10), 2(20), 3(30), 4(alt0=11, parent=0), 5(alt1=21, parent=1)
		wantTokens := []int32{5, 10, 20, 30, 11, 21}
		wantParents := []int{-1, 0, 1, 2, 0, 1}
		wantSecondary := []bool{false, false, false, false, true, true}
		if !slices.Equal(tree.nodeTokens, wantTokens) {
			t.Fatalf("nodeTokens = %v, want %v", tree.nodeTokens, wantTokens)
		}
		if !slices.Equal(tree.sched.Parents, wantParents) {
			t.Fatalf("parents = %v, want %v", tree.sched.Parents, wantParents)
		}
		if !slices.Equal(tree.sched.Secondary, wantSecondary) {
			t.Fatalf("secondary = %v, want %v", tree.sched.Secondary, wantSecondary)
		}
	})
}

// fakeTreeModel wraps a runner test model to implement treeVerifyModel and
// test acceptDraftTree wiring, secondary-row zero-extra-fetch marking,
// secondary branch acceptance, and rough-node capping end-to-end.
type fakeTreeModel struct {
	model.Model
	predict       map[int32]int32 // maps node token -> target's deterministic next token
	roughRows     []bool
	sawBegin      bool
	sawSecondary  []bool
	sawTree       *nn.TreeSchedule
	committedPath []int
	committedToks []int32
}

func (m *fakeTreeModel) BeginVerify()                      { m.sawBegin = true }
func (m *fakeTreeModel) RoughRows() []bool                 { return m.roughRows }
func (m *fakeTreeModel) SetSecondaryTreeRows(sec []bool)   { m.sawSecondary = append([]bool(nil), sec...) }
func (m *fakeTreeModel) TreeVerifySupported(int, int) bool { return true }
func (m *fakeTreeModel) TreeConvKernelSize() int           { return 4 }
func (m *fakeTreeModel) DiscardTreeVerify()                {}
func (m *fakeTreeModel) CommitTreePath(path []int, tokens []int32, _ int, _ []cache.Layer) {
	m.committedPath = append([]int(nil), path...)
	m.committedToks = append([]int32(nil), tokens...)
}

func (m *fakeTreeModel) Forward(b *batch.Batch, _ []cache.Layer) (*mlx.Array, *mlx.Array) {
	m.sawTree = nn.BatchTree(b)
	in := b.InputIDs.Ints()
	out := make([]int32, len(in))
	for i, tok := range in {
		if next, ok := m.predict[tok]; ok {
			out[i] = next
		} else {
			out[i] = 1
		}
	}
	logits := oneHotLogits(out)
	return logits, logits
}

func (m *fakeTreeModel) Unembed(h *mlx.Array) *mlx.Array { return h }

func TestAcceptDraftTreeSecondaryBranchAndRoughCap(t *testing.T) {
	t.Setenv(envTreeSpec, "6")
	mlxtest.Run(t, func(t *mlxtest.T) {
		// Primary spine drafts [2, 3], secondary branch at root proposes 4.
		// Target prefers 4 after anchor 1, and 5 after 4 -> secondary branch wins!
		predict := map[int32]int32{1: 4, 4: 5, 2: 3, 3: 6}
		r, _, _, _ := newBlockTestSession(t, predict, 4)
		tm := &fakeTreeModel{Model: r.Model, predict: predict}
		r.Model = tm
		sess := r.spec.open(request{SamplerOpts: sampler.Options{}}, nil)
		sess.treeRNG = rand.New(rand.NewPCG(1, 2))
		defer sess.close()
		sess.committed(mlx.FromValues([]int32{0}, 1, 1), oneHotLogits([]int32{0}), 0, nil)

		cand := &draftCandidates{
			tokens: mlx.FromValues([]int32{2, 3}, 1, 2),
			dist: sampler.Distribution{
				IDs:   mlx.FromValues([]int32{2, 4, 3, 5}, 2, 2),
				Probs: mlx.FromValues([]float32{0.6, 0.4, 0.7, 0.3}, 2, 2),
			},
		}
		pos := 1
		out := r.acceptDrafts([]draftRound{{
			s:          sess,
			position:   &pos,
			current:    sampler.Result{Token: mlx.FromValues([]int32{1}, 1)},
			candidates: cand,
		}})[0]
		if out.err != nil {
			t.Fatalf("acceptDrafts error: %v", out.err)
		}
		if !tm.sawBegin || tm.sawTree == nil {
			t.Fatalf("tree verify was not invoked (begin=%v tree=%v)", tm.sawBegin, tm.sawTree)
		}
		// Nodes: [1, 2, 3, 4, 5], secondary: [false, false, false, true, true]
		if len(tm.sawSecondary) < 4 || tm.sawSecondary[0] || tm.sawSecondary[1] || !tm.sawSecondary[3] {
			t.Fatalf("unexpected secondary flags: %v", tm.sawSecondary)
		}
		// Secondary branch node 3 (token 4) accepted + bonus token 5 emitted!
		gotToks := make([]int32, len(out.results))
		for i, res := range out.results {
			gotToks[i] = res.Token.Int()
		}
		if out.accepted != 1 || !slices.Equal(gotToks, []int32{4, 5}) {
			t.Fatalf("secondary accept: accepted=%d emitted=%v, want accepted=1 emitted=[4 5]", out.accepted, gotToks)
		}
		if !slices.Equal(tm.committedPath, []int{0, 3}) || !slices.Equal(tm.committedToks, []int32{1, 4}) {
			t.Fatalf("CommitTreePath: path=%v toks=%v, want [0 3] [1 4]", tm.committedPath, tm.committedToks)
		}

		// Now mark secondary node 3 rough: token 4 (verified by non-rough root 0)
		// is still emitted as next token, but node 3 is NOT committed and its
		// rough bonus token 5 is dropped.
		tm.roughRows = []bool{false, false, false, true, false}
		pos2 := 3
		out2 := r.acceptDrafts([]draftRound{{
			s:          sess,
			position:   &pos2,
			current:    sampler.Result{Token: mlx.FromValues([]int32{1}, 1)},
			candidates: cand,
		}})[0]
		if out2.err != nil {
			t.Fatalf("rough acceptDrafts error: %v", out2.err)
		}
		gotToks2 := make([]int32, len(out2.results))
		for i, res := range out2.results {
			gotToks2[i] = res.Token.Int()
		}
		if out2.accepted != 0 || !slices.Equal(gotToks2, []int32{4}) {
			t.Fatalf("rough cap: accepted=%d emitted=%v, want accepted=0 emitted=[4]", out2.accepted, gotToks2)
		}
		if !slices.Equal(tm.committedPath, []int{0}) || !slices.Equal(tm.committedToks, []int32{1}) {
			t.Fatalf("rough cap CommitTreePath: path=%v toks=%v, want [0] [1]", tm.committedPath, tm.committedToks)
		}
	})
}
