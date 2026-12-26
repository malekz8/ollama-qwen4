package mlxrunner

import (
	"math"
	"math/rand/v2"
	"testing"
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
