package mlxrunner

import (
	"math/rand/v2"
	"os"
	"strconv"
	"strings"
)

const envTreeSpec = "OLLAMA_QWEN4_TREE_SPEC"

// treeSpecNodes returns the configured compact tree size (0 = disabled,
// typical enabled values: 8..10 for SSD-streamed MoE on 16 GB RAM).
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
