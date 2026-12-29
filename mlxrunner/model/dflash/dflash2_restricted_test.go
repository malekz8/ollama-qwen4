package dflash

import (
	"math"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/nn"
)

func TestDFlash2SelectRestrictedMatchesFull(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		const (
			vocab    = 32
			subVocab = 12
			hidden   = 8
			rank     = 4
			topK     = 4
			length   = 3
		)
		// Sub-vocab token IDs (sorted subset of [0, vocab)).
		subIDs := []int32{1, 3, 5, 7, 9, 11, 14, 17, 20, 23, 27, 30}
		vocabIDs := mlx.FromValues(subIDs, subVocab)

		// Build full logits [1, length, vocab] where all high scores live inside subIDs
		// and all outside tokens have -1000 so full TopK == restricted TopK.
		fullData := make([]float32, length*vocab)
		for i := range fullData {
			fullData[i] = -1000
		}
		subData := make([]float32, length*subVocab)
		for pos := range length {
			for j, gid := range subIDs {
				v := float32(((pos*7 + j*5) % 19) - 5)
				subData[pos*subVocab+j] = v
				fullData[pos*vocab+int(gid)] = v
			}
		}
		hData := make([]float32, length*hidden)
		for i := range hData {
			hData[i] = float32((i%11)-5) * 0.1
		}
		projW := make([]float32, rank*hidden)
		for i := range projW {
			projW[i] = float32((i%7)-3) * 0.1
		}
		predW := make([]float32, vocab*rank)
		succW := make([]float32, vocab*rank)
		for i := range predW {
			predW[i] = float32((i%9)-4) * 0.1
			succW[i] = float32(((i*3)%9)-4) * 0.1
		}

		m := &model2{
			Model: &Model{Config: &Config{SelectorRank: rank, SelectorTopK: topK, VocabSize: vocab}},
			Selector: &candidateSelector{
				Projection:  nn.NewLinear(mlx.FromValues(projW, rank, hidden), nil),
				Predecessor: mlx.FromValues(predW, vocab, rank),
				Successor:   mlx.FromValues(succW, vocab, rank),
				TopK:        topK,
			},
		}

		greedyChoose := func(ids, scores *mlx.Array) (*mlx.Array, *mlx.Array) {
			probs := mlx.SoftmaxAxis(scores, -1, true)
			best := probs.Argmax(-1, false).AsType(mlx.DTypeInt32)
			toks := ids.TakeAlongAxis(best.ExpandDims(-1), -1).Squeeze(-1)
			return toks, probs
		}

		h := mlx.FromValues(hData, 1, length, hidden)
		anchor := mlx.FromValues([]int32{3}, 1)
		fullLogits := mlx.FromValues(fullData, 1, length, vocab)
		subLogits := mlx.FromValues(subData, 1, length, subVocab)

		tokFull, idsFull, pFull := m.Select(h, fullLogits, anchor, greedyChoose)
		tokSub, idsSub, pSub := m.SelectRestricted(h, subLogits, vocabIDs, anchor, greedyChoose)
		mlx.Eval(tokFull, idsFull, pFull, tokSub, idsSub, pSub)

		if !slices.Equal(tokFull.Ints(), tokSub.Ints()) {
			t.Fatalf("tokens mismatch: full=%v restricted=%v", tokFull.Ints(), tokSub.Ints())
		}
		if !slices.Equal(idsFull.Ints(), idsSub.Ints()) {
			t.Fatalf("ids mismatch: full=%v restricted=%v", idsFull.Ints(), idsSub.Ints())
		}
		pf, ps := pFull.Floats(), pSub.Floats()
		for i := range pf {
			if math.Abs(float64(pf[i]-ps[i])) > 1e-5 {
				t.Fatalf("prob[%d]: full=%g restricted=%g", i, pf[i], ps[i])
			}
		}
	})
}
