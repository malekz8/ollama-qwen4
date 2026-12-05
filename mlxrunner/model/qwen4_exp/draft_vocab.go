package qwen4_exp

import (
	"encoding/json"
	"fmt"
	"log/slog"
	"math"
	"os"
	"slices"
	"strings"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// OLLAMA_QWEN4_DRAFT_VOCAB=<path> restricts the MTP drafter's vocabulary
// projection to the token ids listed in the JSON file ({"ids": [...]}): each
// draft step multiplies against those rows of lm_head only (the full head is
// 540 MB at 8 bits, ~4.5 ms a call) and every other token gets logit -inf.
// The target's own logits always use the full head, and speculative
// verification compares against them, so the output (greedy or sampled with
// standard acceptance) is unchanged; drafts can only miss the tokens outside
// the list. off or empty: the full head.
const envDraftVocab = "OLLAMA_QWEN4_DRAFT_VOCAB"

// draftVocabHead is lm_head restricted to IDs (exported fields: mlx.Collect
// keeps the arrays).
type draftVocabHead struct {
	Head  nn.LinearLayer
	IDs   *mlx.Array // int32 [n]
	Vocab int
}

func loadDraftVocabIDs(path string, vocab int) ([]int32, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var spec struct {
		IDs []int32 `json:"ids"`
	}
	if err := json.Unmarshal(data, &spec); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	ids := slices.Clone(spec.IDs)
	slices.Sort(ids)
	ids = slices.Compact(ids)
	for len(ids) > 0 && ids[len(ids)-1] >= int32(vocab) {
		ids = ids[:len(ids)-1]
	}
	if len(ids) == 0 || ids[0] < 0 {
		return nil, fmt.Errorf("%s: no token ids in [0, %d)", path, vocab)
	}
	return ids, nil
}

// restrictHead returns head's rows ids as a new projection.
func restrictHead(head nn.LinearLayer, ids []int32) (nn.LinearLayer, error) {
	at := mlx.FromValues(ids, len(ids))
	switch h := head.(type) {
	case *nn.QuantizedLinear:
		if h.Bias != nil || h.GlobalScale != nil {
			return nil, fmt.Errorf("lm_head with bias or global scale")
		}
		r := &nn.QuantizedLinear{Weight: h.Weight.TakeAxis(at, 0), Scales: h.Scales.TakeAxis(at, 0),
			GroupSize: h.GroupSize, Bits: h.Bits, Mode: h.Mode}
		evals := []*mlx.Array{r.Weight, r.Scales}
		if h.QBiases != nil {
			r.QBiases = h.QBiases.TakeAxis(at, 0)
			evals = append(evals, r.QBiases)
		}
		mlx.Eval(evals...)
		return r, nil
	case *nn.Linear:
		if h.Bias != nil {
			return nil, fmt.Errorf("lm_head with bias")
		}
		r := nn.NewLinear(h.Weight.TakeAxis(at, 0), nil)
		mlx.Eval(r.Weight)
		return r, nil
	}
	return nil, fmt.Errorf("lm_head is %T", head)
}

// enableDraftVocab builds the restricted drafter head from
// OLLAMA_QWEN4_DRAFT_VOCAB, if set.
func (m *Model) enableDraftVocab() error {
	path := strings.TrimSpace(os.Getenv(envDraftVocab))
	if path == "" || strings.EqualFold(path, "off") || m.MTP == nil {
		return nil
	}
	return m.setDraftVocab(path)
}

func (m *Model) setDraftVocab(path string) error {
	vocab := int(m.VocabSize)
	ids, err := loadDraftVocabIDs(path, vocab)
	if err != nil {
		return err
	}
	head, err := restrictHead(m.LMHead, ids)
	if err != nil {
		return fmt.Errorf("%s: %w", envDraftVocab, err)
	}
	m.DraftVocab = &draftVocabHead{Head: head, IDs: mlx.FromValues(ids, len(ids)), Vocab: vocab}
	mlx.Eval(m.DraftVocab.IDs)
	slog.Info("Qwen MTP drafter vocabulary restricted", "tokens", len(ids), "of", vocab, "file", path)
	return nil
}

// forward is the drafter's logits for x [B, L, H]: the restricted head's
// logits at IDs and -inf elsewhere, [B, L, vocab].
func (d *draftVocabHead) forward(x *mlx.Array) *mlx.Array {
	sub := d.Head.Forward(x)
	dims := sub.Dims()
	n := dims[len(dims)-1]
	shape := append(slices.Clone(dims[:len(dims)-1]), d.Vocab)
	full := mlx.AddScalar(mlx.Zeros(sub.DType(), shape...), float32(math.Inf(-1)))
	idShape := make([]int, len(dims))
	for i := range idShape {
		idShape[i] = 1
	}
	idShape[len(idShape)-1] = n
	target := make([]int32, len(dims))
	for i, v := range dims {
		target[i] = int32(v)
	}
	idx := mlx.BroadcastTo(d.IDs.Reshape(idShape...), target...)
	return full.PutAlongAxis(idx, sub, -1)
}
