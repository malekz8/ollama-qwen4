package qwen4_exp

import (
	"encoding/json"
	"fmt"
	"log/slog"
	"math"
	"os"
	"slices"
	"strconv"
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
const (
	envDraftVocab      = "OLLAMA_QWEN4_DRAFT_VOCAB"
	envDraftVocabLimit = "OLLAMA_QWEN4_DRAFT_VOCAB_LIMIT"
	envDraftVocabBits  = "OLLAMA_QWEN4_DRAFT_VOCAB_BITS"
)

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
	// Optional cap via OLLAMA_QWEN4_DRAFT_VOCAB_LIMIT (e.g. 16384): keeps lowest-ID
	// (highest-frequency BPE) tokens plus all special tokens >= 248000, padded to 32.
	if rawLim := strings.TrimSpace(os.Getenv(envDraftVocabLimit)); rawLim != "" {
		if lim, err := strconv.Atoi(rawLim); err == nil && lim > 0 && lim < len(ids) {
			var specials []int32
			var regular []int32
			for _, id := range ids {
				if id >= 248000 {
					specials = append(specials, id)
				} else {
					regular = append(regular, id)
				}
			}
			keepReg := max(0, lim-len(specials))
			if keepReg > len(regular) {
				keepReg = len(regular)
			}
			trimmed := make([]int32, 0, keepReg+len(specials))
			trimmed = append(trimmed, regular[:keepReg]...)
			trimmed = append(trimmed, specials...)
			slices.Sort(trimmed)
			ids = trimmed
		}
	}
	return ids, nil
}

// restrictHead returns head's rows ids as a new projection. If
// OLLAMA_QWEN4_DRAFT_VOCAB_BITS=4 is set, requantizes ONLY this drafter-side
// lm_head slice to 4-bit g64 affine (target m.LMHead remains 100% untouched).
func restrictHead(head nn.LinearLayer, ids []int32) (nn.LinearLayer, error) {
	at := mlx.FromValues(ids, len(ids))
	wantBits := 0
	if rawB := strings.TrimSpace(os.Getenv(envDraftVocabBits)); rawB != "" {
		if b, err := strconv.Atoi(rawB); err == nil && (b == 4 || b == 8) {
			wantBits = b
		}
	}
	switch h := head.(type) {
	case *nn.QuantizedLinear:
		if h.Bias != nil || h.GlobalScale != nil {
			return nil, fmt.Errorf("lm_head with bias or global scale")
		}
		w := h.Weight.TakeAxis(at, 0)
		s := h.Scales.TakeAxis(at, 0)
		var qb *mlx.Array
		if h.QBiases != nil {
			qb = h.QBiases.TakeAxis(at, 0)
		}
		if wantBits == 4 && h.Bits > 4 && h.Mode == "affine" {
			deq := mlx.Dequantize(w, s, qb, h.GroupSize, h.Bits, h.Mode, nil)
			wq, sq, bq := mlx.Quantize(deq, 64, 4, "affine")
			mlx.Eval(wq, sq, bq)
			return &nn.QuantizedLinear{Weight: wq, Scales: sq, QBiases: bq, GroupSize: 64, Bits: 4, Mode: "affine"}, nil
		}
		r := &nn.QuantizedLinear{Weight: w, Scales: s, QBiases: qb,
			GroupSize: h.GroupSize, Bits: h.Bits, Mode: h.Mode}
		evals := []*mlx.Array{r.Weight, r.Scales}
		if r.QBiases != nil {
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
// OLLAMA_QWEN4_DRAFT_VOCAB, if set (used by both MTP and external DFlash/DFlash2).
func (m *Model) enableDraftVocab() error {
	path := strings.TrimSpace(os.Getenv(envDraftVocab))
	if path == "" || strings.EqualFold(path, "off") || (m.MTP == nil && dflashDirFromEnv() == "") {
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
