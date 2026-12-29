package mlxrunner

import (
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/sample"
)

// dflashPendingFlushTokens bounds the held feature rows between flushes.
const dflashPendingFlushTokens = 256

// DFlash2's learned selector uses seven proposals per round.
const dflash2Depth = 7

// OLLAMA_QWEN4_DFLASH_CONF=<0..1> enables confidence-gated block truncation
// for DFlash/DFlash2: tail draft tokens from the first position i >= 1 whose
// draft probability falls below the threshold are trimmed before verification,
// avoiding wasted SSD expert reads on low-confidence tails.
const envDFlashConf = "OLLAMA_QWEN4_DFLASH_CONF"

func dflashConfThreshold() float32 {
	v := strings.TrimSpace(os.Getenv(envDFlashConf))
	if v == "" || strings.EqualFold(v, "off") || v == "0" {
		return 0
	}
	f, err := strconv.ParseFloat(v, 64)
	if err != nil || math.IsNaN(f) || f <= 0 || f >= 1 {
		return 0
	}
	return float32(f)
}

// dflashDrafter drafts with a block-diffusion draft model (DFlash): one
// forward proposes a whole block. A context-cache entry depends only on its
// own position, so the trie keys need no look-ahead.
type dflashDrafter struct {
	spec      *speculation
	blockSize int
	maskToken int32
}

func newDFlashDrafter(s *speculation, draft model.BlockDraft) *dflashDrafter {
	blockSize, maskToken := draft.BlockParams()
	return &dflashDrafter{spec: s, blockSize: blockSize, maskToken: maskToken}
}

func (d *dflashDrafter) draftLimit() int {
	lim := d.blockSize - 1
	if d.spec != nil {
		if capper, ok := d.spec.draft.(interface{ DraftLimit() int }); ok {
			if n := capper.DraftLimit(); n > 0 && n < lim {
				lim = n
			}
		}
	}
	return lim
}

// open returns a session synced to the draft caches' restored offset.
func (d *dflashDrafter) open(layout []any) draftSession {
	s := &dflashDraftSession{drafter: d, layout: layout}
	if kv := d.spec.draftKV; len(kv) > 0 {
		s.ctxOffset = kv[0].Offset()
	}
	return s
}

// dflashDraftSession runs one request's drafting. A context entry at slot S
// derives only from the features at S; ctxOffset+pendingCount is the slot
// after the last reported token.
type dflashDraftSession struct {
	drafter *dflashDrafter
	layout  []any

	// ctxOffset is the slot after the last feature row written; pendingCount
	// rows are buffered past it.
	ctxOffset       int
	pendingFeatures []*mlx.Array
	pendingCount    int
	pending         *mlx.Scope // holds the rows until the flush

	// blockOutstanding tracks the proposal's scheduled rollback point, which
	// commitBlock has to drain even when it needs no rewind.
	blockOutstanding bool
}

// committed ignores the media manifest: a context row derives from the
// target hidden at its slot, which already carries any image content.
func (d *dflashDraftSession) committed(tokens, features *mlx.Array, position int, _ []batch.MediaItem) {
	n := tokens.Dim(1)
	// Skip leading rows the session already has (a restored prefix). A run
	// that starts past the frontier would leave a gap, which is a bug.
	start := d.ctxOffset + d.pendingCount - position
	if start < 0 {
		panic(fmt.Sprintf("dflash: committed run at %d leaves a context gap at %d", position, d.ctxOffset+d.pendingCount))
	}
	if start < n {
		f := features.Slice(mlx.Slice(), mlx.Slice(start, n), mlx.Slice())
		if d.pending == nil {
			d.pending = mlx.NewScope()
		}
		d.pending.Attach(f)
		d.pendingFeatures = append(d.pendingFeatures, f)
		d.pendingCount += n - start
		if d.pendingCount >= dflashPendingFlushTokens {
			d.flush()
		}
	}
}

// settle writes buffered rows through, leveling the draft caches with the
// target's; next is unused.
func (d *dflashDraftSession) settle(_ *mlx.Array) {
	d.flush()
}

func (d *dflashDraftSession) close() {
	d.flush()
}

// takePending returns the buffered rows, advancing ctxOffset past them.
func (d *dflashDraftSession) takePending() *mlx.Array {
	if len(d.pendingFeatures) == 0 {
		return nil
	}
	features := mlx.Concatenate(d.pendingFeatures, 1)
	d.pending.Close()
	d.pending = nil
	d.pendingFeatures = nil
	d.ctxOffset += d.pendingCount
	d.pendingCount = 0
	return features
}

// commitBlock rewinds the round's block out of the draft caches; the caches
// keep only context rows, and accepted tokens arrive as context later. Every
// write path must run this first, otherwise the new rows land after the block
// and the cache contents no longer match their positions.
func (d *dflashDraftSession) commitBlock() {
	if !d.blockOutstanding {
		return
	}
	commitSpeculation(d.drafter.spec.draftKV, 0, 1, d.ctxOffset)
	d.blockOutstanding = false
}

// flush rewinds the round's block, then writes the pending rows in one
// context-only forward. The block is rewound even when nothing is pending.
func (d *dflashDraftSession) flush() {
	spec := d.drafter.spec
	d.commitBlock()

	if len(d.pendingFeatures) == 0 {
		return
	}
	offset := d.ctxOffset
	start := draftProfileStart()
	defer draftProfileDone(&draftTimes.flush, start, 0)
	// Evaluating the cache state forces the writes: a session that never
	// drafts would otherwise leave the flush chain unevaluated, holding
	// every feature until close.
	mlx.ScopedAsyncEval(func() []*mlx.Array {
		spec.draft.Forward(&batch.Batch{
			SeqOffsets: []int32{int32(offset)},
			Hidden:     d.takePending(),
			Layout:     d.layout,
		}, cache.Layers(spec.targets), cache.Layers(spec.draftKV))
		state := make([]*mlx.Array, 0, 2*len(spec.draftKV))
		for _, c := range spec.draftKV {
			state = append(state, c.State()...)
		}
		return state
	})
}

// propose drafts a block after the not-yet-validated current token, one
// forward filling every mask position.
func (d *dflashDraftSession) propose(current *mlx.Array, maxTokens int) *draftCandidates {
	spec := d.drafter.spec
	blockSize := d.drafter.blockSize

	n := min(maxTokens, blockSize-1)
	if n <= 0 || d.ctxOffset+d.pendingCount == 0 {
		return nil
	}
	d.commitBlock()

	// Changing the mask count changes a bidirectional draft's predictions.
	// An adaptive selector consumes a prefix after the full draft forward.
	rows := n
	if spec.depth.block {
		rows = blockSize - 1
	}
	var candidates *draftCandidates
	start := draftProfileStart()
	mlx.ScopedArrays(func() []*mlx.Array {
		masks := make([]int32, rows)
		for i := range masks {
			masks[i] = d.drafter.maskToken
		}
		block := current.ExpandDims(-1).Concatenate(1, mlx.FromValues(masks, 1, len(masks)))

		offset := d.ctxOffset
		features := d.takePending()

		scheduleSpeculation(spec.draftKV, d.ctxOffset, 1)
		d.blockOutstanding = true

		hidden, _ := spec.draft.Forward(&batch.Batch{
			InputIDs:     block,
			SeqOffsets:   []int32{int32(offset)},
			SeqQueryLens: []int32{int32(rows + 1)},
			Hidden:       features,
			Layout:       d.layout,
		}, cache.Layers(spec.targets), cache.Layers(spec.draftKV))
		candidates = d.selectBlock(hidden, current, rows, n)
		if draftProfiling {
			mlx.Eval(candidates.Arrays()...)
		}
		return candidates.Arrays()
	})
	draftProfileDone(&draftTimes.propose, start, rows)
	return candidates
}

// selectBlock samples the proposal from a draft forward's block rows.
func (d *dflashDraftSession) selectBlock(hidden, current *mlx.Array, rows, n int) *draftCandidates {
	spec := d.drafter.spec
	r := spec.r

	// Row i predicts the token at its own position; the anchor row is unused.
	hidden = hidden.Slice(mlx.Slice(), mlx.Slice(1, rows+1), mlx.Slice())
	var cand *draftCandidates

	if selector, ok := spec.draft.(model.BlockSelector); ok {
		// Fast path: restricted draft vocabulary projection (e.g. 36.8K instead
		// of 248.3K) projects only the n verified rows and runs TopK over the
		// compact sub-vocabulary before mapping back to global token IDs.
		if rd, ok := spec.draft.(interface {
			UnembedRestricted(*mlx.Array) (*mlx.Array, *mlx.Array)
			SelectRestricted(hidden, subLogits, vocabIDs, anchor *mlx.Array, choose func(ids, scores *mlx.Array) (tokens, probs *mlx.Array)) (tokens, ids, probs *mlx.Array)
			BlockSelectorTopK() int
		}); ok {
			hPrefix := hidden
			if n < rows {
				hPrefix = hidden.Slice(mlx.Slice(), mlx.Slice(0, n), mlx.Slice())
			}
			if subLogits, vocabIDs := rd.UnembedRestricted(hPrefix); subLogits != nil && vocabIDs != nil && subLogits.Dim(-1) >= rd.BlockSelectorTopK() {
				tokens, ids, probs := rd.SelectRestricted(hPrefix, subLogits, vocabIDs, current, func(ids, scores *mlx.Array) (*mlx.Array, *mlx.Array) {
					tokens, dist := r.Sampler.SampleCandidates(spec.slotID, ids, scores)
					return tokens, dist.Probs
				})
				if ids != nil {
					ids = ids.Squeeze(0)
				}
				cand = &draftCandidates{tokens: tokens, dist: sample.Distribution{IDs: ids, Probs: probs.Squeeze(0)}}
			}
		}
		if cand == nil {
			logits := spec.draft.Unembed(hidden)
			if n < rows {
				hidden = hidden.Slice(mlx.Slice(), mlx.Slice(0, n), mlx.Slice())
				logits = logits.Slice(mlx.Slice(), mlx.Slice(0, n), mlx.Slice())
			}
			tokens, ids, probs := selector.Select(hidden, logits, current, func(ids, scores *mlx.Array) (*mlx.Array, *mlx.Array) {
				tokens, dist := r.Sampler.SampleCandidates(spec.slotID, ids, scores)
				return tokens, dist.Probs
			})
			if ids != nil {
				ids = ids.Squeeze(0)
			}
			cand = &draftCandidates{tokens: tokens, dist: sample.Distribution{IDs: ids, Probs: probs.Squeeze(0)}}
		}
		return truncateDFlashByConfidence(cand, dflashConfThreshold())
	}

	// Independent DFlash rows see the committed history, without the other
	// rows of the block contributing to penalties.
	var dist sample.Distribution
	if rd, ok := spec.draft.(interface {
		UnembedRestricted(*mlx.Array) (*mlx.Array, *mlx.Array)
	}); ok && r.Sampler.CanUseRestrictedVocab(spec.slotID) {
		hPrefix := hidden
		if n < rows {
			hPrefix = hidden.Slice(mlx.Slice(), mlx.Slice(0, n), mlx.Slice())
		}
		if subLogits, vocabIDs := rd.UnembedRestricted(hPrefix); subLogits != nil && vocabIDs != nil {
			dist = r.Sampler.Distribution(spec.slotID, subLogits, nil)
			if dist.IDs != nil {
				dist.IDs = vocabIDs.TakeAxis(mlx.Flatten(dist.IDs), 0).Reshape(dist.IDs.Dims()...)
			} else {
				dist = sample.Distribution{}
			}
		}
	}
	if dist.Probs == nil {
		logits := spec.draft.Unembed(hidden)
		if n < rows {
			logits = logits.Slice(mlx.Slice(), mlx.Slice(0, n), mlx.Slice())
		}
		dist = r.Sampler.Distribution(spec.slotID, logits, nil)
	}
	tokens := r.Sampler.SampleDistribution(spec.slotID, dist)
	cand = &draftCandidates{
		tokens: tokens.ExpandDims(0),
		dist:   dist,
	}
	return truncateDFlashByConfidence(cand, dflashConfThreshold())
}

// truncateDFlashByConfidence drops low-confidence tail draft tokens (from the
// first index >= 1 with draft probability < threshold), keeping at least 1
// token so verification still makes progress and feeds the depth controller.
func truncateDFlashByConfidence(cand *draftCandidates, threshold float32) *draftCandidates {
	if cand == nil || threshold <= 0 || cand.tokens == nil {
		return cand
	}
	n := cand.tokens.Dim(1)
	if n <= 1 {
		return cand
	}
	probsArr := cand.dist.Prob(cand.tokens).AsType(mlx.DTypeFloat32)
	mlx.Eval(probsArr)
	probs := probsArr.Floats()
	keep := n
	for i := 1; i < len(probs) && i < n; i++ {
		if probs[i] < threshold {
			keep = i
			break
		}
	}
	if keep >= n {
		return cand
	}
	return &draftCandidates{
		tokens: cand.tokens.Slice(mlx.Slice(), mlx.Slice(0, keep)),
		dist:   cand.dist.SliceRows(0, keep),
	}
}
