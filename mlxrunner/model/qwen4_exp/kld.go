package qwen4_exp

import (
	"bufio"
	"encoding/binary"
	"errors"
	"fmt"
	"hash/fnv"
	"io"
	"maps"
	"math"
	"os"
	"slices"
	"strings"
	"time"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/tokenizer"
)

// TeacherForced runs a fixed token stream through the model one token per
// forward (decode steps, after an unscored chunked prefill) and compares
// each position's next-token distribution under SSD expert cache policies
// with the exact model's (cmd/qwen4-kld; inkling2's kld.go for Qwen 4).
//
// With lenient deltas it also runs the MTP head teacher-forced at depth 1,
// as the runner's self-draft fills its draft caches: the pair at slot S
// fuses token S+1 with the target's multi-stream hidden at S, and its output
// is the draft distribution of target position S+1 (see kld_math.go).
type TeacherForced struct {
	root    *model.Root
	m       *Model
	draft   model.DraftModel
	weights *mlx.Scope
	closed  bool

	// newDraftCaches builds the MTP head's caches (tests swap it).
	newDraftCaches func() []cache.Cache

	// Per run: verify-block size, whether the row being scored survives the
	// rough-row cap, and the verify counters.
	block                      int
	rowKept                    bool
	verifyForwards, keptTokens int
	verifyRows, roughRows      int
	mtpTime                    time.Duration
}

// OpenTeacherForced reads a model's manifest and config the way the runner
// does (model.Open, model.New), without loading weights. The expert cache
// must be on (OLLAMA_QWEN4_EXPERT_MODE not resident).
func OpenTeacherForced(name string) (*TeacherForced, error) {
	root, err := model.Open(name)
	if err != nil {
		return nil, err
	}
	mm, err := model.New(root)
	if err != nil {
		return nil, err
	}
	m, ok := mm.(*Model)
	if !ok {
		return nil, fmt.Errorf("%s is not a Qwen 4 model", name)
	}
	if m.experts == nil {
		return nil, errors.New("the SSD expert cache is off: unset OLLAMA_QWEN4_EXPERT_MODE=resident")
	}
	return &TeacherForced{root: root, m: m}, nil
}

// newTeacherForced wraps a loaded model (tests).
func newTeacherForced(m *Model) *TeacherForced {
	return &TeacherForced{m: m, draft: m.SelfDraft()}
}

// FixedBytes is the size of the tensors loaded into RAM: every manifest
// tensor but the expert banks and the host-backed PLE tables (dense weights,
// the MTP head and the vision tower).
func (t *TeacherForced) FixedBytes() int64 {
	fixed, _ := t.tensorBytes()
	return fixed
}

// MTPBytes is the part of FixedBytes that belongs to the MTP head.
func (t *TeacherForced) MTPBytes() int64 {
	_, mtp := t.tensorBytes()
	return mtp
}

func (t *TeacherForced) tensorBytes() (fixed, mtp int64) {
	if t.root == nil {
		return 0, 0
	}
	skipped := map[string]bool{}
	for _, name := range t.m.SkippedTensorNames() {
		skipped[name] = true
	}
	for _, layer := range t.root.Manifest.TensorLayers() {
		if skipped[layer.Name] {
			continue
		}
		fixed += layer.Size
		if strings.HasPrefix(layer.Name, "mtp.") || strings.Contains(layer.Name, ".mtp.") {
			mtp += layer.Size
		}
	}
	return fixed, mtp
}

// EmbedSSDBytes is the token embedding's size when its rows are read from
// the SSD (OLLAMA_QWEN4_EMBED=ssd), else 0.
func (t *TeacherForced) EmbedSSDBytes() int64 {
	if t.root == nil || t.m.ssdEmbed == nil {
		return 0
	}
	var n int64
	for _, layer := range t.root.Manifest.TensorLayers() {
		if slices.Contains(t.m.ssdEmbed.names, layer.Name) {
			n += layer.Size
		}
	}
	return n
}

// MTPFreedBytes is the part of the MTP head's routed expert banks that
// OLLAMA_QWEN4_MTP_EXPERTS leaves unloaded (the bank bytes times the share of
// experts dropped), else 0.
func (t *TeacherForced) MTPFreedBytes() int64 {
	if t.root == nil || t.m.MTP == nil || t.m.MTP.Layer == nil || t.m.MTP.Layer.MoE == nil || t.m.MTP.Layer.MoE.GateUp == nil {
		return 0
	}
	kept, all := t.m.MTP.Layer.MoE.GateUp.Weight.Dim(0), int(t.m.NumExperts)
	if kept >= all {
		return 0
	}
	var bank int64
	for _, layer := range t.root.Manifest.TensorLayers() {
		if strings.HasPrefix(layer.Name, "mtp.layers.0.mlp.experts.") {
			bank += layer.Size
		}
	}
	return bank * int64(all-kept) / int64(all)
}

// BudgetBytes is the resident expert budget.
func (t *TeacherForced) BudgetBytes() int64 { return t.m.experts.cfg.BudgetBytes }

// MLXCacheBytes is the MLX buffer cache cap the expert cache set.
func (t *TeacherForced) MLXCacheBytes() int64 { return int64(t.m.experts.cfg.MLXCacheMB) << 20 }

// KVBytes estimates the caches of a ctx-token window: bf16 keys and values
// and the indexer keys of the full-attention layers and the MTP head, the
// recurrent and convolution states of the linear-attention layers.
func (t *TeacherForced) KVBytes(ctx int) int64 {
	c := t.m.Config
	var n int64
	attention := int64(2*2*c.NumKeyValueHeads*c.HeadDim) + int64(2*max(c.IndexerKVHeads, 1)*c.IndexerHeadDim) + 16
	conv := int64(2*c.LinearNumKeyHeads*c.LinearKeyHeadDim + c.LinearNumValueHeads*c.LinearValueHeadDim)
	recurrent := int64(4*c.LinearNumValueHeads*c.LinearValueHeadDim*c.LinearKeyHeadDim) + int64(2*max(c.LinearConvKernelDim-1, 0))*conv
	for i := range int(c.NumHiddenLayers) {
		if i < len(c.LayerTypes) && c.LayerTypes[i] == "linear_attention" {
			n += recurrent
		} else {
			n += int64(ctx) * attention
		}
	}
	return n + int64(ctx)*attention // MTP
}

// Tokenizer returns the model's tokenizer.
func (t *TeacherForced) Tokenizer() *tokenizer.Tokenizer { return t.m.tok }

// HasMTP reports whether the checkpoint ships the MTP draft head (loaded).
func (t *TeacherForced) HasMTP() bool { return t.draft != nil }

// Load loads the weights as the runner does: the manifest tensors (without
// the skipped ones), LoadWeights (which fills the expert slot banks), then
// one evaluation of every model array.
func (t *TeacherForced) Load() error {
	var err error
	weights := mlx.ScopedArrays(func() []*mlx.Array {
		tensors, e := model.LoadManifestTensors(t.root, t.m.SkippedTensorNames())
		if e != nil {
			err = e
			return nil
		}
		if mlx.MetalIsAvailable() {
			mlx.Eval(slices.Collect(maps.Values(tensors))...)
		}
		if err = t.m.LoadWeights(tensors); err != nil {
			return nil
		}
		return mlx.Collect(t.m)
	})
	if err != nil {
		return err
	}
	mlx.Eval(weights...)
	mlx.ClearCache()
	t.weights = mlx.NewScope()
	t.weights.Attach(weights...)
	t.draft = t.m.SelfDraft()
	mlx.EnableCompile()
	return nil
}

// Close releases the expert cache and the weights.
func (t *TeacherForced) Close() {
	if t.closed {
		return
	}
	t.closed = true
	if t.weights != nil {
		t.weights.Close()
		t.weights = nil
	}
	t.m.Close()
	closeHostPLETables(t.m.hostPLE)
}

// TeacherForcedOptions configures a run.
type TeacherForcedOptions struct {
	// Docs are token sequences; each is cut into windows of at most Context
	// tokens, each window with fresh caches.
	Docs    [][]int32
	Context int
	// Prefill tokens of each window run unscored in chunks of at most
	// PrefillChunk (0 or more than 512: 512) tokens; every later token is
	// its own forward (a decode step, or a row of a verify forward) and is
	// scored.
	Prefill, PrefillChunk int
	// TopK reference log-probabilities are kept per position (0: the
	// vocabulary).
	TopK int
	// RefPath is the reference file, reused when its header matches the
	// tokens and settings, else the exact model runs first and writes it.
	RefPath  string
	Policies []Policy
	// Lenient deltas (0 = lenient off) run the MTP head teacher-forced and
	// report KL(exact || induced output distribution) at Temperature.
	Lenient     []float64
	// Slack values (OLLAMA_QWEN4_SPEC_SLACK, kld_math.go) are scored like
	// lenient deltas, after them, with lenient off.
	Slack       []float64
	Temperature float64
	// Progress, if set, receives a line per finished window.
	Progress io.Writer
	// Dump, if set, receives the reference pass's full log-probabilities
	// (kld_dump.go), the whole vector for the first DumpFull positions.
	Dump     string
	DumpFull int
	// RefBlock runs the reference pass in verify forwards of RefBlock+1
	// rows (every draft accepted), as the runner verifies MTP drafts.
	RefBlock int
}

// maxPrefillChunk bounds unscored prefill forwards (the runner's cap with
// the expert cache, prefill_cap.go).
const maxPrefillChunk = defaultPrefillChunk

func (o TeacherForcedOptions) chunk() int {
	if o.PrefillChunk <= 0 || o.PrefillChunk > maxPrefillChunk {
		return maxPrefillChunk
	}
	return o.PrefillChunk
}

func (o TeacherForcedOptions) drafting() bool { return len(o.Lenient)+len(o.Slack) > 0 }

// variants lists the acceptance rules scored: each lenient delta, then each
// slack.
func (o TeacherForcedOptions) variants() []lenientVariant {
	v := make([]lenientVariant, 0, len(o.Lenient)+len(o.Slack))
	for _, d := range o.Lenient {
		v = append(v, lenientVariant{Delta: d})
	}
	for _, e := range o.Slack {
		v = append(v, lenientVariant{Slack: e})
	}
	return v
}

// LenientResult is one delta's lenient KLD: the mean and p99 of
// KL(exact_T || p'), and the expected depth-1 acceptance rate.
type LenientResult struct {
	Delta   float64 `json:"delta"`
	Slack   float64 `json:"slack,omitempty"`
	KLDMean float64 `json:"kld_mean"`
	KLDP99  float64 `json:"kld_p99"`
	Accept  float64 `json:"accept"`
}

// PolicyResult summarizes one policy against the exact reference. KLD is
// KL(exact || policy) of the next-token distribution in nats at temperature
// 1 over the reference's top-K plus a tail bucket. Per-token counters cover
// the scored forwards only.
type PolicyResult struct {
	Policy      string            `json:"policy"`
	Env         map[string]string `json:"env,omitempty"`
	Block       int               `json:"block,omitempty"`
	Reference   bool              `json:"reference,omitempty"`
	BudgetMB    float64           `json:"budget_mb"`
	Slots       int               `json:"slots"`
	Positions   int               `json:"positions"`
	RefTopK     int               `json:"ref_topk"`
	RefTailMass float64           `json:"ref_tail_mass_mean"`

	KLDMean   float64 `json:"kld_mean"`
	KLDP50    float64 `json:"kld_p50"`
	KLDP95    float64 `json:"kld_p95"`
	KLDP99    float64 `json:"kld_p99"`
	KLDMax    float64 `json:"kld_max"`
	KLDOver01 float64 `json:"kld_frac_over_0.1"`
	Top1Agree float64 `json:"top1_agree"`
	NLLExact  float64 `json:"nll_exact_mean"`
	NLL       float64 `json:"nll_mean"`
	NLLDelta  float64 `json:"nll_delta_mean"`
	PPLChange float64 `json:"ppl_change"`

	MissesPerToken  float64 `json:"misses_per_token"`
	FetchedPerToken float64 `json:"fetched_per_token"`
	DroppedPerToken float64 `json:"dropped_routes_per_token"`
	DroppedMass     float64 `json:"dropped_mass_per_token"`
	HitRate         float64 `json:"hit_rate"`
	ReadMBPerToken  float64 `json:"read_mb_per_token"`
	ReadWaitMs      float64 `json:"read_wait_ms_per_token"`
	MsPerToken      float64 `json:"ms_per_token"`
	Prefetch        string  `json:"prefetch"`
	PrefetchUsed    float64 `json:"prefetch_used_per_token"`
	PrefetchWasted  float64 `json:"prefetch_wasted_per_token"`
	PrefetchRecall  float64 `json:"prefetch_recall"`

	// Verify-block runs (all drafts accepted, teacher-forced): forwards, ms
	// per forward, tokens a forward keeps under the rough-row cap, ms per
	// kept token, the share of draft rows that were rough, and the KLD of the
	// kept rows only (KLDMean is every row's).
	VerifyForwards int     `json:"verify_forwards,omitempty"`
	MsPerVerify    float64 `json:"ms_per_verify,omitempty"`
	KeptPerVerify  float64 `json:"kept_per_verify,omitempty"`
	MsPerKeptToken float64 `json:"ms_per_kept_token,omitempty"`
	RoughRowFrac   float64 `json:"rough_row_frac,omitempty"`
	KLDKeptMean    float64 `json:"kld_kept_mean,omitempty"`

	// Lenient: temperature, KL(exact_T || policy_T), per delta results, the
	// positions with a draft, the largest |KL at delta 0 - KL_T| over
	// positions (lossless check) and the MTP head's ms per scored token.
	Temperature    float64         `json:"temperature,omitempty"`
	KLDTMean       float64         `json:"kld_t_mean,omitempty"`
	Lenient        []LenientResult `json:"lenient,omitempty"`
	DraftPositions int             `json:"draft_positions,omitempty"`
	LosslessErr    float64         `json:"lossless_err,omitempty"`
	MTPMsPerToken  float64         `json:"mtp_ms_per_token,omitempty"`

	WallSeconds float64 `json:"wall_s"`
	MLXPeakMB   float64 `json:"mlx_peak_mb"`
}

// refRecord is one scored position of the exact model.
type refRecord struct {
	next   int32   // the next token, -1 at the end of a window
	lpNext float32 // its log-probability
	tail   float32 // probability outside ids
	lseT   float32 // logsumexp(lp / T) over the vocabulary
	ids    []int32 // top-k tokens, most likely first
	lps    []float32
}

const refMagic = "Q4RF"

type refHeader struct {
	Magic     [4]byte
	Version   uint32
	TopK      uint32
	Vocab     uint32
	Positions uint32
	Context   uint32
	Prefill   uint32
	Temp      float32
	Hash      uint64
}

func (h refHeader) recordBytes() int64 { return 16 + 8*int64(h.TopK) }

func (o TeacherForcedOptions) hash(vocab int) uint64 {
	h := fnv.New64a()
	for _, doc := range o.Docs {
		binary.Write(h, binary.LittleEndian, int32(len(doc)))
		binary.Write(h, binary.LittleEndian, doc)
	}
	binary.Write(h, binary.LittleEndian, [5]int32{int32(o.Context), int32(o.Prefill), int32(o.TopK), int32(vocab), int32(o.chunk())})
	binary.Write(h, binary.LittleEndian, math.Float64bits(o.Temperature))
	return h.Sum64()
}

type window struct{ ids []int32 }

func (o TeacherForcedOptions) windows() []window {
	var ws []window
	for _, doc := range o.Docs {
		for start := 0; start < len(doc); start += o.Context {
			if w := doc[start:min(len(doc), start+o.Context)]; len(w) > o.Prefill {
				ws = append(ws, window{w})
			}
		}
	}
	return ws
}

// RefSpec is what an external scorer (e.g. a bf16 reference on another
// machine) needs to write a reference file this tool accepts: the scored
// windows in order and the header fields the file must carry.
type RefSpec struct {
	Windows   [][]int32 `json:"windows"`
	TopK      int       `json:"top_k"`
	Vocab     int       `json:"vocab"`
	Positions int       `json:"positions"`
	Context   int       `json:"context"`
	Prefill   int       `json:"prefill"`
	Temp      float64   `json:"temp"`
	Hash      uint64    `json:"hash"`
	Magic     string    `json:"magic"`
	Version   int       `json:"version"`
}

// Spec returns the RefSpec of o for a vocabulary of vocab tokens, with the
// defaults Run applies.
func (o TeacherForcedOptions) Spec(vocab int) RefSpec {
	if o.Temperature <= 0 {
		o.Temperature = 1
	}
	if o.TopK <= 0 || o.TopK > vocab {
		o.TopK = vocab
	}
	s := RefSpec{TopK: o.TopK, Vocab: vocab, Positions: o.Positions(), Context: o.Context, Prefill: o.Prefill,
		Temp: o.Temperature, Hash: o.hash(vocab), Magic: refMagic, Version: 1}
	for _, w := range o.windows() {
		s.Windows = append(s.Windows, w.ids)
	}
	return s
}

// Vocab is the model's vocabulary size.
func (t *TeacherForced) Vocab() int { return t.vocab() }

// Positions is the number of scored positions.
func (o TeacherForcedOptions) Positions() int {
	n := 0
	for _, w := range o.windows() {
		n += len(w.ids) - o.Prefill
	}
	return n
}

func (t *TeacherForced) vocab() int { return int(t.m.VocabSize) }

// Run evaluates the reference (unless the file matches) and the policies;
// emit receives each result as it finishes. The process environment of the
// per-policy settings is restored afterwards.
func (t *TeacherForced) Run(o TeacherForcedOptions, emit func(PolicyResult) error) error {
	if o.Context < 2 || o.Prefill < 0 || o.Prefill >= o.Context {
		return fmt.Errorf("want context >= 2 and 0 <= prefill < context")
	}
	if o.drafting() {
		if t.draft == nil {
			return errors.New("lenient KLD needs the MTP head, which this checkpoint does not ship")
		}
		if !(o.Temperature > 0) {
			return errors.New("lenient KLD needs a temperature > 0 (greedy acceptance is a point mass)")
		}
		for _, d := range o.Lenient {
			if math.IsNaN(d) || d < 0 || d > 1 {
				return fmt.Errorf("lenient delta %v: want 0 (off) or a number in (0, 1]", d)
			}
		}
		for _, e := range o.Slack {
			if math.IsNaN(e) || e <= 0 {
				return fmt.Errorf("slack %v: want a number > 0", e)
			}
		}
	}
	if o.Temperature <= 0 {
		o.Temperature = 1
	}
	vocab := t.vocab()
	if o.TopK <= 0 || o.TopK > vocab {
		o.TopK = vocab
	}
	header := refHeader{Version: 1, TopK: uint32(o.TopK), Vocab: uint32(vocab), Positions: uint32(o.Positions()),
		Context: uint32(o.Context), Prefill: uint32(o.Prefill), Temp: float32(o.Temperature), Hash: o.hash(vocab)}
	copy(header.Magic[:], refMagic)
	if header.Positions == 0 {
		return errors.New("no positions to score: the documents are shorter than the prefill")
	}
	base := captureEnv()
	defer base.restore()
	if !refMatches(o.RefPath, header) {
		if err := t.m.applyPolicy(referencePolicy, base); err != nil {
			return err
		}
		res, err := t.runReference(o, header)
		if err != nil {
			return err
		}
		if err := emit(res); err != nil {
			return err
		}
	}
	for _, p := range o.Policies {
		if err := t.m.applyPolicy(p, base); err != nil {
			return err
		}
		res, err := t.runPolicy(o, header, p)
		if err != nil {
			return fmt.Errorf("policy %s: %w", p, err)
		}
		if err := emit(res); err != nil {
			return err
		}
	}
	return nil
}

func refMatches(path string, want refHeader) bool {
	f, err := os.Open(path)
	if err != nil {
		return false
	}
	defer f.Close()
	var got refHeader
	if binary.Read(f, binary.LittleEndian, &got) != nil || got != want {
		return false
	}
	info, err := f.Stat()
	return err == nil && info.Size() == int64(binary.Size(want))+int64(want.Positions)*want.recordBytes()
}

// stepFunc scores one position: token i of window w, the policy's
// log-probabilities [vocab] (float32, temperature 1) and the MTP head's
// draft logits [vocab] for it (nil without drafting or without a draft).
type stepFunc func(w window, i int, lp, draft *mlx.Array) error

// sweep runs every window: the chunked unscored prefill, then the scored
// positions one forward each (Block+1 rows per verify forward with a
// block), calling score per position. It returns the summed time of the
// scored target forwards and the expert cache counters gained by them.
func (t *TeacherForced) sweep(o TeacherForcedOptions, score stepFunc) (time.Duration, ExpertCacheStats, error) {
	vocab := t.vocab()
	drafting := o.drafting()
	newDraftCaches := t.newDraftCaches
	if newDraftCaches == nil && drafting {
		newDraftCaches = t.draft.NewCaches
	}
	var elapsed time.Duration
	var total ExpertCacheStats
	t.mtpTime = 0
	keep := mlx.NewScope()
	defer keep.Close()
	windows := o.windows()
	for wi, w := range windows {
		if wi > 0 {
			// A window is a request: the slot rebalance may move slots here.
			t.m.experts.markBoundary()
		}
		states := t.m.NewCaches()
		layers := cache.Layers(states)
		var draftStates []cache.Cache
		var draftLayers []cache.Layer
		if drafting {
			draftStates = newDraftCaches()
			draftLayers = cache.Layers(draftStates)
		}
		stateArrays := func() []*mlx.Array {
			var out []*mlx.Array
			for _, s := range slices.Concat(states, draftStates) {
				if s != nil {
					out = append(out, s.State()...)
				}
			}
			return out
		}
		forward := func(from, to int) (*mlx.Array, *mlx.Array) {
			return t.m.Forward(&batch.Batch{
				InputIDs:   mlx.FromValues(w.ids[from:to], 1, to-from),
				SeqOffsets: []int32{int32(from)}, SeqQueryLens: []int32{int32(to - from)},
			}, layers)
		}
		// mtp runs draft-cache slots [slot, slot+n) on tokens slot+1.. and
		// the target hiddens of those slots; it returns the logits [rows,
		// vocab] of every slot, or of the last one.
		mtp := func(slot, n int, multi *mlx.Array, lastOnly bool) *mlx.Array {
			sample, _ := t.draft.Forward(&batch.Batch{
				InputIDs:   mlx.FromValues(w.ids[slot+1:slot+1+n], 1, n),
				SeqOffsets: []int32{int32(slot)}, SeqQueryLens: []int32{int32(n)},
				Hidden: multi,
			}, nil, draftLayers)
			rows := n
			if lastOnly {
				sample, rows = sample.Slice(mlx.Slice(), mlx.Slice(n-1, n), mlx.Slice()), 1
			}
			logits := t.draft.Unembed(sample).AsType(mlx.DTypeFloat32).Reshape(rows, -1)
			if logits.Dim(1) > vocab {
				logits = logits.Slice(mlx.Slice(), mlx.Slice(0, vocab))
			}
			return logits
		}
		// pending is the draft logits [1, vocab] of the next position.
		var pending *mlx.Array
		setPending := func(row *mlx.Array) {
			if pending != nil {
				keep.Discard(pending)
			}
			pending = row
			if row != nil {
				keep.Attach(row)
			}
		}

		for p := 0; p < o.Prefill; {
			end := min(o.Prefill, p+o.chunk())
			mlx.Scoped(func() {
				outs := mlx.ScopedArrays(func() []*mlx.Array {
					_, multi := forward(p, end)
					out := []*mlx.Array{nil}
					if drafting {
						out[0] = mtp(p, end-p, multi, true)
					}
					return append(out, stateArrays()...)
				})
				mlx.Eval(outs...)
				if drafting {
					setPending(outs[0])
				}
			})
			p = end
		}

		t.m.experts.pf.settleAll()
		before := t.m.experts.Stats()
		var err error
		n := max(1, t.block+1)
		for i := o.Prefill; i < len(w.ids) && err == nil; {
			rows := min(n, len(w.ids)-i)
			mlx.Scoped(func() {
				start := time.Now()
				if rows > 1 {
					t.m.BeginVerify()
				}
				var rough []bool
				outs := mlx.ScopedArrays(func() []*mlx.Array {
					hidden, multi := forward(i, i+rows)
					rough = t.m.RoughRows()
					logits := t.m.Unembed(hidden).AsType(mlx.DTypeFloat32).Reshape(rows, -1)
					if logits.Dim(1) > vocab {
						logits = logits.Slice(mlx.Slice(), mlx.Slice(0, vocab))
					}
					lp := mlx.Sub(logits, logits.LogsumexpAxis(1, true))
					return append([]*mlx.Array{lp, multi}, stateArrays()...)
				})
				mlx.Eval(outs...)
				elapsed += time.Since(start)
				lp, multi := outs[0], outs[1]
				if t.block > 0 {
					kept := rows
					if f := firstRough(rough); f > 0 {
						kept = f
					}
					t.verifyForwards++
					t.keptTokens += kept
					t.verifyRows += rows - 1
					for _, r := range rough {
						if r {
							t.roughRows++
						}
					}
				}
				// Draft-cache slots i..i+m-1 pair tokens i+1..i+m with this
				// forward's hiddens: the drafts of positions i+1..i+m.
				var drafts *mlx.Array
				m := 0
				if drafting {
					if m = min(rows, len(w.ids)-1-i); m > 0 {
						mstart := time.Now()
						d := mlx.ScopedArrays(func() []*mlx.Array {
							h := multi
							if m < rows {
								h = multi.Slice(mlx.Slice(), mlx.Slice(0, m), mlx.Slice())
							}
							return append([]*mlx.Array{mtp(i, m, h, false)}, stateArrays()...)
						})
						mlx.Eval(d...)
						drafts = d[0]
						t.mtpTime += time.Since(mstart)
					}
				}
				for j := 0; j < rows && err == nil; j++ {
					t.rowKept = t.block == 0 || j < max(1, keptRows(rough, rows))
					var draft *mlx.Array
					switch {
					case !drafting:
					case j == 0:
						draft = pending
						if draft != nil {
							draft = draft.Reshape(-1)
						}
					case j-1 < m:
						draft = drafts.Slice(mlx.Slice(j-1, j), mlx.Slice()).Reshape(-1)
					}
					err = score(w, i+j, lp.Slice(mlx.Slice(j, j+1), mlx.Slice()).Reshape(-1), draft)
				}
				if drafting {
					var next *mlx.Array
					if m == rows {
						next = mlx.Contiguous(drafts.Slice(mlx.Slice(m-1, m), mlx.Slice()), false)
						mlx.Eval(next)
					}
					setPending(next)
				}
			})
			i += rows
		}
		setPending(nil)
		t.m.experts.pf.settleAll()
		total = addStats(total, t.m.experts.Stats().sub(before))
		for _, s := range slices.Concat(states, draftStates) {
			if s != nil {
				s.Free()
			}
		}
		if err != nil {
			return 0, total, err
		}
		if o.Progress != nil {
			fmt.Fprintf(o.Progress, "  window %d/%d: %d tokens (%d prefilled), %.0f ms/token so far (MLX active %.2f GB, cache %.2f GB, peak %.2f GB)\n",
				wi+1, len(windows), len(w.ids), o.Prefill, float64(elapsed.Milliseconds())/math.Max(1, float64(total.Tokens)),
				float64(mlx.ActiveMemory())/1e9, float64(mlx.CacheMemory())/1e9, float64(mlx.PeakMemory())/1e9)
		}
	}
	return elapsed, total, nil
}

// keptRows is the rows a verify forward keeps under the rough-row cap.
func keptRows(rough []bool, rows int) int {
	if f := firstRough(rough); f > 0 {
		return f
	}
	return rows
}

// firstRough is the first rough row index >= 1 (0: none), as the runner's
// acceptance cap uses it.
func firstRough(rough []bool) int {
	for i := 1; i < len(rough); i++ {
		if rough[i] {
			return i
		}
	}
	return 0
}

// addStats adds the counters of b (a window's gain) to a.
func addStats(a, b ExpertCacheStats) ExpertCacheStats {
	zero := ExpertCacheStats{}
	neg := zero.sub(b) // -b
	out := a.sub(neg)
	out.Mode, out.Prefetch, out.Slots, out.Experts, out.SlotBytes = b.Mode, b.Prefetch, b.Slots, b.Experts, b.SlotBytes
	return out
}

func (t *TeacherForced) newResult(p Policy, h refHeader, elapsed time.Duration, s ExpertCacheStats, wall time.Duration) PolicyResult {
	r := PolicyResult{
		Policy: p.Name, Block: p.Block, BudgetMB: float64(t.BudgetBytes()) / 1e6, Slots: s.Slots,
		Positions: int(h.Positions), RefTopK: int(h.TopK),
		MissesPerToken: s.PerToken(float64(s.Misses)), FetchedPerToken: s.PerToken(float64(s.Loads)),
		DroppedPerToken: s.PerToken(float64(s.Dropped)), DroppedMass: s.PerToken(s.DroppedMass),
		HitRate: s.HitRate(), ReadMBPerToken: s.PerToken(float64(s.BytesRead) / 1e6),
		ReadWaitMs: s.PerToken(float64(s.ReadWait.Microseconds()) / 1e3),
		MsPerToken: float64(elapsed.Microseconds()) / 1e3 / math.Max(1, float64(h.Positions)),
		Prefetch:   s.Prefetch, PrefetchUsed: s.PerToken(float64(s.PrefetchUsed)), PrefetchWasted: s.PerToken(float64(s.PrefetchWasted)),
		PrefetchRecall: s.PrefetchRecall(),
		WallSeconds:    wall.Seconds(), MLXPeakMB: float64(mlx.PeakMemory()) / 1e6,
	}
	if len(p.Env) > 0 {
		r.Env = map[string]string{}
		for _, kv := range p.Env {
			r.Env[kv[0]] = kv[1]
		}
	}
	if t.verifyForwards > 0 {
		ms := float64(elapsed.Microseconds()) / 1e3
		r.VerifyForwards = t.verifyForwards
		r.MsPerVerify = ms / float64(t.verifyForwards)
		r.KeptPerVerify = float64(t.keptTokens) / float64(t.verifyForwards)
		r.MsPerKeptToken = ms / float64(max(t.keptTokens, 1))
		if t.verifyRows > 0 {
			r.RoughRowFrac = float64(t.roughRows) / float64(t.verifyRows)
		}
	}
	return r
}

// lenientAcc accumulates a run's lenient scores.
type lenientAcc struct {
	o        TeacherForcedOptions
	vs       []lenientVariant
	buf      []float64
	klT      float64
	kls      [][]float64
	accept   []float64
	drafts   int
	lossless float64
	n        int
}

func newLenientAcc(o TeacherForcedOptions, vocab int) *lenientAcc {
	if !o.drafting() {
		return nil
	}
	n := len(o.variants())
	return &lenientAcc{o: o, vs: o.variants(), buf: make([]float64, vocab), kls: make([][]float64, n), accept: make([]float64, n)}
}

// add scores one position: lp is the policy's log-probabilities at
// temperature 1, draft the MTP logits (nil: no draft).
func (a *lenientAcc) add(rec *refRecord, lp, draft *mlx.Array) {
	if a == nil {
		return
	}
	temp := float32(a.o.Temperature)
	pT := mlx.SoftmaxAxis(mlx.DivScalar(lp, temp), -1, true)
	outs := []*mlx.Array{pT}
	if draft != nil {
		outs = append(outs, mlx.SoftmaxAxis(mlx.DivScalar(draft, temp), -1, true))
	}
	mlx.Eval(outs...)
	p := pT.Floats()
	var q []float32
	if draft != nil {
		q = outs[1].Floats()
		a.drafts++
	}
	s := scoreLenientVariants(rec, a.o.Temperature, p, q, a.vs, a.buf)
	a.n++
	a.klT += s.klT
	for i, v := range a.vs {
		a.kls[i] = append(a.kls[i], s.kl[i])
		a.accept[i] += s.accept[i]
		if v.Delta == 0 && v.Slack == 0 {
			a.lossless = max(a.lossless, math.Abs(s.kl[i]-s.klT))
		}
	}
}

func (a *lenientAcc) fill(r *PolicyResult) {
	if a == nil || a.n == 0 {
		return
	}
	r.Temperature = a.o.Temperature
	r.KLDTMean = a.klT / float64(a.n)
	r.DraftPositions = a.drafts
	r.LosslessErr = a.lossless
	for i, v := range a.vs {
		mean, _, _, p99, _ := quantiles(a.kls[i])
		acc := 0.0
		if a.drafts > 0 {
			acc = a.accept[i] / float64(a.drafts)
		}
		r.Lenient = append(r.Lenient, LenientResult{Delta: v.Delta, Slack: v.Slack, KLDMean: mean, KLDP99: p99, Accept: acc})
	}
}

// quantiles returns the mean, p50, p95, p99 and max of v.
func quantiles(v []float64) (mean, p50, p95, p99, top float64) {
	if len(v) == 0 {
		return
	}
	var sum float64
	for _, x := range v {
		sum += x
	}
	sorted := slices.Clone(v)
	slices.Sort(sorted)
	q := func(f float64) float64 { return sorted[min(len(sorted)-1, int(math.Floor(f*float64(len(sorted)))))] }
	return sum / float64(len(v)), q(0.5), q(0.95), q(0.99), sorted[len(sorted)-1]
}

// topK returns the k most likely tokens of lp [vocab] (most likely first,
// ties by id) and their log-probabilities.
func topK(lp *mlx.Array, k int) ([]int32, []float32) {
	var idx *mlx.Array
	if k >= lp.Dim(0) {
		idx = mlx.Arange(0, float64(lp.Dim(0)), 1, mlx.DTypeInt32)
	} else {
		idx = mlx.Argpartition(mlx.Neg(lp), k-1, 0).Slice(mlx.Slice(0, k)).AsType(mlx.DTypeInt32)
	}
	vals := mlx.Take(lp, idx, 0)
	mlx.Eval(idx, vals)
	ids, lps := idx.Ints(), vals.Floats()
	order := make([]int, k)
	for j := range order {
		order[j] = j
	}
	slices.SortStableFunc(order, func(a, b int) int {
		if lps[a] != lps[b] {
			if lps[a] > lps[b] {
				return -1
			}
			return 1
		}
		return int(ids[a] - ids[b])
	})
	outIDs, outLps := make([]int32, k), make([]float32, k)
	for j, at := range order {
		outIDs[j], outLps[j] = int32(ids[at]), lps[at]
	}
	return outIDs, outLps
}

// runReference runs the exact model and writes the reference file.
func (t *TeacherForced) runReference(o TeacherForcedOptions, h refHeader) (PolicyResult, error) {
	tmp := o.RefPath + ".tmp"
	f, err := os.Create(tmp)
	if err != nil {
		return PolicyResult{}, err
	}
	defer os.Remove(tmp)
	bw := bufio.NewWriterSize(f, 1<<20)
	if err := binary.Write(bw, binary.LittleEndian, h); err != nil {
		f.Close()
		return PolicyResult{}, err
	}
	k := int(h.TopK)
	var nll, tail float64
	scored := 0
	len_ := newLenientAcc(o, t.vocab())
	t.block, t.verifyForwards, t.keptTokens, t.verifyRows, t.roughRows = max(0, o.RefBlock), 0, 0, 0, 0
	defer func() { t.block = 0 }()
	var dump *logprobDump
	if o.Dump != "" {
		if dump, err = createLogprobDump(o.Dump, t.vocab(), int(h.Positions), o.DumpFull); err != nil {
			f.Close()
			return PolicyResult{}, err
		}
	}
	mlx.ResetPeakMemory()
	wall := time.Now()
	elapsed, stats, err := t.sweep(o, func(w window, i int, lp, draft *mlx.Array) error {
		rec := refRecord{next: -1}
		rec.ids, rec.lps = topK(lp, k)
		var mass float64
		for _, l := range rec.lps {
			mass += math.Exp(float64(l))
		}
		rec.tail = float32(max(0, 1-mass))
		lse := mlx.DivScalar(lp, float32(o.Temperature)).LogsumexpAxis(0, false)
		outs := []*mlx.Array{lse}
		var lpNext *mlx.Array
		if i+1 < len(w.ids) {
			rec.next = w.ids[i+1]
			lpNext = mlx.Take(lp, mlx.FromValues([]int32{rec.next}, 1), 0)
			outs = append(outs, lpNext)
		}
		mlx.Eval(outs...)
		rec.lseT = lse.Float()
		if lpNext != nil {
			rec.lpNext = lpNext.Floats()[0]
			nll -= float64(rec.lpNext)
			scored++
		}
		tail += float64(rec.tail)
		len_.add(&rec, lp, draft)
		if dump != nil {
			if err := dump.add(lp.Floats()); err != nil {
				return err
			}
		}
		return writeRef(bw, rec)
	})
	if err == nil {
		err = bw.Flush()
	}
	if dump != nil {
		if derr := dump.close(); err == nil {
			err = derr
		}
	}
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	if err == nil {
		err = os.Rename(tmp, o.RefPath)
	}
	if err != nil {
		return PolicyResult{}, err
	}
	r := t.newResult(referencePolicy, h, elapsed, stats, time.Since(wall))
	r.Reference, r.Top1Agree = true, 1
	r.RefTailMass = tail / float64(h.Positions)
	if scored > 0 {
		r.NLLExact = nll / float64(scored)
		r.NLL = r.NLLExact
	}
	if len_ != nil {
		len_.fill(&r)
		r.MTPMsPerToken = float64(t.mtpTime.Microseconds()) / 1e3 / float64(h.Positions)
	}
	return r, nil
}

func writeRef(w io.Writer, r refRecord) error {
	if err := binary.Write(w, binary.LittleEndian, [4]uint32{uint32(r.next), math.Float32bits(r.lpNext), math.Float32bits(r.tail), math.Float32bits(r.lseT)}); err != nil {
		return err
	}
	if err := binary.Write(w, binary.LittleEndian, r.ids); err != nil {
		return err
	}
	return binary.Write(w, binary.LittleEndian, r.lps)
}

func readRef(r io.Reader, k int, rec *refRecord) error {
	var head [4]uint32
	if err := binary.Read(r, binary.LittleEndian, &head); err != nil {
		return err
	}
	rec.next, rec.lpNext = int32(head[0]), math.Float32frombits(head[1])
	rec.tail, rec.lseT = math.Float32frombits(head[2]), math.Float32frombits(head[3])
	if len(rec.ids) != k {
		rec.ids, rec.lps = make([]int32, k), make([]float32, k)
	}
	if err := binary.Read(r, binary.LittleEndian, rec.ids); err != nil {
		return err
	}
	return binary.Read(r, binary.LittleEndian, rec.lps)
}

// runPolicy replays the reference positions under a policy (applied).
func (t *TeacherForced) runPolicy(o TeacherForcedOptions, h refHeader, p Policy) (PolicyResult, error) {
	t.block, t.verifyForwards, t.keptTokens, t.verifyRows, t.roughRows = p.Block, 0, 0, 0, 0
	defer func() { t.block = 0 }()
	f, err := os.Open(o.RefPath)
	if err != nil {
		return PolicyResult{}, err
	}
	defer f.Close()
	br := bufio.NewReaderSize(f, 1<<20)
	if _, err := br.Discard(binary.Size(h)); err != nil {
		return PolicyResult{}, err
	}
	k := int(h.TopK)
	var rec refRecord
	klds := make([]float64, 0, h.Positions)
	var keptKLD, nllExact, nllDelta, tail float64
	keptN, agree, scored := 0, 0, 0
	len_ := newLenientAcc(o, t.vocab())
	mlx.ResetPeakMemory()
	wall := time.Now()
	elapsed, stats, err := t.sweep(o, func(w window, i int, lp, draft *mlx.Array) error {
		if err := readRef(br, k, &rec); err != nil {
			return fmt.Errorf("read reference: %w", err)
		}
		q := mlx.Take(lp, mlx.FromValues(rec.ids, k), 0)
		arg := lp.Argmax(0, false).AsType(mlx.DTypeInt32)
		outs := []*mlx.Array{q, arg}
		var qNext *mlx.Array
		if rec.next >= 0 {
			qNext = mlx.Take(lp, mlx.FromValues([]int32{rec.next}, 1), 0)
			outs = append(outs, qNext)
		}
		mlx.Eval(outs...)
		kld := refKLD(&rec, q.Floats())
		klds = append(klds, kld)
		if t.rowKept {
			keptKLD += kld
			keptN++
		}
		if arg.Int() == rec.ids[0] {
			agree++
		}
		if qNext != nil {
			nllExact -= float64(rec.lpNext)
			nllDelta += float64(rec.lpNext) - float64(qNext.Floats()[0])
			scored++
		}
		tail += float64(rec.tail)
		len_.add(&rec, lp, draft)
		return nil
	})
	if err != nil {
		return PolicyResult{}, err
	}
	r := t.newResult(p, h, elapsed, stats, time.Since(wall))
	if r.VerifyForwards > 0 && keptN > 0 {
		r.KLDKeptMean = keptKLD / float64(keptN)
	}
	n := float64(len(klds))
	r.RefTailMass = tail / n
	r.Top1Agree = float64(agree) / n
	if scored > 0 {
		r.NLLExact, r.NLLDelta = nllExact/float64(scored), nllDelta/float64(scored)
		r.NLL = r.NLLExact + r.NLLDelta
		r.PPLChange = math.Exp(r.NLLDelta) - 1
	}
	over := 0
	for _, v := range klds {
		if v > 0.1 {
			over++
		}
	}
	r.KLDOver01 = float64(over) / n
	r.KLDMean, r.KLDP50, r.KLDP95, r.KLDP99, r.KLDMax = quantiles(klds)
	if len_ != nil {
		len_.fill(&r)
		r.MTPMsPerToken = float64(t.mtpTime.Microseconds()) / 1e3 / float64(h.Positions)
	}
	return r, nil
}

// SplitDocuments splits text at lines holding only "%%%".
func SplitDocuments(text string) []string {
	var docs []string
	var cur []string
	flush := func() {
		if s := strings.Join(cur, "\n"); strings.TrimSpace(s) != "" {
			docs = append(docs, s)
		}
		cur = nil
	}
	for line := range strings.SplitSeq(text, "\n") {
		if strings.TrimSpace(line) == "%%%" {
			flush()
			continue
		}
		cur = append(cur, line)
	}
	flush()
	return docs
}
