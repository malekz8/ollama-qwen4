package inkling2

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
	"strconv"
	"strings"
	"time"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/tokenizer"
)

// ExpertPolicy is an SSD expert cache routing policy, for offline
// evaluation (cmd/inkling-kld). Spec strings:
//
//	exact
//	fast | fast:substitute | fast:drop | fast:drop-renorm
//	threshold:weight:<tau>[:renorm]   (or weight:<tau>[:renorm])
//	threshold:mass:<tau>[:renorm]     (or mass:<tau>[:renorm])
//	threshold:rank:<r>[:renorm]       (or rank:<r>[:renorm])
type ExpertPolicy struct {
	mode      expertMode
	fast      fastPolicy
	threshold thresholdPolicy
	// block > 0 runs the decode steps as speculative verify forwards of
	// block+1 tokens (every draft accepted, teacher-forced) with the draft-row
	// policy draft (expert_draft_rows.go).
	block int
	draft draftRowPolicy
	// adapter runs every forward of the policy with this runtime LoRA
	// (+lora=NAME); the reference always runs without one.
	adapter string
}

// ParseExpertPolicy reads exact, fast[:...] or <rule>:<tau>[:renorm], each
// optionally followed by +blockK (verify forwards of K+1 tokens), +draftT
// (draft-row tau) and +roughM (rough-row mass), e.g. weight:0.08+block7+draft0.3.
func ParseExpertPolicy(spec string) (ExpertPolicy, error) {
	opts := strings.Split(strings.ToLower(strings.TrimSpace(spec)), "+")
	p, err := parseBasePolicy(spec, opts[0])
	if err != nil {
		return p, err
	}
	draftTau, rough, share := "", "", ""
	for _, o := range opts[1:] {
		switch {
		case strings.HasPrefix(o, "block"):
			if p.block, err = strconv.Atoi(o[len("block"):]); err != nil || p.block < 1 {
				return p, fmt.Errorf("policy %q: want +blockK with K >= 1", spec)
			}
		case strings.HasPrefix(o, "draft"):
			draftTau = o[len("draft"):]
		case strings.HasPrefix(o, "rough"):
			rough = o[len("rough"):]
		case strings.HasPrefix(o, "share"):
			share = o[len("share"):]
		case strings.HasPrefix(o, "lora="):
			if p.adapter = o[len("lora="):]; p.adapter == "" {
				return p, fmt.Errorf("policy %q: want +lora=NAME", spec)
			}
		case strings.HasPrefix(o, "v") && strings.Contains(o, "="):
			if p.mode != expertModeThreshold {
				return p, fmt.Errorf("policy %q: per-visit taus (+vA-B=tau) need a threshold policy", spec)
			}
			v, err := parseVisitTaus(o)
			if err != nil {
				return p, fmt.Errorf("policy %q: %w", spec, err)
			}
			for len(p.threshold.Visits) < len(v) {
				p.threshold.Visits = append(p.threshold.Visits, math.NaN())
			}
			for i, tau := range v {
				if !math.IsNaN(tau) {
					p.threshold.Visits[i] = tau
				}
			}
		default:
			return p, fmt.Errorf("policy %q: unknown option %q (want +blockK, +draftT, +roughM, +shareS, +vA-B=tau, +lora=NAME)", spec, o)
		}
	}
	if (draftTau != "" || rough != "") && (p.block == 0 || p.mode != expertModeThreshold) {
		return p, fmt.Errorf("policy %q: +draft and +rough need a threshold policy with +blockK", spec)
	}
	if rough != "" && draftTau == "" {
		return p, fmt.Errorf("policy %q: +rough needs +draft", spec)
	}
	if draftTau != "" {
		if p.draft, err = parseDraftRowPolicy(draftTau, rough); err != nil {
			return p, fmt.Errorf("policy %q: %w", spec, err)
		}
		if p.draft.Share, err = parseDraftShare(share); err != nil {
			return p, fmt.Errorf("policy %q: %w", spec, err)
		}
	}
	return p, nil
}

func parseBasePolicy(spec, base string) (ExpertPolicy, error) {
	parts := strings.Split(base, ":")
	switch parts[0] {
	case "weight", "mass", "rank":
		parts = append([]string{"threshold"}, parts...)
	}
	var p ExpertPolicy
	var err error
	switch parts[0] {
	case "exact":
		if len(parts) != 1 {
			return p, fmt.Errorf("policy %q: exact takes no options", spec)
		}
		p.mode = expertModeExact
	case "fast":
		p.mode = expertModeFast
		if len(parts) > 2 {
			return p, fmt.Errorf("policy %q: want fast[:substitute|drop|drop-renorm]", spec)
		}
		if len(parts) == 2 {
			if p.fast, err = parseFastPolicy(parts[1]); err != nil {
				return p, err
			}
		}
	case "threshold":
		p.mode = expertModeThreshold
		if len(parts) < 3 || len(parts) > 4 || (len(parts) == 4 && parts[3] != "renorm") {
			return p, fmt.Errorf("policy %q: want threshold:<weight|mass|rank>:<tau>[:renorm]", spec)
		}
		renorm := "0"
		if len(parts) == 4 {
			renorm = "1"
		}
		if p.threshold, err = parseThresholdPolicy(parts[1], parts[2], renorm); err != nil {
			return p, err
		}
	default:
		return p, fmt.Errorf("policy %q: want exact, fast[:...] or threshold:<rule>:<tau>", spec)
	}
	return p, nil
}

func (p ExpertPolicy) String() string {
	var s string
	switch p.mode {
	case expertModeExact:
		s = "exact"
	case expertModeThreshold:
		s = "threshold:" + p.threshold.String()
	default:
		s = "fast:" + p.fast.String()
	}
	if p.block > 0 {
		s += "+block" + strconv.Itoa(p.block)
	}
	if p.draft.On {
		s += "+draft" + strconv.FormatFloat(p.draft.Tau, 'g', -1, 64) + "+rough" + strconv.FormatFloat(p.draft.RoughMass, 'g', -1, 64)
		if p.draft.Share > 0 {
			s += "+share" + strconv.FormatFloat(p.draft.Share, 'g', -1, 64)
		}
	}
	if p.adapter != "" {
		s += "+lora=" + p.adapter
	}
	return s
}

// SetExpertPolicy switches the SSD expert cache's policy and resets every
// slot bank to its load-time contents and the counters to zero.
func (m *targetModel) SetExpertPolicy(p ExpertPolicy) error {
	if m.experts == nil {
		return errors.New("the Inkling2 SSD expert cache is off")
	}
	if err := m.experts.setPolicy(p.mode, p.fast, p.threshold); err != nil {
		return err
	}
	m.experts.cfg.DraftRows = p.draft
	return nil
}

// TeacherForced runs a fixed token stream through the model one token per
// forward (after an optional prefill) and compares each position's
// next-token distribution under SSD expert cache policies with the exact
// model's.
type TeacherForced struct {
	// stepMs is the forward time of the position being scored (per row).
	stepMs float64

	root    *model.Root
	m       *targetModel
	weights *mlx.Scope
	closed  bool
	// lastKV is the largest window's global KV usage of the last sweep.
	lastKV kvUsage
	// Verify-block runs (ExpertPolicy.block): set by runPolicy, read by
	// sweep. rowKept tells the score callback whether the scored row would
	// survive the rough-row cap.
	block                      int
	rowKept                    bool
	verifyForwards, keptTokens int
	verifyRows, roughRows      int
}

// OpenTeacherForced reads a model's manifest and config the way the runner
// does (model.Open, model.New), without loading weights. The expert cache
// must be enabled (OLLAMA_INKLING_EXPERT_BUDGET_MB or a plan budget).
func OpenTeacherForced(name string) (*TeacherForced, error) {
	root, err := model.Open(name)
	if err != nil {
		return nil, err
	}
	mm, err := model.New(root)
	if err != nil {
		return nil, err
	}
	m, ok := mm.(*targetModel)
	if !ok {
		return nil, fmt.Errorf("%s is not an Inkling2 model", name)
	}
	if m.experts == nil {
		return nil, errors.New("the SSD expert cache is off: set OLLAMA_INKLING_EXPERT_BUDGET_MB (oQ checkpoints only)")
	}
	return &TeacherForced{root: root, m: m}, nil
}

// FixedBytes is the size of the tensors loaded into RAM (all but the expert
// banks and the vision tower).
func (t *TeacherForced) FixedBytes() int64 {
	skipped := map[string]bool{}
	for _, name := range t.m.SkippedTensorNames() {
		skipped[name] = true
	}
	var n int64
	for _, layer := range t.root.Manifest.TensorLayers() {
		if !skipped[layer.Name] {
			n += layer.Size
		}
	}
	return n
}

// BudgetBytes is the resident expert budget.
func (t *TeacherForced) BudgetBytes() int64 { return t.m.experts.cfg.BudgetBytes }

// KVBytes estimates the attention and convolution caches for a context of
// ctx tokens: bf16 keys and values per visit, local layers capped at the
// sliding window.
func (t *TeacherForced) KVBytes(ctx int) int64 {
	c := t.m.config
	local := map[int]bool{}
	for _, l := range c.LocalLayers {
		local[l] = true
	}
	var n int64
	for _, visit := range t.m.plan {
		tokens, width := ctx, c.KVHeads*c.HeadDim
		if local[visit.layer] {
			tokens, width = min(ctx, c.Window), c.LocalKVHeads*c.LocalHeadDim
		}
		n += int64(2*2*tokens*width) + int64(2*(c.ConvTaps-1)*(2*width+2*c.HiddenSize))
	}
	return n
}

// Tokenizer returns the model's tokenizer.
func (t *TeacherForced) Tokenizer() *tokenizer.Tokenizer { return t.m.tok }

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
	mlx.EnableCompile()
	return nil
}

// Close releases the expert cache and the weights.
func (t *TeacherForced) Close() {
	if t.closed {
		return
	}
	t.closed = true
	if t.m.experts != nil {
		t.m.experts.Close()
		if t.m.ssdEmbed != nil {
			t.m.ssdEmbed.Close()
		}
	}
	if t.weights != nil {
		t.weights.Close()
		t.weights = nil
	}
}

// TeacherForcedOptions configures a run.
type TeacherForcedOptions struct {
	// Docs are token sequences; each starts with empty caches and is cut
	// into windows of at most Context tokens (each window starts empty too).
	Docs    [][]int32
	Context int
	// Prefill tokens of each window run in one forward and are not scored;
	// every later token is its own forward (a decode step) and is scored.
	Prefill int
	// TopK is the number of reference log-probabilities kept per position
	// (0: the full vocabulary).
	TopK int
	// RefPath is the reference file. It is reused when its header matches
	// the tokens and settings, else the exact policy runs first and writes it.
	RefPath  string
	Policies []ExpertPolicy
	// Prefetch runs every policy once per setting (empty: the loaded
	// setting). The reference runs without prefetch.
	Prefetch []PrefetchSetting
	// Progress, if set, receives a line per finished window.
	Progress io.Writer

	// ScoreLast > 0 scores only the last ScoreLast positions of each
	// window, and of each ScoreAt offset (window-relative ends, ascending):
	// the rest (at least Prefill) is prefilled unscored in chunks.
	ScoreLast int
	ScoreAt   []int
	// ScoreRanges, when set, are the scored decode-step ranges [from, to)
	// (ascending, disjoint) of a single document no longer than Context,
	// e.g. the assistant messages of a chat (-chat); ScoreLast and Prefill
	// are then ignored.
	ScoreRanges [][2]int
	// PrefillChunk is the prefill forward width (0: auto, see
	// prefillChunk, bounded by ChunkScratchBytes).
	PrefillChunk      int
	ChunkScratchBytes int64
	// KV runs every policy once per setting (empty: the loaded setting).
	// The reference always runs with bf16 KV.
	KV []KVSetting
	// Buckets are ascending position boundaries for per-bucket results
	// (positions within their window).
	Buckets []int
}

// PolicyResult summarizes one policy against the exact reference. KLD is
// KL(exact || policy) of the next-token distribution in nats. Per-token
// counters cover the scored decode steps only; fetched counts experts read
// into slots (in fast mode: promotions), dropped counts routes run without
// their expert (fast mode: missed routes, dropped or substituted) and their
// normalized routing weight (each visit's top-k weights sum to 1).
type PolicyResult struct {
	Policy        string  `json:"policy"`
	KV            string  `json:"kv"`
	BudgetMB      float64 `json:"budget_mb"`
	Slots         int     `json:"slots"`
	Positions     int     `json:"positions"`
	Reference     bool    `json:"reference,omitempty"`
	RefTopK       int     `json:"ref_topk"`
	RefTailMass   float64 `json:"ref_tail_mass_mean"`
	KLDMean       float64 `json:"kld_mean"`
	KLDP50        float64 `json:"kld_p50"`
	KLDP95        float64 `json:"kld_p95"`
	KLDP99        float64 `json:"kld_p99"`
	KLDMax        float64 `json:"kld_max"`
	KLDOver01     float64 `json:"kld_frac_over_0.1"`
	Top1Agree     float64 `json:"top1_agree"`
	NLLExact      float64 `json:"nll_exact_mean"`
	NLLDelta      float64 `json:"nll_delta_mean"`
	Fetched       float64 `json:"fetched_per_token"`
	Dropped       float64 `json:"dropped_routes_per_token"`
	DroppedMass   float64 `json:"dropped_mass_per_token"`
	DroppedPerVis float64 `json:"dropped_mass_per_visit"`
	HitRate       float64 `json:"hit_rate"`
	ReadMB        float64 `json:"read_mb_per_token"`
	MsPerToken    float64 `json:"ms_per_token"`
	// Verify-block runs: forwards, ms per forward, tokens a forward keeps
	// under the rough-row cap (all drafts accepted), ms per kept token, the
	// fraction of draft rows that were rough, and the KLD of kept rows only.
	VerifyForwards int     `json:"verify_forwards,omitempty"`
	MsPerVerify    float64 `json:"ms_per_verify,omitempty"`
	KeptPerVerify  float64 `json:"kept_per_verify,omitempty"`
	MsPerKeptToken float64 `json:"ms_per_kept_token,omitempty"`
	RoughRowFrac   float64 `json:"rough_row_frac,omitempty"`
	KLDKeptMean    float64 `json:"kld_kept_mean,omitempty"`
	WallSeconds    float64 `json:"wall_s"`
	MLXPeakMB      float64 `json:"mlx_peak_mb"`

	// Prefetch (expert_prefetch.go): the setting, then per scored token the
	// time waited for missing experts, prefetch reads and MB, misses served
	// by them (finished, still running, taken over while queued), prefetch
	// reads that left the pool unused, experts predicted per predicting
	// visit, and the recall of the read misses per predictor (count, mass).
	Prefetch   string  `json:"prefetch"`
	ReadWaitMs float64 `json:"read_wait_ms_per_token"`
	// Decode profile per scored token: routing reads, the time they waited
	// for the GPU, the host work between them, and load's installs; and the
	// routing wait per plan visit.
	SyncsPerToken      float64   `json:"syncs_per_token"`
	SyncWaitMs         float64   `json:"sync_wait_ms_per_token"`
	HostMs             float64   `json:"host_ms_per_token"`
	SegmentedPerFwd    float64   `json:"segmented_visits_per_forward"`
	SegmentsPerFwd     float64   `json:"segments_per_forward"`
	InstallMs          float64   `json:"install_ms_per_token"`
	VisitSyncMs        []float64 `json:"visit_sync_ms_per_token,omitempty"`
	VisitReadWaitMs    []float64 `json:"visit_read_wait_ms_per_token,omitempty"`
	VisitLoads         []float64 `json:"visit_loads_per_token,omitempty"`
	VisitPrefetched    []float64 `json:"visit_prefetched_per_token,omitempty"`
	PrefetchReads      float64   `json:"prefetch_reads_per_token"`
	PrefetchMB         float64   `json:"prefetch_mb_per_token"`
	StagedHits         float64   `json:"staged_hits_per_token"`
	InflightHits       float64   `json:"inflight_hits_per_token"`
	Takeovers          float64   `json:"takeovers_per_token"`
	WastedReads        float64   `json:"wasted_reads_per_token"`
	PoolFull           float64   `json:"pool_full_per_token"`
	PredictedPerVisit  float64   `json:"predicted_per_visit"`
	RecallRouter       float64   `json:"recall_router"`
	RecallRouterMass   float64   `json:"recall_router_mass"`
	RecallCooc         float64   `json:"recall_cooc"`
	RecallCoocMass     float64   `json:"recall_cooc_mass"`
	RecallPrefetch     float64   `json:"recall_prefetch"`
	RecallPrefetchMass float64   `json:"recall_prefetch_mass"`

	// PPLChange is exp(NLLDelta) - 1, the relative perplexity change.
	PPLChange float64        `json:"ppl_change"`
	Buckets   []BucketResult `json:"buckets,omitempty"`
	// KVTiers is the global layers' KV per precision at the end of the
	// largest window.
	KVTiers []KVTierResult `json:"kv_tiers,omitempty"`
	KVMB    float64        `json:"kv_mb"`
}

// nanNull keeps NaN (no data) out of JSON.
func nanNull(v float64) float64 {
	if math.IsNaN(v) {
		return -1
	}
	return v
}

// refRecord is one scored position of the exact model.
type refRecord struct {
	next   int32   // the next token, -1 at the end of a window
	lpNext float32 // its log-probability
	tail   float32 // probability outside ids
	ids    []int32 // top-k tokens, most likely first
	lps    []float32
}

const refMagic = "IKRF"

type refHeader struct {
	Magic     [4]byte
	Version   uint32
	TopK      uint32
	Vocab     uint32
	Positions uint32
	Context   uint32
	Prefill   uint32
	Hash      uint64
}

func (o TeacherForcedOptions) hash(vocab int) uint64 {
	h := fnv.New64a()
	for _, doc := range o.Docs {
		binary.Write(h, binary.LittleEndian, int32(len(doc)))
		binary.Write(h, binary.LittleEndian, doc)
	}
	binary.Write(h, binary.LittleEndian, [4]int32{int32(o.Context), int32(o.Prefill), int32(o.TopK), int32(vocab)})
	// Chunking changes prefill numerics; older references (one prefill
	// forward up to 2048 tokens, everything scored) keep their hash.
	if len(o.ScoreRanges) > 0 {
		binary.Write(h, binary.LittleEndian, int64(-1))
		for _, r := range o.ScoreRanges {
			binary.Write(h, binary.LittleEndian, [2]int64{int64(r[0]), int64(r[1])})
		}
	}
	if o.ScoreLast > 0 || o.maxPrefill() > 2048 || o.PrefillChunk > 0 || len(o.ScoreRanges) > 0 {
		binary.Write(h, binary.LittleEndian, [2]int64{int64(o.ScoreLast), int64(o.PrefillChunk)})
		binary.Write(h, binary.LittleEndian, o.ChunkScratchBytes)
		for _, a := range o.ScoreAt {
			binary.Write(h, binary.LittleEndian, int64(a))
		}
	}
	return h.Sum64()
}

// window is a slice of a document scored with fresh caches.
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

// scored returns the decode-step ranges [from, to) of a window, ascending
// and disjoint; everything before and between them is prefilled unscored.
// Without ScoreLast it is [Prefill, len). With it, ScoreLast positions end
// at each ScoreAt offset below the window's length and at its end.
func (o TeacherForcedOptions) scored(w window) [][2]int {
	n := len(w.ids)
	if len(o.ScoreRanges) > 0 {
		var out [][2]int
		for _, r := range o.ScoreRanges {
			r[0], r[1] = max(r[0], 0), min(r[1], n)
			if r[0] < r[1] {
				out = append(out, r)
			}
		}
		return out
	}
	if o.ScoreLast <= 0 {
		return [][2]int{{o.Prefill, n}}
	}
	var out [][2]int
	for _, end := range append(slices.Clone(o.ScoreAt), n) {
		end = min(end, n)
		from := max(o.Prefill, end-o.ScoreLast)
		if from >= end {
			continue
		}
		if k := len(out); k > 0 && from <= out[k-1][1] {
			out[k-1][1] = max(out[k-1][1], end)
			continue
		}
		out = append(out, [2]int{from, end})
	}
	return out
}

func (o TeacherForcedOptions) maxPrefill() int {
	n := 0
	for _, w := range o.windows() {
		if r := o.scored(w); len(r) > 0 {
			n = max(n, r[len(r)-1][0])
		}
	}
	return n
}

func (o TeacherForcedOptions) positions() int {
	n := 0
	for _, w := range o.windows() {
		for _, r := range o.scored(w) {
			n += r[1] - r[0]
		}
	}
	return n
}

// Run evaluates the policies; emit receives each result as it finishes.
func (t *TeacherForced) Run(o TeacherForcedOptions, emit func(PolicyResult) error) error {
	if o.Context < 2 || o.Prefill < 0 || o.Prefill >= o.Context {
		return fmt.Errorf("want context >= 2 and 0 <= prefill < context")
	}
	if len(o.ScoreRanges) > 0 && (len(o.Docs) != 1 || len(o.Docs[0]) > o.Context) {
		return fmt.Errorf("score ranges need a single document of at most the context (%d tokens)", o.Context)
	}
	vocab := t.m.config.UnpaddedVocab
	k := o.TopK
	if k <= 0 || k > vocab {
		k = vocab
	}
	o.TopK = k
	header := refHeader{Version: 1, TopK: uint32(k), Vocab: uint32(vocab), Positions: uint32(o.positions()),
		Context: uint32(o.Context), Prefill: uint32(o.Prefill), Hash: o.hash(vocab)}
	copy(header.Magic[:], refMagic)
	if header.Positions == 0 {
		return errors.New("no positions to score: the documents are shorter than the prefill")
	}

	loadedKV, loadedPin := t.m.kvTiers, t.m.kvPin
	defer func() { t.m.kvTiers, t.m.kvPin = loadedKV, loadedPin }()
	if !refMatches(o.RefPath, header) {
		loaded := PrefetchSetting{cfg: t.m.experts.pf.cfg}
		if err := t.m.SetExpertPrefetch(PrefetchSetting{cfg: prefetchConfig{Predictor: prefetchOff}}); err != nil {
			return err
		}
		t.m.kvTiers = nil
		res, err := t.runReference(o, header)
		if err == nil {
			err = t.m.SetExpertPrefetch(loaded)
		}
		if err != nil {
			return err
		}
		if err := emit(res); err != nil {
			return err
		}
	}
	settings := o.Prefetch
	if len(settings) == 0 {
		settings = []PrefetchSetting{{cfg: t.m.experts.pf.cfg}}
	}
	kvs := o.KV
	if len(kvs) == 0 {
		kvs = []KVSetting{{Tiers: loadedKV, Pin: loadedPin}}
	}
	for _, p := range o.Policies {
		for _, pf := range settings {
			for _, kv := range kvs {
				if err := t.m.SetExpertPrefetch(pf); err != nil {
					return err
				}
				if err := kv.apply(t.m); err != nil {
					return err
				}
				res, err := t.runPolicy(o, header, p)
				if err != nil {
					return fmt.Errorf("policy %s prefetch %s kv %s: %w", p, pf, kv, err)
				}
				if err := emit(res); err != nil {
					return err
				}
			}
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
	size := int64(binary.Size(want)) + int64(want.Positions)*int64(12+8*want.TopK)
	return err == nil && info.Size() == size
}

// stepFunc scores one decode step: token i of window w and its next-token
// log-probabilities.
type stepFunc func(w window, i int, lp *mlx.Array) error

// sweep runs every window: the prefill forward, then one forward per later
// token, calling score with the log-probabilities [vocab] (float32) of each
// decode step. It returns the summed decode-step time and the expert cache
// counters of the decode steps.
func (t *TeacherForced) sweep(o TeacherForcedOptions, score stepFunc) (time.Duration, ExpertCacheStats, error) {
	vocab := t.m.config.UnpaddedVocab
	var elapsed time.Duration
	var total ExpertCacheStats
	var err error
	t.lastKV = nil
	keep := mlx.NewScope()
	defer keep.Close()
	for wi, w := range o.windows() {
		states := t.m.NewCaches()
		layers := cache.Layers(states)
		ranges := o.scored(w)
		forward := func(from, to int) *mlx.Array {
			b := &batch.Batch{
				InputIDs:   mlx.FromValues(w.ids[from:to], 1, to-from),
				SeqOffsets: []int32{int32(from)}, SeqQueryLens: []int32{int32(to - from)},
			}
			hidden, _ := t.m.Forward(b, layers)
			return hidden
		}
		cursor, prefilled := 0, 0
		for _, r := range ranges {
			if r[0] > cursor {
				if cursor == 0 && r[0] <= 2048 && o.PrefillChunk == 0 && o.ScoreLast == 0 && len(o.ScoreRanges) == 0 {
					// One forward, as before chunking existed (reference files stay valid).
					mlx.Scoped(func() { mlx.Eval(forward(0, r[0])) })
				} else {
					keep.Discard(t.prefillWindow(o, states, w.ids, cursor, r[0], keep))
				}
				prefilled += r[0] - cursor
			}
			cursor = r[1]
			t.m.experts.drain(true)
			before := t.m.experts.Stats()
			for i := r[0]; i < r[1] && err == nil && t.block > 0; {
				n := min(t.block+1, r[1]-i)
				mlx.Scoped(func() {
					start := time.Now()
					if n > 1 {
						t.m.BeginVerify()
					}
					hidden := forward(i, i+n)
					rough := t.m.RoughRows()
					logits := t.m.Unembed(hidden).AsType(mlx.DTypeFloat32).Reshape(n, -1)
					if logits.Dim(1) > vocab {
						logits = logits.Slice(mlx.Slice(), mlx.Slice(0, vocab))
					}
					lp := mlx.Sub(logits, logits.LogsumexpAxis(1, true))
					mlx.Eval(lp)
					elapsed += time.Since(start)
					t.stepMs = float64(time.Since(start).Microseconds()) / 1e3 / float64(n)
					kept := n
					if f := firstRough(rough); f > 0 {
						kept = f
					}
					t.verifyForwards++
					t.keptTokens += kept
					t.verifyRows += n - 1
					for _, r := range rough {
						if r {
							t.roughRows++
						}
					}
					for j := 0; j < n && err == nil; j++ {
						t.rowKept = j < kept
						err = score(w, i+j, lp.Slice(mlx.Slice(j, j+1), mlx.Slice()).Reshape(-1))
					}
				})
				i += n
			}
			for i := r[0]; i < r[1] && err == nil && t.block == 0; i++ {
				t.rowKept = true
				mlx.Scoped(func() {
					start := time.Now()
					hidden := forward(i, i+1)
					logits := t.m.Unembed(hidden).AsType(mlx.DTypeFloat32).Reshape(-1)
					if logits.Dim(0) > vocab {
						logits = logits.Slice(mlx.Slice(0, vocab))
					}
					lp := mlx.Sub(logits, logits.LogsumexpAxis(0, true))
					mlx.Eval(lp)
					elapsed += time.Since(start)
					t.stepMs = float64(time.Since(start).Microseconds()) / 1e3
					err = score(w, i, lp)
				})
			}
			t.m.experts.drain(true)
			after := t.m.experts.Stats()
			total = addStats(total, subStats(after, before))
			if err != nil {
				break
			}
		}
		if u := t.globalKVUsage(states); u.total() >= t.lastKV.total() {
			t.lastKV = u
		}
		for _, s := range states {
			s.Free()
		}
		if err != nil {
			return 0, total, err
		}
		if o.Progress != nil {
			fmt.Fprintf(o.Progress, "  window %d/%d: %d tokens (%d prefilled), %.0f ms/token so far (MLX active %.2f GB, cache %.2f GB, peak %.2f GB), KV %s\n", wi+1, len(o.windows()), len(w.ids), prefilled,
				float64(elapsed.Milliseconds())/math.Max(1, float64(total.Tokens)),
				float64(mlx.ActiveMemory())/1e9, float64(mlx.CacheMemory())/1e9, float64(mlx.PeakMemory())/1e9, FormatKVTierUsage(t.lastKV))
		}
	}
	return elapsed, total, nil
}

// combineVisitSync returns a + sign*b per visit in a new slice.
func combineVisitSync[T ~int64](a, b []T, sign int) []T {
	out := make([]T, max(len(a), len(b)))
	copy(out, a)
	for i, d := range b {
		out[i] += T(sign) * d
	}
	return out
}

func subStats(a, b ExpertCacheStats) ExpertCacheStats {
	a.Tokens -= b.Tokens
	a.Forwards -= b.Forwards
	a.Routes -= b.Routes
	a.Hits -= b.Hits
	a.Misses -= b.Misses
	a.MissMass -= b.MissMass
	a.RouteMass -= b.RouteMass
	a.Loads -= b.Loads
	a.Syncs -= b.Syncs
	a.BytesRead -= b.BytesRead
	a.Reads -= b.Reads
	a.TokenVisits -= b.TokenVisits
	a.Dropped -= b.Dropped
	a.DroppedMass -= b.DroppedMass
	a.ReadWait -= b.ReadWait
	a.RoutingSyncs -= b.RoutingSyncs
	a.SyncWait -= b.SyncWait
	a.HostTime -= b.HostTime
	a.Segmented -= b.Segmented
	a.Segments -= b.Segments
	a.InstallTime -= b.InstallTime
	a.VisitSync = combineVisitSync(a.VisitSync, b.VisitSync, -1)
	a.VisitReadWait = combineVisitSync(a.VisitReadWait, b.VisitReadWait, -1)
	a.VisitLoads = combineVisitSync(a.VisitLoads, b.VisitLoads, -1)
	a.VisitPrefetched = combineVisitSync(a.VisitPrefetched, b.VisitPrefetched, -1)
	a.PrefetchStats = a.PrefetchStats.add(b.PrefetchStats, -1)
	return a
}

func addStats(a, b ExpertCacheStats) ExpertCacheStats {
	a.Mode, a.Slots, a.Experts, a.SlotBytes, a.Prefetch = b.Mode, b.Slots, b.Experts, b.SlotBytes, b.Prefetch
	a.Tokens += b.Tokens
	a.Forwards += b.Forwards
	a.Routes += b.Routes
	a.Hits += b.Hits
	a.Misses += b.Misses
	a.MissMass += b.MissMass
	a.RouteMass += b.RouteMass
	a.Loads += b.Loads
	a.Syncs += b.Syncs
	a.BytesRead += b.BytesRead
	a.Reads += b.Reads
	a.TokenVisits += b.TokenVisits
	a.Dropped += b.Dropped
	a.DroppedMass += b.DroppedMass
	a.ReadWait += b.ReadWait
	a.RoutingSyncs += b.RoutingSyncs
	a.SyncWait += b.SyncWait
	a.HostTime += b.HostTime
	a.Segmented += b.Segmented
	a.Segments += b.Segments
	a.InstallTime += b.InstallTime
	a.VisitSync = combineVisitSync(a.VisitSync, b.VisitSync, 1)
	a.VisitReadWait = combineVisitSync(a.VisitReadWait, b.VisitReadWait, 1)
	a.VisitLoads = combineVisitSync(a.VisitLoads, b.VisitLoads, 1)
	a.VisitPrefetched = combineVisitSync(a.VisitPrefetched, b.VisitPrefetched, 1)
	a.PrefetchStats = a.PrefetchStats.add(b.PrefetchStats, 1)
	return a
}

func (t *TeacherForced) newResult(p string, h refHeader, elapsed time.Duration, s ExpertCacheStats, wall time.Duration) PolicyResult {
	r := PolicyResult{
		Policy: p, BudgetMB: float64(t.BudgetBytes()) / 1e6, Slots: s.Slots, Positions: int(h.Positions), RefTopK: int(h.TopK),
		Fetched: s.PerToken(float64(s.Loads)), Dropped: s.PerToken(float64(s.Dropped)), DroppedMass: s.PerToken(s.DroppedMass),
		HitRate: s.HitRate(), ReadMB: s.PerToken(float64(s.BytesRead) / 1e6),
		MsPerToken:  float64(elapsed.Microseconds()) / 1e3 / math.Max(1, float64(h.Positions)),
		WallSeconds: wall.Seconds(), MLXPeakMB: float64(mlx.PeakMemory()) / 1e6,
		KV: KVSetting{Tiers: t.m.kvTiers, Pin: t.m.kvPin}.String(), KVTiers: t.lastKV.results(), KVMB: float64(t.lastKV.total()) / 1e6,
	}
	if t.m.experts.cfg.Mode == expertModeFast {
		// The fast mode drops or substitutes its missed routes.
		s.Dropped, s.DroppedMass = s.Misses, s.MissMass/float64(t.m.config.RouteScale)
		r.Dropped, r.DroppedMass = s.PerToken(float64(s.Dropped)), s.PerToken(s.DroppedMass)
	}
	if s.TokenVisits > 0 {
		r.DroppedPerVis = s.DroppedMass / float64(s.TokenVisits)
	}
	ps := s.PrefetchStats
	r.Prefetch = s.Prefetch
	r.ReadWaitMs = s.PerToken(float64(s.ReadWait.Microseconds()) / 1e3)
	ms := func(d time.Duration) float64 { return s.PerToken(float64(d.Microseconds()) / 1e3) }
	r.SyncsPerToken = s.PerToken(float64(s.RoutingSyncs))
	r.SyncWaitMs, r.HostMs, r.InstallMs = ms(s.SyncWait), ms(s.HostTime), ms(s.InstallTime)
	if s.Forwards > 0 {
		r.SegmentedPerFwd = float64(s.Segmented) / float64(s.Forwards)
		r.SegmentsPerFwd = float64(s.Segments) / float64(s.Forwards)
	}
	for _, d := range s.VisitSync {
		r.VisitSyncMs = append(r.VisitSyncMs, ms(d))
	}
	for _, d := range s.VisitReadWait {
		r.VisitReadWaitMs = append(r.VisitReadWaitMs, ms(d))
	}
	for i := range s.VisitLoads {
		r.VisitLoads = append(r.VisitLoads, s.PerToken(float64(s.VisitLoads[i])))
	}
	for i := range s.VisitPrefetched {
		r.VisitPrefetched = append(r.VisitPrefetched, s.PerToken(float64(s.VisitPrefetched[i])))
	}
	r.PrefetchReads, r.PrefetchMB = s.PerToken(float64(ps.Reads)), s.PerToken(float64(ps.Bytes)/1e6)
	r.StagedHits, r.InflightHits, r.Takeovers = s.PerToken(float64(ps.StagedHits)), s.PerToken(float64(ps.InflightHit)), s.PerToken(float64(ps.Takeovers))
	r.WastedReads, r.PoolFull = s.PerToken(float64(ps.Wasted)), s.PerToken(float64(ps.PoolFull))
	if ps.Visits > 0 {
		r.PredictedPerVisit = float64(ps.Predicted) / float64(ps.Visits)
	}
	var recall [recallKinds][2]float64
	for kind := range recallKinds {
		c, m := ps.recall(kind)
		recall[kind] = [2]float64{nanNull(c), nanNull(m)}
	}
	r.RecallRouter, r.RecallRouterMass = recall[recallRouter][0], recall[recallRouter][1]
	r.RecallCooc, r.RecallCoocMass = recall[recallCooc][0], recall[recallCooc][1]
	r.RecallPrefetch, r.RecallPrefetchMass = recall[recallQueued][0], recall[recallQueued][1]
	return r
}

// runReference runs the exact policy and writes the reference file.
func (t *TeacherForced) runReference(o TeacherForcedOptions, h refHeader) (PolicyResult, error) {
	if err := t.m.SetExpertPolicy(ExpertPolicy{mode: expertModeExact}); err != nil {
		return PolicyResult{}, err
	}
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
	buckets := newBucketAcc(o.Buckets)
	mlx.ResetPeakMemory()
	wall := time.Now()
	elapsed, stats, err := t.sweep(o, func(w window, i int, lp *mlx.Array) error {
		rec := refRecord{next: -1}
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
		rec.ids, rec.lps = make([]int32, k), make([]float32, k)
		var mass float64
		for j, at := range order {
			rec.ids[j], rec.lps[j] = ids[at], lps[at]
			mass += math.Exp(float64(lps[at]))
		}
		rec.tail = float32(max(0, 1-mass))
		if i+1 < len(w.ids) {
			rec.next = w.ids[i+1]
			rec.lpNext = mlx.Take(lp, mlx.FromValues([]int32{rec.next}, 1), 0).Floats()[0]
			nll -= float64(rec.lpNext)
			scored++
		}
		buckets.add(i, 0, true, rec.next >= 0, -float64(rec.lpNext), 0, t.stepMs)
		tail += float64(rec.tail)
		return writeRef(bw, rec)
	})
	if err == nil {
		err = bw.Flush()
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
	r := t.newResult("exact", h, elapsed, stats, time.Since(wall))
	r.Reference, r.Top1Agree = true, 1
	r.RefTailMass = tail / float64(h.Positions)
	r.Buckets = buckets.results()
	if scored > 0 {
		r.NLLExact = nll / float64(scored)
	}
	return r, nil
}

func writeRef(w io.Writer, r refRecord) error {
	if err := binary.Write(w, binary.LittleEndian, [3]uint32{uint32(r.next), math.Float32bits(r.lpNext), math.Float32bits(r.tail)}); err != nil {
		return err
	}
	if err := binary.Write(w, binary.LittleEndian, r.ids); err != nil {
		return err
	}
	return binary.Write(w, binary.LittleEndian, r.lps)
}

func readRef(r io.Reader, k int, rec *refRecord) error {
	var head [3]uint32
	if err := binary.Read(r, binary.LittleEndian, &head); err != nil {
		return err
	}
	rec.next, rec.lpNext, rec.tail = int32(head[0]), math.Float32frombits(head[1]), math.Float32frombits(head[2])
	if len(rec.ids) != k {
		rec.ids, rec.lps = make([]int32, k), make([]float32, k)
	}
	if err := binary.Read(r, binary.LittleEndian, rec.ids); err != nil {
		return err
	}
	return binary.Read(r, binary.LittleEndian, rec.lps)
}

// refKLD is KL(p || q) over the reference's top-k tokens plus one bucket for
// the rest: sum_i p_i (log p_i - log q_i) + p_tail log(p_tail / q_tail). By
// the log-sum inequality it is a lower bound of the full-vocabulary KLD and
// equals it when k is the vocabulary. Both tails come from the stored
// float32 values, so identical distributions give exactly 0.
func refKLD(rec *refRecord, lq []float32) float64 {
	var kld, pMass, qMass float64
	for j, lpv := range rec.lps {
		p := math.Exp(float64(lpv))
		kld += p * (float64(lpv) - float64(lq[j]))
		pMass += p
		qMass += math.Exp(float64(lq[j]))
	}
	if pt := 1 - pMass; pt > 1e-9 {
		kld += pt * (math.Log(pt) - math.Log(max(1-qMass, 1e-30)))
	}
	return max(kld, 0)
}

// firstRough is the first rough row index >= 1 (0: none), as speculation's
// acceptance cap uses it.
func firstRough(rough []bool) int {
	for i := 1; i < len(rough); i++ {
		if rough[i] {
			return i
		}
	}
	return 0
}

// runPolicy replays the reference positions under a policy.
func (t *TeacherForced) runPolicy(o TeacherForcedOptions, h refHeader, p ExpertPolicy) (PolicyResult, error) {
	if err := t.m.SetExpertPolicy(p); err != nil {
		return PolicyResult{}, err
	}
	if p.adapter != "" {
		layout, _, err := t.m.AdapterLayout(p.adapter)
		if err != nil {
			return PolicyResult{}, err
		}
		t.m.kldLayout = layout
		defer func() { t.m.kldLayout = nil }()
	}
	t.block, t.verifyForwards, t.keptTokens, t.verifyRows, t.roughRows = p.block, 0, 0, 0, 0
	defer func() { t.block = 0 }()
	var keptKLD float64
	keptN := 0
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
	var nllExact, nllDelta, tail float64
	agree, scored := 0, 0
	buckets := newBucketAcc(o.Buckets)
	mlx.ResetPeakMemory()
	wall := time.Now()
	elapsed, stats, err := t.sweep(o, func(w window, i int, lp *mlx.Array) error {
		if err := readRef(br, k, &rec); err != nil {
			return fmt.Errorf("read reference: %w", err)
		}
		idx := mlx.FromValues(rec.ids, k)
		q := mlx.Take(lp, idx, 0)
		arg := lp.Argmax(0, false).AsType(mlx.DTypeInt32)
		outputs := []*mlx.Array{q, arg}
		var qNext *mlx.Array
		if rec.next >= 0 {
			qNext = mlx.Take(lp, mlx.FromValues([]int32{rec.next}, 1), 0)
			outputs = append(outputs, qNext)
		}
		mlx.Eval(outputs...)
		kld := refKLD(&rec, q.Floats())
		klds = append(klds, kld)
		if t.rowKept {
			keptKLD += kld
			keptN++
		}
		same := arg.Int() == rec.ids[0]
		if same {
			agree++
		}
		var delta float64
		if qNext != nil {
			delta = float64(rec.lpNext) - float64(qNext.Floats()[0])
			nllExact -= float64(rec.lpNext)
			nllDelta += delta
			scored++
		}
		buckets.add(i, kld, same, qNext != nil, -float64(rec.lpNext), delta, t.stepMs)
		tail += float64(rec.tail)
		return nil
	})
	if err != nil {
		return PolicyResult{}, err
	}
	r := t.newResult(p.String(), h, elapsed, stats, time.Since(wall))
	if t.verifyForwards > 0 {
		r.VerifyForwards = t.verifyForwards
		r.MsPerVerify = float64(elapsed.Microseconds()) / 1000 / float64(t.verifyForwards)
		r.KeptPerVerify = float64(t.keptTokens) / float64(t.verifyForwards)
		r.MsPerKeptToken = float64(elapsed.Microseconds()) / 1000 / float64(max(t.keptTokens, 1))
		if t.verifyRows > 0 {
			r.RoughRowFrac = float64(t.roughRows) / float64(t.verifyRows)
		}
		if keptN > 0 {
			r.KLDKeptMean = keptKLD / float64(keptN)
		}
	}
	n := float64(len(klds))
	r.RefTailMass = tail / n
	r.Top1Agree = float64(agree) / n
	if scored > 0 {
		r.NLLExact, r.NLLDelta = nllExact/float64(scored), nllDelta/float64(scored)
		r.PPLChange = math.Exp(r.NLLDelta) - 1
	}
	r.Buckets = buckets.results()
	var sum float64
	over := 0
	for _, v := range klds {
		sum += v
		if v > 0.1 {
			over++
		}
	}
	r.KLDMean, r.KLDOver01 = sum/n, float64(over)/n
	sorted := slices.Clone(klds)
	slices.Sort(sorted)
	quantile := func(q float64) float64 { return sorted[min(len(sorted)-1, int(math.Floor(q*float64(len(sorted)))))] }
	r.KLDP50, r.KLDP95, r.KLDP99, r.KLDMax = quantile(0.5), quantile(0.95), quantile(0.99), sorted[len(sorted)-1]
	return r, nil
}

// ParseTokenFile reads whitespace- or comma-separated token ids; a line
// holding only "%%%" starts a new document.
func ParseTokenFile(data string) ([][]int32, error) {
	var docs [][]int32
	var cur []int32
	for line := range strings.SplitSeq(data, "\n") {
		if strings.TrimSpace(line) == docSeparator {
			if len(cur) != 0 {
				docs = append(docs, cur)
			}
			cur = nil
			continue
		}
		for _, f := range strings.FieldsFunc(line, func(r rune) bool { return r == ',' || r == ' ' || r == '\t' || r == '[' || r == ']' || r == '\r' }) {
			v, err := strconv.ParseInt(f, 10, 32)
			if err != nil {
				return nil, fmt.Errorf("token %q: %w", f, err)
			}
			cur = append(cur, int32(v))
		}
	}
	if len(cur) != 0 {
		docs = append(docs, cur)
	}
	return docs, nil
}

// docSeparator on a line of its own splits a text or token file into
// documents.
const docSeparator = "%%%"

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
		if strings.TrimSpace(line) == docSeparator {
			flush()
			continue
		}
		cur = append(cur, line)
	}
	flush()
	return docs
}
