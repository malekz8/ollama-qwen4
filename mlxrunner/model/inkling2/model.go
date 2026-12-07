package inkling2

import (
	"encoding/json"
	"fmt"
	"log/slog"
	"os"
	"slices"

	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/nn"
	"github.com/ollama/ollama/mlxrunner/tokenizer"
)

func init() {
	model.Register("Inkling2LoopForConditionalGeneration", newModel)
}

type targetModel struct {
	config    textConfig
	plan      []layerVisit
	tok       *tokenizer.Tokenizer
	Vision    *visionEncoder
	draftTaps []int
	// trainedPlan is the checkpoint's own visit plan; plan is shorter when
	// OLLAMA_INKLING_PASSES drops passes. loopOmega is the LoopCD-Hidden
	// strength (loopcd.go), 0 when off.
	trainedPlan []layerVisit
	loopOmega   float32
	skipped     []string
	// experts is the SSD expert cache of an oQ checkpoint, nil when every
	// expert loads into RAM.
	experts *expertCache
	// ssdEmbed reads the token embedding's rows from its blob
	// (embed_store.go); nil when the table is resident.
	ssdEmbed *ssdEmbedding
	// kvTiers, when set, makes the global layers' caches age-tiered
	// (kv_tiers.go); nil keeps bf16 KVCache.
	kvTiers *cache.TierConfig
	// kvPin selects the chat roles whose tokens tiered caches keep bf16
	// (kv_pins.go); markers are the chat template's token ids.
	kvPin     KVPin
	markers   chatMarkers
	pinWarned bool

	Embed      nn.EmbeddingLayer
	EmbedNorm  *mlx.Array
	OutputNorm *mlx.Array
	// FP32 copies of the norm weights (fuse.go), nil before LoadWeights.
	EmbedNormF32  *mlx.Array
	OutputNormF32 *mlx.Array
	OutputQuery   *mlx.Array
	Output        nn.LinearLayer
	CompactOutput *mlx.Array
	fp32Output    bool
	Layers        []decoderLayer
	// adapters are the runtime LoRA adapters (lora.go), empty without any.
	adapters []loadedAdapter
	// kldLayout, set only by the offline KLD tool (+lora=NAME), stamps an
	// adapter on forwards that name none.
	kldLayout any
	// expertLoRA is the expert-covering adapter prepared before the weights
	// load (lora_experts.go), nil without one.
	expertLoRA *expertLoRAPlan
}

type decoderLayer struct {
	Attention          selfAttention
	AttentionNorm      []*mlx.Array
	AttentionQuery     *mlx.Array
	AttentionOutput    shortConv
	FeedForward        routedExperts
	FeedForwardNorm    *mlx.Array
	FeedForwardQuery   *mlx.Array
	FeedForwardOutput  shortConv
	MessageProjections []messageGate
	MessageQueries     *mlx.Array
	// FP32 copies of the norm weights (fuse.go).
	AttentionNormF32   []*mlx.Array
	FeedForwardNormF32 *mlx.Array
}

const numVisitCaches = 5

func newModel(root *model.Root) (model.Model, error) {
	raw, err := root.Manifest.ReadConfig("config.json")
	if err != nil {
		return nil, err
	}
	var cfg struct {
		Text   textConfig    `json:"text_config"`
		Vision *visionConfig `json:"vision_config"`
	}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return nil, fmt.Errorf("parse Inkling2 config: %w", err)
	}
	if err := cfg.Text.validate(); err != nil {
		return nil, err
	}
	loop, err := loopSettingsFromEnv()
	if err != nil {
		return nil, err
	}
	if _, err := fuseFromEnv(); err != nil {
		return nil, err
	}
	trained, err := cfg.Text.executionPlan()
	if err != nil {
		return nil, err
	}
	if cfg.Text, err = cfg.Text.withPasses(loop.passes); err != nil {
		return nil, err
	}
	plan, err := cfg.Text.executionPlan()
	if err != nil {
		return nil, err
	}
	tokData, err := root.Manifest.ReadConfig("tokenizer.json")
	if err != nil {
		return nil, err
	}
	tokConfig, err := root.Manifest.ReadConfig("tokenizer_config.json")
	if err != nil {
		return nil, err
	}
	var generation []byte
	if _, exists := root.Manifest.ConfigLayer("generation_config.json"); exists {
		generation, err = root.Manifest.ReadConfig("generation_config.json")
		if err != nil {
			return nil, err
		}
	}
	tok, err := tokenizer.LoadFromBytesWithConfig(tokData, &tokenizer.TokenizerConfig{
		ConfigJSON: raw, GenerationConfigJSON: generation, TokenizerConfigJSON: tokConfig,
	})
	if err != nil {
		return nil, fmt.Errorf("parse Inkling2 tokenizer: %w", err)
	}

	m := &targetModel{config: cfg.Text, plan: plan, trainedPlan: trained, loopOmega: loop.omega, tok: tok, markers: chatMarkersFrom(tok)}
	if len(plan) != len(trained) || loop.omega != 0 {
		slog.Info("Inkling2 loop decoding", "visits", len(plan), "trained_visits", len(trained), "loopcd_omega", loop.omega)
	}
	tiers, err := loadKVTiers()
	if err != nil {
		return nil, err
	}
	if err := m.SetKVTiers(tiers); err != nil {
		return nil, err
	}
	if m.kvPin, err = KVPinFromEnv(); err != nil {
		return nil, err
	}
	oq, skipped := oqManifestLayout(root.Manifest.TensorLayers())
	m.skipped = skipped
	if oq {
		if err := m.openExpertCache(root.Manifest); err != nil {
			return nil, err
		}
	}
	// The oQ layout is loaded as text only, without the vision encoder.
	if cfg.Vision != nil && !oq {
		if err := cfg.Vision.validate(); err != nil {
			return nil, err
		}
		var processor struct {
			ImageToken string `json:"image_token"`
		}
		if err := root.Manifest.ReadConfigJSON("processor_config.json", &processor); err != nil {
			return nil, fmt.Errorf("load Inkling2 image processor: %w", err)
		}
		id, ok := tok.GetSpecialToken(processor.ImageToken)
		if !ok {
			return nil, fmt.Errorf("Inkling2 image token %q is missing from the tokenizer", processor.ImageToken)
		}
		m.Vision = &visionEncoder{config: *cfg.Vision, imageToken: id}
	}
	if _, exists := root.Manifest.ConfigLayer("hf_quant_config.json"); exists {
		var quant struct {
			Model struct {
				Groups []struct {
					Tensors []string `json:"tensors"`
					Output  string   `json:"fwd_output_dtype"`
				} `json:"parameter_groups"`
			} `json:"model"`
		}
		if err := root.Manifest.ReadConfigJSON("hf_quant_config.json", &quant); err != nil {
			return nil, fmt.Errorf("parse Inkling2 precision config: %w", err)
		}
		for _, group := range quant.Model.Groups {
			if slices.Contains(group.Tensors, "model.llm.unembed.weight") {
				m.fp32Output = group.Output == "float32"
			}
		}
	}
	return m, nil
}

// SkippedTensorNames leaves the unused vision tower of an oQ checkpoint
// unloaded, and its expert banks when the SSD expert cache reads them.
func (m *targetModel) SkippedTensorNames() []string { return m.skipped }

// openExpertCache enables the SSD expert cache for an oQ manifest when a
// budget is configured.
func (m *targetModel) openExpertCache(mf *manifest.Manifest) error {
	params, err := readModelParams(mf)
	if err != nil {
		return err
	}
	cfg, enabled, err := loadExpertCacheConfig(params)
	if err != nil || !enabled {
		return err
	}
	blobs := map[string]string{}
	for _, layer := range mf.TensorLayers() {
		path, err := manifest.BlobsPath(layer.Digest)
		if err != nil {
			return err
		}
		blobs[layer.Name] = path
	}
	if err := m.enableExpertCache(cfg, blobs); err != nil {
		return err
	}
	ssd, err := embedFromSSD()
	if err != nil || !ssd {
		return err
	}
	return m.enableSSDEmbedding(blobs)
}

// enableSSDEmbedding leaves the oQ embedding table in its blob; LoadWeights
// then uses the row reader instead of loading the table.
func (m *targetModel) enableSSDEmbedding(blobs map[string]string) error {
	e, err := openSSDEmbedding(m.config, blobs)
	if err != nil {
		return err
	}
	m.ssdEmbed = e
	m.skipped = append(m.skipped, embedTensorNames()...)
	return nil
}

// enableExpertCache opens the expert banks named in blobs (tensor name to
// safetensors file) for the cache; LoadWeights then fills the slot banks.
func (m *targetModel) enableExpertCache(cfg expertCacheConfig, blobs map[string]string) error {
	store, err := openExpertStore(m.config, blobs, cfg.Readers)
	if err != nil {
		return err
	}
	store.chunkBytes = int64(cfg.ReadChunkKB) << 10
	m.experts = newExpertCache(cfg, store, m.config)
	m.skipped = append(m.skipped, store.names...)
	return nil
}

// ExpertCacheStats reports the SSD expert cache counters, if the cache is on.
func (m *targetModel) ExpertCacheStats() (ExpertCacheStats, bool) {
	if m.experts == nil {
		return ExpertCacheStats{}, false
	}
	return m.experts.Stats(), true
}

func (m *targetModel) MaxContextLength() int           { return m.config.Context }
func (m *targetModel) Tokenizer() *tokenizer.Tokenizer { return m.tok }

// Routed low-precision experts can make different choices when the same rows
// are processed in a different size of token batch.
func (*targetModel) AlignPrefillToSnapshots() {}

func (m *targetModel) NewCaches() []cache.Cache {
	states := make([]cache.Cache, 0, numVisitCaches*len(m.plan))
	pins := m.newPins() // one per sequence, shared by its tiered caches
	for _, visit := range m.plan {
		a := m.Layers[visit.layer].Attention
		if a.window > 0 {
			states = append(states, cache.NewOrderedWindowKVCache(a.window))
		} else if m.kvTiers != nil {
			t := cache.NewTieredKVCache(*m.kvTiers)
			t.SetPins(pins)
			states = append(states, t)
		} else {
			states = append(states, cache.NewKVCache())
		}
		for _, width := range []int{a.kvHeads * a.headDim, a.kvHeads * a.headDim, m.config.HiddenSize, m.config.HiddenSize} {
			states = append(states, cache.NewRecurrentCache(int32(m.config.ConvTaps-1), int32(width), 1, 1, 1))
		}
	}
	return states
}

func (m *targetModel) embedTokens(ids *mlx.Array) *mlx.Array {
	return modelRMS(m.Embed.Forward(ids), f32Weight(m.EmbedNorm, m.EmbedNormF32), m.config.NormEps)
}

func (m *targetModel) Forward(b *batch.Batch, caches []cache.Layer) (hidden, auxHidden *mlx.Array) {
	if m.kldLayout != nil && len(b.Layout) == 0 {
		b.Layout = []any{m.kldLayout} // offline evaluation (cmd/inkling-kld +lora=NAME): every row runs the adapter
	}
	if m.experts != nil {
		m.experts.beginForward(b.InputIDs.Dim(1))
		m.experts.verify.beginForward(m.experts.cfg.DraftRows, b.InputIDs.Dim(0), b.InputIDs.Dim(1))
		if t := m.experts.trace; t != nil {
			t.beginForward(b.SeqOffsets, b.InputIDs.Dim(0), b.InputIDs.Dim(1))
		}
	}
	tieredBefore := firstTieredOffset(caches)
	m.observePins(b, caches)
	embeddings := m.embedTokens(b.InputIDs)
	state := residualStream{partial: m.imageEmbeddings(b, embeddings)}
	var prelude, firstPass residualStream
	var previous []*mlx.Array
	features := make([]*mlx.Array, 0, len(m.draftTaps))
	for i, visit := range m.plan {
		if loop := m.config.Loop; loop != nil && visit.layer == loop.Start {
			if visit.pass == 0 {
				prelude = state
			} else {
				if visit.pass == 1 {
					firstPass = state
				}
				blocks := state.blocks[len(prelude.blocks)+1:]
				previous = append(slices.Clone(blocks), state.partial)
				state = prelude
			}
		}
		// LoopCD-Hidden: the coda reads the last pass pushed away from the
		// first. Blocks up to the prelude's partial are shared by every pass.
		if loop := m.config.Loop; loop != nil && m.loopOmega != 0 && visit.layer == loop.End && visit.pass == 0 && firstPass.partial != nil {
			state = contrastPasses(state, firstPass, len(prelude.blocks)+1, m.loopOmega)
		}
		if len(features) < len(m.draftTaps) && i == m.draftTaps[len(features)] {
			features = append(features, state.partial)
		}
		var layerCaches [numVisitCaches]cache.Layer
		if caches != nil {
			copy(layerCaches[:], caches[i*numVisitCaches:(i+1)*numVisitCaches])
		}
		var messages *mlx.Array
		layer := m.Layers[visit.layer]
		if m.experts != nil {
			m.experts.visit = i
		}
		// Each visit builds in its own function scope. The expert cache evaluates
		// inside every visit (it reads the routing back), and without a scope
		// every visit's evaluated intermediates stay held until the forward
		// ends: ~1.16 GB per visit for a 1,024-token prefill. Only the residual
		// stream leaves the scope; caches hold their own arrays.
		out := mlx.ScopedArrays(func() []*mlx.Array {
			if visit.pass > 0 {
				messages = mixResiduals(previous, layer.MessageQueries, true)
			}
			next := layer.forward(state, messages, b, layerCaches, visit.layer%m.config.ResidualBlockSize == 0, visit.pass, m.config)
			return append(slices.Clone(next.blocks), next.partial)
		})
		state = residualStream{blocks: out[:len(out)-1], partial: out[len(out)-1]}
		if memLog && b.InputIDs.Dim(1) > 1 {
			mlx.Eval(append(slices.Clone(state.blocks), state.partial)...)
			copies := 0
			if m.experts != nil {
				copies = m.experts.bankCopies
			}
			slog.Info("Inkling2 prefill memory", "visit", i, "layer", visit.layer, "pass", visit.pass, "tokens", b.InputIDs.Dim(1),
				"active_gb", float64(mlx.ActiveMemory())/1e9, "peak_gb", float64(mlx.PeakMemory())/1e9,
				"cache_gb", float64(mlx.CacheMemory())/1e9, "bank_copies", copies)
		}
	}
	hidden = modelRMS(state.mix(m.OutputQuery, m.config.NormalizeResidualValues), f32Weight(m.OutputNorm, m.OutputNormF32), m.config.NormEps)
	if splitProfiling {
		splitMark(&splitTimes.Tail, hidden)
		splitTimes.Forwards++
	}
	if tieredBefore >= 0 {
		m.logKVTiers(caches, tieredBefore)
	}
	if m.experts != nil {
		hidden = m.experts.endForward(hidden, b.InputIDs.Dim(0)*b.InputIDs.Dim(1))
	}
	if len(features) != 0 {
		features = append(features, hidden)
		return hidden, mlx.Concatenate(features, -1)
	}
	return hidden, hidden
}

func (m *targetModel) shortVocabularyProjection(hidden *mlx.Array) *mlx.Array {
	if m.CompactOutput == nil || hidden.NumDims() != 3 {
		return nil
	}
	b, t, width := hidden.Dim(0), hidden.Dim(1), hidden.Dim(2)
	if b < 1 || b > 2 || t < 1 || t > shortTargetRows {
		return nil
	}
	scores := mlx.MatmulBF16Weight(hidden.Reshape(b*t, width), m.CompactOutput)
	if scores == nil {
		return nil
	}
	vocab := m.config.UnpaddedVocab
	return scores.Slice(mlx.Slice(), mlx.Slice(0, vocab)).Reshape(b, t, vocab)
}

func (m *targetModel) Unembed(hidden *mlx.Array) *mlx.Array {
	if logits := m.shortVocabularyProjection(hidden); logits != nil {
		return headSoftcap(logits, m.config.LogitCap)
	}
	if m.fp32Output {
		hidden = hidden.AsType(mlx.DTypeFloat32)
	}
	return headSoftcap(projectTarget(m.Output, hidden).AsType(mlx.DTypeFloat32), m.config.LogitCap)
}

func modelRMS(x, weight *mlx.Array, epsilon float32) *mlx.Array {
	return mlx.RMSNormFn(x.AsType(mlx.DTypeFloat32), weight.AsType(mlx.DTypeFloat32), epsilon).AsType(mlx.DTypeBFloat16)
}

func (l decoderLayer) forward(state residualStream, messages *mlx.Array, b *batch.Batch, caches [numVisitCaches]cache.Layer, boundary bool, pass int, cfg textConfig) residualStream {
	inputs := [3]*mlx.Array{state.partial, state.partial, state.partial}
	if len(state.blocks) != 0 && l.AttentionQuery != nil {
		mixed := state.mix(l.AttentionQuery, cfg.NormalizeResidualValues)
		if l.AttentionQuery.NumDims() == 1 {
			inputs = [3]*mlx.Array{mixed, mixed, mixed}
		} else {
			for index := range inputs {
				inputs[index] = selectMessage(mixed, index)
			}
		}
	}
	var normIn, normWeight *mlx.Array
	for index, input := range inputs {
		if messages != nil {
			input = l.MessageProjections[index].apply(input, selectMessage(messages, index))
		}
		weight := l.attentionNorm(index)
		if fuseKernels && index > 0 && input == normIn && weight == normWeight {
			// A local layer's q, k and v inputs are one array with one norm.
			inputs[index] = inputs[index-1]
			continue
		}
		normIn, normWeight = input, weight
		inputs[index] = modelRMS(input, weight, cfg.NormEps)
	}
	splitMark(&splitTimes.Pre, inputs[:]...)
	attention := l.Attention.forward(inputs[0], inputs[1], inputs[2], b, caches[0], caches[1], caches[2])
	var subtotal residualStream
	if add := fusedConvAdd(mlx.DTypeFloat32); add != nil && !boundary && l.AttentionOutput.Dynamic == nil {
		// afterAttention's FP32 add, inside the output convolution's kernel.
		subtotal = state
		subtotal.partial = l.AttentionOutput.forwardAdd(add, attention, state.partial, b, caches[3])
		splitMark(&splitTimes.Attention, subtotal.partial)
	} else {
		attention = l.AttentionOutput.forward(attention, nil, b, caches[3])
		splitMark(&splitTimes.Attention, attention)
		subtotal = state.afterAttention(attention, boundary)
	}
	ffnInput := subtotal.mix(l.FeedForwardQuery, cfg.NormalizeResidualValues)
	if messages != nil {
		ffnInput = l.MessageProjections[3].apply(ffnInput, selectMessage(messages, 3))
	}
	splitMark(&splitTimes.FFNInput, ffnInput, subtotal.partial)
	if s := l.FeedForward.Slots; s != nil {
		// The prefetch router look-ahead scores this input with the next
		// visits' norms and routers.
		s.cache.pf.ffnInput = ffnInput
	}
	ffn := l.FeedForward.forward(modelRMS(ffnInput, l.feedForwardNorm(), cfg.NormEps), pass, b)
	if add := fusedConvAdd(state.partial.DType()); add != nil && l.FeedForwardOutput.Dynamic == nil {
		subtotal.partial = l.FeedForwardOutput.forwardAdd(add, ffn, subtotal.partial, b, caches[4])
	} else {
		ffn = l.FeedForwardOutput.forward(ffn, nil, b, caches[4])
		subtotal.partial = mlx.Add(subtotal.partial.AsType(mlx.DTypeFloat32), ffn.AsType(mlx.DTypeFloat32)).AsType(state.partial.DType())
	}
	if splitProfiling {
		splitMark(&splitTimes.MoE, subtotal.partial)
		splitTimes.Visits++
	}
	return subtotal
}

func selectMessage(inputs *mlx.Array, index int) *mlx.Array {
	return inputs.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(index, index+1), mlx.Slice()).Squeeze(2)
}

// memLog (OLLAMA_INKLING_MEMLOG=1) evaluates each visit of a multi-token
// forward and logs MLX memory, to find prefill memory growth.
var memLog = os.Getenv(envMemLog) == "1"
