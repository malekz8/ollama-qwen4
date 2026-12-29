// Package qwen4_exp implements the Qwen 4 MLX model family.
package qwen4_exp

import (
	"fmt"
	"log/slog"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/nn"
	"github.com/ollama/ollama/mlxrunner/tokenizer"
	"os"
	"slices"
	"strings"
	"sync/atomic"
	"time"
)

func init() {
	model.Register("Qwen4ExpForConditionalGeneration", NewModel)
	// Unsloth's mlx-lm export: same network, mlx-lm tensor names (see
	// unsloth_names.go).
	model.Register("Qwen4MoeForConditionalGeneration", NewModel)
}

var (
	_ model.Model               = (*Model)(nil)
	_ model.SkippedTensorsModel = (*Model)(nil)
	_ model.SelfDraft           = (*Model)(nil)
	_ model.DraftModel          = (*mtpDraft)(nil)
	_ model.MediaModel          = (*Model)(nil)
)

// Model carries the validated architecture and tokenizer.
type Model struct {
	EmbedTokens nn.EmbeddingLayer
	// ssdEmbed reads embedding rows from the blob (embed_store.go).
	ssdEmbed    *ssdEmbedding
	Layers      []*Layer
	OutputMixer *hyperConnection
	LMHead      nn.LinearLayer
	// DraftVocab restricts the MTP drafter's head (draft_vocab.go).
	DraftVocab *draftVocabHead
	MTP        *MTPHead
	Vision     *VisionAdapter

	*Config
	tok         *tokenizer.Tokenizer
	quantBits   int
	quantGroup  int
	quantMode   string
	tensorQuant map[string]*model.TensorQuantInfo
	configData  []byte
	hostPLE     map[string]*hostPLETable
	numCaches   int

	// experts is the SSD expert cache of the main layers' routed banks, nil
	// when every expert is resident (OLLAMA_QWEN4_EXPERT_MODE=resident).
	experts *expertCache
	// skippedMTP lists manifest mtp.* tensor names skipped when
	// OLLAMA_QWEN4_MTP_FILE replaces the checkpoint's MTP head.
	skippedMTP []string

	// adapters are the runtime LoRA adapters (lora.go), empty without any.
	adapters  []loadedAdapter
	loraFiles []*os.File

	// kvTiers enables age-tiered quantized KV on the 10 full-attention layers
	// (and the MTP draft layer) when OLLAMA_QWEN4_KV=tiered.
	kvTiers       *cache.TierConfig
	kvHardReject  float64
	kvBudgetBytes int64
	kvPin         KVPin
	markers       chatMarkers
	pinWarned     bool

	// auxHiddenLayers taps layer outputs for an external DFlash/DFlash2 drafter.
	auxHiddenLayers []int

	// treePending holds uncommitted per-layer node tensors from a read-only
	// tree verification forward until CommitTreePath or DiscardTreeVerify runs.
	treePending *treePendingCommit
}

// NewModel validates the publisher config before constructing runtime state.
func NewModel(root *model.Root) (model.Model, error) {
	configData, err := root.Manifest.ReadConfig("config.json")
	if err != nil {
		return nil, fmt.Errorf("load config: %w", err)
	}
	cfg, err := parseConfig(configData)
	if err != nil {
		return nil, err
	}

	tokenizerData, err := root.Manifest.ReadConfig("tokenizer.json")
	if err != nil {
		return nil, fmt.Errorf("load tokenizer: %w", err)
	}
	tokenizerConfig := &tokenizer.TokenizerConfig{ConfigJSON: configData}
	if data, err := root.Manifest.ReadConfig("generation_config.json"); err == nil {
		tokenizerConfig.GenerationConfigJSON = data
	}
	if data, err := root.Manifest.ReadConfig("tokenizer_config.json"); err == nil {
		tokenizerConfig.TokenizerConfigJSON = data
	}
	tok, err := tokenizer.LoadFromBytesWithConfig(tokenizerData, tokenizerConfig)
	if err != nil {
		return nil, fmt.Errorf("parse tokenizer: %w", err)
	}
	group, bits, mode := model.QuantizationParams(root.QuantType())
	if root.GroupSize() > 0 {
		group = root.GroupSize()
	}
	hostPLE, err := openHostPLETables(root, &cfg)
	if err != nil {
		return nil, fmt.Errorf("open host-backed PLE: %w", err)
	}
	kvTiers, err := loadKVTiers()
	if err != nil {
		return nil, err
	}
	if kvTiers != nil {
		if err := kvTiers.Validate(int(cfg.HeadDim)); err != nil {
			return nil, err
		}
	}
	kvHardReject, err := kvHardRejectFromEnv()
	if err != nil {
		return nil, err
	}
	kvBudgetBytes, err := kvBudgetBytesFromEnv()
	if err != nil {
		return nil, err
	}
	kvPin, err := KVPinFromEnv()
	if err != nil {
		return nil, err
	}
	markers := chatMarkersFrom(tok)
	if kvTiers != nil {
		slog.Info("qwen4 tiered KV", "recent", kvTiers.Recent, "q8", kvTiers.Q8, "q4", kvTiers.Q4,
			"floor", kvTiers.FloorBits, "block", kvTiers.Block, "group", kvTiers.GroupSize,
			"hard_reject", kvHardReject, "budget_mb", kvBudgetBytes>>20, "pin", kvPin.String())
	}
	m := &Model{
		Config:        &cfg,
		Layers:        make([]*Layer, cfg.NumHiddenLayers),
		tok:           tok,
		quantBits:     bits,
		quantGroup:    group,
		quantMode:     mode,
		tensorQuant:   normalizeMLXTensorQuant(root.AllTensorQuant()),
		configData:    configData,
		hostPLE:       hostPLE,
		kvTiers:       kvTiers,
		kvHardReject:  kvHardReject,
		kvBudgetBytes: kvBudgetBytes,
		kvPin:         kvPin,
		markers:       markers,
	}
	if mtpFilePathFromEnv() != "" || dflashDirFromEnv() != "" {
		for _, layer := range root.Manifest.TensorLayers() {
			if strings.HasPrefix(layer.Name, "mtp.") {
				m.skippedMTP = append(m.skippedMTP, layer.Name, layer.Name+".scale", layer.Name+".bias", layer.Name+".global_scale")
			}
		}
	}
	if err := m.openModelExperts(root); err != nil {
		closeHostPLETables(hostPLE)
		return nil, fmt.Errorf("open Qwen expert cache: %w", err)
	}
	return m, nil
}

func (m *Model) LoadWeights(tensors map[string]*mlx.Array) error {
	normalizeMLXTensors(tensors)
	linears := model.NewLinearFactory(tensors, m.quantGroup, m.quantBits, m.quantMode, m.tensorQuant)
	var err error
	if m.ssdEmbed != nil {
		m.EmbedTokens = m.ssdEmbed
	} else {
		m.EmbedTokens = model.MakeEmbeddingLayer(tensors, "model.language_model.embed_tokens", m.quantGroup, m.quantBits, m.quantMode, m.tensorQuant)
	}
	if m.EmbedTokens == nil {
		return fmt.Errorf("missing embedding weight")
	}
	if m.LMHead, err = requiredLinear(linears, "lm_head"); err != nil {
		return err
	}
	if m.OutputMixer, err = loadHyperConnection(linears, tensors, "model.language_model.hyper_connection_mixer", false, m.Config); err != nil {
		return err
	}

	m.numCaches = len(m.Layers)
	for i := range m.Layers {
		prefix := fmt.Sprintf("model.language_model.layers.%d", i)
		if m.Layers[i], err = m.loadLayer(linears, tensors, prefix, m.LayerTypes[i], i); err != nil {
			return fmt.Errorf("load layer %d: %w", i, err)
		}
		layer := m.Layers[i]
		if layer.Attention != nil {
			layer.indexerCache = m.numCaches
			m.numCaches++
		}
		if layer.PLE != nil {
			layer.pleCache = m.numCaches
			m.numCaches++
		}
	}
	if m.experts != nil {
		if err := m.experts.attach(m); err != nil {
			return fmt.Errorf("attach expert cache: %w", err)
		}
	}
	if err := m.loadLoRAFromEnv(); err != nil {
		return err
	}
	if dflashDirFromEnv() == "" {
		if m.MTP, err = m.loadMTP(linears, tensors); err != nil {
			return fmt.Errorf("load MTP: %w", err)
		}
		if err := m.enableMTPExperts(); err != nil {
			return fmt.Errorf("MTP experts: %w", err)
		}
	}
	if err := m.enableDraftVocab(); err != nil {
		return fmt.Errorf("draft vocabulary: %w", err)
	}
	m.Vision, err = newVisionAdapter(m.configData, tensors, visionAdapterConfig{
		HiddenSize:  m.HiddenSize,
		QuantGroup:  m.quantGroup,
		QuantBits:   m.quantBits,
		QuantMode:   m.quantMode,
		TensorQuant: m.tensorQuant,
	})
	if err != nil {
		return fmt.Errorf("load vision tower: %w", err)
	}

	return nil
}

func (m *Model) NewCaches() []cache.Cache {
	caches := make([]cache.Cache, m.numCaches)
	pins := m.newPins() // one per sequence, shared by its tiered caches
	var hard *cache.HardBlocks
	if m.kvTiers != nil && m.kvHardReject > 0 {
		hard = cache.NewHardBlocks(m.kvTiers.Block, m.kvHardReject)
	}
	convTail := m.LinearConvKernelDim - 1
	convDim := 2*m.LinearNumKeyHeads*m.LinearKeyHeadDim + m.LinearNumValueHeads*m.LinearValueHeadDim
	var fullAttnCount int64
	if m.kvBudgetBytes > 0 {
		for _, layer := range m.Layers {
			if layer.Linear == nil {
				fullAttnCount++
			}
		}
	}
	var perLayerBudget int64
	if m.kvBudgetBytes > 0 && fullAttnCount > 0 {
		perLayerBudget = max(1, m.kvBudgetBytes/fullAttnCount)
	}
	for i, layer := range m.Layers {
		if layer.Linear != nil {
			caches[i] = cache.NewRecurrentCache(convTail, convDim, m.LinearNumValueHeads, m.LinearValueHeadDim, m.LinearKeyHeadDim)
		} else {
			if m.kvTiers != nil {
				t := cache.NewTieredKVCache(*m.kvTiers)
				t.SetPins(pins)
				t.SetHardBlocks(hard)
				if perLayerBudget > 0 {
					t.SetBudgetBytes(perLayerBudget)
				}
				caches[i] = t
			} else {
				caches[i] = cache.NewKVCache()
			}
			// QSA retains raw index keys and exact 3-axis positions separately
			// from the attention's rotated keys and values. Positions are exact
			// int32 triples, so the indexer side cache stays plain KVCache.
			caches[layer.indexerCache] = cache.NewKVCache()
		}
		if layer.PLE != nil {
			caches[layer.pleCache] = layer.PLE.NewCache(m.Config)
		}
	}
	return caches
}

func (m *Model) Forward(b *batch.Batch, caches []cache.Layer) (*mlx.Array, *mlx.Array) {
	// The runner may append draft caches; only the target's slots belong here.
	if len(caches) != 0 && len(caches) < m.numCaches {
		panic(fmt.Sprintf("Qwen cache count = %d, need at least %d", len(caches), m.numCaches))
	}
	defer func(start time.Time) { forwardWall.Add(int64(time.Since(start))) }(time.Now())
	L := int32(b.InputIDs.Dim(1))
	var mrope []int32
	if m.Vision != nil {
		mrope = m.Vision.RopePositions(b, L)
	}
	ropePositions := canonicalRopePositionRows(b, L, mrope)
	embedding := m.EmbedTokens.Forward(b.InputIDs)
	if len(b.Media) > 0 {
		embedding = m.Vision.ScatterMedia(embedding, b, 0)
	}
	var ropeCos, ropeSin *mlx.Array
	if m.Config.RopeDim > 0 {
		ropeCos, ropeSin = qsaRopeCosSin(m.Config, ropePositions)
		ropeCos = ropeCos.AsType(embedding.DType())
		ropeSin = ropeSin.AsType(embedding.DType())
	}
	hidden := expandStreams(embedding, m.Config)
	splitMark(&splitTimes.Embed, hidden)
	tieredBefore := firstTieredOffset(caches)
	sched := nn.BatchTree(b)
	if sched != nil {
		m.DiscardTreeVerify()
		if len(caches) > 0 {
			m.treePending = newTreePendingCommit(len(m.Layers))
		}
	} else {
		m.observePins(b, caches)
	}
	tokens := b.InputIDs.Dim(0) * b.InputIDs.Dim(1)
	if m.experts != nil {
		m.experts.beginForward(b.InputIDs.Dim(0), b.InputIDs.Dim(1))
	}

	var features []*mlx.Array
	if len(m.auxHiddenLayers) > 0 {
		features = make([]*mlx.Array, 0, len(m.auxHiddenLayers))
	}
	for i, layer := range m.Layers {
		if layer.PLE != nil {
			var tokens engramState
			if len(caches) > 0 {
				tokens = caches[layer.pleCache].(engramState)
			} else {
				temporary := layer.PLE.NewCache(m.Config)
				defer temporary.Free()
				tokens = temporary
			}
			hidden = mlx.Add(hidden, layer.PLE.forwardTree(hidden, b, tokens, sched, m.treePending, i, m.Config))
			splitMark(&splitTimes.PLE, hidden)
		}
		var c, side cache.Layer
		if len(caches) > 0 {
			c = caches[i]
			if layer.Attention != nil {
				side = caches[layer.indexerCache]
			}
		}
		hidden = m.layerScope(func() *mlx.Array {
			return layer.forwardTree(hidden, b, c, side, ropePositions, ropeCos, ropeSin, sched, m.treePending, i, m.Config)
		})
		if len(m.auxHiddenLayers) > 0 && slices.Contains(m.auxHiddenLayers, i) {
			features = append(features, meanStreams(hidden, m.Config))
		}
		if eagerCache && len(caches) > 0 {
			// The routing syncs evaluate only what the routers need; the
			// layer's cache writes (recurrent state copies, verify snapshots,
			// KV and Engram history) would otherwise all run after the last
			// layer. Queue them now, so the GPU runs them while later layers
			// wait on the SSD. Same graph, same results.
			var state []*mlx.Array
			for _, l := range []cache.Layer{c, side} {
				if l != nil {
					state = append(state, l.State()...)
				}
			}
			if layer.PLE != nil {
				state = append(state, caches[layer.pleCache].State()...)
			}
			state = slices.DeleteFunc(state, func(a *mlx.Array) bool { return a == nil })
			if len(state) > 0 {
				mlx.AsyncEval(state...)
			}
		}
	}
	if m.experts != nil {
		hidden = m.experts.endForward(hidden, tokens)
	}
	m.logKVTiers(caches, tieredBefore)
	multiHidden := hidden
	hidden = m.OutputMixer.Reduce(multiHidden, m.Config)
	splitMark(&splitTimes.Tail, hidden)
	splitForwardDone()
	if len(features) > 0 {
		return hidden, mlx.Concatenate(features, -1)
	}
	return hidden, multiHidden
}

// OLLAMA_QWEN4_EAGER_CACHE=off leaves every layer's cache writes to the
// forward's final evaluation (see Forward). On by default.
const envEagerCache = "OLLAMA_QWEN4_EAGER_CACHE"

var eagerCache = parseEagerCache(os.Getenv(envEagerCache))

// parseEagerCache reads OLLAMA_QWEN4_EAGER_CACHE: only "off" turns it off.
func parseEagerCache(v string) bool { return !strings.EqualFold(strings.TrimSpace(v), "off") }

// forwardWall sums Forward's wall time (the graph building plus every sync
// inside it, not the GPU work after its last sync); logged per request.
var forwardWall atomic.Int64

func (m *Model) Unembed(hidden *mlx.Array) *mlx.Array {
	logits := m.LMHead.Forward(hidden)
	splitMark(&splitTimes.Head, logits)
	return logits
}

func (m *Model) Tokenizer() *tokenizer.Tokenizer { return m.tok }

func (m *Model) MaxContextLength() int {
	return int(m.MaxPositionEmbeddings)
}

func (m *Model) PrepareMedia(segments []model.Segment) (*model.PreparedRequest, error) {
	if m.Vision == nil {
		return nil, fmt.Errorf("this model does not support media input")
	}
	return m.Vision.PrepareMedia(segments)
}

func (m *Model) EncodeMedia(item *model.PreparedItem, data *mlx.Array) *mlx.Array {
	return m.Vision.EncodeMedia(item, data)
}

type Layer struct {
	AttentionConnection *hyperConnection
	MLPConnection       *hyperConnection
	Linear              *linearAttention
	Attention           *fullAttention
	MoE                 *sparseMoE
	PLE                 *PLE

	// Main attention/recurrent caches occupy the first len(Layers) slots.
	// These indices identify this layer's additional state in the same slice.
	indexerCache int
	pleCache     int
}

func (m *Model) loadLayer(linears model.LinearFactory, tensors map[string]*mlx.Array, prefix, kind string, layer int) (*Layer, error) {
	l := &Layer{}
	var err error
	if l.AttentionConnection, err = loadHyperConnection(linears, tensors, prefix+".attn_hyper_connection", true, m.Config); err != nil {
		return nil, err
	}
	if l.MLPConnection, err = loadHyperConnection(linears, tensors, prefix+".mlp_hyper_connection", true, m.Config); err != nil {
		return nil, err
	}
	if kind == "linear_attention" {
		if l.Linear, err = loadLinearAttention(linears, tensors, prefix+".linear_attn"); err != nil {
			return nil, err
		}
	} else if l.Attention, err = loadFullAttention(linears, tensors, prefix+".self_attn", m.RMSNormEps); err != nil {
		return nil, err
	}
	if l.MoE, err = m.loadSparseMoE(linears, tensors, prefix+".mlp", m.experts != nil && layer >= 0); err != nil {
		return nil, err
	}

	for _, id := range m.PLELayerIDs {
		// PLE layer IDs are one-based and identify the layer receiving the
		// additive n-gram features before its attention branch.
		if int(id-1) == layer {
			l.PLE, err = m.loadPLE(linears, tensors, prefix+".ple")
			if err != nil {
				return nil, err
			}
		}
	}
	return l, nil
}

func (l *Layer) Forward(x *mlx.Array, b *batch.Batch, c, side cache.Layer, ropePositions, ropeCos, ropeSin *mlx.Array, cfg *Config) *mlx.Array {
	return l.forwardTree(x, b, c, side, ropePositions, ropeCos, ropeSin, nil, nil, -1, cfg)
}

func (l *Layer) forwardTree(x *mlx.Array, b *batch.Batch, c, side cache.Layer, ropePositions, ropeCos, ropeSin *mlx.Array, sched *nn.TreeSchedule, pending *treePendingCommit, layerIdx int, cfg *Config) *mlx.Array {
	branch, state := l.AttentionConnection.Prepare(x, cfg)
	splitMark(&splitTimes.AttnPrep, branch)
	if l.Linear != nil {
		branch = l.Linear.forwardTree(branch, b, c, sched, pending, layerIdx, cfg)
		splitMark(&splitTimes.DeltaNet, branch)
	} else {
		branch = l.Attention.forwardTree(branch, b, c, side, ropePositions, ropeCos, ropeSin, sched, pending, layerIdx, cfg)
		splitMark(&splitTimes.QSA, branch)
	}
	x = l.AttentionConnection.Inject(state, branch, cfg)
	splitMark(&splitTimes.AttnInject, x)

	if s := l.MoE.Slots; s != nil {
		// The router look-ahead estimates the next layer's MoE input from
		// this residual (expert_prefetch.go).
		s.cache.pf.setResidual(x)
	}
	branch, state = l.MLPConnection.Prepare(x, cfg)
	splitMark(&splitTimes.MLPPrep, branch)
	branch = l.MoE.forwardBatch(branch, b, cfg)
	splitMark(&splitTimes.Experts, branch)
	x = l.MLPConnection.Inject(state, branch, cfg)
	splitMark(&splitTimes.MLPInject, x)
	return x
}
