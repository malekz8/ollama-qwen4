package mlxrunner

import (
	"context"
	"errors"
	"log/slog"
	"maps"
	"math"
	"net"
	"net/http"
	"slices"

	"golang.org/x/sync/errgroup"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxthread"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	_ "github.com/ollama/ollama/mlxrunner/model/architectures"
	"github.com/ollama/ollama/mlxrunner/model/dflash"
	"github.com/ollama/ollama/mlxrunner/sample"
	"github.com/ollama/ollama/mlxrunner/tokenizer"
)

// request is a short-lived struct that carries a completion request through
// a channel from the HTTP handler to the runner goroutine. The ctx field
// must travel with the request so that cancellation propagates across the
// channel boundary.
type request struct {
	CompletionRequest
	Responses chan CompletionResponse

	Ctx        context.Context //nolint:containedctx // Queued requests carry caller cancellation to the runner.
	Tokens     []int32
	MediaItems []mediaItem
	Layout     any // opaque PrepareMedia layout state, stamped on every batch
	// KeySalt namespaces the request's prefix-cache keys (an adapter's
	// state never matches plain state); 0 for plain requests.
	KeySalt     uint32
	SamplerOpts sample.Options
	Grammar     *grammarCompilation
}

func (r request) context() context.Context { return r.Ctx }

func (r request) reject(err error) {
	r.Grammar.close()
	if err != nil && !errors.Is(err, context.Canceled) && !errors.Is(err, context.DeadlineExceeded) {
		// An unadmitted request has no queued responses, so the production
		// buffer accepts this error without blocking scheduler teardown.
		select {
		case r.Responses <- CompletionResponse{Error: completionStatusError(err)}:
		default:
		}
	}
	close(r.Responses)
}

func completionStatusError(err error) *api.StatusError {
	var statusErr api.StatusError
	if !errors.As(err, &statusErr) {
		statusErr = api.StatusError{
			StatusCode:   http.StatusInternalServerError,
			ErrorMessage: err.Error(),
		}
	}
	return &statusErr
}

// An evaluation computes embeddings or decision scores from the supplied input without
// entering the token decode loop. Its callback runs on the MLX worker.
type evaluationRequest struct {
	ctx    context.Context //nolint:containedctx // Queued requests carry caller cancellation to the runner.
	tokens []int32
	items  []mediaItem
	open   func(*batchSlot, []*prefixCache) (*evaluationState, error)
	done   chan error
}

func (r *evaluationRequest) reject(err error) { r.done <- err }

func (r *evaluationRequest) context() context.Context { return r.ctx }

type speechRequest struct {
	ctx   context.Context //nolint:containedctx // Queued requests carry caller cancellation to the runner.
	input llm.SpeechRequest
	state model.SpeechState
	queue *audioQueue
	done  chan error
}

func (r *speechRequest) reject(err error) { r.done <- err }

func (r *speechRequest) context() context.Context { return r.ctx }

// All request types share admission and the same slot limit. Once admitted,
// the scheduler advances each type using its own model operations.
type queuedRequest interface {
	context() context.Context
	// reject releases a request that has not acquired a slot.
	reject(error)
}

type Runner struct {
	parallel         int
	parallelContext  int
	fullContextBytes int64 // Estimated per-client storage at the projected context size.
	Model            model.Model
	weights          *mlx.Scope
	Tokenizer        *tokenizer.Tokenizer
	Requests         chan queuedRequest
	Sampler          *sample.Sampler
	cache            *prefixCache
	contextLength    int
	mlxThread        *mlxthread.Thread
	// grammarEngine is the structured-output subsystem; nil when the grammar
	// library or vocabulary failed to load.
	grammarEngine *grammarEngine
	// grammarScratch is built on a side goroutine while tensors and the
	// expert cache load; grammarDone closes when it finishes. Both nil when
	// no background build is running.
	grammarScratch      *grammarEngine
	grammarScratchWidth int
	grammarDone         chan struct{}
	// spec is the speculative-decoding subsystem. Nil when the model ships no
	// draft head.
	spec *speculation

	// Last retention observation for new slots; accessed on the MLX worker.
	snapshotLimitBytes int64
}

func (r *Runner) Load(modelName string) error {
	weights, err := r.loadModel(modelName)
	if err != nil {
		return err
	}
	mlx.Eval(weights...)
	mlx.ClearCache()
	r.weights = mlx.NewScope()
	r.weights.Attach(weights...)
	configureWiredMemory()
	r.configureParallelism()
	return nil
}

func (r *Runner) loadModel(modelName string) (weights []*mlx.Array, err error) {
	weights = mlx.ScopedArrays(func() []*mlx.Array {
		root, e := model.Open(modelName)
		if e != nil {
			err = e
			return nil
		}

		m, e := model.New(root)
		if e != nil {
			err = e
			return nil
		}
		r.launchGrammar(m)

		var skippedTensors []string
		if s, ok := m.(model.SkippedTensorsModel); ok {
			skippedTensors = s.SkippedTensorNames()
		}
		tensors, e := loadTensorsFromManifest(root, skippedTensors)
		if e != nil {
			err = e
			return nil
		}

		// On Metal, materialize the loaded tensors with CPU reads before any
		// weight graph exists, so the weight eval never commits a command buffer
		// that waits on file data. CUDA loads read at dispatch and need no pre-pass.
		if mlx.MetalIsAvailable() {
			mlx.Eval(slices.Collect(maps.Values(tensors))...)
		}

		// Assign weights to model (model-specific logic). Target and draft weights
		// must be loaded before the load scope ends so tensors from a combined
		// manifest are not discarded before the draft model can retain them.
		if err = m.LoadWeights(tensors); err != nil {
			return nil
		}

		var draftModel model.DraftModel
		draft, e := model.NewDraft(root, m)
		if e != nil {
			err = e
			return nil
		}
		if draft != nil {
			if err = draft.LoadWeights(tensors); err != nil {
				return nil
			}
			draftModel = draft
		} else if dfDir := dflash.DirFromEnv(); dfDir != "" {
			if draft, err = dflash.LoadFromDir(dfDir, m); err != nil {
				return nil
			}
			draftModel = draft
		} else if sd, ok := m.(model.SelfDraft); ok {
			// Inline draft head: already loaded with the target; nil if none shipped.
			draftModel = sd.SelfDraft()
		}

		w := mlx.Collect(m)
		if draft != nil {
			draftArrays := mlx.Collect(draft)
			w = append(w, draftArrays...)
			if root.Draft != nil {
				slog.Info("Loaded draft model", "tensor_prefix", root.Draft.TensorPrefix, "config", root.Draft.Config, "arrays", len(draftArrays))
			} else {
				slog.Info("Loaded draft model", "arrays", len(draftArrays))
			}
		}

		r.Model = m
		prefillChunkCap = nil
		if c, ok := m.(interface{ PrefillChunkCap(offset int) int }); ok {
			prefillChunkCap = c.PrefillChunkCap
		}
		mlx.EnableCompile()
		// Speech-only models have no tokenizer; models that also chat need
		// the text pipeline.
		if _, ok := m.(model.SpeechModel); ok && m.Tokenizer() == nil {
			return w
		}
		r.Tokenizer = m.Tokenizer()
		r.contextLength = m.MaxContextLength()
		// Decision and embedding models read hidden states directly. They do
		// not need a text sampler or a synthetic generation forward for grammar.
		if _, ok := m.(model.Scorer); ok {
			return w
		}
		if _, ok := m.(interface{ EmbeddingDim() int }); ok {
			return w
		}
		caches := m.NewCaches()
		draftCaches := newDraftCaches(draftModel)
		r.cache = newPrefixCache(slices.Concat(caches, draftCaches))
		r.Sampler = sample.New(r.contextLength)
		if tb, ok := m.(interface{ ThinkBias() *sample.ThinkBias }); ok {
			r.Sampler.SetThinkBias(tb.ThinkBias())
		}
		if dry, ok := m.(interface{ DRYConfig() *sample.DRYConfig }); ok {
			r.Sampler.SetDRY(dry.DRYConfig())
		}
		r.spec = newSlotSpeculation(r, pipelineSlot, draftModel, caches, draftCaches)
		var capacity int
		if r.parallel <= 0 && mlx.MetalIsAvailable() {
			capacity = parallelContextLength(r.contextLength, r.parallelContext)
		}
		width, fullContextBytes := modelShapes(m, draftModel, capacity)
		r.fullContextBytes = fullContextBytes
		r.grammarEngine = r.finishGrammar(width)

		return w
	})
	return weights, err
}

// launchGrammar starts building the xgrammar compiler on a side goroutine,
// overlapped with the tensor and expert-cache load that follows. The
// candidate width is the tokenizer vocabulary, known as soon as the model
// object exists; finishGrammar adopts the result only if it matches the
// measured logits width. Scorer, embedding and tokenizer-less speech models
// never build one, matching the checks at the end of loadModel.
func (r *Runner) launchGrammar(m model.Model) {
	tok := m.Tokenizer()
	if tok == nil {
		return
	}
	if _, ok := m.(model.Scorer); ok {
		return
	}
	if _, ok := m.(interface{ EmbeddingDim() int }); ok {
		return
	}
	if r.grammarDone != nil { // a previous failed load left one running
		<-r.grammarDone
		r.grammarDone = nil
		if r.grammarScratch != nil {
			r.grammarScratch.close()
			r.grammarScratch = nil
		}
	}
	width := tok.VocabSize()
	if width <= 1 {
		return
	}
	r.grammarScratchWidth = width
	r.grammarDone = make(chan struct{})
	done := r.grammarDone
	go func() {
		r.grammarScratch = buildGrammarEngine(width, tok)
		close(done)
	}()
}

// finishGrammar adopts the background-built compiler when its candidate
// width matches the measured logits width; otherwise (or when nothing was
// launched) it builds synchronously as before.
func (r *Runner) finishGrammar(width int) *grammarEngine {
	if r.grammarDone == nil {
		return newGrammarEngine(width, r.Tokenizer)
	}
	<-r.grammarDone
	r.grammarDone = nil
	scratch := r.grammarScratch
	r.grammarScratch = nil
	if scratch != nil && r.grammarScratchWidth == width {
		scratch.initMask(width)
		return scratch
	}
	if scratch != nil {
		scratch.close()
	}
	return newGrammarEngine(width, r.Tokenizer)
}

func (r *Runner) Close() {
	r.cache.close()
	r.cache = nil
	if r.grammarDone != nil {
		<-r.grammarDone
		r.grammarDone = nil
		if r.grammarScratch != nil {
			r.grammarScratch.close()
			r.grammarScratch = nil
		}
	}
	if r.grammarEngine != nil {
		r.grammarEngine.close()
		r.grammarEngine = nil
	}
	r.weights.Close()
	r.weights = nil
	// Models with resources outside MLX (the Qwen 4 SSD expert cache's
	// blob readers) release them last.
	if c, ok := r.Model.(interface{ Close() }); ok {
		c.Close()
	}
}

// newDraftCaches returns nil when the model ships no draft.
func newDraftCaches(draft model.DraftModel) []cache.Cache {
	if draft == nil {
		return nil
	}
	return draft.NewCaches()
}

// modelShapes inspects the existing one-token load graph without evaluating it.
// Cache dimensions come from the same forward used for inference, including the
// drafter, at the projected context size.
func modelShapes(m model.Model, draft model.DraftModel, tokens int) (width int, fullContextBytes int64) {
	mlx.Scoped(func() {
		caches := m.NewCaches()
		var draftCaches []cache.Cache
		if tokens > 0 {
			draftCaches = newDraftCaches(draft)
		}
		defer func() {
			for _, c := range slices.Concat(caches, draftCaches) {
				if c != nil {
					c.Free()
				}
			}
		}()
		b := &batch.Batch{
			InputIDs:     mlx.FromValues([]int32{0}, 1, 1),
			SeqOffsets:   []int32{0},
			SeqQueryLens: []int32{1},
		}
		hidden, aux := m.Forward(b, cache.Layers(caches))
		logits := m.Unembed(hidden)
		width = logits.Dim(logits.NumDims() - 1)
		if tokens <= 0 {
			return
		}
		if len(draftCaches) > 0 {
			if aux == nil {
				return
			}
			b.Hidden = aux
			draft.Forward(b, cache.Layers(caches), cache.Layers(draftCaches))
		}
		checkpoints := (tokens + prefillSnapshotInterval - 1) / prefillSnapshotInterval
		for _, c := range caches {
			bytes, ok := cache.EstimateMemory(c, tokens, checkpoints)
			if !ok || bytes > math.MaxInt64-fullContextBytes {
				fullContextBytes = 0
				return
			}
			fullContextBytes += bytes
		}
		if fullContextBytes == 0 {
			return
		}
		// Scoring keeps the target's hidden outputs and briefly holds both
		// sides of a growing concatenation. It does not run the drafter.
		hiddenBytes := int64(hidden.NumBytes())
		if hiddenBytes > (math.MaxInt64-fullContextBytes)/int64(tokens)/2 {
			fullContextBytes = 0
			return
		}
		scoreBytes := fullContextBytes + 2*hiddenBytes*int64(tokens)
		for _, c := range draftCaches {
			bytes, ok := cache.EstimateMemory(c, tokens, checkpoints)
			if !ok || bytes > math.MaxInt64-fullContextBytes {
				fullContextBytes = 0
				return
			}
			fullContextBytes += bytes
		}
		fullContextBytes = max(fullContextBytes, scoreBytes)
	})
	return width, fullContextBytes
}

func configureWiredMemory() {
	if !mlx.GPUIsAvailable() {
		return
	}

	active := mlx.ActiveMemory()
	maxRecommended, err := mlx.MaxRecommendedWorkingSetSize()
	if err != nil {
		slog.Warn("Unable to query MLX recommended working set; using pageable memory", "error", err)
		return
	}

	limit := min(active, maxRecommended)
	previous, err := mlx.SetWiredLimit(limit)
	if err != nil {
		slog.Warn("Unable to configure MLX wired memory; using pageable memory",
			"active", mlx.PrettyBytes(active),
			"limit", mlx.PrettyBytes(limit),
			"error", err)
		return
	}

	if active > maxRecommended {
		slog.Warn("MLX model exceeds the recommended working set; performance may be degraded",
			"active", mlx.PrettyBytes(active),
			"recommended", mlx.PrettyBytes(maxRecommended))
	}
	// Limiting residency to the loaded model's active allocations avoids
	// reserving the remaining capacity for growing KV caches.
	slog.Debug("Configured MLX wired memory",
		"active", mlx.PrettyBytes(active),
		"limit", mlx.PrettyBytes(limit),
		"previous", mlx.PrettyBytes(previous))
}

// loadTensorsFromManifest loads tensor blobs into a flat map, excluding
// specified tensors; see model.LoadManifestTensors.
func loadTensorsFromManifest(root *model.Root, skippedTensors []string) (map[string]*mlx.Array, error) {
	return model.LoadManifestTensors(root, skippedTensors)
}

func (r *Runner) Run(host, port string, mux http.Handler) error {
	g, ctx := errgroup.WithContext(context.Background())

	g.Go(func() error { return r.runBatchRequests(ctx) })

	g.Go(func() error {
		slog.Info("Starting HTTP server", "host", host, "port", port)
		return http.ListenAndServe(net.JoinHostPort(host, port), mux)
	})

	return g.Wait()
}
