package qwen4_exp

import (
	"log/slog"

	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/model"
)

// openModelExperts enables the SSD expert cache for the main layers' routed
// banks unless OLLAMA_QWEN4_EXPERT_MODE=resident. The MTP head's experts are
// not cached: they load with the other weights.
func (m *Model) openModelExperts(root *model.Root) error {
	cfg, enabled, err := loadExpertCacheConfigForLoad()
	if err != nil || !enabled {
		return err
	}
	blobs := map[string]string{}
	for _, layer := range root.Manifest.TensorLayers() {
		path, err := manifest.BlobsPath(layer.Digest)
		if err != nil {
			return err
		}
		blobs[layer.Name] = path
	}
	if err := m.enableExpertCache(cfg, m.expertStoreShape(), blobs); err != nil {
		return err
	}
	return m.enableSSDEmbedding(blobs)
}

func (m *Model) expertStoreShape() expertStoreShape {
	return expertStoreShape{
		layers: int(m.NumHiddenLayers), experts: int(m.NumExperts), hidden: int(m.HiddenSize),
		intermediate: int(m.MoeIntermediateSize), group: m.quantGroup, bits: m.quantBits, mode: m.quantMode,
	}
}

// enableExpertCache opens the expert banks named in blobs (blob tensor name
// to file); LoadWeights then skips them and attaches the slot banks.
func (m *Model) enableExpertCache(cfg expertCacheConfig, shape expertStoreShape, blobs map[string]string) error {
	store, err := openExpertStore(shape, blobs, m.tensorQuant, cfg.Readers)
	if err != nil {
		return err
	}
	store.chunkBytes = int64(cfg.ReadChunkKB) << 10
	m.experts = newExpertCache(cfg, store, shape.experts, int(m.NumExpertsPerTok))
	return nil
}

// layerScope runs one layer's forward in its own function scope when the
// expert cache is on: the cache evaluates inside every MoE visit (it reads
// the routing back), and without a scope every visit's evaluated
// intermediates would stay held until the forward ends. Only the returned
// residual leaves the scope; caches hold their own arrays.
func (m *Model) layerScope(fn func() *mlx.Array) *mlx.Array {
	if m.experts == nil {
		return fn()
	}
	return mlx.ScopedArrays(func() []*mlx.Array { return []*mlx.Array{fn()} })[0]
}

// ExpertCacheStats reports the SSD expert cache counters, if the cache is on.
func (m *Model) ExpertCacheStats() (ExpertCacheStats, bool) {
	if m.experts == nil {
		return ExpertCacheStats{}, false
	}
	return m.experts.Stats(), true
}

// LogRequestStats logs the expert cache counters of the request that just
// finished (the runner's scheduler calls it).
func (m *Model) LogRequestStats() {
	if m.experts != nil {
		m.experts.logRequest()
	}
	m.writeMTPRouteStats()
}

// Close waits for the expert cache's reads and closes its blob files and
// host-mapped PLE tables (the runner calls it on shutdown, after the weights
// are freed).
func (m *Model) Close() {
	m.DiscardTreeVerify()
	if m.experts != nil {
		slog.Info("Qwen expert cache totals", "stats", m.experts.Stats())
		m.experts.Close()
	}
	if m.ssdEmbed != nil {
		m.ssdEmbed.Close()
	}
	if len(m.hostPLE) > 0 {
		closeHostPLETables(m.hostPLE)
		m.hostPLE = nil
	}
	for _, f := range m.loraFiles {
		_ = f.Close()
	}
	m.loraFiles = nil
}
