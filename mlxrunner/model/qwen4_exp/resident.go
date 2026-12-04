package qwen4_exp

import (
	"regexp"
	"slices"
	"strings"

	"github.com/ollama/ollama/manifest"
)

// qwen4Architectures are the config architectures NewModel is registered for.
var qwen4Architectures = []string{"Qwen4ExpForConditionalGeneration", "Qwen4MoeForConditionalGeneration"}

// mainExpertBank matches the main layers' routed expert banks as blob
// tensor names (mlx-lm "switch_mlp" or publisher "experts"); the MTP head's
// "mtp.layers.0.mlp.experts" banks stay resident and do not match.
var mainExpertBank = regexp.MustCompile(`^model\.(language_model\.)?layers\.\d+\.mlp\.(switch_mlp|experts)\.`)

// ResidentBytes is what a Qwen 4 manifest occupies in memory when the SSD
// expert cache is on: every tensor except the main layers' routed expert
// banks (read from the blobs into a fixed slot budget) and the Engram
// n-gram tables (read from host-mapped blobs, not wired) and, with
// OLLAMA_QWEN4_EMBED=ssd, the token embedding (rows read on demand), plus the slot
// budget and the MLX buffer-cache cap. ok is false when the manifest is not
// a Qwen 4 checkpoint or the cache is off; the caller then keeps its own
// estimate (all tensors).
func ResidentBytes(m *manifest.Manifest) (int64, bool) {
	var config struct {
		Architectures []string `json:"architectures"`
	}
	if err := m.ReadConfigJSON("config.json", &config); err != nil {
		return 0, false
	}
	if !slices.ContainsFunc(config.Architectures, func(a string) bool { return slices.Contains(qwen4Architectures, a) }) {
		return 0, false
	}
	cfg, enabled, err := loadExpertCacheConfig()
	if err != nil || !enabled {
		return 0, false
	}
	embedSSD, _ := embedFromSSD()
	var resident int64
	for _, layer := range m.TensorLayers() {
		if mainExpertBank.MatchString(layer.Name) || strings.Contains(layer.Name, ".ple_embedding.ngram_embedding.") {
			continue
		}
		if embedSSD && slices.Contains(embedBlobNames, layer.Name) {
			continue
		}
		resident += layer.Size
	}
	return resident + cfg.BudgetBytes + int64(cfg.MLXCacheMB)<<20, true
}
