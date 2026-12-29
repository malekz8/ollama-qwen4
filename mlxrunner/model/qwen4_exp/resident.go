package qwen4_exp

import (
	"log/slog"
	"os"
	"path/filepath"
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
// budget and the MLX buffer-cache cap. When OLLAMA_QWEN4_MTP_FILE replaces the
// checkpoint's MTP head, that file's size replaces the manifest's mtp.* bytes.
//
// ResidentBytes parses only the settings that affect resident memory (mode,
// MLX cache cap, expert budget, embedding mode, MTP file) and does not read
// OLLAMA_QWEN4_SLOT_PLAN from disk, so an unreadable slot plan file can never
// cause a false 32.6 GiB fallback.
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
	budgetBytes, mlxCacheMB, enabled, err := loadResidentCacheSizing(os.Getenv)
	if err != nil {
		slog.Warn("qwen4 ResidentBytes: invalid expert cache config; falling back to full manifest size", "error", err)
		return 0, false
	}
	if !enabled {
		return 0, false
	}
	embedSSD, err := embedFromSSD()
	if err != nil {
		slog.Warn("qwen4 ResidentBytes: invalid embedding mode; assuming ram", "error", err)
	}
	var draftFileBytes int64
	mtpReplaced := false
	if dfDir := dflashDirFromEnv(); dfDir != "" {
		weightsPath := filepath.Join(dfDir, "model.safetensors")
		if info, err := os.Stat(weightsPath); err == nil {
			draftFileBytes = info.Size()
			mtpReplaced = true
		} else {
			slog.Warn("qwen4 ResidentBytes: could not stat DFlash weights; skipping manifest MTP size", "path", weightsPath, "error", err)
			mtpReplaced = true
		}
	} else if mtpReplacePath := mtpFilePathFromEnv(); mtpReplacePath != "" {
		if info, err := os.Stat(mtpReplacePath); err == nil {
			draftFileBytes = info.Size()
			mtpReplaced = true
		} else {
			slog.Warn("qwen4 ResidentBytes: could not stat MTP replacement file; using manifest MTP size", "path", mtpReplacePath, "error", err)
		}
	}
	var resident int64
	for _, layer := range m.TensorLayers() {
		if mainExpertBank.MatchString(layer.Name) || strings.Contains(layer.Name, ".ple_embedding.ngram_embedding.") {
			continue
		}
		if embedSSD && slices.Contains(embedBlobNames, layer.Name) {
			continue
		}
		if mtpReplaced && strings.HasPrefix(layer.Name, "mtp.") {
			continue
		}
		resident += layer.Size
	}
	if mtpReplaced {
		resident += draftFileBytes
	}
	return resident + budgetBytes + int64(mlxCacheMB)<<20, true
}
