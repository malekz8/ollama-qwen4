package qwen4_exp

import (
	"os"
	"strings"

	"github.com/ollama/ollama/mlx"
)

const envDFlashDir = "OLLAMA_QWEN4_DFLASH_DIR"

func dflashDirFromEnv() string {
	dir := strings.TrimSpace(os.Getenv(envDFlashDir))
	if dir == "" || strings.EqualFold(dir, "off") {
		return ""
	}
	return dir
}

// meanStreams averages Qwen 4's multi-stream residual [B, L, HC*H] into the
// single-stream hidden state [B, L, H] expected by DFlash/DFlash2 drafters.
func meanStreams(hidden *mlx.Array, cfg *Config) *mlx.Array {
	dims := hidden.Dims()
	streams := mlx.Reshape(hidden, int32(dims[0]), int32(dims[1]), cfg.HCCount, cfg.HiddenSize)
	return mlx.Mean(streams, 2, false)
}

// NumLayers is the depth a block drafter's tap ids are validated against.
func (m *Model) NumLayers() int { return len(m.Layers) }

// SetAuxHiddenLayers taps the listed layers' outputs, which Forward then
// returns concatenated as the draft-conditioning features (replacing MTP's
// multi-stream hidden when an external DFlash/DFlash2 drafter is loaded).
func (m *Model) SetAuxHiddenLayers(layers []int) {
	m.auxHiddenLayers = append([]int(nil), layers...)
}

// TokenEmbeddings is the raw lookup for a draft model that shares the target's
// embedding table (works identically with SSD-backed or RAM-backed embeddings).
func (m *Model) TokenEmbeddings(ids *mlx.Array) *mlx.Array {
	return m.EmbedTokens.Forward(ids)
}

// RawLogits is the raw head projection for DFlash/DFlash2.
func (m *Model) RawLogits(hidden *mlx.Array) *mlx.Array {
	return m.LMHead.Forward(hidden)
}

// AdaptiveDraftDepth tells DFlash2 to verify an adaptive prefix of its 7-token
// block when SSD-streamed MoE experts are active (extra verify rows read more
// experts).
func (m *Model) AdaptiveDraftDepth() bool {
	return m.experts != nil
}
