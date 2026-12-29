package qwen4_exp

import (
	"os"
	"strconv"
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

// RawLogitsRestricted projects hidden through the restricted draft vocabulary
// head (OLLAMA_QWEN4_DRAFT_VOCAB) when enabled, returning compact logits
// [B, L, V_sub] and their global token IDs [V_sub].
func (m *Model) RawLogitsRestricted(hidden *mlx.Array) (*mlx.Array, *mlx.Array) {
	if m.DraftVocab == nil {
		return nil, nil
	}
	return m.DraftVocab.Head.Forward(hidden), m.DraftVocab.IDs
}

// AdaptiveDraftDepth tells DFlash2 to verify an adaptive prefix of its block
// when SSD-streamed MoE experts are active (extra verify rows read more
// experts).
func (m *Model) AdaptiveDraftDepth() bool {
	return m.experts != nil
}

// BlockDraftLimit caps DFlash/DFlash2 verify width: honors OLLAMA_QWEN4_MAX_DRAFT
// when set, and defaults to mergedRowsMax-1 (6 drafts + 1 anchor = 7 rows) when
// SSD experts are active so verify forwards stay in the bit-exact merged QMV
// fast path.
func (m *Model) BlockDraftLimit() int {
	if v := strings.TrimSpace(os.Getenv(envMaxDraft)); v != "" && !strings.EqualFold(v, "off") {
		if n, err := strconv.Atoi(v); err == nil && n > 0 {
			return n
		}
	}
	if m.experts != nil {
		return mergedRowsMax - 1
	}
	return 0
}
