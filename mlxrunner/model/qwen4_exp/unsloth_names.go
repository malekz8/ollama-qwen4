package qwen4_exp

import (
	"strconv"
	"strings"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/model"
)

// Unsloth's mlx-lm export of Qwen 4 differs from the publisher checkpoint in
// names and in a few layouts. Verified against the publisher bf16 files:
//
//   - text weights live under "model." instead of "model.language_model.";
//   - routed experts are "mlp.switch_mlp.{gate,up,down}_proj" banks, with gate
//     and up kept as separate banks instead of a fused gate_up_proj;
//   - each per-layer hyper-connection's block_inject_weight [HC, HC*H] is
//     appended to input_mix_weight_down as its last HC rows ([256+4, 8192]);
//   - the Engram table is stored as one table per hash head
//     ("ngram_embedding.<head>", rows = ngram_heads_vocab_sizes[head]) instead
//     of equal row shards; the head offsets, vocab sizes and hash multipliers
//     are not in the export and are imported from the publisher files;
//   - depthwise conv weights are already in MLX [C, K, 1] layout;
//   - zero-centered RMSNorm weights (hc_norm, q/k norms, indexer and PLE norms)
//     are stored as 1+w (mlx-lm's sanitize), while the loader adds the 1
//     itself; linear_attn.norm (gated, weight used as is) is not shifted. The
//     MTP tensors come from the publisher files and are not shifted either.
//
// normalizeMLXName maps a source name to the publisher name the loader uses.
func normalizeMLXName(name string) string {
	if !strings.HasPrefix(name, "model.") ||
		strings.HasPrefix(name, "model.language_model.") ||
		strings.HasPrefix(name, "model.visual") {
		return name
	}
	name = "model.language_model." + strings.TrimPrefix(name, "model.")
	return strings.Replace(name, ".mlp.switch_mlp.", ".mlp.experts.", 1)
}

func normalizeMLXTensors(tensors map[string]*mlx.Array) {
	renamed := make(map[string]*mlx.Array)
	for name, value := range tensors {
		if to := normalizeMLXName(name); to != name {
			delete(tensors, name)
			if shiftedNormName(to) {
				value = mlx.AddScalar(value, -1)
			}
			renamed[to] = value
		}
	}
	for name, value := range renamed {
		tensors[name] = value
	}
}

// shiftedNormName reports whether a (normalized) export tensor is a
// zero-centered RMSNorm weight that the mlx-lm export stored as 1+w.
func shiftedNormName(name string) bool {
	if !strings.HasSuffix(name, ".weight") || strings.HasSuffix(name, ".linear_attn.norm.weight") {
		return false
	}
	base := name[strings.LastIndex(strings.TrimSuffix(name, ".weight"), ".")+1 : len(name)-len(".weight")]
	return strings.Contains(base, "norm")
}

func normalizeMLXTensorQuant(quant map[string]*model.TensorQuantInfo) map[string]*model.TensorQuantInfo {
	if quant == nil {
		return nil
	}
	out := make(map[string]*model.TensorQuantInfo, len(quant))
	for name, info := range quant {
		out[normalizeMLXName(name)] = info
	}
	return out
}

// perHeadPLETableName names one per-head Engram table of the mlx-lm export.
func perHeadPLETableName(prefix string, head int) string {
	return prefix + ".ple_embedding.ngram_embedding." + strconv.Itoa(head) + ".weight"
}
