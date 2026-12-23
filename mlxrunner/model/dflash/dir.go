package dflash

import (
	"encoding/json"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"
	"strings"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/model"
)

// EnvDir loads an external DFlash/DFlash2 draft checkpoint directory
// (containing config.json + model.safetensors, optionally 4-bit/8-bit
// MLX-quantized) instead of the target model's built-in MTP head.
const EnvDir = "OLLAMA_QWEN4_DFLASH_DIR"

// DirFromEnv returns the configured external DFlash directory, or "" when off.
func DirFromEnv() string {
	dir := strings.TrimSpace(os.Getenv(EnvDir))
	if dir == "" || strings.EqualFold(dir, "off") {
		return ""
	}
	return dir
}

// LoadFromDir loads a standalone DFlash/DFlash2 checkpoint from dir (containing
// config.json and model.safetensors) and binds it to target. Supports both BF16
// checkpoints and MLX affine-quantized checkpoints (with .scales / .biases).
func LoadFromDir(dir string, target model.Model) (model.DraftModel, error) {
	dt, ok := target.(draftTarget)
	if !ok {
		return nil, fmt.Errorf("dflash: target %T does not implement draftTarget", target)
	}
	cfgBytes, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, fmt.Errorf("dflash: read config.json: %w", err)
	}
	cfg, err := parseConfig(cfgBytes)
	if err != nil {
		return nil, fmt.Errorf("dflash: parse config.json: %w", err)
	}
	for _, id := range cfg.TargetLayerIDs {
		if id < 0 || id >= dt.NumLayers() {
			return nil, fmt.Errorf("dflash: target_layer_id %d out of range [0, %d)", id, dt.NumLayers())
		}
	}

	var meta struct {
		Architectures []string `json:"architectures"`
		Quantization  struct {
			GroupSize int    `json:"group_size"`
			Bits      int    `json:"bits"`
			Mode      string `json:"mode"`
		} `json:"quantization"`
	}
	_ = json.Unmarshal(cfgBytes, &meta)

	isDFlash2 := cfg.SelectorRank > 0 || cfg.ConvKernelSize > 0
	for _, a := range meta.Architectures {
		if a == "DFlash2DraftModel" {
			isDFlash2 = true
		}
	}

	m := &Model{
		Config:       cfg,
		target:       dt,
		tensorPrefix: "draft.",
		Layers:       make([]*Layer, cfg.NumHiddenLayers),
	}
	if meta.Quantization.Bits > 0 {
		m.QuantBits = meta.Quantization.Bits
		m.QuantGroupSize = meta.Quantization.GroupSize
		if m.QuantGroupSize <= 0 {
			m.QuantGroupSize = 64
		}
		m.QuantMode = meta.Quantization.Mode
		if m.QuantMode == "" {
			m.QuantMode = "affine"
		}
	}

	weightsPath := filepath.Join(dir, "model.safetensors")
	// Normalize MLX-style .scales/.biases to Ollama LinearFactory's
	// .weight_scale/.weight_qbias and attach the "draft." prefix.
	tensors := map[string]*mlx.Array{}
	quantizedCount := 0
	for name, arr := range mlx.Load(weightsPath) {
		k := name
		if !strings.HasPrefix(k, "draft.") {
			k = "draft." + k
		}
		switch {
		case strings.HasSuffix(k, ".scales"):
			k = strings.TrimSuffix(k, ".scales") + ".weight_scale"
			quantizedCount++
		case strings.HasSuffix(k, ".biases"):
			k = strings.TrimSuffix(k, ".biases") + ".weight_qbias"
		}
		tensors[k] = arr
	}
	if len(tensors) == 0 {
		return nil, fmt.Errorf("dflash: no tensors loaded from %s", weightsPath)
	}

	// Optional per-tensor quant sidecar (model.safetensors.quant.json).
	if qRaw, err := os.ReadFile(weightsPath + ".quant.json"); err == nil {
		var per map[string]struct {
			Bits      int    `json:"bits"`
			GroupSize int    `json:"group_size"`
			Mode      string `json:"mode"`
		}
		if err := json.Unmarshal(qRaw, &per); err != nil {
			return nil, fmt.Errorf("dflash: parse quant sidecar: %w", err)
		}
		tq := make(map[string]*model.TensorQuantInfo, len(per))
		for name, q := range per {
			k := name
			if !strings.HasPrefix(k, "draft.") {
				k = "draft." + k
			}
			qt := fmt.Sprintf("INT%d", q.Bits)
			if q.Mode == "mxfp4" {
				qt = "MXFP4"
			}
			tq[k] = &model.TensorQuantInfo{QuantType: qt, GroupSize: q.GroupSize}
		}
		m.TensorQuant = tq
	}

	var dm model.DraftModel
	if isDFlash2 {
		if err := m.Config.validateDFlash2(); err != nil {
			return nil, err
		}
		if m.Causal == nil {
			causal := m.isCausal != nil && *m.isCausal
			m.Causal = &causal
		}
		if t, ok := target.(interface{ SetDraftSelectorTopK(topK int) }); ok {
			t.SetDraftSelectorTopK(m.Config.SelectorTopK)
		}
		m2 := &model2{Model: m}
		if err := m2.LoadWeights(tensors); err != nil {
			return nil, err
		}
		dm = m2
	} else {
		if err := m.LoadWeights(tensors); err != nil {
			return nil, err
		}
		dm = m
	}

	dt.SetAuxHiddenLayers(cfg.TargetLayerIDs)
	slog.Info("qwen4: DFlash drafter loaded from dir",
		"dir", dir, "dflash2", isDFlash2, "layers", cfg.NumHiddenLayers,
		"block_size", cfg.BlockSize, "taps", cfg.TargetLayerIDs,
		"quant_bits", m.QuantBits, "quantized_linears", quantizedCount)
	return dm, nil
}
