package qwen4_exp

import (
	"encoding/json"
	"fmt"
	"log/slog"
	"os"
	"strings"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/model"
)

// OLLAMA_QWEN4_MTP_FILE=<path.safetensors> replaces the checkpoint's MTP head
// with the mtp.* tensors of another file, without re-importing the model.
// The file uses the publisher names the loader reads (quantized linears as
// path.weight / .weight_scale / .weight_qbias, routed expert banks as base /
// base_scale / base_qbias) and <path>.quant.json gives each quantized tensor's
// {"bits", "group_size", "mode"}. runs/qwen4/mtp1207/gguf_mtp_to_mlx.py writes
// such a file from unsloth's standalone MTP GGUFs (the Dec 7 official update).
//
// Only drafts change: the target verifies every token.
const envMTPFile = "OLLAMA_QWEN4_MTP_FILE"

type mtpFileQuant struct {
	Bits      int    `json:"bits"`
	GroupSize int    `json:"group_size"`
	Mode      string `json:"mode"`
}

// mtpQuantType names an affine bit width the way TensorQuantInfo does.
func mtpQuantType(q mtpFileQuant) (string, error) {
	if q.Mode != "" && q.Mode != "affine" {
		return "", fmt.Errorf("mode %q not supported", q.Mode)
	}
	switch q.Bits {
	case 4:
		return "INT4", nil
	case 5:
		return "INT5", nil
	case 8:
		return "INT8", nil
	}
	return "", fmt.Errorf("%d-bit not supported", q.Bits)
}

// readMTPFileQuant reads path's sidecar quant table.
func readMTPFileQuant(path string) (map[string]*model.TensorQuantInfo, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var raw map[string]mtpFileQuant
	if err := json.Unmarshal(data, &raw); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	out := make(map[string]*model.TensorQuantInfo, len(raw))
	for name, q := range raw {
		if !strings.HasPrefix(name, "mtp.") {
			return nil, fmt.Errorf("%s: %q is not an MTP tensor", path, name)
		}
		qt, err := mtpQuantType(q)
		if err != nil {
			return nil, fmt.Errorf("%s: %s: %w", path, name, err)
		}
		out[name] = &model.TensorQuantInfo{QuantType: qt, GroupSize: q.GroupSize}
	}
	return out, nil
}

// replaceMTPTensors swaps every mtp.* entry of tensors and tensorQuant for
// the file's.
func replaceMTPTensors(tensors map[string]*mlx.Array, tensorQuant map[string]*model.TensorQuantInfo, file map[string]*mlx.Array, quant map[string]*model.TensorQuantInfo) error {
	for name := range file {
		if !strings.HasPrefix(name, "mtp.") {
			return fmt.Errorf("%q is not an MTP tensor", name)
		}
	}
	if len(quant) > 0 && tensorQuant == nil {
		return fmt.Errorf("the model has no per-tensor quant table to extend")
	}
	for name := range tensors {
		if strings.HasPrefix(name, "mtp.") {
			delete(tensors, name)
		}
	}
	for name := range tensorQuant {
		if strings.HasPrefix(name, "mtp.") {
			delete(tensorQuant, name)
		}
	}
	for name, a := range file {
		tensors[name] = a
	}
	for name, q := range quant {
		tensorQuant[name] = q
	}
	return nil
}

// mtpFilePathFromEnv returns the replacement MTP safetensors path, or "" when
// unset or "off".
func mtpFilePathFromEnv() string {
	path := strings.TrimSpace(os.Getenv(envMTPFile))
	if path == "" || strings.EqualFold(path, "off") {
		return ""
	}
	return path
}

// mtpTensorsFromEnv applies OLLAMA_QWEN4_MTP_FILE. It reports whether the
// head was replaced, so the caller can rebuild its linear factory.
func (m *Model) mtpTensorsFromEnv(tensors map[string]*mlx.Array) (bool, error) {
	path := mtpFilePathFromEnv()
	if path == "" {
		return false, nil
	}
	quant, err := readMTPFileQuant(path + ".quant.json")
	if err != nil {
		return false, fmt.Errorf("%s: %w", envMTPFile, err)
	}
	file := map[string]*mlx.Array{}
	for name, a := range mlx.Load(path) {
		file[name] = a
	}
	if len(file) == 0 {
		return false, fmt.Errorf("%s: no tensors read from %s", envMTPFile, path)
	}
	if m.tensorQuant == nil && len(quant) > 0 {
		m.tensorQuant = map[string]*model.TensorQuantInfo{}
	}
	if err := replaceMTPTensors(tensors, m.tensorQuant, file, quant); err != nil {
		return false, fmt.Errorf("%s: %w", envMTPFile, err)
	}
	slog.Info("qwen4: MTP head from file", "path", path, "tensors", len(file), "quantized", len(quant))
	return true, nil
}
