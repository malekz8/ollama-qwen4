package qwen4_exp

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/model"
)

func TestReadMTPFileQuant(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "q.json")
	os.WriteFile(path, []byte(`{"mtp.fc_hidden.weight":{"bits":5,"group_size":32,"mode":"affine"},
		"mtp.layers.0.mlp.experts.down_proj":{"bits":4,"group_size":32}}`), 0o644)
	q, err := readMTPFileQuant(path)
	if err != nil {
		t.Fatal(err)
	}
	if got := q["mtp.fc_hidden.weight"]; got == nil || got.QuantType != "INT5" || got.GroupSize != 32 {
		t.Fatalf("fc_hidden: %+v", got)
	}
	if got := q["mtp.layers.0.mlp.experts.down_proj"]; got == nil || got.QuantType != "INT4" {
		t.Fatalf("down_proj: %+v", got)
	}
	for _, bad := range []string{
		`{"model.x.weight":{"bits":4,"group_size":32}}`,
		`{"mtp.x.weight":{"bits":6,"group_size":32}}`,
		`{"mtp.x.weight":{"bits":4,"group_size":32,"mode":"mxfp4"}}`,
	} {
		os.WriteFile(path, []byte(bad), 0o644)
		if _, err := readMTPFileQuant(path); err == nil {
			t.Fatalf("accepted %s", bad)
		}
	}
}

func TestReplaceMTPTensors(t *testing.T) {
	if mlx.CheckInit() != nil {
		t.Skip("MLX not available")
	}
	a := func() *mlx.Array { return mlx.FromValues([]float32{1}, 1) }
	tensors := map[string]*mlx.Array{"mtp.old.weight": a(), "mtp.fc_hidden.weight": a(), "model.language_model.x.weight": a()}
	quant := map[string]*model.TensorQuantInfo{"mtp.old.weight": {QuantType: "INT8"}, "model.language_model.x.weight": {QuantType: "INT4"}}
	file := map[string]*mlx.Array{"mtp.fc_hidden.weight": a(), "mtp.fc_hidden.weight_scale": a()}
	fileQuant := map[string]*model.TensorQuantInfo{"mtp.fc_hidden.weight": {QuantType: "INT5", GroupSize: 32}}
	if err := replaceMTPTensors(tensors, quant, file, fileQuant); err != nil {
		t.Fatal(err)
	}
	if tensors["mtp.old.weight"] != nil || quant["mtp.old.weight"] != nil {
		t.Fatal("old MTP entries kept")
	}
	if tensors["model.language_model.x.weight"] == nil || quant["model.language_model.x.weight"] == nil {
		t.Fatal("main-model entries dropped")
	}
	if tensors["mtp.fc_hidden.weight"] != file["mtp.fc_hidden.weight"] || tensors["mtp.fc_hidden.weight_scale"] == nil || quant["mtp.fc_hidden.weight"].QuantType != "INT5" {
		t.Fatal("file entries not installed")
	}
	if err := replaceMTPTensors(tensors, quant, map[string]*mlx.Array{"model.x": a()}, nil); err == nil {
		t.Fatal("accepted a non-MTP tensor")
	}
}

func TestMTPFileOffDisabled(t *testing.T) {
	for _, v := range []string{"", "off", "OFF", " off "} {
		t.Setenv(envMTPFile, v)
		if got := mtpFilePathFromEnv(); got != "" {
			t.Fatalf("mtpFilePathFromEnv(%q) = %q, want empty", v, got)
		}
		m := &Model{}
		replaced, err := m.mtpTensorsFromEnv(nil)
		if err != nil || replaced {
			t.Fatalf("mtpTensorsFromEnv(%q) = (%v, %v), want (false, nil)", v, replaced, err)
		}
	}
}
