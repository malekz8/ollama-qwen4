package create

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	st "github.com/ollama/ollama/fs/safetensors"
)

// Mixed-precision mlx-lm exports list per-module bits in config.quantization.
// Their blobs must carry each module's own bits: an 8-bit/group-64 tensor has
// the same packed shapes as a 4-bit/group-128 one, and 5-bit has no shape
// rule at all.
func TestPlanPrequantizedMLXModuleQuant(t *testing.T) {
	dir := t.TempDir()
	writeConfigJSON(t, dir, `{"architectures":["Qwen4MoeForConditionalGeneration"],
		"quantization":{"group_size":64,"bits":4,"mode":"affine",
			"a":{"group_size":64,"bits":8,"mode":"affine"},
			"b":{"group_size":64,"bits":5,"mode":"affine"}}}`)
	createTestSafetensors(t, filepath.Join(dir, "model.safetensors"), []*st.TensorData{
		st.NewTensorDataFromBytes("a.weight", "U32", []int32{4, 32}, make([]byte, 4*32*4)),
		st.NewTensorDataFromBytes("a.scales", "BF16", []int32{4, 2}, make([]byte, 16)),
		st.NewTensorDataFromBytes("a.biases", "BF16", []int32{4, 2}, make([]byte, 16)),
		st.NewTensorDataFromBytes("b.weight", "U32", []int32{4, 10}, make([]byte, 4*10*4)),
		st.NewTensorDataFromBytes("b.scales", "BF16", []int32{4, 1}, make([]byte, 8)),
		st.NewTensorDataFromBytes("b.biases", "BF16", []int32{4, 1}, make([]byte, 8)),
		st.NewTensorDataFromBytes("c.weight", "U32", []int32{4, 8}, make([]byte, 4*8*4)),
		st.NewTensorDataFromBytes("c.scales", "BF16", []int32{4, 1}, make([]byte, 8)),
		st.NewTensorDataFromBytes("c.biases", "BF16", []int32{4, 1}, make([]byte, 8)),
	})
	inv, err := ReadInventory(dir)
	if err != nil {
		t.Fatal(err)
	}
	specs, err := Plan(inv, Classification{Kind: SourcePrequantized}, defaultQuantPolicy{})
	if err != nil {
		t.Fatal(err)
	}
	for name, want := range map[string]string{"a.weight": "int8", "b.weight": "int5", "c.weight": "int4"} {
		spec, ok := specByName(specs, name)
		if !ok {
			t.Fatalf("missing %s", name)
		}
		if spec.Metadata["quant_type"] != want || spec.Metadata["group_size"] != "64" {
			t.Errorf("%s metadata = %v, want %s/64", name, spec.Metadata, want)
		}
	}
}

func TestWriteBlobsConsumesSources(t *testing.T) {
	dir := t.TempDir()
	writeConfigJSON(t, dir, `{"architectures":["TestModel"]}`)
	createTestSafetensors(t, filepath.Join(dir, "model-00001-of-00002.safetensors"), []*st.TensorData{
		st.NewTensorDataFromBytes("x.weight", "BF16", []int32{4}, make([]byte, 8)),
		st.NewTensorDataFromBytes("y.weight", "BF16", []int32{4}, make([]byte, 8)),
	})
	createTestSafetensors(t, filepath.Join(dir, "model-00002-of-00002.safetensors"), []*st.TensorData{
		st.NewTensorDataFromBytes("a.weight", "BF16", []int32{4}, make([]byte, 8)),
	})
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors.index.json"), []byte(`{"weight_map":{
		"x.weight":"model-00001-of-00002.safetensors","y.weight":"model-00001-of-00002.safetensors",
		"a.weight":"model-00002-of-00002.safetensors"}}`), 0o644); err != nil {
		t.Fatal(err)
	}
	inv, err := ReadInventory(dir)
	if err != nil {
		t.Fatal(err)
	}
	specs, err := Plan(inv, Classification{Kind: SourceFloat}, defaultQuantPolicy{})
	if err != nil {
		t.Fatal(err)
	}
	t.Setenv("OLLAMA_CREATE_CONSUME_SOURCES", "1")
	store := newCaptureStore()
	layers, err := WriteBlobs(context.Background(), specs, dir, store)
	if err != nil {
		t.Fatal(err)
	}
	if len(layers) != 3 || len(store.blobs) != 3 {
		t.Fatalf("got %d layers, %d blobs, want 3", len(layers), len(store.blobs))
	}
	// Name order puts a.weight (shard 2) first; consumption order must finish
	// shard 1's readers before shard 2's.
	if layers[0].Name == "a.weight" {
		t.Fatalf("blobs not grouped by source file: %v", store.names())
	}
	for _, f := range []string{"model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"} {
		if _, err := os.Stat(filepath.Join(dir, f)); !os.IsNotExist(err) {
			t.Errorf("%s still present (err %v)", f, err)
		}
	}
	if _, err := os.Stat(filepath.Join(dir, "config.json")); err != nil {
		t.Errorf("config.json must stay: %v", err)
	}
}
