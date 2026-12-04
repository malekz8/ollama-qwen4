package qwen4_exp

import (
	"math/rand/v2"
	"path/filepath"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// The SSD embedding gives rows bit-identical to the resident quantized
// table (nn.QuantizedEmbedding), for batches, repeated tokens and rows
// evicted from its host LRU; the model skips the table at load.
func TestSSDEmbeddingBitIdentical(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		const vocab, hidden = 300, 128
		r := rand.New(rand.NewPCG(7, 8))
		v := make([]float32, vocab*hidden)
		for i := range v {
			v[i] = float32(r.NormFloat64())
		}
		table := mlx.FromValues(v, vocab, hidden).AsType(mlx.DTypeBFloat16)
		w, scales, biases := mlx.Quantize(table, 64, 8, "affine")
		path := filepath.Join(dir, "embed.safetensors")
		name := embedBlobNames[0]
		if err := mlx.SaveSafetensors(path, map[string]*mlx.Array{name: w, name + ".scale": scales, name + ".bias": biases}); err != nil {
			t.Fatal(err)
		}
		resident := &nn.QuantizedEmbedding{Weight: w, Scales: scales, QBiases: biases, GroupSize: 64, Bits: 8, Mode: "affine"}

		m := &Model{Config: &Config{}}
		m.VocabSize, m.HiddenSize = vocab, hidden
		if err := m.enableSSDEmbedding(map[string]string{name: path}); err != nil {
			t.Fatal(err)
		}
		e := m.ssdEmbed
		if e == nil {
			t.Fatal("the SSD embedding did not open")
		}
		defer e.Close()
		if e.bits != 8 || e.groupSize != 64 {
			t.Fatalf("bits %d group %d", e.bits, e.groupSize)
		}
		for _, n := range []string{name, name + ".scale", name + ".bias"} {
			if !slices.Contains(m.SkippedTensorNames(), n) {
				t.Fatalf("%s is not skipped at load", n)
			}
		}
		check := func(ids []int32, dims ...int) {
			t.Helper()
			idx := mlx.FromValues(ids, dims...)
			want, got := resident.Forward(idx), e.Forward(idx)
			mlx.Eval(want, got)
			if !slices.Equal(want.Dims(), got.Dims()) {
				t.Fatalf("dims %v, want %v", got.Dims(), want.Dims())
			}
			a, b := want.AsType(mlx.DTypeFloat32).Floats(), got.AsType(mlx.DTypeFloat32).Floats()
			if !slices.Equal(a, b) {
				t.Fatalf("ids %v: rows differ from the resident table", ids)
			}
		}
		check([]int32{3, 299, 0, 17, 3}, 1, 5)
		check([]int32{5, 6, 7, 5, 8, 9}, 2, 3)
		reads := e.reads
		check([]int32{5, 7, 5}, 1, 3)
		if e.reads != reads {
			t.Fatalf("cached rows were read again (%d -> %d)", reads, e.reads)
		}
		// Evicted rows read again give the same rows.
		e.mu.Lock()
		for e.lru.Len() > 0 {
			old := e.lru.Remove(e.lru.Back()).(*embedRow)
			delete(e.rows, old.id)
		}
		e.mu.Unlock()
		check([]int32{299, 3, 42}, 1, 3)
		if e.reads != reads+3 {
			t.Fatalf("after eviction %d reads, want %d", e.reads, reads+3)
		}
	})
}
