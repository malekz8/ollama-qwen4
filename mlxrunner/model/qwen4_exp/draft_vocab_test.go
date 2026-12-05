package qwen4_exp

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

// The restricted drafter head gives the full head's logits at its ids and
// -inf elsewhere, and speculative decoding with it gives the plain greedy
// output (the target always verifies with the full head).
func TestDraftVocabLossless(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		f := tinyFixture(t, dir)
		const n, depth = 18, 3
		ref := f.fullModel(t, nil)
		want, _ := greedy(ref, tinyPrompt(), n)

		m := f.fullModel(t, nil)
		var ids []int32
		for i := int32(0); i < tinyVocab; i += 2 { // half the vocabulary
			ids = append(ids, i)
		}
		ids = append(ids, want...) // keep some drafts acceptable
		path := filepath.Join(dir, "vocab.json")
		data, _ := json.Marshal(map[string]any{"ids": ids})
		if err := os.WriteFile(path, data, 0o644); err != nil {
			t.Fatal(err)
		}
		if err := m.setDraftVocab(path); err != nil {
			t.Fatal(err)
		}
		x := mlx.FromValues(make([]float32, f.hidden), 1, 1, f.hidden).AsType(mlx.DTypeBFloat16)
		x = mlx.AddScalar(x, 0.3)
		full, draft := m.Unembed(x), (*mtpDraft)(m).Unembed(x)
		mlx.Eval(full, draft)
		a, b := full.AsType(mlx.DTypeFloat32).Floats(), draft.AsType(mlx.DTypeFloat32).Floats()
		in := map[int32]bool{}
		for _, id := range ids {
			in[id] = true
		}
		for i := range a {
			if in[int32(i)] {
				if a[i] != b[i] {
					t.Fatalf("token %d: draft logit %v, full %v", i, b[i], a[i])
				}
			} else if !math.IsInf(float64(b[i]), -1) {
				t.Fatalf("token %d outside the list has logit %v", i, b[i])
			}
		}
		got, _ := greedy(m, tinyPrompt(), n)
		spec, accepted, drafted, _ := speculative(t, m, tinyPrompt(), n, depth, want)
		if !slices.Equal(got, want) || !slices.Equal(spec, want) {
			t.Fatalf("greedy %v, speculative %v, want %v", got, spec, want)
		}
		t.Logf("accepted %d of %d drafts with half the vocabulary", accepted, drafted)
	})
}
