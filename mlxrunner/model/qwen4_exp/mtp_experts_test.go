package qwen4_exp

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx/mlxtest"
)

// Restricting the MTP head to all its experts leaves the drafts bit
// identical; restricting it to half keeps speculative decoding equal to
// greedy decoding (the target verifies every token).
func TestMTPExpertsRestricted(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		f := tinyFixture(t, dir)
		const n, depth = 18, 3
		ref := f.fullModel(t, nil)
		want, _ := greedy(ref, tinyPrompt(), n)
		_, _, _, wantSpec := speculative(t, ref, tinyPrompt(), n, depth, want)

		write := func(name string, ids []int32) string {
			path := filepath.Join(dir, name)
			data, _ := json.Marshal(map[string]any{"ids": ids})
			if err := os.WriteFile(path, data, 0o644); err != nil {
				t.Fatal(err)
			}
			return path
		}
		var all, half []int32
		for e := int32(0); e < int32(f.experts); e++ {
			all = append(all, e)
			if e%2 == 0 {
				half = append(half, e)
			}
		}

		m := f.fullModel(t, nil)
		if err := m.restrictMTPExperts(write("all.json", all)); err != nil {
			t.Fatal(err)
		}
		spec, _, _, logits := speculative(t, m, tinyPrompt(), n, depth, want)
		if !slices.Equal(spec, want) {
			t.Fatalf("all experts: speculative %v, want %v", spec, want)
		}
		for i := range wantSpec {
			if !slices.Equal(logits[i], wantSpec[i]) {
				t.Fatalf("all experts: verify forward %d differs (the drafts changed)", i)
			}
		}

		m = f.fullModel(t, nil)
		if err := m.restrictMTPExperts(write("half.json", half)); err != nil {
			t.Fatal(err)
		}
		if got := m.MTP.Layer.MoE.GateUp.Weight.Dim(0); got != len(half) {
			t.Fatalf("restricted bank holds %d experts, want %d", got, len(half))
		}
		spec, accepted, drafted, _ := speculative(t, m, tinyPrompt(), n, depth, want)
		if !slices.Equal(spec, want) {
			t.Fatalf("half the experts: speculative %v, want %v", spec, want)
		}
		t.Logf("half the MTP experts: accepted %d of %d drafts", accepted, drafted)
	})
}
