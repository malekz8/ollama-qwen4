package qwen4_exp

import (
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"

	"github.com/ollama/ollama/mlx/mlxtest"
)

// TestLayerProbe captures a decode-step pass and a 4-row verify pass of the
// tiny model; LAYER_PROBE_KEEP=<dir> keeps the files for layer_diff.py.
func TestLayerProbe(t *testing.T) {
	for _, name := range policyEnv {
		t.Setenv(name, "")
		os.Unsetenv(name)
	}
	t.Setenv(envReadChunkKB, "4")
	dir, out := t.TempDir(), t.TempDir()
	if keep := os.Getenv("LAYER_PROBE_KEEP"); keep != "" {
		out = keep
	}
	mlxtest.Run(t, func(t *mlxtest.T) {
		f := tinyFixture(t, dir)
		cfg := tinyCacheConfig(f, expertModeExact, tinySlots)
		tf := newTeacherForced(f.fullModel(t, &cfg))
		r := rand.New(rand.NewPCG(7, 8))
		ids := make([]int32, 20)
		for i := range ids {
			ids[i] = int32(r.IntN(tinyVocab))
		}
		defer func() { layerProbe = nil }()
		sizes := map[string]int64{}
		for _, run := range []struct {
			name  string
			block int
		}{{"decode", 0}, {"verify", 3}} {
			path := filepath.Join(out, run.name+".probe")
			p, err := openLayerProbe(path, 8)
			if err != nil {
				t.Fatal(err)
			}
			layerProbe = p
			opts := TeacherForcedOptions{Docs: [][]int32{ids}, Context: 24, TopK: 8, RefBlock: run.block,
				RefPath: filepath.Join(out, run.name+".ref")}
			if err := tf.Run(opts, func(PolicyResult) error { return nil }); err != nil {
				t.Fatal(err)
			}
			layerProbe = nil
			if err := p.close(); err != nil {
				t.Fatal(err)
			}
			st, err := os.Stat(path)
			if err != nil {
				t.Fatal(err)
			}
			sizes[run.name] = st.Size()
		}
		if sizes["decode"] == 0 || sizes["decode"] != sizes["verify"] {
			t.Fatalf("probe sizes %v: want equal and nonzero (same rows and stages)", sizes)
		}
	})
}
