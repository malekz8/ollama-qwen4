package qwen4_exp

import (
	"bytes"
	"encoding/binary"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"

	"github.com/ollama/ollama/mlx/mlxtest"
)

func TestLogprobDump(t *testing.T) {
	path := filepath.Join(t.TempDir(), "d.bin")
	d, err := createLogprobDump(path, 3, 2, 1)
	if err != nil {
		t.Fatal(err)
	}
	a, b := []float32{-1, -0.5, -3}, []float32{-1, -0.5, float32(math.Nextafter32(-3, 0))}
	if err := d.add(a); err != nil {
		t.Fatal(err)
	}
	if err := d.add(b); err != nil {
		t.Fatal(err)
	}
	if err := d.close(); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if want := 20 + (16 + 12) + 16; len(data) != want {
		t.Fatalf("size %d, want %d", len(data), want)
	}
	if string(data[:4]) != dumpMagic || binary.LittleEndian.Uint32(data[16:]) != 1 {
		t.Fatalf("header %v", data[:20])
	}
	h1, h2 := binary.LittleEndian.Uint64(data[20:]), binary.LittleEndian.Uint64(data[48:])
	if h1 == h2 {
		t.Fatal("one ULP apart, same hash")
	}
	if arg := int32(binary.LittleEndian.Uint32(data[28:])); arg != 1 {
		t.Fatalf("argmax %d, want 1", arg)
	}
	if v := math.Float32frombits(binary.LittleEndian.Uint32(data[36+8:])); v != -3 {
		t.Fatalf("full vector [2] = %v", v)
	}
}

// TestTeacherForcedDump runs the reference pass with a dump twice (same
// setting: identical files) and with verify forwards (same layout).
func TestTeacherForcedDump(t *testing.T) {
	for _, name := range policyEnv {
		t.Setenv(name, "")
		os.Unsetenv(name)
	}
	t.Setenv(envReadChunkKB, "4")
	dir, out := t.TempDir(), t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		f := tinyFixture(t, dir)
		cfg := tinyCacheConfig(f, expertModeExact, tinySlots)
		tf := newTeacherForced(f.fullModel(t, &cfg))
		r := rand.New(rand.NewPCG(5, 6))
		ids := make([]int32, 40)
		for i := range ids {
			ids[i] = int32(r.IntN(tinyVocab))
		}
		run := func(name string, block int) []byte {
			opts := TeacherForcedOptions{
				Docs: [][]int32{ids}, Context: 24, Prefill: 3, PrefillChunk: 2, TopK: 8,
				RefPath: filepath.Join(out, name+".ref"), Dump: filepath.Join(out, name+".dump"), DumpFull: 4, RefBlock: block,
			}
			if err := tf.Run(opts, func(PolicyResult) error { return nil }); err != nil {
				t.Fatal(err)
			}
			data, err := os.ReadFile(opts.Dump)
			if err != nil {
				t.Fatal(err)
			}
			if want := 20 + opts.Positions()*16 + 4*tinyVocab*4; len(data) != want {
				t.Fatalf("%s: %d bytes, want %d", name, len(data), want)
			}
			return data
		}
		a, b, v := run("a", 0), run("b", 0), run("v", 3)
		if !bytes.Equal(a, b) {
			t.Fatal("two reference passes of one setting dumped different log-probs")
		}
		if bytes.Equal(a, v) {
			t.Log("verify forwards bit identical to decode steps")
		} else {
			t.Log("verify forwards differ from decode steps (allowed)")
		}
	})
}
