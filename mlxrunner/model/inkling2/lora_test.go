package inkling2

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
)

// tinyLoRA builds random adapter tensors for every layer of c under the
// GGUF names, A [r, in] and B [out, r].
func tinyLoRA(c textConfig, rank int, seed uint64, scale float32) map[string]loraTensor {
	r := rand.New(rand.NewPCG(seed, seed^0x9e37))
	gen := func(rows, cols int) loraTensor {
		v := make([]float32, rows*cols)
		for i := range v {
			v[i] = scale * float32(r.NormFloat64())
		}
		return loraTensor{rows: rows, cols: cols, values: v}
	}
	out := map[string]loraTensor{}
	for i := range c.NumLayers {
		dim, heads, kvHeads := c.HeadDim, c.Heads, c.KVHeads
		if slices.Contains(c.LocalLayers, i) {
			dim, heads, kvHeads = c.LocalHeadDim, c.LocalHeads, c.LocalKVHeads
		}
		width, kvWidth, h := dim*heads, dim*kvHeads, c.HiddenSize
		for _, t := range []struct {
			name    string
			in, out int
		}{{"attn_q", h, width}, {"attn_k", h, kvWidth}, {"attn_v", h, kvWidth}, {"attn_output", width, h}} {
			base := fmt.Sprintf("blk.%d.%s.weight.lora_", i, t.name)
			out[base+"a"] = gen(rank, t.in)
			out[base+"b"] = gen(t.out, rank)
		}
	}
	return out
}

// mergeLoRA returns publisher tensors with W + s·B·A folded in (FP32, then
// the weight's dtype): the reference an unmerged side path should track.
func mergeLoRA(c textConfig, tensors map[string]*mlx.Array, lora map[string]loraTensor, alpha float32) map[string]*mlx.Array {
	out := make(map[string]*mlx.Array, len(tensors))
	for k, v := range tensors {
		out[k] = v
	}
	names := map[string]string{"attn_q": "wq_du", "attn_k": "wk_dv", "attn_v": "wv_dv", "attn_output": "wo_ud",
		"attn_gate": "gate_attn", "attn_rel": "wr_du"}
	for i := range c.NumLayers {
		for g, p := range names {
			base := fmt.Sprintf("blk.%d.%s.weight.lora_", i, g)
			a, b := lora[base+"a"], lora[base+"b"]
			if a.values == nil {
				continue
			}
			key := fmt.Sprintf("%slayers.%d.attn.%s.weight", textPrefix, i, p)
			w := tensors[key]
			A := mlx.FromValues(a.values, a.rows, a.cols)
			B := mlx.FromValues(b.values, b.rows, b.cols)
			s := alpha / float32(a.rows)
			merged := w.AsType(mlx.DTypeFloat32).Add(mlx.MulScalar(B.Matmul(A), s)).AsType(w.DType())
			mlx.Eval(merged)
			out[key] = merged
		}
	}
	return out
}

func layoutLogits(t fataler, m *targetModel, ids []int32, layout []any) []float32 {
	t.Helper()
	b := &batch.Batch{
		InputIDs:   mlx.FromValues(ids, 1, len(ids)),
		SeqOffsets: []int32{0}, SeqQueryLens: []int32{int32(len(ids))},
		Layout: layout,
	}
	var caches []cache.Layer
	hidden, _ := m.Forward(b, caches)
	return m.Unembed(hidden).AsType(mlx.DTypeFloat32).Floats()
}

func TestLoRAOffIsBitIdentical(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			c := tinyOQConfig()
			tensors := tinyPublisherTensors(c, 1, 0.15)
			plain := loadTiny(t, c, tensors)
			adapted := loadTiny(t, c, tensors)
			if err := adapted.attachLoRA("pi", tinyLoRA(c, 4, 7, 0.2), 8); err != nil {
				t.Fatal(err)
			}
			for _, n := range []int{5, len(tinyPrompt)} {
				want := tinyLogits(t, plain, tinyPrompt[:n], nil, 0)
				got := tinyLogits(t, adapted, tinyPrompt[:n], nil, 0)
				if !slices.Equal(got, want) {
					t.Fatalf("%d tokens: adapter loaded but off changed the logits (max diff %g)", n, maxAbsDiff(got, want))
				}
				// A layout naming no adapter is off as well.
				got = layoutLogits(t, adapted, tinyPrompt[:n], []any{nil})
				if !slices.Equal(got, want) {
					t.Fatalf("%d tokens: nil layout changed the logits", n)
				}
			}
		})
	})
}

// TestLoRAMatchesMergedWeights checks each attention layer against weights
// with the adapter merged in. Whole-model logits are not compared: in a tiny
// random MoE, BF16 rounding differences between merged and unmerged weights
// flip expert choices and swamp the comparison.
func TestLoRAMatchesMergedWeights(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			c := tinyOQConfig()
			tensors := tinyPublisherTensors(c, 1, 0.15)
			lora := tinyLoRA(c, 4, 7, 0.2)
			const alpha = 8
			merged := loadTiny(t, c, mergeLoRA(c, tensors, lora, alpha))
			adapted := loadTiny(t, c, tensors)
			if err := adapted.attachLoRA("pi", lora, alpha); err != nil {
				t.Fatal(err)
			}
			layout, salt, err := adapted.AdapterLayout("pi")
			if err != nil || salt&(1<<31) == 0 {
				t.Fatalf("AdapterLayout: %v salt %#x", err, salt)
			}
			if _, _, err := adapted.AdapterLayout("nope"); err == nil {
				t.Fatal("unknown adapter accepted")
			}
			g := tensorGen{rand.New(rand.NewPCG(3, 5))}
			for _, n := range []int{1, 5} {
				x := g.normal(mlx.DTypeBFloat16, 1, 0, 1, n, c.HiddenSize)
				ids := mlx.Zeros(mlx.DTypeInt32, 1, n)
				on := &batch.Batch{InputIDs: ids, SeqOffsets: []int32{0}, SeqQueryLens: []int32{int32(n)}, Layout: []any{layout}}
				off := &batch.Batch{InputIDs: ids, SeqOffsets: []int32{0}, SeqQueryLens: []int32{int32(n)}}
				for li := range c.NumLayers {
					am, aa := merged.Layers[li].Attention, adapted.Layers[li].Attention
					// Same array for q, k and v (fused path) and separate arrays.
					for _, k := range []*mlx.Array{x, mlx.MulScalar(x, 1)} {
						want := am.forward(x, k, k, off, nil, nil, nil).AsType(mlx.DTypeFloat32).Floats()
						got := aa.forward(x, k, k, on, nil, nil, nil).AsType(mlx.DTypeFloat32).Floats()
						base := aa.forward(x, k, k, off, nil, nil, nil).AsType(mlx.DTypeFloat32).Floats()
						shift, diff := maxAbsDiff(want, base), maxAbsDiff(got, want)
						if shift < 0.05 {
							t.Fatalf("layer %d: adapter barely moves the attention output (%.4f)", li, shift)
						}
						if diff > 0.03*shift+0.01 {
							t.Fatalf("layer %d, %d tokens: side path differs from merged weights by %.4f (adapter shift %.4f)", li, n, diff, shift)
						}
					}
				}
			}
		})
	})
}

func TestLoRAMixedRows(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			c := tinyOQConfig()
			tensors := tinyPublisherTensors(c, 1, 0.15)
			adapted := loadTiny(t, c, tensors)
			if err := adapted.attachLoRA("pi", tinyLoRA(c, 4, 7, 0.2), 8); err != nil {
				t.Fatal(err)
			}
			layout, _, _ := adapted.AdapterLayout("pi")
			ids := tinyPrompt[:6]
			two := func(l []any) []float32 {
				b := &batch.Batch{
					InputIDs:   mlx.FromValues(append(slices.Clone(ids), ids...), 2, len(ids)),
					SeqOffsets: []int32{0, 0}, SeqQueryLens: []int32{int32(len(ids)), int32(len(ids))},
					Layout: l,
				}
				hidden, _ := adapted.Forward(b, nil)
				return adapted.Unembed(hidden).AsType(mlx.DTypeFloat32).Floats()
			}
			half := len(ids) * c.UnpaddedVocab
			off, on, mixed := two(nil), two([]any{layout, layout}), two([]any{layout, nil})
			if slices.Equal(off[:half], on[:half]) {
				t.Fatal("adapter rows match plain rows")
			}
			if !slices.Equal(mixed[half:], off[half:]) {
				t.Errorf("plain row in a mixed batch changed (max diff %g)", maxAbsDiff(mixed[half:], off[half:]))
			}
			if d := maxAbsDiff(mixed[:half], on[:half]); d > 1e-2 {
				t.Errorf("adapter row in a mixed batch differs from an all-adapter batch by %g", d)
			}
		})
	})
}

// The runner keeps loaded arrays alive through mlx.Collect, which walks only
// exported fields: every adapter array must be reachable that way.
func TestLoRAArraysSurviveTheLoadScope(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			c := tinyOQConfig()
			m := loadTiny(t, c, tinyPublisherTensors(c, 1, 0.15))
			before := len(mlx.Collect(m))
			if err := m.attachLoRA("pi", tinyLoRA(c, 4, 7, 0.2), 8); err != nil {
				t.Fatal(err)
			}
			// 4 pairs (8 arrays) per layer plus the fused q/k/v A per layer.
			if got, want := len(mlx.Collect(m))-before, c.NumLayers*9; got != want {
				t.Fatalf("mlx.Collect sees %d adapter arrays, want %d", got, want)
			}
		})
	})
}

func TestLoRAShapeMismatchRejected(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			c := tinyOQConfig()
			m := loadTiny(t, c, tinyPublisherTensors(c, 1, 0.15))
			lora := tinyLoRA(c, 4, 7, 0.2)
			lora["blk.0.attn_q.weight.lora_a"] = loraTensor{rows: 4, cols: 3, values: make([]float32, 12)}
			if err := m.attachLoRA("pi", lora, 8); err == nil {
				t.Fatal("mismatched adapter accepted")
			}
		})
	})
}

// writeLoRAGGUF writes a minimal llama.cpp-style adapter GGUF (F16 tensors).
func writeLoRAGGUF(t *testing.T, path string, tensors map[string]loraTensor, alpha float32) {
	t.Helper()
	var buf []byte
	u32 := func(v uint32) { buf = binary.LittleEndian.AppendUint32(buf, v) }
	u64 := func(v uint64) { buf = binary.LittleEndian.AppendUint64(buf, v) }
	str := func(s string) { u64(uint64(len(s))); buf = append(buf, s...) }
	names := make([]string, 0, len(tensors))
	for k := range tensors {
		names = append(names, k)
	}
	slices.Sort(names)
	buf = append(buf, "GGUF"...)
	u32(3)
	u64(uint64(len(names)))
	u64(3)
	str("general.architecture")
	u32(8)
	str("inkling2_loop")
	str("adapter.type")
	u32(8)
	str("lora")
	str("adapter.lora.alpha")
	u32(6)
	u32(math.Float32bits(alpha))
	var data []byte
	for _, n := range names {
		tt := tensors[n]
		str(n)
		u32(2)
		u64(uint64(tt.cols))
		u64(uint64(tt.rows))
		u32(1)
		u64(uint64(len(data)))
		for _, v := range tt.values {
			data = binary.LittleEndian.AppendUint16(data, floatToHalf(v))
		}
		for len(data)%32 != 0 {
			data = append(data, 0)
		}
	}
	for len(buf)%32 != 0 {
		buf = append(buf, 0)
	}
	buf = append(buf, data...)
	if err := os.WriteFile(path, buf, 0o644); err != nil {
		t.Fatal(err)
	}
}

func floatToHalf(f float32) uint16 {
	b := math.Float32bits(f)
	sign := uint16(b>>16) & 0x8000
	exp := int32(b>>23&0xff) - 127 + 15
	mant := b & 0x7fffff
	switch {
	case exp <= 0:
		return sign
	case exp >= 31:
		return sign | 0x7c00
	}
	// Round to nearest even.
	h := uint32(exp)<<10 | mant>>13
	rem := mant & 0x1fff
	if rem > 0x1000 || (rem == 0x1000 && h&1 == 1) {
		h++
	}
	return sign | uint16(h)
}

func TestLoRAGGUFRoundTrip(t *testing.T) {
	c := tinyOQConfig()
	want := tinyLoRA(c, 4, 3, 0.2)
	path := filepath.Join(t.TempDir(), "lora.gguf")
	writeLoRAGGUF(t, path, want, 8)
	got, alpha, err := readLoRAGGUF(path)
	if err != nil {
		t.Fatal(err)
	}
	if alpha != 8 || len(got) != len(want) {
		t.Fatalf("alpha %v, %d tensors; want 8, %d", alpha, len(got), len(want))
	}
	for k, w := range want {
		g := got[k]
		if g.rows != w.rows || g.cols != w.cols {
			t.Fatalf("%s: shape %dx%d, want %dx%d", k, g.rows, g.cols, w.rows, w.cols)
		}
		for i := range w.values {
			if math.Abs(float64(g.values[i]-w.values[i])) > 1e-3*math.Max(1, math.Abs(float64(w.values[i]))) {
				t.Fatalf("%s[%d] = %v, want %v", k, i, g.values[i], w.values[i])
			}
		}
	}
	for _, v := range []float32{0, 1, -2.5, 6.2e-5, 65504} {
		if back := halfToFloat(floatToHalf(v)); math.Abs(float64(back-v)) > 1e-3*math.Max(1e-4, math.Abs(float64(v))) {
			t.Errorf("half round trip %v -> %v", v, back)
		}
	}
}

// TestPiAdapterFiles checks the downloaded harness-hub adapters when present:
// the preview (effort none) and the final pi-adapted (effort high).
func TestPiAdapterFiles(t *testing.T) {
	home, _ := os.UserHomeDir()
	for _, rel := range []string{
		"models/Inkling-2-Mini-pi-lora/Inkling-2-Mini-pi-lora-F16.gguf",
		"models/Inkling-2-Mini-pi-adapted-lora/Inkling-2-Mini-pi-adapted-lora-F16.gguf",
	} {
		path := filepath.Join(home, rel)
		if _, err := os.Stat(path); err != nil {
			t.Logf("%s not downloaded", rel)
			continue
		}
		tensors, alpha, err := readLoRAGGUF(path)
		if err != nil {
			t.Fatal(err)
		}
		if alpha != 64 || len(tensors) != 192 {
			t.Fatalf("%s: alpha %v, %d tensors; want 64, 192", rel, alpha, len(tensors))
		}
		q := tensors["blk.5.attn_q.weight.lora_b"]
		if q.rows != 3072 || q.cols != 32 {
			t.Fatalf("%s: blk.5 q lora_b is %dx%d, want 3072x32", rel, q.rows, q.cols)
		}
		var sum float64
		for _, v := range q.values {
			sum += math.Abs(float64(v))
		}
		if sum == 0 || math.IsNaN(sum) {
			t.Fatalf("%s: blk.5 q lora_b sum |v| = %v", rel, sum)
		}
	}
}

// TestPiBlendFiles checks the rank-64 low/medium blends of the two Pi
// adapters (runs/lora_blend.py) when present.
func TestPiBlendFiles(t *testing.T) {
	home, _ := os.UserHomeDir()
	for _, name := range []string{"pi-low-linear", "pi-low-ties", "pi-medium-linear", "pi-medium-ties"} {
		path := filepath.Join(home, "models/Inkling-2-Mini-pi-blends", name+".gguf")
		if _, err := os.Stat(path); err != nil {
			t.Logf("%s not built", name)
			continue
		}
		tensors, alpha, err := readLoRAGGUF(path)
		if err != nil {
			t.Fatal(err)
		}
		q := tensors["blk.5.attn_q.weight.lora_b"]
		a := tensors["blk.5.attn_q.weight.lora_a"]
		if alpha != 64 || len(tensors) != 192 || q.rows != 3072 || q.cols != 64 || a.rows != 64 {
			t.Fatalf("%s: alpha %v, %d tensors, q B %dx%d A rows %d", name, alpha, len(tensors), q.rows, q.cols, a.rows)
		}
	}
}

// TestLoRATwoAdapters loads two adapters into one model: each row runs only
// the adapter it names, a batch mixing them matches each one run alone, and
// the second adapter leaves plain rows bit-identical.
func TestLoRATwoAdapters(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			c := tinyOQConfig()
			tensors := tinyPublisherTensors(c, 1, 0.15)
			plain := loadTiny(t, c, tensors)
			m := loadTiny(t, c, tensors)
			if err := m.attachLoRA("pi", tinyLoRA(c, 4, 7, 0.2), 8); err != nil {
				t.Fatal(err)
			}
			// A different rank on purpose (blends are rank 64 over rank 32 parents).
			if err := m.attachLoRA("pi-preview", tinyLoRA(c, 8, 11, 0.2), 16); err != nil {
				t.Fatal(err)
			}
			if err := m.attachLoRA("pi", tinyLoRA(c, 4, 7, 0.2), 8); err == nil {
				t.Fatal("duplicate adapter name accepted")
			}
			la, sa, err := m.AdapterLayout("pi")
			if err != nil {
				t.Fatal(err)
			}
			lb, sb, err := m.AdapterLayout("pi-preview")
			if err != nil {
				t.Fatal(err)
			}
			if sa == sb {
				t.Fatal("two adapters share a prefix-cache salt")
			}
			if want, got := tinyLogits(t, plain, tinyPrompt, nil, 0), tinyLogits(t, m, tinyPrompt, nil, 0); !slices.Equal(got, want) {
				t.Fatalf("two adapters loaded but off changed the logits (max diff %g)", maxAbsDiff(got, want))
			}
			ids := tinyPrompt[:6]
			two := func(l []any) []float32 {
				b := &batch.Batch{
					InputIDs:   mlx.FromValues(append(slices.Clone(ids), ids...), 2, len(ids)),
					SeqOffsets: []int32{0, 0}, SeqQueryLens: []int32{int32(len(ids)), int32(len(ids))},
					Layout: l,
				}
				hidden, _ := m.Forward(b, nil)
				return m.Unembed(hidden).AsType(mlx.DTypeFloat32).Floats()
			}
			half := len(ids) * c.UnpaddedVocab
			aa, bb, ab := two([]any{la, la}), two([]any{lb, lb}), two([]any{la, lb})
			if slices.Equal(aa[:half], bb[:half]) {
				t.Fatal("the two adapters give the same logits")
			}
			if d := maxAbsDiff(ab[:half], aa[:half]); d > 1e-2 {
				t.Errorf("row naming pi differs from an all-pi batch by %g", d)
			}
			if d := maxAbsDiff(ab[half:], bb[half:]); d > 1e-2 {
				t.Errorf("row naming pi-preview differs from an all-pi-preview batch by %g", d)
			}
		})
	})
}

func TestParseLoRASpec(t *testing.T) {
	got, err := parseLoRASpec(" pi=/a/b.gguf , pi-preview=/c d/e.gguf,")
	if err != nil || len(got) != 2 || got[0] != (loraSpecEntry{"pi", "/a/b.gguf"}) || got[1] != (loraSpecEntry{"pi-preview", "/c d/e.gguf"}) {
		t.Fatalf("got %v, %v", got, err)
	}
	for _, bad := range []string{"pi", "=x", "pi=", "pi=a,pi=b", ","} {
		if _, err := parseLoRASpec(bad); err == nil {
			t.Errorf("%q accepted", bad)
		}
	}
}

// tinyLoRASix adds the gate and relative projections to tinyLoRA's q, k, v
// and output (a PEFT "all-linear" adapter's attention part).
func tinyLoRASix(c textConfig, rank int, seed uint64, scale float32) map[string]loraTensor {
	out := tinyLoRA(c, rank, seed, scale)
	r := rand.New(rand.NewPCG(seed+1, seed^0x51))
	gen := func(rows, cols int) loraTensor {
		v := make([]float32, rows*cols)
		for i := range v {
			v[i] = scale * float32(r.NormFloat64())
		}
		return loraTensor{rows: rows, cols: cols, values: v}
	}
	for i := range c.NumLayers {
		dim, heads := c.HeadDim, c.Heads
		if slices.Contains(c.LocalLayers, i) {
			dim, heads = c.LocalHeadDim, c.LocalHeads
		}
		h := c.HiddenSize
		for _, t := range []struct {
			name string
			out  int
		}{{"attn_gate", dim * heads}, {"attn_rel", heads * c.RelativeDim}} {
			base := fmt.Sprintf("blk.%d.%s.weight.lora_", i, t.name)
			out[base+"a"] = gen(rank, h)
			out[base+"b"] = gen(t.out, rank)
		}
	}
	return out
}

// All six attention projections (q, k, v, output, gate, relative) through the
// side path match merged weights, layer by layer.
func TestLoRASixProjectionsMatchMerged(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			c := tinyOQConfig()
			tensors := tinyPublisherTensors(c, 1, 0.15)
			lora := tinyLoRASix(c, 4, 9, 0.2)
			const alpha = 8
			merged := loadTiny(t, c, mergeLoRA(c, tensors, lora, alpha))
			adapted := loadTiny(t, c, tensors)
			if err := adapted.attachLoRA("ft", lora, alpha); err != nil {
				t.Fatal(err)
			}
			layout, _, _ := adapted.AdapterLayout("ft")
			g := tensorGen{rand.New(rand.NewPCG(4, 6))}
			for _, n := range []int{1, 5} {
				x := g.normal(mlx.DTypeBFloat16, 1, 0, 1, n, c.HiddenSize)
				ids := mlx.Zeros(mlx.DTypeInt32, 1, n)
				on := &batch.Batch{InputIDs: ids, SeqOffsets: []int32{0}, SeqQueryLens: []int32{int32(n)}, Layout: []any{layout}}
				off := &batch.Batch{InputIDs: ids, SeqOffsets: []int32{0}, SeqQueryLens: []int32{int32(n)}}
				for li := range c.NumLayers {
					am, aa := merged.Layers[li].Attention, adapted.Layers[li].Attention
					for _, k := range []*mlx.Array{x, mlx.MulScalar(x, 1)} {
						want := am.forward(x, k, k, off, nil, nil, nil).AsType(mlx.DTypeFloat32).Floats()
						got := aa.forward(x, k, k, on, nil, nil, nil).AsType(mlx.DTypeFloat32).Floats()
						base := aa.forward(x, k, k, off, nil, nil, nil).AsType(mlx.DTypeFloat32).Floats()
						shift, diff := maxAbsDiff(want, base), maxAbsDiff(got, want)
						if shift < 0.05 {
							t.Fatalf("layer %d: adapter barely moves the attention output (%.4f)", li, shift)
						}
						if diff > 0.03*shift+0.01 {
							t.Fatalf("layer %d, %d tokens: side path differs from merged weights by %.4f (shift %.4f)", li, n, diff, shift)
						}
					}
				}
			}
		})
	})
}

// writePEFT writes GGUF-named attention tensors as a PEFT directory under
// the checkpoint's module names (F32), plus optional extra tensors.
func writePEFT(t *testing.T, dir string, lora map[string]loraTensor, rank int, alpha float64, extra map[string]loraTensor) {
	t.Helper()
	back := map[string]string{"attn_q": "wq_du", "attn_k": "wk_dv", "attn_v": "wv_dv", "attn_output": "wo_ud",
		"attn_gate": "gate_attn", "attn_rel": "wr_du"}
	header := map[string]any{}
	var data []byte
	add := func(name string, tt loraTensor, shape []int) {
		start := len(data)
		for _, v := range tt.values {
			data = binary.LittleEndian.AppendUint32(data, math.Float32bits(v))
		}
		header[name] = map[string]any{"dtype": "F32", "shape": shape, "data_offsets": []int{start, len(data)}}
	}
	keys := make([]string, 0, len(lora))
	for k := range lora {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	for _, k := range keys {
		var layer int
		var g, ab string
		parts := strings.Split(k, ".") // blk N name weight lora_x
		fmt.Sscanf(parts[1], "%d", &layer)
		g, ab = parts[2], strings.ToUpper(strings.TrimPrefix(parts[4], "lora_"))
		add(fmt.Sprintf("base_model.model.language_model.layers.%d.attn.%s.lora_%s.weight", layer, back[g], ab),
			lora[k], []int{lora[k].rows, lora[k].cols})
	}
	for k, v := range extra {
		add(k, v, []int{1, v.rows, v.cols})
	}
	h, _ := json.Marshal(header)
	file := binary.LittleEndian.AppendUint64(nil, uint64(len(h)))
	file = append(append(file, h...), data...)
	if err := os.WriteFile(filepath.Join(dir, "adapter_model.safetensors"), file, 0o644); err != nil {
		t.Fatal(err)
	}
	cfg, _ := json.Marshal(map[string]any{"peft_type": "LORA", "r": rank, "lora_alpha": alpha, "target_modules": "all-linear"})
	if err := os.WriteFile(filepath.Join(dir, "adapter_config.json"), cfg, 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestPEFTAdapterRoundTrip(t *testing.T) {
	c := tinyOQConfig()
	want := tinyLoRASix(c, 4, 3, 0.2)
	dir := t.TempDir()
	writePEFT(t, dir, want, 4, 8, nil)
	if !isPEFTPath(dir) || !isPEFTPath(filepath.Join(dir, "adapter_model.safetensors")) || isPEFTPath("x.gguf") {
		t.Fatal("isPEFTPath")
	}
	got, alpha, err := readPEFTAdapter(dir)
	if err != nil {
		t.Fatal(err)
	}
	if alpha != 8 || len(got) != len(want) {
		t.Fatalf("alpha %v, %d tensors; want 8, %d", alpha, len(got), len(want))
	}
	for k, w := range want {
		if g := got[k]; g.rows != w.rows || g.cols != w.cols || !slices.Equal(g.values, w.values) {
			t.Fatalf("%s did not round-trip", k)
		}
	}
	// An incomplete expert adapter is refused, never applied half-way.
	dir2 := t.TempDir()
	writePEFT(t, dir2, want, 4, 8, map[string]loraTensor{
		"language_model.layers.0.mlp.experts.w1.lora_A.weight": {rows: 4, cols: c.HiddenSize, values: make([]float32, 4*c.HiddenSize)},
	})
	ex, err := peftExpertTensors(dir2)
	if err != nil || len(ex) != 1 || ex[0]["w1"]["A"].Shape[0] != 1 {
		t.Fatalf("peftExpertTensors: %v %v", ex, err)
	}
	t.Setenv("OLLAMA_INKLING_LORA", "ft="+dir2)
	m := &targetModel{config: c}
	if err := m.loadLoRAFromEnv(); err == nil || !strings.Contains(err.Error(), "expert adapter layer 0: missing") {
		t.Fatalf("expert adapter accepted: %v", err)
	}
}

// TestFinetuneAdapterFile checks the downloaded v3.1 finetune adapter, when present.
func TestFinetuneAdapterFile(t *testing.T) {
	home, _ := os.UserHomeDir()
	dir := filepath.Join(home, "models/Inkling-2-Mini-finetune-v3.1-lora")
	if _, err := os.Stat(filepath.Join(dir, "adapter_model.safetensors")); err != nil {
		t.Skip("finetune adapter not copied")
	}
	got, alpha, err := readPEFTAdapter(dir)
	if err != nil {
		t.Fatal(err)
	}
	if alpha != 32 || len(got) != 24*6*2 {
		t.Fatalf("alpha %v, %d attention tensors; want 32, %d", alpha, len(got), 24*6*2)
	}
	want := map[string][2]int{"attn_q": {3072, 2304}, "attn_k": {1024, 2304}, "attn_v": {1024, 2304},
		"attn_output": {2304, 3072}, "attn_gate": {3072, 2304}, "attn_rel": {384, 2304}}
	for g, ws := range want {
		a, b := got["blk.7."+g+".weight.lora_a"], got["blk.7."+g+".weight.lora_b"]
		if a.rows != 32 || a.cols != ws[1] || b.rows != ws[0] || b.cols != 32 {
			t.Fatalf("%s: A %dx%d B %dx%d", g, a.rows, a.cols, b.rows, b.cols)
		}
	}
	ex, err := peftExpertTensors(dir)
	if err != nil || len(ex) != 24 {
		t.Fatalf("expert layers %d: %v", len(ex), err)
	}
	if s := ex[3]["w1"]["B"].Shape; !slices.Equal(s, []int{128, 1152, 32}) {
		t.Fatalf("w1 B shape %v", s)
	}
}
