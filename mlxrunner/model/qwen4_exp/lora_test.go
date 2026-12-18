package qwen4_exp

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
	"github.com/ollama/ollama/mlxrunner/nn"
)

// randLoRA builds random PEFT modules for every Gated DeltaNet projection of
// m's main layers (the tiny fixture has no QSA layers; qsa side paths are
// checked on their own below).
func randLoRA(m *Model, rank int, seed uint64, mag float64, scale float32) *peftAdapter {
	r := rand.New(rand.NewPCG(seed, 99))
	mat := func(rows, cols int, s float64) loraTensor {
		v := make([]float32, rows*cols)
		for i := range v {
			v[i] = float32(r.NormFloat64() * s)
		}
		return loraTensor{rows: rows, cols: cols, values: v}
	}
	ad := &peftAdapter{modules: map[string]*loraModule{}, scale: scale}
	H := int(m.HiddenSize)
	value := int(m.LinearNumValueHeads * m.LinearValueHeadDim)
	for i, l := range m.Layers {
		a := l.Linear
		for _, t := range []struct {
			proj    string
			in, out int
		}{
			{"in_proj_qkv", H, int(a.QKV.OutputDim())},
			{"in_proj_z", H, int(a.Z.OutputDim())},
			{"in_proj_b", H, int(a.B.OutputDim())},
			{"in_proj_a", H, int(a.A.OutputDim())},
			{"out_proj", value, int(a.Out.OutputDim())},
		} {
			ad.modules[fmt.Sprintf("%d.linear_attn.%s", i, t.proj)] = &loraModule{
				A: mat(rank, t.in, 1/math.Sqrt(float64(t.in))),
				B: mat(t.out, rank, mag),
			}
		}
	}
	return ad
}

// mergeInto returns lin with s·B·A folded into its float weight.
func mergeInto(lin nn.LinearLayer, mod *loraModule, scale float32) nn.LinearLayer {
	w := lin.(*nn.Linear).Weight
	a := mlx.FromValues(mod.A.values, mod.A.rows, mod.A.cols)
	b := mlx.FromValues(mod.B.values, mod.B.rows, mod.B.cols)
	merged := w.AsType(mlx.DTypeFloat32).Add(mlx.MulScalar(b.Matmul(a), scale)).AsType(w.DType())
	return nn.NewLinear(merged, nil)
}

func oneRow(n int) *batch.Batch {
	return &batch.Batch{InputIDs: mlx.Zeros(mlx.DTypeInt32, 1, n), SeqOffsets: []int32{0}, SeqQueryLens: []int32{int32(n)}}
}

func floats(a *mlx.Array) []float32 { return a.AsType(mlx.DTypeFloat32).Floats() }

func TestQwen4LoRAOffIsBitIdentical(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		f := tinyFixture(t, dir)
		plain := f.fullModel(t, nil)
		adapted := f.fullModel(t, nil)
		if err := adapted.attachLoRA("pi", randLoRA(adapted, 4, 7, 0.05, 1)); err != nil {
			t.Fatal(err)
		}
		_, want := greedy(plain, tinyPrompt(), 6)
		_, got := greedy(adapted, tinyPrompt(), 6)
		for i := range want {
			if !slices.Equal(got[i], want[i]) {
				t.Fatalf("forward %d: adapter loaded but off changed the logits", i)
			}
		}
	})
}

// Each Gated DeltaNet layer with the side path matches the same layer with
// the adapter merged into its weights (BF16 tolerance), on the separate and
// the FUSE-merged projections.
func TestQwen4LoRAMatchesMergedDeltaNet(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		f := tinyFixture(t, dir)
		m := f.fullModel(t, nil)
		const scale = 2
		ad := randLoRA(m, 4, 7, 0.05, scale)
		merged := f.fullModel(t, nil)
		for i, l := range merged.Layers {
			a := l.Linear
			key := func(p string) *loraModule { return ad.modules[fmt.Sprintf("%d.linear_attn.%s", i, p)] }
			a.QKV, a.Z = mergeInto(a.QKV, key("in_proj_qkv"), scale), mergeInto(a.Z, key("in_proj_z"), scale)
			a.B, a.A = mergeInto(a.B, key("in_proj_b"), scale), mergeInto(a.A, key("in_proj_a"), scale)
			a.Out = mergeInto(a.Out, key("out_proj"), scale)
		}
		if err := m.attachLoRA("pi", ad); err != nil {
			t.Fatal(err)
		}
		layout, salt, err := m.AdapterLayout("pi")
		if err != nil || salt&(1<<31) == 0 {
			t.Fatalf("AdapterLayout: %v salt %#x", err, salt)
		}
		if _, _, err := m.AdapterLayout("nope"); err == nil {
			t.Fatal("unknown adapter accepted")
		}
		g := rand.New(rand.NewPCG(3, 5))
		for _, n := range []int{1, 3, 9} {
			v := make([]float32, n*f.hidden)
			for i := range v {
				v[i] = float32(g.NormFloat64())
			}
			x := mlx.FromValues(v, 1, n, f.hidden).AsType(mlx.DTypeBFloat16)
			off, on := oneRow(n), oneRow(n)
			on.Layout = []any{layout}
			for li := range m.Layers {
				want := floats(merged.Layers[li].Linear.Forward(x, off, nil, m.Config))
				got := floats(m.Layers[li].Linear.Forward(x, on, nil, m.Config))
				base := floats(m.Layers[li].Linear.Forward(x, off, nil, m.Config))
				shift, diff := maxAbsDiff(want, base), maxAbsDiff(got, want)
				if shift < 1e-3 {
					t.Fatalf("layer %d: adapter barely moves the output (%g)", li, shift)
				}
				if diff > 0.05*shift+1e-3 {
					t.Fatalf("layer %d, %d tokens: side path differs from merged weights by %g (shift %g)", li, n, diff, shift)
				}
			}
		}
	})
}

// With the adapter on, the FUSE-merged DeltaNet projections give the
// separate projections' logits bit for bit (the side path is added after the
// merged matmul's slices), and a request without the adapter is unchanged.
func TestQwen4LoRAFusedMatchesUnfused(t *testing.T) {
	prev := hcMetalKernels
	hcMetalKernels = false
	defer func() { hcMetalKernels = prev }()
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		f := tinyFixture(t, dir)
		if f.hidden%64 != 0 {
			t.Skipf("fixture hidden %d is not a multiple of 64", f.hidden)
		}
		run := func(m *Model, layout any) [][]float32 {
			r := newLMRun(m)
			defer r.free()
			ids := tinyPrompt()
			for step := range 5 {
				out := mlx.ScopedEval(func() []*mlx.Array {
					b := &batch.Batch{InputIDs: mlx.FromValues(ids, 1, len(ids)), SeqOffsets: []int32{int32(r.pos)}, SeqQueryLens: []int32{int32(len(ids))}}
					if layout != nil {
						b.Layout = []any{layout}
					}
					hidden, _ := m.Forward(b, cache.Layers(r.caches))
					return []*mlx.Array{m.Unembed(hidden).AsType(mlx.DTypeFloat32)}
				})
				r.pos += len(ids)
				lg := out[0].Floats()
				r.logits = append(r.logits, lg)
				next := argmaxRows(lg, len(ids))
				ids = next[len(next)-1:]
				if step == 2 {
					ids = []int32{ids[0], 5, 9} // a 3-row verify-sized forward
				}
			}
			return r.logits
		}
		var logits [2][][]float32
		var plain [2][][]float32
		for i, merge := range []bool{false, true} {
			m := f.fullModel(t, nil)
			quantizeLinearAttention(t, m, merge)
			if err := m.attachLoRA("pi", randLoRA(m, 4, 7, 0.05, 1)); err != nil {
				t.Fatal(err)
			}
			layout, _, _ := m.AdapterLayout("pi")
			logits[i] = run(m, layout)
			plain[i] = run(m, nil)
		}
		for s := range logits[0] {
			if !slices.Equal(logits[0][s], logits[1][s]) {
				t.Fatalf("forward %d: fused and unfused adapted logits differ (max %g)", s, maxAbsDiff(logits[0][s], logits[1][s]))
			}
			if !slices.Equal(plain[0][s], plain[1][s]) {
				t.Fatalf("forward %d: fused and unfused plain logits differ", s)
			}
			if slices.Equal(logits[1][s], plain[1][s]) {
				t.Fatalf("forward %d: adapter changed nothing", s)
			}
		}
	})
}

func TestQwen4LoRAMixedRowsAndTwoAdapters(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		f := tinyFixture(t, dir)
		m := f.fullModel(t, nil)
		if err := m.attachLoRA("flagship", randLoRA(m, 4, 7, 0.05, 1)); err != nil {
			t.Fatal(err)
		}
		if err := m.attachLoRA("kl-dpop", randLoRA(m, 8, 9, 0.05, 1)); err != nil {
			t.Fatal(err)
		}
		if err := m.attachLoRA("flagship", randLoRA(m, 4, 7, 0.05, 1)); err == nil {
			t.Fatal("duplicate name accepted")
		}
		la, sa, _ := m.AdapterLayout("flagship")
		lb, sb, _ := m.AdapterLayout("kl-dpop")
		if sa == sb {
			t.Fatal("two adapters share a salt")
		}
		ids := tinyPrompt()[:6]
		two := func(l []any) []float32 {
			out := mlx.ScopedEval(func() []*mlx.Array {
				b := &batch.Batch{
					InputIDs:   mlx.FromValues(append(slices.Clone(ids), ids...), 2, len(ids)),
					SeqOffsets: []int32{0, 0}, SeqQueryLens: []int32{int32(len(ids)), int32(len(ids))},
					Layout: l,
				}
				hidden, _ := m.Forward(b, nil)
				return []*mlx.Array{m.Unembed(hidden).AsType(mlx.DTypeFloat32)}
			})
			return out[0].Floats()
		}
		half := len(ids) * tinyVocab
		off, aa, bb := two(nil), two([]any{la, la}), two([]any{lb, lb})
		mixed, ab := two([]any{la, nil}), two([]any{la, lb})
		if slices.Equal(off[:half], aa[:half]) || slices.Equal(aa[:half], bb[:half]) {
			t.Fatal("adapters do not change the logits")
		}
		if !slices.Equal(mixed[half:], off[half:]) {
			t.Errorf("plain row in a mixed batch changed (max %g)", maxAbsDiff(mixed[half:], off[half:]))
		}
		if d := maxAbsDiff(mixed[:half], aa[:half]); d > 1e-2 {
			t.Errorf("adapter row in a mixed batch differs by %g", d)
		}
		if d := maxAbsDiff(ab[half:], bb[half:]); d > 1e-2 {
			t.Errorf("kl-dpop row next to a flagship row differs by %g", d)
		}
	})
}

// The QSA side paths (q, k, v through one shared A, and o) match merged
// projections at Qwen 4's real widths.
func TestQwen4QSALoRAMatchesMerged(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		r := rand.New(rand.NewPCG(21, 22))
		const H, rank, scale = 256, 8, 1.5
		dense := func(rows, cols int, s float64) []float32 {
			v := make([]float32, rows*cols)
			for i := range v {
				v[i] = float32(r.NormFloat64() * s)
			}
			return v
		}
		lin := func(out, in int) nn.LinearLayer {
			return nn.NewLinear(mlx.FromValues(dense(out, in, 1/math.Sqrt(float64(in))), out, in).AsType(mlx.DTypeBFloat16), nil)
		}
		mods := map[string]*loraModule{}
		pairs := map[string]*loraPair{}
		for _, p := range []struct {
			name    string
			in, out int
		}{{"q", H, 512}, {"k", H, 64}, {"v", H, 64}, {"o", 256, H}} {
			mod := &loraModule{A: loraTensor{rank, p.in, dense(rank, p.in, 0.1)}, B: loraTensor{p.out, rank, dense(p.out, rank, 0.1)}}
			mods[p.name] = mod
			A := mlx.FromValues(mod.A.values, rank, p.in).Transpose(1, 0).AsType(mlx.DTypeBFloat16)
			B := mlx.MulScalar(mlx.FromValues(mod.B.values, p.out, rank), scale).Transpose(1, 0).AsType(mlx.DTypeBFloat16)
			pairs[p.name] = &loraPair{A: mlx.Contiguous(A, false), B: mlx.Contiguous(B, false)}
		}
		ls := qsaLoRAs{{id: 1, In: newSharedInput(pairs["q"], pairs["k"], pairs["v"]), Out: pairs["o"]}}
		qp, kp, vp, op := lin(512, H), lin(64, H), lin(64, H), lin(H, 256)
		x := mlx.FromValues(dense(3, H, 1), 1, 3, H).AsType(mlx.DTypeBFloat16)
		xo := mlx.FromValues(dense(3, 256, 1), 1, 3, 256).AsType(mlx.DTypeBFloat16)
		on := oneRow(3)
		on.Layout = []any{adapterLayout{id: 1}}
		q, k, v := ls.applyInputs(x, qp.Forward(x), kp.Forward(x), vp.Forward(x), on)
		o := ls.applyOutput(op.Forward(xo), xo, on)
		for _, c := range []struct {
			name      string
			got, base *mlx.Array
			lin       nn.LinearLayer
			in        *mlx.Array
		}{{"q", q, qp.Forward(x), qp, x}, {"k", k, kp.Forward(x), kp, x}, {"v", v, vp.Forward(x), vp, x}, {"o", o, op.Forward(xo), op, xo}} {
			want := floats(mergeInto(c.lin, mods[c.name], scale).Forward(c.in))
			got, base := floats(c.got), floats(c.base)
			shift, diff := maxAbsDiff(want, base), maxAbsDiff(got, want)
			if shift < 1e-3 || diff > 0.05*shift+1e-3 {
				t.Fatalf("%s: shift %g diff %g", c.name, shift, diff)
			}
		}
		// Rows without the adapter skip it.
		q2, _, _ := ls.applyInputs(x, qp.Forward(x), kp.Forward(x), vp.Forward(x), oneRow(3))
		if !slices.Equal(floats(q2), floats(qp.Forward(x))) {
			t.Fatal("a row without the adapter changed")
		}
	})
}

func TestQwen4LoRAArraysSurviveTheLoadScope(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		f := tinyFixture(t, dir)
		m := f.fullModel(t, nil)
		before := len(mlx.Collect(m))
		if err := m.attachLoRA("pi", randLoRA(m, 4, 7, 0.05, 1)); err != nil {
			t.Fatal(err)
		}
		// Per layer: the shared A, four B and the out pair.
		if got, want := len(mlx.Collect(m))-before, len(m.Layers)*(1+4+2)+4*len(m.Layers); got != want {
			t.Fatalf("mlx.Collect sees %d adapter arrays, want %d", got, want)
		}
	})
}

func TestQwen4LoRAShapeAndKindRejected(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		f := tinyFixture(t, dir)
		m := f.fullModel(t, nil)
		ad := randLoRA(m, 4, 7, 0.05, 1)
		ad.modules["0.linear_attn.in_proj_z"].B = loraTensor{rows: 3, cols: 4, values: make([]float32, 12)}
		if err := m.attachLoRA("bad", ad); err == nil {
			t.Fatal("mismatched adapter accepted")
		}
		ad = randLoRA(m, 4, 7, 0.05, 1)
		ad.modules["1.self_attn.q_proj"] = ad.modules["1.linear_attn.in_proj_z"]
		if err := m.attachLoRA("bad", ad); err == nil {
			t.Fatal("self_attn module on a DeltaNet layer accepted")
		}
		if len(m.adapters) != 0 || len(m.Layers[0].Linear.LoRA) != 0 {
			t.Fatal("a rejected adapter left side paths installed")
		}
	})
}

// writePEFT writes ad as a PEFT directory (F32 safetensors), as the
// published adapters are.
func writePEFT(t *testing.T, dir string, ad *peftAdapter, rank int, alpha float64) {
	t.Helper()
	header := map[string]any{"__metadata__": map[string]string{"format": "pt"}}
	var data []byte
	keys := make([]string, 0, len(ad.modules))
	for k := range ad.modules {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	for _, k := range keys {
		mod := ad.modules[k]
		var layer int
		var kind, proj string
		fmt.Sscanf(k, "%d", &layer)
		rest := k[len(fmt.Sprint(layer))+1:]
		for i := range rest {
			if rest[i] == '.' {
				kind, proj = rest[:i], rest[i+1:]
				break
			}
		}
		for _, ab := range []struct {
			s string
			t loraTensor
		}{{"A", mod.A}, {"B", mod.B}} {
			name := fmt.Sprintf("base_model.model.model.language_model.layers.%d.%s.%s.lora_%s.weight", layer, kind, proj, ab.s)
			start := len(data)
			for _, v := range ab.t.values {
				data = binary.LittleEndian.AppendUint32(data, math.Float32bits(v))
			}
			header[name] = map[string]any{"dtype": "F32", "shape": []int{ab.t.rows, ab.t.cols}, "data_offsets": []int{start, len(data)}}
		}
	}
	h, _ := json.Marshal(header)
	file := binary.LittleEndian.AppendUint64(nil, uint64(len(h)))
	file = append(append(file, h...), data...)
	if err := os.WriteFile(filepath.Join(dir, "adapter_model.safetensors"), file, 0o644); err != nil {
		t.Fatal(err)
	}
	cfg, _ := json.Marshal(map[string]any{"peft_type": "LORA", "r": rank, "lora_alpha": alpha})
	if err := os.WriteFile(filepath.Join(dir, "adapter_config.json"), cfg, 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestQwen4PEFTRoundTrip(tt *testing.T) {
	dir, peft := tt.TempDir(), tt.TempDir()
	tt.Setenv("OLLAMA_QWEN4_LORA", "pi="+peft)
	mlxtest.Run(tt, func(t *mlxtest.T) {
		f := tinyFixture(t, dir)
		m := f.fullModel(t, nil)
		want := randLoRA(m, 4, 3, 0.05, 1)
		writePEFT(tt, peft, want, 4, 8)
		got, err := readPEFTAdapter(peft)
		if err != nil {
			t.Fatal(err)
		}
		if got.scale != 2 || len(got.modules) != len(want.modules) {
			t.Fatalf("scale %v, %d modules; want 2, %d", got.scale, len(got.modules), len(want.modules))
		}
		for k, w := range want.modules {
			g := got.modules[k]
			if g == nil || !slices.Equal(g.A.values, w.A.values) || !slices.Equal(g.B.values, w.B.values) {
				t.Fatalf("module %s did not round-trip", k)
			}
		}
		if err := m.loadLoRAFromEnv(); err != nil {
			t.Fatal(err)
		}
		if _, _, err := m.AdapterLayout("pi"); err != nil {
			t.Fatal(err)
		}
	})
}

// TestPiAgentAdapterFiles checks the downloaded jamesarslan Pi-Agent
// adapters against Qwen 4's real projection widths, when present.
func TestPiAgentAdapterFiles(t *testing.T) {
	home, _ := os.UserHomeDir()
	for _, variant := range []string{"flagship", "kl-dpop"} {
		dir := filepath.Join(home, "models/Qwen4-35B-A3B-Pi-Agent-LoRA", variant)
		if _, err := os.Stat(filepath.Join(dir, "adapter_model.safetensors")); err != nil {
			t.Logf("%s not downloaded", variant)
			continue
		}
		ad, err := readPEFTAdapter(dir)
		if err != nil {
			t.Fatal(err)
		}
		if ad.scale != 1 || len(ad.modules) != 190 {
			t.Fatalf("%s: scale %v, %d modules; want 1, 190", variant, ad.scale, len(ad.modules))
		}
		widths := map[string][2]int{ // in, out at Qwen4-35B-A3B's shapes
			"in_proj_qkv": {2048, 8192}, "in_proj_z": {2048, 4096}, "in_proj_b": {2048, 32}, "in_proj_a": {2048, 32},
			"out_proj": {4096, 2048}, "q_proj": {2048, 8192}, "k_proj": {2048, 512}, "v_proj": {2048, 512}, "o_proj": {4096, 2048},
		}
		var sum float64
		for k, mod := range ad.modules {
			var layer int
			var kind, proj string
			fmt.Sscanf(k, "%d", &layer)
			rest := k[len(fmt.Sprint(layer))+1:]
			for i := range rest {
				if rest[i] == '.' {
					kind, proj = rest[:i], rest[i+1:]
					break
				}
			}
			w, ok := widths[proj]
			if !ok || mod.A.rows != 16 || mod.A.cols != w[0] || mod.B.rows != w[1] {
				t.Fatalf("%s %s: A[%d,%d] B[%d,%d]", variant, k, mod.A.rows, mod.A.cols, mod.B.rows, mod.B.cols)
			}
			// Qwen 4: every fourth layer (3, 7, ...) is QSA, the rest DeltaNet.
			if (layer%4 == 3) != (kind == "self_attn") {
				t.Fatalf("%s %s: layer kind", variant, k)
			}
			for _, v := range mod.B.values {
				sum += math.Abs(float64(v))
			}
		}
		if sum == 0 || math.IsNaN(sum) {
			t.Fatalf("%s: sum |B| = %v", variant, sum)
		}
	}
}

// harness-hub/Qwen4-35B-A3B-pi-adapted: r32/α64 on the QSA layers' q/k/v/o only, F32.
func TestHarnessHubPiAdapterFile(t *testing.T) {
	home, _ := os.UserHomeDir()
	dir := filepath.Join(home, "models/Qwen4-35B-A3B-pi-adapted-lora")
	if _, err := os.Stat(filepath.Join(dir, "adapter_model.safetensors")); err != nil {
		t.Skip("harness-hub Pi adapter not downloaded")
	}
	ad, err := readPEFTAdapter(dir)
	if err != nil {
		t.Fatal(err)
	}
	if ad.scale != 2 || len(ad.modules) != 40 {
		t.Fatalf("scale %v, %d modules; want 2, 40", ad.scale, len(ad.modules))
	}
	widths := map[string][2]int{"q_proj": {2048, 8192}, "k_proj": {2048, 512}, "v_proj": {2048, 512}, "o_proj": {4096, 2048}}
	var sum float64
	for k, mod := range ad.modules {
		var layer int
		fmt.Sscanf(k, "%d", &layer)
		rest := k[len(fmt.Sprint(layer))+1:]
		kind, proj, _ := strings.Cut(rest, ".")
		w, ok := widths[proj]
		if kind != "self_attn" || layer%4 != 3 || !ok || mod.A.rows != 32 || mod.A.cols != w[0] || mod.B.rows != w[1] {
			t.Fatalf("%s: A[%d,%d] B[%d,%d]", k, mod.A.rows, mod.A.cols, mod.B.rows, mod.B.cols)
		}
		for _, v := range mod.B.values {
			sum += math.Abs(float64(v))
		}
	}
	if sum == 0 || math.IsNaN(sum) {
		t.Fatalf("sum |B| = %v", sum)
	}
}

func maxAbsDiff(a, b []float32) float64 {
	var m float64
	for i := range a {
		m = math.Max(m, math.Abs(float64(a[i])-float64(b[i])))
	}
	return m
}
