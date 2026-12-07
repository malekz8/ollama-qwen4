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
	"time"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
)

// expertFactor is one PEFT expert matrix, [dim0, rows, cols] F32.
type expertFactor struct {
	shape  [3]int
	values []float32
}

// loraFactorPEFT maps a factor to its PEFT module and A/B (no w1/w3 swap).
var loraFactorPEFT = [loraFactors][2]string{{"w1", "A"}, {"w1", "B"}, {"w3", "A"}, {"w3", "B"}, {"w2", "A"}, {"w2", "B"}}

func peftExpertKey(layer, f int) string {
	return fmt.Sprintf("base_model.model.language_model.layers.%d.mlp.experts.%s.lora_%s.weight", layer, loraFactorPEFT[f][0], loraFactorPEFT[f][1])
}

// finetuneLayout is the v3.1 finetune's sharing: A1, A3 and B2 shared.
var finetuneLayout = [loraFactors]bool{false, true, false, true, true, false}

// tinyExpertLoRA builds random expert LoRA matrices (PEFT shapes) for every
// layer; perExpert picks dim0 = experts or 1 per factor.
func tinyExpertLoRA(c textConfig, rank int, seed uint64, scale float32, perExpert [loraFactors]bool) map[string]expertFactor {
	r := rand.New(rand.NewPCG(seed, seed^0x77))
	D, I, E := c.HiddenSize, c.ExpertWidth, c.Experts
	out := map[string]expertFactor{}
	for layer := range c.NumLayers {
		for f := range loraFactors {
			dims := map[int][2]int{loraGateA: {rank, D}, loraGateB: {I, rank}, loraUpA: {rank, D}, loraUpB: {I, rank}, loraDownA: {rank, I}, loraDownB: {D, rank}}[f]
			d0 := 1
			if perExpert[f] {
				d0 = E
			}
			v := make([]float32, d0*dims[0]*dims[1])
			for i := range v {
				v[i] = scale * float32(r.NormFloat64())
			}
			out[peftExpertKey(layer, f)] = expertFactor{[3]int{d0, dims[0], dims[1]}, v}
		}
	}
	return out
}

// writeExpertPEFT writes a PEFT directory with GGUF-named attention tensors
// and PEFT-named expert tensors (F32).
func writeExpertPEFT(t fataler, dir string, attn map[string]loraTensor, experts map[string]expertFactor, rank int, alpha float64) {
	t.Helper()
	back := map[string]string{"attn_q": "wq_du", "attn_k": "wk_dv", "attn_v": "wv_dv", "attn_output": "wo_ud",
		"attn_gate": "gate_attn", "attn_rel": "wr_du"}
	header := map[string]any{}
	var data []byte
	add := func(name string, values []float32, shape []int) {
		start := len(data)
		for _, v := range values {
			data = binary.LittleEndian.AppendUint32(data, math.Float32bits(v))
		}
		header[name] = map[string]any{"dtype": "F32", "shape": shape, "data_offsets": []int{start, len(data)}}
	}
	keys := make([]string, 0, len(attn))
	for k := range attn {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	for _, k := range keys {
		var layer int
		parts := strings.Split(k, ".")
		fmt.Sscanf(parts[1], "%d", &layer)
		ab := strings.ToUpper(strings.TrimPrefix(parts[4], "lora_"))
		add(fmt.Sprintf("base_model.model.language_model.layers.%d.attn.%s.lora_%s.weight", layer, back[parts[2]], ab),
			attn[k].values, []int{attn[k].rows, attn[k].cols})
	}
	keys = keys[:0]
	for k := range experts {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	for _, k := range keys {
		e := experts[k]
		add(k, e.values, e.shape[:])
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

// unit returns factor f of expert e as rank × cols, B transposed and scaled.
func (ef expertFactor) unit(f, e int, scale float32) [][]float64 {
	if ef.shape[0] == 1 {
		e = 0
	}
	rows, cols := ef.shape[1], ef.shape[2]
	at := func(i, j int) float64 { return float64(ef.values[(e*rows+i)*cols+j]) }
	if !loraFactorB(f) {
		out := make([][]float64, rows)
		for i := range out {
			out[i] = make([]float64, cols)
			for j := range cols {
				out[i][j] = at(i, j)
			}
		}
		return out
	}
	out := make([][]float64, cols)
	for r := range out {
		out[r] = make([]float64, rows)
		for o := range rows {
			out[r][o] = float64(scale) * at(o, r)
		}
	}
	return out
}

const expertLoRARank = 4

// expertAdapterDir writes the tiny model's expert adapter (with an attention
// part) and points OLLAMA_INKLING_LORA at it as "ft".
func expertAdapterDir(t fataler, outer *testing.T, c textConfig, perExpert [loraFactors]bool) (string, map[string]expertFactor) {
	dir := outer.TempDir()
	experts := tinyExpertLoRA(c, expertLoRARank, 11, 0.25, perExpert)
	writeExpertPEFT(t, dir, tinyLoRASix(c, expertLoRARank, 9, 0.1), experts, expertLoRARank, 8)
	outer.Setenv("OLLAMA_INKLING_LORA", "ft="+dir)
	return dir, experts
}

// runPromptLayout is runPrompt with a batch layout on every forward.
func runPromptLayout(t fataler, m *targetModel, ids []int32, prefill int, layout []any) []float32 {
	t.Helper()
	states := m.NewCaches()
	defer func() {
		for _, s := range states {
			s.Free()
		}
	}()
	layers := cache.Layers(states)
	var out []float32
	step := func(from, to int) {
		mlx.Scoped(func() {
			b := &batch.Batch{
				InputIDs:   mlx.FromValues(ids[from:to], 1, to-from),
				SeqOffsets: []int32{int32(from)}, SeqQueryLens: []int32{int32(to - from)},
				Layout: layout,
			}
			hidden, _ := m.Forward(b, layers)
			out = append(out, m.Unembed(hidden).AsType(mlx.DTypeFloat32).Floats()...)
		})
	}
	step(0, prefill)
	for i := prefill; i < len(ids); i++ {
		step(i, i+1)
	}
	return out
}

type lpPrompt struct {
	ids     []int32
	prefill int
}

func expertLoRAPrompts(c textConfig) []lpPrompt {
	r := rand.New(rand.NewPCG(41, 3))
	long := randomPrompt(r, 100, c.UnpaddedVocab)
	// Decode steps, a grouped (sorted, segmented with few slots) prefill and
	// a short multi-row prefill.
	return []lpPrompt{{long[:30], 1}, {long, 96}, {tinyPrompt, 5}}
}

func runPrompts(t fataler, m *targetModel, layout []any) []float32 {
	var out []float32
	for _, p := range expertLoRAPrompts(m.config) {
		out = append(out, runPromptLayout(t, m, p.ids, p.prefill, layout)...)
	}
	return out
}

// 1. An expert adapter that is loaded but not used changes nothing: resident,
// and under the SSD cache (exact and threshold, prefetch on and off, direct
// slots on and off) with the LoRA banks outside the budget (same slots).
func TestExpertLoRAOffIsBitIdentical(t *testing.T) {
	dir := t.TempDir()
	outer := t
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			c := tinyOQConfig()
			f := newCacheFixture(t, dir, c, 5)
			outer.Setenv("OLLAMA_INKLING_LORA", "")
			ref := loadTiny(t, c, f.quantized)
			want := runPrompts(t, ref, nil)
			plainCache := map[string][]float32{}
			type mode struct {
				name string
				cfg  expertCacheConfig
			}
			var modes []mode
			for _, pf := range []string{"off", "both:4:2"} {
				for _, direct := range []bool{true, false} {
					for _, m := range []mode{
						{"exact", f.config(expertModeExact, 3)},
						{"threshold", thresholdConfig(f, 3, thresholdPolicy{Rule: thresholdWeight, Tau: 0.45})},
					} {
						cfg := withPrefetch(t, m.cfg, pf)
						cfg.DirectSlots = direct
						modes = append(modes, mode{fmt.Sprintf("%s prefetch %s direct %v", m.name, pf, direct), cfg})
					}
				}
			}
			for _, md := range modes {
				plainCache[md.name] = runPrompts(t, f.cached(t, md.cfg), nil)
			}

			expertAdapterDir(t, outer, c, finetuneLayout)
			outer.Setenv(envLoRAExpertBudget, "extra")
			adapted := loadTiny(t, c, f.quantized)
			if adapted.Layers[0].FeedForward.LoRA == nil {
				t.Fatal("expert adapter not installed")
			}
			for _, layout := range [][]any{nil, {nil}} {
				if got := runPrompts(t, adapted, layout); !slices.Equal(got, want) {
					t.Fatalf("resident, layout %v: unused expert adapter changed the logits (max diff %g)", layout, maxAbsDiff(got, want))
				}
			}
			for _, md := range modes {
				m := f.cached(t, md.cfg)
				if m.experts.layers[0].loraNarrow == nil || m.Layers[0].FeedForward.LoRA == nil {
					t.Fatalf("%s: no LoRA slot banks", md.name)
				}
				got := runPrompts(t, m, nil)
				if !slices.Equal(got, plainCache[md.name]) {
					t.Fatalf("%s: unused expert adapter changed the logits (max diff %g)", md.name, maxAbsDiff(got, plainCache[md.name]))
				}
				if md.cfg.Mode == expertModeExact && !slices.Equal(got, want) {
					t.Fatalf("%s: differs from the resident model", md.name)
				}
			}
		})
	})
}

// referenceRoutes is the dense FP64 expert output of flat for the given
// routes: dequantized expert weights plus the adapter's s·B·A in every
// projection, SwiGLU, routing weight, down projection.
func referenceRoutes(t *mlxtest.T, e routedExperts, experts map[string]expertFactor, layer int, scale float32,
	flat []float32, ids []int32, weights []float32, rows, topK int, withLoRA bool) []float32 {
	t.Helper()
	deq := func(b expertBank) []float32 {
		return mlx.Dequantize(b.Weight, b.BlockScales, b.Biases, b.GroupSize, b.Bits, "affine", nil).AsType(mlx.DTypeFloat32).Floats()
	}
	w13, w2 := deq(e.GateUp), deq(e.Down)
	D := len(flat) / rows
	I := len(w13) / (e.GateUp.Weight.Dim(0) * D) / 2
	units := func(f, ex int) [][]float64 { return experts[peftExpertKey(layer, f)].unit(f, ex, scale) }
	out := make([]float32, rows*D)
	for row := range rows {
		x := flat[row*D : (row+1)*D]
		for k := range topK {
			ex := int(ids[row*topK+k])
			gate, up := make([]float64, I), make([]float64, I)
			for i := range I {
				for d := range D {
					gate[i] += float64(w13[(ex*2*I+2*i)*D+d]) * float64(x[d])
					up[i] += float64(w13[(ex*2*I+2*i+1)*D+d]) * float64(x[d])
				}
			}
			if withLoRA {
				for _, p := range []struct {
					a, b int
					dst  []float64
				}{{loraGateA, loraGateB, gate}, {loraUpA, loraUpB, up}} {
					A, B := units(p.a, ex), units(p.b, ex)
					for r := range A {
						var h float64
						for d := range D {
							h += A[r][d] * float64(x[d])
						}
						for i := range I {
							p.dst[i] += B[r][i] * h
						}
					}
				}
			}
			act := make([]float64, I)
			for i := range I {
				g, u := gate[i], up[i]
				act[i] = 4 * math.Tanh(g/4) / (1 + math.Exp(-g)) * 25 * math.Tanh(u/25) * float64(weights[row*topK+k])
			}
			down := make([]float64, D)
			for o := range D {
				for i := range I {
					down[o] += float64(w2[(ex*D+o)*I+i]) * act[i]
				}
			}
			if withLoRA {
				A, B := units(loraDownA, ex), units(loraDownB, ex)
				for r := range A {
					var h float64
					for i := range I {
						h += A[r][i] * act[i]
					}
					for o := range D {
						down[o] += B[r][o] * h
					}
				}
			}
			for o := range D {
				out[row*D+o] += float32(down[o])
			}
		}
	}
	return out
}

// 2. The expert side path matches a dense FP64 reference, for the finetune's
// sharing, every factor per expert and a mix (wide per-expert factors), with
// the sorted (grouped) and plain gathers, fused kernels on and off.
func TestExpertLoRAMatchesReference(t *testing.T) {
	outer := t
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			c := tinyOQConfig()
			quantized, _ := quantizeOQ(packOQ(t, c, tinyPublisherTensors(c, 1, 0.15)), tinyOQSpecs(c))
			for _, lc := range []struct {
				name string
				pe   [loraFactors]bool
			}{
				{"finetune", finetuneLayout},
				{"all per expert", [loraFactors]bool{true, true, true, true, true, true}},
				{"mixed", [loraFactors]bool{true, false, false, true, false, true}},
			} {
				_, experts := expertAdapterDir(t, outer, c, lc.pe)
				m := loadTiny(t, c, quantized)
				layout, _, err := m.AdapterLayout("ft")
				if err != nil {
					t.Fatal(err)
				}
				g := tensorGen{rand.New(rand.NewPCG(5, 8))}
				r := rand.New(rand.NewPCG(6, 9))
				const rows = 64
				for _, layer := range []int{0, 3} {
					e := m.Layers[layer].FeedForward
					flat := g.normal(mlx.DTypeBFloat16, 1, 0, rows, c.HiddenSize)
					ids := make([]int32, rows*c.TopK)
					weights := make([]float32, rows*c.TopK)
					for row := range rows {
						perm := r.Perm(c.Experts)
						for k := range c.TopK {
							ids[row*c.TopK+k] = int32(perm[k])
							weights[row*c.TopK+k] = float32(0.2 + r.Float64())
						}
					}
					flatValues := flat.AsType(mlx.DTypeFloat32).Floats()
					want := referenceRoutes(t, e, experts, layer, 2, flatValues, ids, weights, rows, c.TopK, true)
					plain := referenceRoutes(t, e, experts, layer, 2, flatValues, ids, weights, rows, c.TopK, false)
					scale, shift := maxAbs(want), maxAbsDiff(want, plain)
					if shift < 0.3*scale {
						t.Fatalf("%s: adapter barely moves the experts (%g of %g)", lc.name, shift, scale)
					}
					on := &batch.Batch{Layout: []any{layout}}
					for _, grouped := range []bool{false, true} {
						if grouped && !mlx.MetalIsAvailable() {
							continue
						}
						for _, fuse := range []bool{false, true} {
							var got []float32
							withFuse(fuse, func() {
								ee := e
								ee.lv = e.LoRA.visit(on, 1, rows, flat)
								got = ee.combine(flat, mlx.FromValues(ids, rows, c.TopK), mlx.FromValues(weights, rows, c.TopK), grouped).AsType(mlx.DTypeFloat32).Floats()
							})
							if diff := maxAbsDiff(got, want); diff > 0.02*scale {
								t.Fatalf("%s layer %d grouped %v fuse %v: differs from the reference by %g (scale %g, shift %g)",
									lc.name, layer, grouped, fuse, diff, scale, shift)
							}
						}
					}
				}
			}
		})
	})
}

// testExpertLoRA builds a layer's side path from rank × cols units (B
// transposed and scaled), as buildExpertLoRA lays them out.
func testExpertLoRA(lay *expertLoRALayout, unit func(f, e int) []float32) *ExpertLoRA {
	l := &ExpertLoRA{id: 1, layout: lay}
	set := map[int]**mlx.Array{loraGateA: &l.GateA, loraGateB: &l.GateB, loraUpA: &l.UpA, loraUpB: &l.UpB, loraDownA: &l.DownA, loraDownB: &l.DownB}
	for f := range loraFactors {
		if lay.perExpert[f] {
			continue
		}
		a := mlx.FromValues(unit(f, 0), lay.rank, lay.cols(f)).AsType(mlx.DTypeBFloat16)
		if !loraFactorB(f) {
			a = mlx.Contiguous(a.Transpose(1, 0), false)
		}
		*set[f] = a
	}
	if l.GateA != nil && l.UpA != nil {
		l.GateUpA = mlx.Contiguous(mlx.Concatenate([]*mlx.Array{l.GateA, l.UpA}, 1), false)
	}
	bank := func(fs []int, cols int) *mlx.Array {
		if len(fs) == 0 {
			return nil
		}
		var v []float32
		for e := range lay.experts {
			for _, f := range fs {
				v = append(v, unit(f, e)...)
			}
		}
		return mlx.FromValues(v, lay.experts, len(fs)*lay.rank, cols).AsType(mlx.DTypeBFloat16)
	}
	l.Narrow, l.Wide = bank(lay.narrow, lay.width), bank(lay.wide, lay.hidden)
	return l
}

// 2b. The fused NVFP4 gate/up epilogue with deltas (real shapes: hidden
// 2304, width 1152, top-8, caps 4 and 25) matches the eager graph with FP64
// deltas.
func TestExpertLoRANVFP4Epilogue(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			if !mlx.MetalIsAvailable() {
				t.Skip("Metal epilogue required")
			}
			mlx.EnableCompile()
			const D, I, E, rank, rows, topK = 2304, 1152, 8, 32, 3, 8
			r := rand.New(rand.NewPCG(13, 17))
			bank := nvfp4TestBank(r, E, 2*I, D)
			e := routedExperts{GateUp: bank, topK: topK, gateCap: 4, upCap: 25, Slots: &expertSlots{}}
			for _, pe := range [][loraFactors]bool{finetuneLayout, {true, true, true, true, true, true}} {
				lay := newExpertLoRALayout(rank, D, I, E, pe)
				values := map[[2]int][]float32{}
				unit := func(f, ex int) []float32 {
					if !pe[f] {
						ex = 0
					}
					key := [2]int{f, ex}
					if v, ok := values[key]; ok {
						return v
					}
					v := make([]float32, rank*lay.cols(f))
					for i := range v {
						v[i] = 0.05 * float32(r.NormFloat64())
					}
					values[key] = v
					return v
				}
				e.LoRA = testExpertLoRA(lay, unit)
				g := tensorGen{r}
				flat := g.normal(mlx.DTypeBFloat16, 1, 0, rows, D)
				ids := make([]uint32, rows*topK)
				scores := make([]float32, rows*topK)
				for i := range ids {
					ids[i] = uint32(r.IntN(E))
					scores[i] = float32(0.1 + r.Float64())
				}
				indices, sc := mlx.FromValues(ids, rows, topK), mlx.FromValues(scores, rows, topK)
				var got, want []float32
				withFuse(true, func() {
					ee := e
					ee.lv = e.LoRA.visit(&batch.Batch{Layout: []any{adapterLayout{id: 1}}}, 1, rows, flat)
					d := ee.lv.routes(indices, nil, false)
					got = ee.gateUpInputWith(flat, indices, nil, sc, false, d).AsType(mlx.DTypeFloat32).Floats()
					// Eager: the projection's outer scale and BF16 rounding, then FP64 deltas.
					inner, xmax := bank.nvfp4Inner(flat.ExpandDims(1).ExpandDims(1), indices, nil, false)
					outer := nvfp4OuterScale(xmax, bank.Maxima, bank.Denominator, indices)
					pre := mlx.Mul(inner, outer).AsType(mlx.DTypeBFloat16).AsType(mlx.DTypeFloat32).Floats()
					x := flat.AsType(mlx.DTypeFloat32).Floats()
					want = make([]float32, rows*topK*I)
					for p := range rows * topK {
						row, ex := p/topK, int(ids[p])
						delta := func(fa, fb int) []float64 {
							A, B := unit(fa, ex), unit(fb, ex)
							out := make([]float64, I)
							for rr := range rank {
								var h float64
								for dd := range D {
									h += float64(A[rr*D+dd]) * float64(x[row*D+dd])
								}
								for i := range I {
									out[i] += float64(B[rr*I+i]) * h
								}
							}
							return out
						}
						dg, du := delta(loraGateA, loraGateB), delta(loraUpA, loraUpB)
						for i := range I {
							gg := float64(pre[p*2*I+2*i]) + dg[i]
							uu := float64(pre[p*2*I+2*i+1]) + du[i]
							want[p*I+i] = float32(4 * math.Tanh(gg/4) / (1 + math.Exp(-gg)) * 25 * math.Tanh(uu/25) * float64(scores[p]))
						}
					}
				})
				if diff, scale := maxAbsDiff(got, want), maxAbs(want); diff > 0.02*scale {
					t.Fatalf("%v: fused epilogue with deltas differs by %g (scale %g)", pe, diff, scale)
				}
			}
		})
	})
}

// nvfp4TestBank is a random publisher-style NVFP4 bank (W4A4, outer scale).
func nvfp4TestBank(r *rand.Rand, experts, rows, in int) expertBank {
	codes := make([]uint32, experts*rows*in/8)
	for i := range codes {
		codes[i] = r.Uint32()
	}
	scales := make([]uint8, experts*rows*in/16)
	for i := range scales {
		scales[i] = uint8(0x30 + r.IntN(16)) // E4M3 0.5 .. 1.9
	}
	maxima := make([]float32, experts)
	for i := range maxima {
		maxima[i] = float32(0.5 + r.Float64())
	}
	return expertBank{
		Weight: mlx.FromValues(codes, experts, rows, in/8), BlockScales: mlx.FromValues(scales, experts, rows, in/16),
		Maxima: mlx.FromValues(maxima, experts), Denominator: mlx.FromValues([]float32{2688}, 1),
	}
}

// 3. With the adapter on, the SSD cache in exact mode gives the resident
// model's logits (evictions, segmented visits, prefetch on and off, direct
// slots on and off); the adapter changes the logits; a mixed batch keeps its
// plain row bit-identical.
func TestExpertLoRACacheMatchesResident(t *testing.T) {
	dir := t.TempDir()
	outer := t
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			c := tinyOQConfig()
			f := newCacheFixture(t, dir, c, 5)
			outer.Setenv("OLLAMA_INKLING_LORA", "")
			plain := runPrompts(t, loadTiny(t, c, f.quantized), nil)
			expertAdapterDir(t, outer, c, finetuneLayout)
			ref := loadTiny(t, c, f.quantized)
			layout, _, _ := ref.AdapterLayout("ft")
			on := []any{layout}
			want := runPrompts(t, ref, on)
			if d := maxAbsDiff(want, plain); d < 0.05 {
				t.Fatalf("expert adapter barely moves the logits (%g)", d)
			}
			// Shared budget: the LoRA slices take room, 3 slots' bytes leave 2.
			outer.Setenv(envLoRAExpertBudget, "shared")
			m := f.cached(t, f.config(expertModeExact, 3))
			total := 0
			for _, s := range m.experts.layers {
				total += s.slots
			}
			if total >= 3*c.NumLayers {
				t.Fatalf("LoRA slices outside the budget: %d slots", total)
			}
			outer.Setenv(envLoRAExpertBudget, "extra")
			for _, slots := range []int{2, 3} {
				for _, pf := range []string{"off", "both:4:2"} {
					for _, direct := range []bool{true, false} {
						cfg := withPrefetch(t, f.config(expertModeExact, slots), pf)
						cfg.DirectSlots = direct
						m := f.cached(t, cfg)
						got := runPrompts(t, m, on)
						name := fmt.Sprintf("slots %d prefetch %s direct %v", slots, pf, direct)
						if !slices.Equal(got, want) {
							t.Fatalf("%s: SSD cache with the adapter differs from resident (max diff %g)", name, maxAbsDiff(got, want))
						}
						st := m.experts.Stats()
						if st.Loads == 0 {
							t.Fatalf("%s: no evictions", name)
						}
						if slots == 2 && st.Segmented == 0 {
							t.Logf("%s: no segmented visit", name)
						}
						slotLoRAMatches(t, m)
					}
				}
			}

			// Threshold mode: tau 0 reads every expert (the resident logits);
			// a dropped route adds nothing, its LoRA included, so running only
			// the kept routes equals running the dropped ones with weight 0.
			zero := runPrompts(t, f.cached(t, thresholdConfig(f, 3, thresholdPolicy{Rule: thresholdWeight, Tau: 0})), on)
			if !slices.Equal(zero, want) {
				t.Fatalf("threshold 0 with the adapter differs from resident (max diff %g)", maxAbsDiff(zero, want))
			}
			var kept [2][]float32
			for i, skip := range []bool{true, false} {
				cfg := thresholdConfig(f, 3, thresholdPolicy{Rule: thresholdWeight, Tau: 0.45})
				cfg.SkipDropped = skip
				m := f.cached(t, cfg)
				kept[i] = runPrompts(t, m, on)
				if st := m.experts.Stats(); st.Dropped == 0 {
					t.Fatal("threshold 0.45 dropped nothing")
				}
			}
			if !slices.Equal(kept[0], kept[1]) {
				t.Fatalf("dropped routes changed the adapted logits (max diff %g)", maxAbsDiff(kept[0], kept[1]))
			}

			// Mixed batch: two rows, one on the adapter.
			two := func(m *targetModel, l []any) []float32 {
				ids := tinyPrompt[:7]
				b := &batch.Batch{
					InputIDs:   mlx.FromValues(append(slices.Clone(ids), ids...), 2, len(ids)),
					SeqOffsets: []int32{0, 0}, SeqQueryLens: []int32{int32(len(ids)), int32(len(ids))},
					Layout: l,
				}
				hidden, _ := m.Forward(b, nil)
				return m.Unembed(hidden).AsType(mlx.DTypeFloat32).Floats()
			}
			half := 7 * c.UnpaddedVocab
			for _, mm := range []*targetModel{ref, f.cached(t, f.config(expertModeExact, 3))} {
				off, all, mixed := two(mm, nil), two(mm, []any{layout, layout}), two(mm, []any{layout, nil})
				if !slices.Equal(mixed[half:], off[half:]) {
					t.Fatalf("plain row in a mixed batch changed (max diff %g)", maxAbsDiff(mixed[half:], off[half:]))
				}
				if d := maxAbsDiff(mixed[:half], all[:half]); d > 1e-2 {
					t.Fatalf("adapter row in a mixed batch differs from an all-adapter batch by %g", d)
				}
				if slices.Equal(all[:half], off[:half]) {
					t.Fatal("adapter rows match plain rows")
				}
			}
		})
	})
}

// slotLoRAMatches checks every slot's LoRA bytes against the sidecar record of
// the expert in it.
func slotLoRAMatches(t *mlxtest.T, m *targetModel) {
	t.Helper()
	c := m.experts
	for _, s := range c.layers {
		src := c.store.layers[s.layer]
		if s.loraNarrow == nil {
			t.Fatalf("layer %d: no LoRA slot bank", s.layer)
		}
		data := s.loraNarrow.Bytes()
		want := make([]byte, src.loraNarrow.stride)
		for slot, e := range s.slotExpert {
			if e < 0 {
				continue
			}
			if err := src.loraNarrow.read(e, want); err != nil {
				t.Fatal(err)
			}
			n := src.loraNarrow.stride
			if !slices.Equal(data[int64(slot)*n:int64(slot+1)*n], want) {
				t.Fatalf("layer %d slot %d holds another expert's LoRA slice than expert %d", s.layer, slot, e)
			}
		}
	}
}

// 4. The sidecar holds the safetensors values in BF16 per (layer, expert)
// record, is reused while the adapter is unchanged and rebuilt when it
// changes; experts span several build chunks.
func TestExpertLoRASidecar(t *testing.T) {
	c := textConfig{NumLayers: 3, HiddenSize: 32, ExpertWidth: 16, Experts: 40}
	for _, pe := range [][loraFactors]bool{finetuneLayout, {true, false, true, true, false, true}} {
		dir := t.TempDir()
		experts := tinyExpertLoRA(c, 4, 3, 0.3, pe)
		delete(experts, peftExpertKey(1, loraGateA)) // layer 1 incomplete: refused
		writeExpertPEFT(t, dir, nil, experts, 4, 12)
		if _, err := planExpertLoRA("ft", dir, c); err == nil || !strings.Contains(err.Error(), "missing w1 lora_A") {
			t.Fatalf("incomplete adapter: %v", err)
		}
		experts = tinyExpertLoRA(c, 4, 3, 0.3, pe)
		writeExpertPEFT(t, dir, nil, experts, 4, 12)
		check := func(experts map[string]expertFactor) *loraSidecar {
			t.Helper()
			p, err := planExpertLoRA("ft", dir, c)
			if err != nil {
				t.Fatal(err)
			}
			sc, err := ensureLoRASidecar(p)
			if err != nil {
				t.Fatal(err)
			}
			raw, err := os.ReadFile(sc.path)
			if err != nil {
				t.Fatal(err)
			}
			h := sc.header
			if int64(len(raw)) != h.size() || h.DataOffset%4096 != 0 || h.Scale != 3 {
				t.Fatalf("sidecar size %d header %+v", len(raw), h)
			}
			lay := sc.layout()
			if !slices.Equal(lay.narrow, p.layout.narrow) || !slices.Equal(lay.wide, p.layout.wide) {
				t.Fatalf("layout %v %v, want %v %v", lay.narrow, lay.wide, p.layout.narrow, p.layout.wide)
			}
			for li, layer := range h.Layers {
				for e := range c.Experts {
					at := h.DataOffset + (int64(li)*int64(c.Experts)+int64(e))*h.RecordBytes
					for _, f := range append(slices.Clone(lay.narrow), lay.wide...) {
						u := experts[peftExpertKey(layer, f)].unit(f, e, 3)
						for _, row := range u {
							for _, v := range row {
								if got, want := binary.LittleEndian.Uint16(raw[at:]), floatToBF16(float32(v)); got != want {
									t.Fatalf("layer %d expert %d %s: %04x, want %04x", layer, e, loraFactorNames[f], got, want)
								}
								at += 2
							}
						}
					}
				}
			}
			return sc
		}
		first := check(experts)
		st1, _ := os.Stat(first.path)
		if again := check(experts); again.path != first.path {
			t.Fatal("unchanged adapter got a new sidecar")
		}
		if st2, _ := os.Stat(first.path); !st2.ModTime().Equal(st1.ModTime()) {
			t.Fatal("unchanged adapter rebuilt its sidecar")
		}
		experts = tinyExpertLoRA(c, 4, 4, 0.3, pe)
		writeExpertPEFT(t, dir, nil, experts, 4, 12)
		future := time.Now().Add(time.Minute)
		os.Chtimes(filepath.Join(dir, "adapter_model.safetensors"), future, future)
		second := check(experts)
		if second.path == first.path {
			t.Fatal("changed adapter kept its sidecar")
		}
		if _, err := os.Stat(first.path); !os.IsNotExist(err) {
			t.Fatal("stale sidecar left behind")
		}
		left, _ := filepath.Glob(filepath.Join(dir, "*.tmp-*"))
		if len(left) != 0 {
			t.Fatalf("temporary files left: %v", left)
		}
	}
}

// floatToBF16 rounds like MLX's cast.
func TestFloatToBF16MatchesMLX(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			r := rand.New(rand.NewPCG(1, 1))
			v := make([]float32, 4096)
			for i := range v {
				v[i] = float32(r.NormFloat64() * math.Pow(10, float64(r.IntN(8)-4)))
			}
			// Exact ties: the lower half of the mantissa is 0x8000.
			v[0], v[1] = math.Float32frombits(0x3f808000), math.Float32frombits(0x3f818000)
			got := mlx.FromValues(v, len(v)).AsType(mlx.DTypeBFloat16).AsType(mlx.DTypeFloat32).Floats()
			for i, x := range v {
				if want := math.Float32bits(got[i]) >> 16; uint32(floatToBF16(x)) != want {
					t.Fatalf("%g: %04x, MLX %04x", x, floatToBF16(x), want)
				}
			}
		})
	})
}

func TestTwoExpertAdaptersRefused(t *testing.T) {
	c := tinyOQConfig()
	dirs := []string{t.TempDir(), t.TempDir()}
	for _, d := range dirs {
		writeExpertPEFT(t, d, nil, tinyExpertLoRA(c, 4, 1, 0.1, finetuneLayout), 4, 8)
	}
	t.Setenv("OLLAMA_INKLING_LORA", "a="+dirs[0]+",b="+dirs[1])
	m := &targetModel{config: c}
	if err := m.prepareExpertLoRA(); err == nil || !strings.Contains(err.Error(), "only one expert adapter") {
		t.Fatalf("two expert adapters: %v", err)
	}
}

// 5. The real finetune adapter, when present: build (or reuse) its sidecar
// and check a few experts' records against the safetensors values.
func TestExpertLoRARealSidecar(t *testing.T) {
	home, _ := os.UserHomeDir()
	dir := filepath.Join(home, "models/Inkling-2-Mini-finetune-v3.1-lora")
	if _, err := os.Stat(filepath.Join(dir, "adapter_model.safetensors")); err != nil || testing.Short() {
		t.Skip("finetune adapter not copied (or -short)")
	}
	t.Setenv(envLoRASwapW1W3, "")
	c := textConfig{NumLayers: 24, HiddenSize: 2304, ExpertWidth: 1152, Experts: 128}
	p, err := planExpertLoRA("ft", dir, c)
	if err != nil {
		t.Fatal(err)
	}
	if len(p.layers) != 24 || !slices.Equal(p.layout.narrow, []int{loraGateB, loraUpB, loraDownA}) || len(p.layout.wide) != 0 || p.scale != 1 {
		t.Fatalf("plan: layers %d narrow %v wide %v scale %g", len(p.layers), p.layout.narrow, p.layout.wide, p.scale)
	}
	start := time.Now()
	sc, err := ensureLoRASidecar(p)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("sidecar %s (%.0f MB) ready in %v", sc.path, float64(sc.header.size())/1e6, time.Since(start))
	if rec := sc.header.RecordBytes; rec != 3*32*1152*2 {
		t.Fatalf("record %d bytes", rec)
	}
	f, err := os.Open(sc.path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	src, err := os.Open(p.stPath)
	if err != nil {
		t.Fatal(err)
	}
	defer src.Close()
	h := sc.header
	for _, le := range [][2]int{{0, 0}, {7, 77}, {13, 5}, {23, 127}} {
		layer, e := le[0], le[1]
		rec := make([]byte, h.RecordBytes)
		if _, err := f.ReadAt(rec, h.DataOffset+(int64(layer)*128+int64(e))*h.RecordBytes); err != nil {
			t.Fatal(err)
		}
		at := 0
		for _, fi := range p.layout.narrow {
			u, err := readLoRAUnit(src, p.stStart, p.factors[layer][fi], fi, e, p.layout, p.scale)
			if err != nil {
				t.Fatal(err)
			}
			nonzero := 0
			for _, v := range u {
				if got, want := binary.LittleEndian.Uint16(rec[at:]), floatToBF16(v); got != want {
					t.Fatalf("layer %d expert %d %s differs", layer, e, loraFactorNames[fi])
				}
				if v != 0 {
					nonzero++
				}
				at += 2
			}
			if nonzero == 0 {
				t.Fatalf("layer %d expert %d %s is all zeros", layer, e, loraFactorNames[fi])
			}
		}
	}
}

// 6. Synthetic micro-benchmark (INKLING_LORA_BENCH=1): the per-token cost of
// the expert deltas at real shapes against a decode token's expert work, 48
// chained visits of one row, top-8, NVFP4 W4A4 banks.
func TestExpertLoRADecodeCost(t *testing.T) {
	if os.Getenv("INKLING_LORA_BENCH") != "1" {
		t.Skip("set INKLING_LORA_BENCH=1")
	}
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			if !mlx.MetalIsAvailable() {
				t.Skip("Metal required")
			}
			mlx.EnableCompile()
			const D, I, E, rank, topK, visits = 2304, 1152, 32, 32, 8, 48
			r := rand.New(rand.NewPCG(3, 4))
			e := routedExperts{GateUp: nvfp4TestBank(r, E, 2*I, D), Down: nvfp4TestBank(r, E, D, I), topK: topK, gateCap: 4, upCap: 25, Slots: &expertSlots{}}
			lay := newExpertLoRALayout(rank, D, I, E, finetuneLayout)
			e.LoRA = testExpertLoRA(lay, func(f, ex int) []float32 {
				v := make([]float32, rank*lay.cols(f))
				for i := range v {
					v[i] = 0.02 * float32(r.NormFloat64())
				}
				return v
			})
			mlx.Eval(e.GateUp.Weight, e.Down.Weight, e.LoRA.Narrow, e.LoRA.GateUpA, e.LoRA.DownB)
			ids := make([][]uint32, visits)
			for v := range ids {
				ids[v] = make([]uint32, topK)
				for k, x := range r.Perm(E)[:topK] {
					ids[v][k] = uint32(x)
				}
			}
			weights := mlx.FromValues([]float32{.3, .2, .15, .1, .1, .05, .05, .05}, 1, topK)
			g := tensorGen{r}
			x0 := g.normal(mlx.DTypeBFloat16, 1, 0, 1, D)
			mlx.Eval(x0, weights)
			step := func(mode string) {
				x := x0
				for v := range visits {
					ee := e
					indices := mlx.FromValues(ids[v], 1, topK)
					switch mode {
					case "lora":
						ee.lv = e.LoRA.visit(&batch.Batch{Layout: []any{adapterLayout{id: 1}}}, 1, 1, x)
					case "deltas":
						// The side path alone, without the expert gathers.
						lv := e.LoRA.visit(&batch.Batch{Layout: []any{adapterLayout{id: 1}}}, 1, 1, x)
						d := lv.routes(indices, nil, false)
						w := mlx.Mul(d.gate, d.up).AsType(mlx.DTypeBFloat16)
						u := e.LoRA.applyA(w, loraDownA, indices, false)
						out := e.LoRA.applyB(u, loraDownB, indices, false).Squeeze(2)
						x = mlx.Sum(out, 1, false).AsType(mlx.DTypeBFloat16)
						continue
					}
					x = ee.combine(x, indices, weights, false).AsType(mlx.DTypeBFloat16)
				}
				mlx.Eval(x)
			}
			for _, mode := range []string{"plain", "lora", "deltas"} {
				withFuse(true, func() {
					for range 3 {
						mlx.Scoped(func() { step(mode) })
					}
					const reps = 30
					start := time.Now()
					for range reps {
						mlx.Scoped(func() { step(mode) })
					}
					t.Logf("%-6s %.3f ms per token (48 visits)", mode, float64(time.Since(start).Microseconds())/1e3/reps)
				})
			}
		})
	})
}

// The LoRA slot banks come on top of the expert budget unless told otherwise.
func TestExpertLoRABudgetDefault(t *testing.T) {
	for _, tc := range []struct {
		env   string
		extra bool
	}{{"", true}, {"extra", true}, {"shared", false}, {" shared ", false}} {
		t.Setenv(envLoRAExpertBudget, tc.env)
		if got := expertLoRABudgetExtra(); got != tc.extra {
			t.Errorf("%q: extra %v, want %v", tc.env, got, tc.extra)
		}
	}
}
