package inkling2

import (
	"fmt"
	"log/slog"
	"os"
	"slices"
	"strings"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
)

// Expert LoRA side path: a PEFT adapter that covers the routed experts
// (language_model.layers.N.mlp.experts.{w1,w2,w3}.lora_{A,B}.weight) runs
// unmerged, like the attention side path (lora.go). Per route (token row t,
// routed expert e) of a row that runs the adapter:
//
//	gate += s·B1[e]·(A1·x)   up += s·B3[e]·(A3·x)       (w1 gate, w3 up; OLLAMA_INKLING_LORA_SWAP_W1W3=1 swaps)
//	out  += s·B2[e]·(A2[e]·weighted)
//
// The gate/up deltas join the real pre-activations after the projection's
// NVFP4 outer scale and BF16 rounding, before the softcaps; the down delta is
// added in FP32 to the route's down projection before the sum over routes.
// The side path runs in BF16 (s folded into the B factors).
//
// Each factor is shared over the experts (PEFT dim0 = 1) or per expert (dim0
// = experts). Shared factors are resident BF16 arrays. Per-expert factors
// live in banks indexed like the expert banks: [experts, ...] when every
// expert is resident, and slot banks under the SSD expert cache, where each
// expert's LoRA slice is two more parts of the expert (expert_store.go), read
// from a BF16 sidecar next to the adapter (lora_sidecar.go) whenever the
// expert is installed in a slot. Narrow factors are rank × expert width (B1,
// B3, A2), wide ones rank × hidden (A1, A3, B2); the finetune adapters share
// A1, A3 and B2, so an expert's slice is one 221 KB narrow record.
//
// Rows that do not run the adapter are bit-identical to a build without it:
// a visit with no such row skips the side path, and in a mixed batch the
// plain rows take the plain computation through a select.

// Factors in canonical order. Every factor is stored as rank × n: A factors
// as PEFT stores them (used transposed), B factors transposed and scaled.
const (
	loraGateA = iota
	loraGateB
	loraUpA
	loraUpB
	loraDownA
	loraDownB
	loraFactors
)

var loraFactorNames = [loraFactors]string{"gate.A", "gate.B", "up.A", "up.B", "down.A", "down.B"}

// loraFactorWide reports factors whose columns are the hidden size (the
// others' are the expert width).
func loraFactorWide(f int) bool { return f == loraGateA || f == loraUpA || f == loraDownB }

func loraFactorB(f int) bool { return f == loraGateB || f == loraUpB || f == loraDownB }

const (
	envLoRASwapW1W3      = "OLLAMA_INKLING_LORA_SWAP_W1W3"
	envLoRAExpertBudget  = "OLLAMA_INKLING_LORA_EXPERT_BUDGET"
	loraExpertSidecarPfx = ".inkling-expert-lora-"
)

// expertLoRABudgetExtra reports whether the LoRA slot banks come on top of
// OLLAMA_INKLING_EXPERT_BUDGET_MB (the default, OLLAMA_INKLING_LORA_EXPERT_BUDGET
// unset or "extra"): the expert slots, and so threshold-mode residency and the
// output of requests without the adapter, stay as they are without it, for
// ~5% more memory. OLLAMA_INKLING_LORA_EXPERT_BUDGET=shared takes the LoRA
// slices out of the budget instead (fewer expert slots, same footprint).
func expertLoRABudgetExtra() bool {
	return strings.TrimSpace(os.Getenv(envLoRAExpertBudget)) != "shared"
}

// expertLoRALayout is the shape of an expert adapter: which factors are per
// expert and their order in an expert's narrow and wide slices.
type expertLoRALayout struct {
	rank, hidden, width, experts int
	perExpert                    [loraFactors]bool
	narrow, wide                 []int
}

func newExpertLoRALayout(rank, hidden, width, experts int, perExpert [loraFactors]bool) *expertLoRALayout {
	l := &expertLoRALayout{rank: rank, hidden: hidden, width: width, experts: experts, perExpert: perExpert}
	for f := range loraFactors {
		if !perExpert[f] {
			continue
		}
		if loraFactorWide(f) {
			l.wide = append(l.wide, f)
		} else {
			l.narrow = append(l.narrow, f)
		}
	}
	return l
}

// unit returns a per-expert factor's bank and its index among that bank's
// units.
func (l *expertLoRALayout) unit(f int) (wide bool, unit, units int) {
	if loraFactorWide(f) {
		return true, slices.Index(l.wide, f), len(l.wide)
	}
	return false, slices.Index(l.narrow, f), len(l.narrow)
}

func (l *expertLoRALayout) narrowBytes() int64 {
	return int64(len(l.narrow) * l.rank * l.width * 2)
}

func (l *expertLoRALayout) wideBytes() int64 { return int64(len(l.wide) * l.rank * l.hidden * 2) }

func (l *expertLoRALayout) recordBytes() int64 { return l.narrowBytes() + l.wideBytes() }

func (l *expertLoRALayout) cols(f int) int {
	if loraFactorWide(f) {
		return l.hidden
	}
	return l.width
}

// ExpertLoRA is one layer's expert side path. Exported array fields keep the
// arrays reachable by mlx.Collect.
type ExpertLoRA struct {
	id     int
	layout *expertLoRALayout
	// Shared factors (nil when per expert): A factors as [n, rank] (transposed
	// for x·A), B factors as [rank, n], scale folded in.
	GateA, GateB, UpA, UpB, DownA, DownB *mlx.Array
	// GateUpA is [GateA | UpA] ([hidden, 2·rank]) when both are shared.
	GateUpA *mlx.Array
	// Narrow [n, units·rank, width] and Wide [n, units·rank, hidden] hold the
	// per-expert factors of n experts, indexed like the expert banks (expert
	// ids, or slot ids under the SSD expert cache, where they are the slot
	// banks themselves).
	Narrow, Wide *mlx.Array
}

func (l *ExpertLoRA) shared(f int) *mlx.Array {
	return [loraFactors]*mlx.Array{l.GateA, l.GateB, l.UpA, l.UpB, l.DownA, l.DownB}[f]
}

// gather is x·F (x·Fᵀ for an A factor) of a per-expert factor f for the
// experts at indices. The bank views it takes are built in their own function
// scope, so no handle outlives the graph: a slot write must find the bank
// referenced by nothing else, or MLX copies the whole bank (expert_slots.go).
func (l *ExpertLoRA) gather(x *mlx.Array, f int, indices *mlx.Array, grouped bool) *mlx.Array {
	return mlx.ScopedArrays(func() []*mlx.Array {
		wide, unit, units := l.layout.unit(f)
		b := l.Narrow
		if wide {
			b = l.Wide
		}
		b = b.Reshape(-1, l.layout.rank, l.layout.cols(f))
		if !loraFactorB(f) {
			b = b.Transpose(0, 2, 1)
		}
		if units > 1 {
			indices = mlx.MulScalar(indices, float32(units))
		}
		if unit > 0 {
			indices = mlx.AddScalar(indices, float32(unit))
		}
		return []*mlx.Array{mlx.GatherMM(x, b, nil, indices, grouped)}
	})[0]
}

// applyA is x·A for an A factor: x [.., 1, cols] gives [.., 1, rank].
func (l *ExpertLoRA) applyA(x *mlx.Array, f int, indices *mlx.Array, grouped bool) *mlx.Array {
	if s := l.shared(f); s != nil {
		return x.Matmul(s)
	}
	return l.gather(x, f, indices, grouped)
}

// applyB is h·B for a B factor: h [.., 1, rank] gives [.., 1, cols].
func (l *ExpertLoRA) applyB(h *mlx.Array, f int, indices *mlx.Array, grouped bool) *mlx.Array {
	if s := l.shared(f); s != nil {
		return h.Matmul(s)
	}
	return l.gather(h, f, indices, grouped)
}

// loraVisit is a layer visit's expert side path state: the rows that run the
// adapter and the shared A projections of every row.
type loraVisit struct {
	l          *ExpertLoRA
	flat       *mlx.Array // BF16 [rows, hidden]
	keep       *mlx.Array // bool [rows]; nil when every row runs the adapter
	hGate, hUp *mlx.Array // [rows, rank] when GateA / UpA are shared
}

// visit returns the side path state of a visit over flat ([batch·tokens,
// hidden]), or nil when no row of b runs the adapter.
func (l *ExpertLoRA) visit(b *batch.Batch, batchSize, tokens int, flat *mlx.Array) *loraVisit {
	if l == nil {
		return nil
	}
	all, none, on := adapterRows(b, l.id, batchSize)
	if none {
		return nil
	}
	v := &loraVisit{l: l, flat: flat.AsType(mlx.DTypeBFloat16)}
	if !all {
		keep := make([]bool, batchSize*tokens)
		for i := range keep {
			keep[i] = on[i/tokens]
		}
		v.keep = mlx.FromValues(keep, len(keep))
	}
	r := l.layout.rank
	switch {
	case l.GateUpA != nil:
		h := v.flat.Matmul(l.GateUpA)
		v.hGate = h.Slice(mlx.Slice(), mlx.Slice(0, r))
		v.hUp = h.Slice(mlx.Slice(), mlx.Slice(r, 2*r))
	default:
		if l.GateA != nil {
			v.hGate = v.flat.Matmul(l.GateA)
		}
		if l.UpA != nil {
			v.hUp = v.flat.Matmul(l.UpA)
		}
	}
	return v
}

// routeLoRA is the side path of one expert gather: its gate and up deltas
// ([routes.., 1, width] BF16) and the routes that take them.
type routeLoRA struct {
	l        *ExpertLoRA
	gate, up *mlx.Array
	keep     *mlx.Array // bool [n, 1, 1, 1]; nil for every route
	indices  *mlx.Array
	grouped  bool
}

// routes builds the side path of a gather over indices (the expert banks'
// indices: [rows, topK], or [routes, 1] with inputRows naming each route's
// row), as gateUpInput and downProject run it. nil without a visit.
func (v *loraVisit) routes(indices, inputRows *mlx.Array, grouped bool) *routeLoRA {
	if v == nil {
		return nil
	}
	l := v.l
	rowsOf := func(a *mlx.Array) *mlx.Array {
		if inputRows != nil {
			a = mlx.Take(a, inputRows, 0)
		}
		return a.ExpandDims(1).ExpandDims(1)
	}
	d := &routeLoRA{l: l, indices: indices, grouped: grouped}
	if v.keep != nil {
		k := v.keep
		if inputRows != nil {
			k = mlx.Take(k, inputRows, 0)
		}
		d.keep = k.Reshape(-1, 1, 1, 1)
	}
	var x *mlx.Array
	h := func(f int, shared *mlx.Array) *mlx.Array {
		if shared != nil {
			return rowsOf(shared)
		}
		if x == nil {
			x = rowsOf(v.flat)
		}
		return l.applyA(x, f, indices, grouped)
	}
	hg, hu := h(loraGateA, v.hGate), h(loraUpA, v.hUp)
	lay := l.layout
	if !grouped && v.hGate != nil && v.hUp != nil && lay.perExpert[loraGateB] && lay.perExpert[loraUpB] {
		// Both B factors in one gather: lhs [.., 2, 1, rank] against the
		// gate and up units of each route's expert. (Not for sorted gathers:
		// two routes on one expert would interleave the unit indices.)
		_, ug, units := lay.unit(loraGateB)
		_, uu, _ := lay.unit(loraUpB)
		out := mlx.ScopedArrays(func() []*mlx.Array {
			b := l.Narrow.Reshape(-1, lay.rank, lay.width)
			ids := mlx.MulScalar(indices.ExpandDims(-1), float32(units))
			ids = ids.Add(mlx.FromValues([]int32{int32(ug), int32(uu)}, 2).AsType(ids.DType()))
			return []*mlx.Array{mlx.GatherMM(mlx.Stack([]*mlx.Array{hg, hu}, 2), b, nil, ids, false)}
		})[0]
		all := mlx.Slice()
		d.gate = out.Slice(all, all, mlx.Slice(0, 1), all, all).Squeeze(2)
		d.up = out.Slice(all, all, mlx.Slice(1, 2), all, all).Squeeze(2)
		return d
	}
	d.gate = l.applyB(hg, loraGateB, indices, grouped)
	d.up = l.applyB(hu, loraUpB, indices, grouped)
	return d
}

// addGateUp adds the deltas to FP32 pre-activations.
func (d *routeLoRA) addGateUp(gate, up *mlx.Array) (*mlx.Array, *mlx.Array) {
	return gate.AsType(mlx.DTypeFloat32).Add(d.gate.AsType(mlx.DTypeFloat32)),
		up.AsType(mlx.DTypeFloat32).Add(d.up.AsType(mlx.DTypeFloat32))
}

// mix keeps the adapted SwiGLU output on the adapter's routes and the plain
// one elsewhere.
func (d *routeLoRA) mix(adapted *mlx.Array, plain func() *mlx.Array) *mlx.Array {
	if d.keep == nil {
		return adapted
	}
	return mlx.Where(d.keep, adapted, plain())
}

// addDown adds the down delta of weighted ([.., 1, width]) to base, the
// route's FP32 down projection ([.., hidden]).
func (d *routeLoRA) addDown(base, weighted *mlx.Array) *mlx.Array {
	l := d.l
	u := l.applyA(weighted.AsType(mlx.DTypeBFloat16), loraDownA, d.indices, d.grouped)
	delta := l.applyB(u, loraDownB, d.indices, d.grouped).Squeeze(2).AsType(mlx.DTypeFloat32)
	adapted := base.Add(delta)
	if d.keep == nil {
		return adapted
	}
	return mlx.Where(d.keep.Squeeze(-1), adapted, base)
}

// compiledGateUpLoRAEpilogue is compiledGateUpEpilogue with the side path's
// gate and up deltas added after the projection's BF16 rounding.
var compiledGateUpLoRAEpilogue = mlx.Compile("InklingGateUpLoRAEpilogue", func(inputs ...*mlx.Array) []*mlx.Array {
	gate, up, dGate, dUp := inputs[0], inputs[1], inputs[2], inputs[3]
	xmax, wmax, denom, ids, scores := inputs[4], inputs[5], inputs[6], inputs[7], inputs[8]
	outer := nvfp4OuterScale(xmax, wmax, denom, ids)
	gate = mlx.Mul(gate, outer).AsType(mlx.DTypeBFloat16).AsType(mlx.DTypeFloat32).Add(dGate.AsType(mlx.DTypeFloat32))
	up = mlx.Mul(up, outer).AsType(mlx.DTypeBFloat16).AsType(mlx.DTypeFloat32).Add(dUp.AsType(mlx.DTypeFloat32))
	return []*mlx.Array{weightedSwiGLU(gate, up, scores, 4, 25, mlx.DTypeBFloat16)}
}, mlx.Shapeless())

// --- loading ------------------------------------------------------------------

// expertLoRAPlan is the expert-covering adapter of OLLAMA_INKLING_LORA,
// prepared before the expert banks load so the SSD expert cache reads its
// slices with the experts.
type expertLoRAPlan struct {
	name, path string
	layout     *expertLoRALayout
	scale      float32
	swap       bool
	layers     []int // covered layers, ascending
	// factors[layer][f] is the factor's safetensors entry.
	factors map[int]*[loraFactors]safetensorsEntry
	stPath  string
	stStart int64
	sidecar *loraSidecar
}

// planExpertLoRA validates a PEFT adapter's expert matrices against the model
// (experts and shapes) and returns its plan, or nil when it has none.
func planExpertLoRA(name, path string, c textConfig) (*expertLoRAPlan, error) {
	experts, err := peftExpertTensors(path)
	if err != nil || len(experts) == 0 {
		return nil, err
	}
	cfgPath, stPath := peftFiles(path)
	cfg, err := readPEFTConfig(cfgPath)
	if err != nil {
		return nil, err
	}
	start, _, err := readSafetensorsHeader(stPath)
	if err != nil {
		return nil, err
	}
	rank := int(cfg.R)
	if float64(rank) != cfg.R {
		return nil, fmt.Errorf("expert adapter rank %v is not an integer", cfg.R)
	}
	swap := os.Getenv(envLoRASwapW1W3) == "1"
	gateName, upName := "w1", "w3"
	if swap {
		gateName, upName = "w3", "w1"
	}
	p := &expertLoRAPlan{
		name: name, path: path, scale: float32(cfg.Alpha / cfg.R), swap: swap,
		factors: map[int]*[loraFactors]safetensorsEntry{}, stPath: stPath, stStart: start,
	}
	D, I, E := c.HiddenSize, c.ExpertWidth, c.Experts
	var perExpert [loraFactors]bool
	first := true
	for layer, mods := range experts {
		if layer < 0 || layer >= c.NumLayers {
			return nil, fmt.Errorf("expert adapter layer %d: the model has %d layers", layer, c.NumLayers)
		}
		var fs [loraFactors]safetensorsEntry
		var pe [loraFactors]bool
		for _, m := range []struct {
			mod    string
			a, b   int
			aShape [2]int // per-expert A [rank, in]
			bShape [2]int // per-expert B [out, rank]
		}{
			{gateName, loraGateA, loraGateB, [2]int{rank, D}, [2]int{I, rank}},
			{upName, loraUpA, loraUpB, [2]int{rank, D}, [2]int{I, rank}},
			{"w2", loraDownA, loraDownB, [2]int{rank, I}, [2]int{D, rank}},
		} {
			for _, part := range []struct {
				ab    string
				f     int
				shape [2]int
			}{{"A", m.a, m.aShape}, {"B", m.b, m.bShape}} {
				e, ok := mods[m.mod][part.ab]
				if !ok {
					return nil, fmt.Errorf("expert adapter layer %d: missing %s lora_%s (needs w1, w2 and w3, A and B)", layer, m.mod, part.ab)
				}
				if len(e.Shape) != 3 || (e.Shape[0] != 1 && e.Shape[0] != E) || e.Shape[1] != part.shape[0] || e.Shape[2] != part.shape[1] {
					return nil, fmt.Errorf("expert adapter layer %d: %s lora_%s has shape %v, want [1 or %d, %d, %d]",
						layer, m.mod, part.ab, e.Shape, E, part.shape[0], part.shape[1])
				}
				if map[string]int{"F32": 4, "F16": 2, "BF16": 2}[e.DType] == 0 {
					return nil, fmt.Errorf("expert adapter layer %d: %s lora_%s has dtype %s", layer, m.mod, part.ab, e.DType)
				}
				fs[part.f], pe[part.f] = e, e.Shape[0] == E && E > 1
			}
		}
		if !first && pe != perExpert {
			return nil, fmt.Errorf("expert adapter layer %d shares other factors across experts than the other layers", layer)
		}
		perExpert, first = pe, false
		p.factors[layer] = &fs
		p.layers = append(p.layers, layer)
	}
	slices.Sort(p.layers)
	p.layout = newExpertLoRALayout(rank, D, I, E, perExpert)
	return p, nil
}

// prepareExpertLoRA finds the expert-covering adapter of OLLAMA_INKLING_LORA
// (at most one), builds or reuses its sidecar and, under the SSD expert
// cache, adds its slices to the experts' reads. It runs before the weights
// load.
func (m *targetModel) prepareExpertLoRA() error {
	m.expertLoRA = nil
	spec := strings.TrimSpace(os.Getenv("OLLAMA_INKLING_LORA"))
	if spec == "" || spec == "off" {
		return nil
	}
	entries, err := parseLoRASpec(spec)
	if err != nil {
		return err
	}
	var plan *expertLoRAPlan
	for _, e := range entries {
		if !isPEFTPath(e.path) {
			continue
		}
		p, err := planExpertLoRA(e.name, e.path, m.config)
		if err != nil {
			return fmt.Errorf("load Inkling2 adapter %q: %w", e.name, err)
		}
		if p == nil {
			continue
		}
		if plan != nil {
			return fmt.Errorf("OLLAMA_INKLING_LORA: adapters %q and %q both cover the routed experts; only one expert adapter can be loaded at a time", plan.name, p.name)
		}
		plan = p
	}
	if plan == nil {
		return nil
	}
	sc, err := ensureLoRASidecar(plan)
	if err != nil {
		return fmt.Errorf("load Inkling2 adapter %q: expert sidecar: %w", plan.name, err)
	}
	plan.sidecar = sc
	if m.experts != nil {
		if err := m.experts.store.useLoRA(sc); err != nil {
			return fmt.Errorf("load Inkling2 adapter %q: %w", plan.name, err)
		}
	}
	m.expertLoRA = plan
	return nil
}

// useLoRA adds a sidecar's expert slices to every covered layer's reads.
func (s *expertStore) useLoRA(sc *loraSidecar) error {
	h := sc.header
	f, err := openExpertFile(sc.path)
	if err != nil {
		return err
	}
	s.files = append(s.files, f)
	lay := sc.layout()
	nb, wb, rec := lay.narrowBytes(), lay.wideBytes(), lay.recordBytes()
	for i, layer := range h.Layers {
		if layer >= len(s.layers) || h.Experts != s.experts {
			return fmt.Errorf("expert sidecar %s does not fit the model", sc.path)
		}
		base := h.DataOffset + int64(i)*int64(h.Experts)*rec
		l := &s.layers[layer]
		if nb > 0 {
			l.loraNarrow = expertTensor{file: f, offset: base, stride: nb, step: rec, dtype: mlx.DTypeBFloat16,
				dims: []int{len(lay.narrow) * lay.rank, lay.width}}
		}
		if wb > 0 {
			l.loraWide = expertTensor{file: f, offset: base + nb, stride: wb, step: rec, dtype: mlx.DTypeBFloat16,
				dims: []int{len(lay.wide) * lay.rank, lay.hidden}}
		}
	}
	return nil
}

// buildExpertLoRA creates the layers' side paths of a prepared plan for
// adapter id: shared factors from the safetensors, per-expert banks from the
// slot banks (SSD expert cache) or, with every expert resident, from the
// sidecar one layer at a time.
func (m *targetModel) buildExpertLoRA(p *expertLoRAPlan, id int) (map[int]*ExpertLoRA, error) {
	f, err := os.Open(p.stPath)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	lay := p.layout
	out := map[int]*ExpertLoRA{}
	var resident *os.File
	if m.experts == nil && len(lay.narrow)+len(lay.wide) > 0 {
		if resident, err = os.Open(p.sidecar.path); err != nil {
			return nil, err
		}
		defer resident.Close()
	}
	var buf []byte
	for li, layer := range p.layers {
		l := &ExpertLoRA{id: id, layout: lay}
		sharedArrays := mlx.ScopedEval(func() []*mlx.Array {
			arrays := make([]*mlx.Array, loraFactors)
			for fi := range loraFactors {
				if lay.perExpert[fi] {
					continue
				}
				values, err2 := readLoRAUnit(f, p.stStart, p.factors[layer][fi], fi, 0, lay, p.scale)
				if err2 != nil {
					err = fmt.Errorf("layer %d %s: %w", layer, loraFactorNames[fi], err2)
					return nil
				}
				a := mlx.FromValues(values, lay.rank, lay.cols(fi)).AsType(mlx.DTypeBFloat16)
				if !loraFactorB(fi) {
					a = a.Transpose(1, 0)
				}
				arrays[fi] = mlx.Contiguous(a, false)
			}
			if arrays[loraGateA] != nil && arrays[loraUpA] != nil {
				arrays = append(arrays, mlx.Contiguous(mlx.Concatenate([]*mlx.Array{arrays[loraGateA], arrays[loraUpA]}, 1), false))
			}
			var live []*mlx.Array
			for _, a := range arrays {
				if a != nil {
					live = append(live, a)
				}
			}
			return live
		})
		if err != nil {
			return nil, err
		}
		// ScopedEval returns the non-nil arrays in order; put them back.
		k := 0
		for fi := range loraFactors {
			if lay.perExpert[fi] {
				continue
			}
			a := sharedArrays[k]
			k++
			switch fi {
			case loraGateA:
				l.GateA = a
			case loraGateB:
				l.GateB = a
			case loraUpA:
				l.UpA = a
			case loraUpB:
				l.UpB = a
			case loraDownA:
				l.DownA = a
			case loraDownB:
				l.DownB = a
			}
		}
		if k < len(sharedArrays) {
			l.GateUpA = sharedArrays[k]
		}
		switch {
		case m.experts != nil:
			s := m.experts.layers[layer]
			l.Narrow, l.Wide = s.loraNarrow, s.loraWide
			if (len(lay.narrow) > 0) != (l.Narrow != nil) || (len(lay.wide) > 0) != (l.Wide != nil) {
				return nil, fmt.Errorf("layer %d: the expert cache has no LoRA slot banks for the adapter", layer)
			}
		case resident != nil:
			rec, E := lay.recordBytes(), lay.experts
			if buf == nil {
				buf = make([]byte, int64(E)*rec)
			}
			if _, err := resident.ReadAt(buf, p.sidecar.header.DataOffset+int64(li)*int64(E)*rec); err != nil {
				return nil, fmt.Errorf("read expert sidecar layer %d: %w", layer, err)
			}
			nb, wb := lay.narrowBytes(), lay.wideBytes()
			split := func(at, n int64) []byte {
				if wb == 0 || nb == 0 {
					return buf
				}
				part := make([]byte, int64(E)*n)
				for e := range int64(E) {
					copy(part[e*n:(e+1)*n], buf[e*rec+at:e*rec+at+n])
				}
				return part
			}
			arrays := mlx.ScopedEval(func() []*mlx.Array {
				var live []*mlx.Array
				if nb > 0 {
					live = append(live, mlx.FromBytes(split(0, nb), mlx.DTypeBFloat16, E, len(lay.narrow)*lay.rank, lay.width))
				}
				if wb > 0 {
					live = append(live, mlx.FromBytes(split(nb, wb), mlx.DTypeBFloat16, E, len(lay.wide)*lay.rank, lay.hidden))
				}
				return live
			})
			if nb > 0 {
				l.Narrow, arrays = arrays[0], arrays[1:]
			}
			if wb > 0 {
				l.Wide = arrays[0]
			}
		}
		out[layer] = l
	}
	return out, nil
}

// attachExpertLoRA loads the attention part of the prepared expert adapter
// (attachLoRA) and installs its expert side path.
func (m *targetModel) attachExpertLoRA(p *expertLoRAPlan, tensors map[string]loraTensor, alpha float32) error {
	for _, a := range m.adapters {
		if a.name == p.name {
			return fmt.Errorf("adapter %q is already loaded", p.name)
		}
	}
	id := len(m.adapters) + 1
	layers, err := m.buildExpertLoRA(p, id)
	if err != nil {
		return fmt.Errorf("load Inkling2 adapter %q: %w", p.name, err)
	}
	if err := m.attachLoRA(p.name, tensors, alpha); err != nil {
		return err
	}
	for layer, l := range layers {
		m.Layers[layer].FeedForward.LoRA = l
	}
	lay := p.layout
	var shared int64
	for _, l := range layers {
		for _, a := range []*mlx.Array{l.GateA, l.GateB, l.UpA, l.UpB, l.DownA, l.DownB, l.GateUpA} {
			if a != nil {
				shared += int64(a.NumBytes())
			}
		}
	}
	banks := "slot banks (SSD expert cache)"
	if m.experts == nil {
		banks = "resident"
	}
	per := func(set []int) []string {
		names := make([]string, len(set))
		for i, f := range set {
			names[i] = loraFactorNames[f]
		}
		return names
	}
	slog.Info("Inkling2 expert LoRA", "adapter", p.name, "layers", len(layers), "rank", lay.rank, "scale", p.scale,
		"swap_w1_w3", p.swap, "per_expert", append(per(lay.narrow), per(lay.wide)...), "expert_slice_kb", float64(lay.recordBytes())/1024,
		"shared_mb", float64(shared)/1e6, "banks", banks, "sidecar", p.sidecar.path)
	return nil
}

// adapterRows reports which of rows batch rows run adapter id: all, none, or
// per row.
func adapterRows(b *batch.Batch, id, rows int) (all, none bool, on []bool) {
	if b == nil || len(b.Layout) == 0 {
		return false, true, nil
	}
	on = make([]bool, rows)
	count := 0
	for i := 0; i < rows && i < len(b.Layout); i++ {
		if l, ok := b.Layout[i].(adapterLayout); ok && l.id == id {
			on[i] = true
			count++
		}
	}
	// A one-row layout stamps every row of a single request's forward
	// (draft verify rows share the request's layout).
	if len(b.Layout) == 1 && count == 1 {
		return true, false, nil
	}
	switch count {
	case 0:
		return false, true, nil
	case rows:
		return true, false, nil
	}
	return false, false, on
}
