package qwen4_exp

import (
	"fmt"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/nn"
)

type sparseMoE struct {
	Gate       nn.LinearLayer
	GateUp     *expertProjection
	Down       *expertProjection
	SharedGate nn.LinearLayer
	Shared     *denseMLP
	// SharedIn is the shared expert's gate and up projections and its gate
	// scalar as one matmul (fuse.go); nil when they could not be merged.
	SharedIn *MergedLinear

	// routeCounts counts routed experts (the MTP head with
	// OLLAMA_QWEN4_MTP_ROUTE_STATS; mtp_experts.go).
	routeCounts []uint64

	// Slots is set when GateUp and Down are slot banks of the SSD expert
	// cache (expert_slots.go) holding only some of the layer's experts; the
	// gathers then run on slot ids.
	Slots *expertSlots

	// SharedLoRA and ExpertLoRA hold runtime adapter side paths for the shared
	// expert and routed experts (lora.go, lora_experts.go). Exported so
	// mlx.Collect retains their arrays.
	SharedLoRA sharedExpertLoRAs
	ExpertLoRA expertLoRAs
}

type denseMLP struct {
	GateProj nn.LinearLayer
	UpProj   nn.LinearLayer
	DownProj nn.LinearLayer
}

func (m *denseMLP) Forward(x *mlx.Array) *mlx.Array {
	return m.DownProj.Forward(mlx.SwiGLU(m.GateProj.Forward(x), m.UpProj.Forward(x)))
}

// expertProjection keeps a packed expert bank and its quantization companions
// together. Unquantized weights are transposed once at load for GatherMM.
type expertProjection struct {
	Weight      *mlx.Array
	Scales      *mlx.Array
	Biases      *mlx.Array
	GlobalScale *mlx.Array
	GroupSize   int
	Bits        int
	Mode        string
}

func (p *expertProjection) Forward(x, indices *mlx.Array, sorted bool) *mlx.Array {
	if p.Scales != nil {
		return mlx.GatherQMM(x, p.Weight, p.Scales, p.Biases,
			nil, indices, true, p.GroupSize, p.Bits, p.Mode, p.GlobalScale, sorted)
	}
	return mlx.GatherMM(x, p.Weight, nil, indices, sorted)
}

func supportsGatherQMM(mode string, bits int) bool {
	switch mode {
	case "affine":
		// MLX's affine kernels cover 2-8 bits (5-bit down projections ship
		// in mixed-precision mlx-lm exports).
		return bits >= 2 && bits <= 8 && bits != 7
	case "mxfp8":
		return bits == 8
	case "nvfp4", "mxfp4":
		return bits == 4
	default:
		return false
	}
}

func (m *Model) loadExpertProjection(tensors map[string]*mlx.Array, base string) (*expertProjection, error) {
	p := &expertProjection{}
	var key string
	for _, candidate := range []string{base, base + ".weight"} {
		if p.Weight = tensors[candidate]; p.Weight != nil {
			key = candidate
			break
		}
	}
	if p.Weight == nil {
		return nil, fmt.Errorf("missing packed expert tensor %q", base)
	}
	p.Scales = tensors[key+"_scale"]
	if p.Scales == nil {
		p.Weight = mlx.Transpose(p.Weight, 0, 2, 1)
	} else {
		p.Biases = tensors[key+"_qbias"]
		p.GroupSize, p.Bits, p.Mode = model.ResolveLinearQuantParams(m.quantGroup, m.quantBits, m.quantMode, m.tensorQuant, key, p.Weight, p.Scales)
		if !supportsGatherQMM(p.Mode, p.Bits) {
			return nil, fmt.Errorf("packed expert tensor %q uses unsupported quantization mode=%q bits=%d", key, p.Mode, p.Bits)
		}
	}
	var err error
	p.GlobalScale, err = loadExpertGlobalScale(tensors, base, p.Weight.Dim(0), p.Mode)
	if err != nil {
		return nil, err
	}
	return p, nil
}

// loadSparseMoE loads one MoE block. cached leaves the routed banks to the
// SSD expert cache, which attaches slot banks after the layers load.
func (m *Model) loadSparseMoE(linears model.LinearFactory, tensors map[string]*mlx.Array, prefix string, cached bool) (*sparseMoE, error) {
	moe := &sparseMoE{}
	var err error
	if moe.Gate, err = requiredLinear(linears, prefix+".gate"); err != nil {
		return nil, err
	}
	if cached {
		// The banks stay in their blobs.
	} else if hasExpertBank(tensors, prefix+".experts.gate_up_proj") || !hasExpertBank(tensors, prefix+".experts.gate_proj") {
		if moe.GateUp, err = m.loadExpertProjection(tensors, prefix+".experts.gate_up_proj"); err != nil {
			return nil, err
		}
	} else if moe.GateUp, err = m.loadSplitGateUp(tensors, prefix+".experts"); err != nil {
		return nil, err
	}
	if cached {
	} else if moe.Down, err = m.loadExpertProjection(tensors, prefix+".experts.down_proj"); err != nil {
		return nil, err
	}
	if moe.SharedGate, err = requiredLinear(linears, prefix+".shared_expert_gate"); err != nil {
		return nil, err
	}
	moe.Shared = &denseMLP{
		GateProj: linears.Make(prefix + ".shared_expert.gate_proj"),
		UpProj:   linears.Make(prefix + ".shared_expert.up_proj"),
		DownProj: linears.Make(prefix + ".shared_expert.down_proj"),
	}
	if moe.Shared.GateProj == nil || moe.Shared.UpProj == nil || moe.Shared.DownProj == nil {
		return nil, fmt.Errorf("missing shared expert projection at %s", prefix)
	}
	if merged := mergeLinears(moe.Shared.GateProj, moe.Shared.UpProj, moe.SharedGate); merged != nil {
		moe.SharedIn = merged
		moe.Shared.GateProj, moe.Shared.UpProj, moe.SharedGate = merged.Parts[0], merged.Parts[1], merged.Parts[2]
	}
	return moe, nil
}

func loadExpertGlobalScale(tensors map[string]*mlx.Array, base string, experts int, mode string) (*mlx.Array, error) {
	scale, _ := model.ReadGlobalScale(tensors, base, base+".weight")
	if scale == nil {
		return nil, nil
	}
	if mode != "nvfp4" {
		return nil, fmt.Errorf("expert tensor %q has a global scale but uses mode=%q", base, mode)
	}
	if scale.Size() != 1 && scale.Size() != experts {
		return nil, fmt.Errorf("expert tensor %q has %d global scales for %d experts", base, scale.Size(), experts)
	}
	return model.PrepareGatherQMMGlobalScale(scale, experts), nil
}

func (m *sparseMoE) Forward(x *mlx.Array, cfg *Config) *mlx.Array {
	return m.forwardBatch(x, nil, cfg)
}

func (m *sparseMoE) forwardBatch(x *mlx.Array, b *batch.Batch, cfg *Config) *mlx.Array {
	indices, scores := m.route(x, cfg)
	splitMark(&splitTimes.Router, indices, scores)
	if m.routeCounts != nil {
		m.countRoutes(indices)
	}
	dims := x.Dims()
	rows, topK := dims[0]*dims[1], int(cfg.NumExpertsPerTok)
	xFlat := mlx.Reshape(x, int32(rows), cfg.HiddenSize)
	indexFlat := mlx.Reshape(indices, int32(rows), int32(topK))
	activeExp := m.ExpertLoRA.active(b)
	var down, shared *mlx.Array
	if m.Slots != nil {
		if fuseKernels {
			// Launch the routing-independent shared expert right after the
			// routing sync so it runs on GPU in parallel with CPU routing
			// bookkeeping and SSD expert reads instead of delaying routing
			// readback.
			m.Slots.afterSync = func() {
				shared = m.sharedExpert(x, b)
				mlx.AsyncEval(shared)
			}
			defer func() { m.Slots.afterSync = nil }()
		}
		down, scores = m.Slots.forward(m, xFlat, indexFlat, mlx.Reshape(scores, int32(rows), int32(topK)), activeExp, cfg)
	} else {
		down = routeDownWithLoRA(m.GateUp, m.Down, xFlat, indexFlat, rows >= 64, activeExp)
	}
	return m.weightRoutes(x, down, scores, shared, b, cfg)
}

// route is the router: softmax over the experts, the top-k by probability
// (argpartition, unordered) and the chosen probabilities renormalized, as
// indices and scores [B, L, topK].
func (m *sparseMoE) route(x *mlx.Array, cfg *Config) (indices, scores *mlx.Array) {
	topK := int(cfg.NumExpertsPerTok)
	probs := mlx.SoftmaxAxis(m.Gate.Forward(x), -1, true)
	indices = mlx.Argpartition(mlx.Neg(probs), topK-1, -1)
	indices = indices.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, topK))
	scores = mlx.TakeAlongAxis(probs, indices, -1)
	scores = mlx.Div(scores, mlx.Sum(scores, -1, true))
	return indices, scores
}

// routeDown runs the routed experts of xFlat [rows, H] on the banks' experts
// indices [rows, topK] and returns their down projections [rows, topK, H]
// in routing order, unweighted. sorted takes the sorted gather: the routes
// are permuted by expert and MLX may run gather_qmm_rhs (when there are at
// least four routes per bank matrix); otherwise each route runs the qmv
// kernel. Each route's output depends only on its row and expert, so a
// subset of routes computed by the same kernel gives the same values.
func routeDown(gateUp, downBank *expertProjection, xFlat, indices *mlx.Array, sorted bool) *mlx.Array {
	return routeDownWithLoRA(gateUp, downBank, xFlat, indices, sorted, nil)
}

func routeDownWithLoRA(gateUp, downBank *expertProjection, xFlat, indices *mlx.Array, sorted bool, active []activeExpertLoRA) *mlx.Array {
	rows, topK, hidden := int32(indices.Dim(0)), int32(indices.Dim(1)), int32(xFlat.Dim(1))
	x := mlx.Reshape(xFlat, rows, 1, 1, hidden)
	var inverse *mlx.Array
	if sorted {
		all := mlx.Flatten(indices)
		order := mlx.Argsort(all, 0)
		inverse = mlx.Argsort(order, 0)
		x = mlx.ExpandDims(mlx.Take(mlx.Squeeze(x, 1), mlx.FloorDivideScalar(order, topK), 0), 1)
		indices = mlx.Reshape(mlx.Take(all, order, 0), rows*topK, 1)
	}

	paired := gateUp.Forward(x, indices, sorted)
	paired = applyGateUpLoRA(paired, x, indices, sorted, active)
	mid := paired.Dim(-1) / 2
	gate := paired.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(0, mid))
	up := paired.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(mid, mlx.End))
	hiddenAct := mlx.SwiGLU(gate, up)
	down := downBank.Forward(hiddenAct, indices, sorted)
	down = applyDownLoRA(down, hiddenAct, indices, sorted, active)
	if sorted {
		return mlx.Reshape(mlx.Take(mlx.Squeeze(mlx.Squeeze(down, 2), 1), inverse, 0), rows, topK, hidden)
	}
	return mlx.Squeeze(down, 2)
}

// routeDownPresorted runs GatherQMM(..., sorted=true) on routes whose slot IDs
// are already sorted ascending on CPU, avoiding both an MLX Argsort and
// duplicate expert weight reads across verify rows.
func routeDownPresorted(gateUp, downBank *expertProjection, xFlat, slotIDs *mlx.Array, active []activeExpertLoRA) *mlx.Array {
	b, hidden := int32(slotIDs.Dim(0)), int32(xFlat.Dim(1))
	x := mlx.Reshape(xFlat, b, 1, 1, hidden)
	paired := gateUp.Forward(x, slotIDs, true)
	paired = applyGateUpLoRA(paired, x, slotIDs, true, active)
	mid := paired.Dim(-1) / 2
	gate := paired.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(0, mid))
	up := paired.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(mid, mlx.End))
	hiddenAct := mlx.SwiGLU(gate, up)
	down := downBank.Forward(hiddenAct, slotIDs, true)
	down = applyDownLoRA(down, hiddenAct, slotIDs, true, active)
	return mlx.Squeeze(mlx.Squeeze(down, 2), 1)
}

// weightRoutes sums each token's route outputs down [rows, topK, H] by its
// routing scores and adds the gated shared expert (shared, or computed here
// when nil).
func (m *sparseMoE) weightRoutes(x, down, scores, shared *mlx.Array, b *batch.Batch, cfg *Config) *mlx.Array {
	dims := x.Dims()
	B, L := int32(dims[0]), int32(dims[1])
	topK := cfg.NumExpertsPerTok
	differentiated := mlx.Reshape(down, B, L, topK, cfg.HiddenSize)
	scores = mlx.Reshape(scores, B, L, topK)
	out := mlx.Sum(mlx.Mul(differentiated, mlx.ExpandDims(scores, -1)), 2, false)

	if shared == nil {
		shared = m.sharedExpert(x, b)
	}
	return mlx.Add(out, shared)
}

// sharedExpert is the gated shared expert of x [B, L, H].
func (m *sparseMoE) sharedExpert(x *mlx.Array, b *batch.Batch) *mlx.Array {
	var gate, up, gateScalar *mlx.Array
	if m.SharedIn != nil && fuseKernels && x.Dim(0)*x.Dim(1) <= mergedRowsMax {
		p := m.SharedIn.forward(x)
		gate, up, gateScalar = p[0], p[1], p[2]
	} else {
		gate = m.Shared.GateProj.Forward(x)
		up = m.Shared.UpProj.Forward(x)
		gateScalar = m.SharedGate.Forward(x)
	}
	gate, up = m.SharedLoRA.applyInputs(x, gate, up, b)
	act := mlx.SwiGLU(gate, up)
	shared := m.SharedLoRA.applyOutput(m.Shared.DownProj.Forward(act), act, b)
	return mlx.Mul(shared, mlx.Sigmoid(gateScalar))
}

func hasExpertBank(tensors map[string]*mlx.Array, base string) bool {
	return tensors[base] != nil || tensors[base+".weight"] != nil
}

// loadSplitGateUp fuses separate gate and up banks (mlx-lm exports) into the
// [gate; up] layout Forward expects. Concatenation is along the output rows,
// so packed words and per-group scales stay valid.
func (m *Model) loadSplitGateUp(tensors map[string]*mlx.Array, prefix string) (*expertProjection, error) {
	gate, err := m.loadExpertProjection(tensors, prefix+".gate_proj")
	if err != nil {
		return nil, err
	}
	up, err := m.loadExpertProjection(tensors, prefix+".up_proj")
	if err != nil {
		return nil, err
	}
	if gate.Mode != up.Mode || gate.Bits != up.Bits || gate.GroupSize != up.GroupSize ||
		(gate.Scales == nil) != (up.Scales == nil) || (gate.Biases == nil) != (up.Biases == nil) ||
		gate.GlobalScale != nil || up.GlobalScale != nil {
		return nil, fmt.Errorf("%s: gate and up banks use different quantization", prefix)
	}
	if gate.Scales == nil {
		// Unquantized banks were transposed to [E, in, out] at load.
		gate.Weight = mlx.Concatenate([]*mlx.Array{gate.Weight, up.Weight}, 2)
		return gate, nil
	}
	gate.Weight = mlx.Concatenate([]*mlx.Array{gate.Weight, up.Weight}, 1)
	gate.Scales = mlx.Concatenate([]*mlx.Array{gate.Scales, up.Scales}, 1)
	if gate.Biases != nil {
		gate.Biases = mlx.Concatenate([]*mlx.Array{gate.Biases, up.Biases}, 1)
	}
	return gate, nil
}
