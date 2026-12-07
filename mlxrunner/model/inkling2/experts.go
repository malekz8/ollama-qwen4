package inkling2

import (
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// Inkling's SGLang reference sets the outer scale to the row maximum magnitude
// divided by 1536. Each block uses the 4- or 6-range scale with the smaller L1 error.
const nvfp4ActivationDenominator = 1536

type expertBank struct {
	Weight      *mlx.Array
	BlockScales *mlx.Array
	Maxima      *mlx.Array
	Denominator *mlx.Array

	// Affine banks (oQ checkpoints) keep a BF16 scale and bias per group of
	// GroupSize input columns in BlockScales and Biases. Bits is zero otherwise.
	Biases    *mlx.Array
	Bits      int
	GroupSize int

	// WeightOnly runs an oQ NVFP4 bank as MLX's weight-only nvfp4 gather on
	// BF16 activations, with Maxima as the MLX global scale (amax * 2688 /
	// denominator), as oMLX does. Otherwise NVFP4 banks quantize their
	// activations like the publisher's reference (4-over-6, outer scale).
	WeightOnly bool
}

// tail is the bank's third stored part: affine biases, or the per-expert
// NVFP4 global scale of an oQ bank.
func (e expertBank) tail() *mlx.Array {
	if e.affine() {
		return e.Biases
	}
	return e.Maxima
}

func (e expertBank) affine() bool { return e.Bits != 0 }

// inputRows gathers the gate/up activations after quantization, so each
// token's activation is quantized once even when several experts use it.
func (e expertBank) project(x, indices, inputRows *mlx.Array, grouped bool) *mlx.Array {
	if e.affine() {
		if inputRows != nil {
			x = mlx.Take(x, inputRows, 0)
		}
		result := mlx.GatherQMM(x, e.Weight, e.BlockScales, e.Biases, nil, indices, true, e.GroupSize, e.Bits, "affine", nil, grouped)
		return result.AsType(x.DType())
	}
	if e.WeightOnly {
		if inputRows != nil {
			x = mlx.Take(x, inputRows, 0)
		}
		result := mlx.GatherQMM(x, e.Weight, e.BlockScales, nil, nil, indices, true, 16, 4, "nvfp4", e.Maxima, grouped)
		return result.AsType(x.DType())
	}
	if e.BlockScales == nil {
		return mlx.GatherMM(x, e.Weight.Transpose(0, 2, 1), nil, indices, false)
	}
	if e.Maxima == nil {
		values := mxfp8ExpertInput(x)
		result := mlx.GatherQMM(values, e.Weight, e.BlockScales, nil, nil, indices, true, 32, 8, "mxfp8", nil, false)
		return result.AsType(x.DType())
	}
	result, activationMax := e.nvfp4Inner(x, indices, inputRows, grouped)
	outerScale := nvfp4OuterScale(activationMax, e.Maxima, e.Denominator, indices)
	return mlx.Mul(result, outerScale).AsType(x.DType())
}

func (e expertBank) nvfp4Inner(x, indices, inputRows *mlx.Array, grouped bool) (*mlx.Array, *mlx.Array) {
	values, activationMax := mlx.QuantizeNVFP4Activation4Over6(x, nvfp4ActivationDenominator)
	if inputRows != nil {
		values = mlx.Take(values, inputRows, 0)
		activationMax = mlx.Take(activationMax, inputRows, 0)
	}
	if !grouped && ((inputRows == nil && indices.Dim(0) == 4) || (nvfp4SmallQMV && indices.Dim(0)*indices.Dim(1) <= 32)) {
		if result := mlx.GatherNVFP4QMV(values, e.Weight, e.BlockScales, indices); result != nil {
			return result, activationMax
		}
	}
	if grouped && inputRows != nil && indices.Dim(0) >= 512 && mlx.PrefersCompactNVFP4QMM() {
		// Each reconstructed E2M1 value times its E4M3 block scale fits exactly in BF16.
		if result := mlx.GatherNVFP4QMM(values.AsType(mlx.DTypeBFloat16), e.Weight, e.BlockScales, indices); result != nil {
			return result, activationMax
		}
	}
	result := mlx.GatherQMM(values, e.Weight, e.BlockScales, nil, nil, indices, true, 16, 4, "nvfp4", nil, grouped)
	return result, activationMax
}

func nvfp4OuterScale(activationMax, expertMaxima, denominator, indices *mlx.Array) *mlx.Array {
	weightMax := mlx.Take(expertMaxima, indices, 0).ExpandDims(-1).ExpandDims(-1)
	return mlx.Div(mlx.Mul(activationMax, weightMax), mlx.MulScalar(denominator, nvfp4ActivationDenominator))
}

func mxfp8ExpertInput(x *mlx.Array) *mlx.Array {
	shape := x.Dims()
	width := shape[len(shape)-1]
	blocks := x.AsType(mlx.DTypeFloat32).Reshape(-1, width/32, 32)
	rawScale := mlx.MulScalar(blocks.Abs().MaxAxis(-1, true), 1.0/448)
	// MX scales are powers of two. Round the exponent up when the
	// FP32 significand has a fractional part.
	bits := rawScale.View(mlx.DTypeInt32)
	exponent := bits.RightShift(mlx.FromValue(23))
	fraction := bits.BitwiseAnd(mlx.FromValue((1 << 23) - 1))
	exponent = exponent.Add(fraction.Greater(mlx.FromValue(0)).AsType(mlx.DTypeInt32))
	exponent = mlx.Minimum(exponent, mlx.FromValue(254))
	minimum := mlx.FromValue(float32(0x1p-127))
	exponent = mlx.Where(rawScale.Greater(minimum), exponent, mlx.FromValue(0))
	encoded := exponent.Multiply(mlx.FromValue(1 << 23)).View(mlx.DTypeFloat32)
	scale := mlx.Maximum(encoded, minimum)
	inverse := mlx.Where(exponent.Equal(mlx.FromValue(0)), mlx.FromValue(float32(0x1p127)), mlx.Div(mlx.FromValue(float32(1)), scale))
	scaled := mlx.Clip(mlx.Mul(blocks, inverse), mlx.FromValue(float32(-448)), mlx.FromValue(float32(448)))
	return mlx.Mul(mlx.FromFP8(mlx.ToFP8(scaled), mlx.DTypeFloat32), scale).Reshape(shape...)
}

func routeExperts(logits, bias *mlx.Array, topK int, scale float32) (indices, weights *mlx.Array) {
	return routeFromSelection(routerSelection(logits, bias), logits, topK, scale)
}

// routerSelection is the score the top-k selection ranks; the routing weights
// come from the logits of the chosen experts.
func routerSelection(logits, bias *mlx.Array) *mlx.Array {
	if bias != nil && fuseKernels && mlx.MetalIsAvailable() {
		return compiledSelection(logits, bias)[0]
	}
	return routerSelectionGraph(logits, bias)
}

func routerSelectionGraph(logits, bias *mlx.Array) *mlx.Array {
	selection := logits.Sigmoid()
	if bias != nil {
		selection = selection.Add(bias)
	}
	return selection
}

func routeFromSelection(selection, logits *mlx.Array, topK int, scale float32) (indices, weights *mlx.Array) {
	indices = mlx.Argpartition(mlx.Neg(selection), topK-1, -1).Slice(mlx.Slice(), mlx.Slice(0, topK))
	chosen := logits.TakeAlongAxis(indices, -1)
	// Not fused: compiled into one kernel, the negation and logaddexp round
	// differently (1 ulp on up to ~40% of values, fuse_test.go).
	logWeights := mlx.Neg(mlx.Softplus(mlx.Neg(chosen)))
	return indices, mlx.MulScalar(mlx.SoftmaxAxis(logWeights, -1, true), scale)
}

type routedExperts struct {
	Router     *mlx.Array
	Bias       *mlx.Array
	GateUp     expertBank
	Down       expertBank
	topK       int
	routeScale float32
	gateCap    float32
	upCap      float32

	// Slots is set when the banks above hold only some experts of an oQ
	// checkpoint (the SSD expert cache); the gathers then run on slot ids.
	Slots *expertSlots

	// LoRA is the expert-covering adapter's side path (lora_experts.go), nil
	// without one; lv is its state for the running visit.
	LoRA *ExpertLoRA
	lv   *loraVisit
}

// forward routes x through the experts. pass is the loop pass of the layer
// visit (0 outside the looped core); b's layout selects the rows that run an
// expert adapter.
func (e routedExperts) forward(x *mlx.Array, pass int, b *batch.Batch) *mlx.Array {
	batch, tokens, width := x.Dim(0), x.Dim(1), x.Dim(2)
	flat := x.Reshape(batch*tokens, width)
	e.lv = e.LoRA.visit(b, batch, tokens, flat)
	router := nn.Linear{Weight: e.Router.AsType(mlx.DTypeFloat32)}
	routerInput := flat.AsType(mlx.DTypeFloat32)
	if tokens <= shortTargetRows {
		routerInput = routerInput.Reshape(batch, tokens, width)
	}
	logits := projectTarget(&router, routerInput).Reshape(batch*tokens, e.Router.Dim(0))
	grouped := e.grouped(batch, tokens)
	if e.Slots != nil {
		return e.Slots.forward(e, flat, logits, pass, tokens, grouped).Reshape(batch, tokens, width)
	}
	indices, weights := routeExperts(logits, e.Bias, e.topK, e.routeScale)
	return e.combine(flat, indices, weights, grouped).Reshape(batch, tokens, width)
}

// grouped reports whether the expert gathers use the sorted (grouped) path.
// The Metal grouped gather reuses each expert when there are at least four
// routes per expert on average. Keep short target verification rows on the
// width-stable path even if multiple requests share a batch. Affine banks use
// the same sorted gather as NVFP4 banks. The decision counts all experts of
// the layer, also when a slot bank holds fewer, so it matches the full model.
func (e routedExperts) grouped(batch, tokens int) bool {
	sortable := (e.GateUp.Maxima != nil && e.Down.Maxima != nil) || (e.GateUp.affine() && e.Down.affine())
	return sortable &&
		tokens >= 64 && batch*tokens*e.topK/e.Router.Dim(0) >= 4 && mlx.MetalIsAvailable()
}

// combine evaluates the selected experts and restores their routing order
// before accumulating the result for each token.
func (e routedExperts) combine(flat, indices, weights *mlx.Array, grouped bool) *mlx.Array {
	rows, width := flat.Dim(0), flat.Dim(1)
	var inputRows, inverse *mlx.Array
	if grouped {
		flatIndices := indices.Reshape(-1)
		order := mlx.Argsort(flatIndices, 0)
		inverse = mlx.Argsort(order, 0)
		inputRows = mlx.FloorDivideScalar(order, int32(e.topK))
		indices = mlx.Take(flatIndices, order, 0).Reshape(-1, 1)
		weights = mlx.Take(weights.Reshape(-1), order, 0).Reshape(-1, 1)
	}
	down := e.routes(flat, indices, inputRows, weights, grouped)
	if grouped {
		down = mlx.Take(down.Reshape(-1, width), inverse, 0).Reshape(rows, e.topK, width)
	}
	return mlx.Sum(down, 1, false).AsType(flat.DType())
}

// routes is the FP32 down projection of a gather's routes (gateUpInput then
// downProject), with the expert adapter's side path on the routes of the rows
// that run it.
func (e routedExperts) routes(flat, indices, inputRows, scores *mlx.Array, grouped bool) *mlx.Array {
	d := e.lv.routes(indices, inputRows, grouped)
	weighted := e.gateUpInputWith(flat, indices, inputRows, scores, grouped, d)
	down := e.downProject(weighted, indices, grouped)
	if d == nil {
		return down
	}
	return d.addDown(down, weighted)
}

// downProject is the down projection of the weighted SwiGLU rows in FP32,
// [routes..., width] with the projection's singleton row removed.
func (e routedExperts) downProject(weighted, indices *mlx.Array, grouped bool) *mlx.Array {
	d := e.Down
	if fuseKernels && mlx.MetalIsAvailable() && weighted.DType() == mlx.DTypeBFloat16 &&
		!d.affine() && !d.WeightOnly && d.BlockScales != nil && d.Maxima != nil {
		// project's NVFP4 outer scale and BF16 rounding, then the FP32 widening,
		// in one kernel after the gather.
		result, xmax := d.nvfp4Inner(weighted, indices, nil, grouped)
		return compiledDownEpilogue(result, xmax, d.Maxima, d.Denominator, indices)[0].Squeeze(2)
	}
	return d.project(weighted, indices, nil, grouped).Squeeze(2).AsType(mlx.DTypeFloat32)
}

// Fuse the checkpoint's NVFP4 outer scale, projection rounding and SwiGLU
// pointwise operations after the Metal gather.
func (e routedExperts) gateUpInput(flat, indices, inputRows, scores *mlx.Array, grouped bool) *mlx.Array {
	return e.gateUpInputWith(flat, indices, inputRows, scores, grouped, nil)
}

// gateUpInputWith is gateUpInput with d's gate and up deltas added to the
// pre-activations of d's routes (nil d: none). The plain routes of a mixed
// gather keep the plain epilogue, so they are unchanged.
func (e routedExperts) gateUpInputWith(flat, indices, inputRows, scores *mlx.Array, grouped bool, d *routeLoRA) *mlx.Array {
	x := flat.ExpandDims(1).ExpandDims(1)
	// A slot bank (SSD expert cache) holds fewer than the 128 experts; its
	// global scales are indexed by slot like its codes.
	experts := e.GateUp.Weight != nil && (e.GateUp.Weight.Dim(0) == 128 || (fuseKernels && e.Slots != nil))
	if mlx.MetalIsAvailable() && flat.DType() == mlx.DTypeBFloat16 && flat.Dim(1) == 2304 &&
		e.GateUp.BlockScales != nil && e.GateUp.Maxima != nil && !e.GateUp.WeightOnly && experts && e.GateUp.Weight.Dim(1) == 2304 &&
		e.topK == 8 && e.gateCap == 4 && e.upCap == 25 {
		inner, xmax := e.GateUp.nvfp4Inner(x, indices, inputRows, grouped)
		gate, up := splitGateUp(inner)
		plain := func() *mlx.Array {
			return compiledGateUpEpilogue(gate, up, xmax, e.GateUp.Maxima, e.GateUp.Denominator, indices, scores)[0]
		}
		if d == nil {
			return plain()
		}
		return d.mix(compiledGateUpLoRAEpilogue(gate, up, d.gate, d.up, xmax, e.GateUp.Maxima, e.GateUp.Denominator, indices, scores)[0], plain)
	}
	if fuseKernels && mlx.MetalIsAvailable() {
		// The projection's FP32 widening and the SwiGLU in one kernel.
		gate, up := splitGateUp(e.GateUp.project(x, indices, inputRows, grouped))
		swiglu := compiledSwiGLU(e.gateCap, e.upCap, flat.DType())
		plain := func() *mlx.Array { return swiglu(gate, up, scores)[0] }
		if d == nil {
			return plain()
		}
		g, u := d.addGateUp(gate, up)
		return d.mix(swiglu(g, u, scores)[0], plain)
	}
	paired := e.GateUp.project(x, indices, inputRows, grouped).AsType(mlx.DTypeFloat32)
	gate, up := splitGateUp(paired)
	plain := func() *mlx.Array { return weightedSwiGLU(gate, up, scores, e.gateCap, e.upCap, flat.DType()) }
	if d == nil {
		return plain()
	}
	g, u := d.addGateUp(gate, up)
	return d.mix(weightedSwiGLU(g, u, scores, e.gateCap, e.upCap, flat.DType()), plain)
}

func splitGateUp(paired *mlx.Array) (gate, up *mlx.Array) {
	end := paired.Dim(-1)
	return paired.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(0, end, 2)),
		paired.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(1, end, 2))
}

// Routing weights apply before the down projection and its quantizer.
func weightedSwiGLU(gate, up, scores *mlx.Array, gateCap, upCap float32, dtype mlx.DType) *mlx.Array {
	activated := mlx.Mul(mlx.Mul(softcap(gate, gateCap), gate.Sigmoid()), softcap(up, upCap))
	return mlx.Mul(activated, scores.ExpandDims(-1).ExpandDims(-1)).AsType(dtype)
}

var compiledGateUpEpilogue = mlx.Compile("InklingGateUpEpilogue", func(inputs ...*mlx.Array) []*mlx.Array {
	gate, up := inputs[0], inputs[1]
	xmax, wmax, denom, ids, scores := inputs[2], inputs[3], inputs[4], inputs[5], inputs[6]
	outer := nvfp4OuterScale(xmax, wmax, denom, ids)
	// Each projection rounds to BF16 before either nonlinearity.
	gate = mlx.Mul(gate, outer).AsType(mlx.DTypeBFloat16).AsType(mlx.DTypeFloat32)
	up = mlx.Mul(up, outer).AsType(mlx.DTypeBFloat16).AsType(mlx.DTypeFloat32)
	return []*mlx.Array{weightedSwiGLU(gate, up, scores, 4, 25, mlx.DTypeBFloat16)}
}, mlx.Shapeless())

func softcap(x *mlx.Array, cap float32) *mlx.Array {
	if cap <= 0 {
		return x
	}
	return mlx.MulScalar(mlx.DivScalar(x, cap).Tanh(), cap)
}
