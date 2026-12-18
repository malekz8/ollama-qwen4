package mlx

import "math"

// Qwen4StreamRMSNorm computes per-stream RMSNorm over x [B, L, S, H] with
// weight [S, H] and scalar eps (fp32), returning [B, L, S, H] in x's dtype.
// Returns nil on unsupported dtypes/devices so the caller falls back to graph ops.
func Qwen4StreamRMSNorm(x, weight, eps *Array) *Array {
	if x == nil || weight == nil || eps == nil || !MetalIsAvailable() || !isAppleGPU() {
		return nil
	}
	dt := x.DType()
	if (dt != DTypeBFloat16 && dt != DTypeFloat32) || weight.DType() != dt {
		return nil
	}
	dims := x.Dims()
	if len(dims) != 4 {
		return nil
	}
	b, l, s, h := dims[0], dims[1], dims[2], dims[3]
	rows := b * l
	if rows < 1 || s < 1 || h < 1 || weight.Dim(0) != s || weight.Dim(1) != h {
		return nil
	}
	if rows > math.MaxUint32/max(1, s*h) {
		return nil
	}
	const tg = 256
	outs, ok := qwen4StreamRMSNormKernel.applyMetal(gpuLaunch{
		dtypes: []gpuDTypeArg{{"T", dt}},
		ints:   []gpuIntArg{{"Streams", s}, {"Width", h}},
		inputs: []*Array{x, weight, eps},
		outputs: []gpuOutputSpec{
			{"out", []int32{int32(b), int32(l), int32(s), int32(h)}, dt},
		},
		grid:        [3]int{tg, s, rows},
		threadGroup: [3]int{tg, 1, 1},
	})
	if !ok {
		return nil
	}
	return outs[0]
}

// Qwen4HCMix computes sum_s(streams[b,l,s,h] * sigmoid(mix[b,l,s,h])) * invCount
// in one Metal kernel launch, returning [B, L, H] in streams' dtype.
func Qwen4HCMix(streams, mix, invCount *Array) *Array {
	if streams == nil || mix == nil || invCount == nil || !MetalIsAvailable() || !isAppleGPU() {
		return nil
	}
	dt := streams.DType()
	if (dt != DTypeBFloat16 && dt != DTypeFloat32) || mix.DType() != dt {
		return nil
	}
	dims := streams.Dims()
	if len(dims) != 4 {
		return nil
	}
	b, l, s, h := dims[0], dims[1], dims[2], dims[3]
	rows := b * l
	if rows < 1 || s < 1 || h < 1 || mix.Dim(0) != b || mix.Dim(1) != l || mix.Dim(2) != s || mix.Dim(3) != h {
		return nil
	}
	if rows > math.MaxUint32/max(1, s*h) {
		return nil
	}
	outs, ok := qwen4HCMixKernel.applyMetal(gpuLaunch{
		dtypes: []gpuDTypeArg{{"T", dt}},
		ints:   []gpuIntArg{{"Streams", s}, {"Width", h}},
		inputs: []*Array{streams, mix, invCount},
		outputs: []gpuOutputSpec{
			{"out", []int32{int32(b), int32(l), int32(h)}, dt},
		},
		grid:        [3]int{h, rows, 1},
		threadGroup: [3]int{min(256, h), 1, 1},
	})
	if !ok {
		return nil
	}
	return outs[0]
}

// Qwen4HCInject computes residual + (2 * sigmoid(logits * invCount)) * branch
// in one Metal kernel launch, returning [B, L, S, H] in residual's dtype.
func Qwen4HCInject(residual, branch, logits, invCount *Array) *Array {
	if residual == nil || branch == nil || logits == nil || invCount == nil || !MetalIsAvailable() || !isAppleGPU() {
		return nil
	}
	dt := residual.DType()
	if (dt != DTypeBFloat16 && dt != DTypeFloat32) || branch.DType() != dt || logits.DType() != dt {
		return nil
	}
	dims := residual.Dims()
	if len(dims) != 4 {
		return nil
	}
	b, l, s, h := dims[0], dims[1], dims[2], dims[3]
	rows := b * l
	if rows < 1 || s < 1 || h < 1 || branch.Dim(0) != b || branch.Dim(1) != l || branch.Dim(2) != h ||
		logits.Dim(0) != b || logits.Dim(1) != l || logits.Dim(2) != s {
		return nil
	}
	if rows > math.MaxUint32/max(1, s*h) {
		return nil
	}
	outs, ok := qwen4HCInjectKernel.applyMetal(gpuLaunch{
		dtypes: []gpuDTypeArg{{"T", dt}},
		ints:   []gpuIntArg{{"Streams", s}, {"Width", h}},
		inputs: []*Array{residual, branch, logits, invCount},
		outputs: []gpuOutputSpec{
			{"out", []int32{int32(b), int32(l), int32(s), int32(h)}, dt},
		},
		grid:        [3]int{h, rows, 1},
		threadGroup: [3]int{min(256, h), 1, 1},
	})
	if !ok {
		return nil
	}
	return outs[0]
}

var qwen4StreamRMSNormKernel = &gpuKernel{
	name:    "qwen4_stream_rmsnorm",
	inputs:  []string{"x", "weight", "eps"},
	outputs: []string{"out"},
	metal: gpuSource{source: `
uint tid = thread_position_in_threadgroup.x;
uint lane = thread_index_in_simdgroup;
uint sg = simdgroup_index_in_threadgroup;
uint s = threadgroup_position_in_grid.y;
uint row = threadgroup_position_in_grid.z;
uint base = (row * Streams + s) * Width;
uint wbase = s * Width;

float sq = 0.0f;
for (uint c = tid; c < Width; c += 256) {
    float v = float(x[base + c]);
    sq += v * v;
}
float subtotal = simd_sum(sq);
threadgroup float partials[8];
threadgroup float invRMS;
if (lane == 0) partials[sg] = subtotal;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0) {
    float total = simd_sum(lane < 8 ? partials[lane] : 0.0f);
    if (lane == 0) invRMS = 1.0f / metal::sqrt(total / float(Width) + float(eps));
}
threadgroup_barrier(mem_flags::mem_threadgroup);
float scale = invRMS;
for (uint c = tid; c < Width; c += 256) {
    float v = (float(x[base + c]) * scale) * float(weight[wbase + c]);
    out[base + c] = T(v);
}
`},
}

var qwen4HCMixKernel = &gpuKernel{
	name:    "qwen4_hc_mix",
	inputs:  []string{"streams", "mix", "invCount"},
	outputs: []string{"out"},
	metal: gpuSource{source: `
uint col = thread_position_in_grid.x;
uint row = thread_position_in_grid.y;
if (col >= Width) return;
float sum = 0.0f;
for (uint s = 0; s < Streams; s++) {
    uint idx = (row * Streams + s) * Width + col;
    T sig = T(1.0f / (1.0f + metal::exp(-float(mix[idx]))));
    T prod = T(float(streams[idx]) * float(sig));
    sum += float(prod);
}
T s_t = T(sum);
T cnt = T(float(Streams));
out[row * Width + col] = T(float(s_t) / float(cnt));
`},
}

var qwen4HCInjectKernel = &gpuKernel{
	name:    "qwen4_hc_inject",
	inputs:  []string{"residual", "branch", "logits", "invCount"},
	outputs: []string{"out"},
	metal: gpuSource{source: `
uint col = thread_position_in_grid.x;
uint row = thread_position_in_grid.y;
if (col >= Width) return;
T b_t = branch[row * Width + col];
T cnt = T(float(Streams));
T two = T(2.0f);
for (uint s = 0; s < Streams; s++) {
    uint idx = (row * Streams + s) * Width + col;
    T ld = T(float(logits[row * Streams + s]) / float(cnt));
    T sig = T(1.0f / (1.0f + metal::exp(-float(ld))));
    T w = T(float(sig) * float(two));
    T upd = T(float(w) * float(b_t));
    out[idx] = T(float(residual[idx]) + float(upd));
}
`},
}
