package qwen4_exp

import (
	"fmt"
	"os"
	"strings"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// OLLAMA_QWEN4_FUSE=off restores the unfused decode graph. On (the default)
// runs projections that read the same input as one quantized matmul over
// their row-concatenated weights, then slices the result: the Gated
// DeltaNet's qkv, z, b and a; the shared expert's gate, up and gate scalar.
// A decode step at batch 1 is bound by kernel launches more than by
// arithmetic (OLLAMA_QWEN4_PROFILE=split: ~0.16 ms per hyper-connection
// call on 4x2048 values), so fewer kernels is the lever.
//
// Each output element of MLX's quantized matmul depends only on its weight
// row and the input row, so the merged matmul is bit identical to the
// separate ones for the row counts fuse_test.go checks (decode and verify
// forwards, at most mergedRowsMax token rows); larger forwards (prefill)
// keep the separate projections (inkling2 also found its merged in_proj not
// bit identical at its 8-row tile).
const envFuse = "OLLAMA_QWEN4_FUSE"

// mergedRowsMax is the largest token row count that takes the merged
// projections: a decode step (1) or an MTP verify forward (anchor plus at
// most 3 drafts). MLX's matvec kernel is bit identical up to 5 rows; at 8
// rows its tiled kernel rounds the wider matrix differently.
const mergedRowsMax = 4

var fuseKernels = func() bool {
	on, err := fuseFromEnv()
	return on || err != nil
}()

func fuseFromEnv() (bool, error) {
	switch v := strings.ToLower(strings.TrimSpace(os.Getenv(envFuse))); v {
	case "", "on", "1", "true":
		return true, nil
	case "off", "0", "false":
		return false, nil
	default:
		return true, fmt.Errorf("%s=%q: want on or off", envFuse, v)
	}
}

// MergedLinear is the row concatenation of projections of one input.
// Parts are row views of Merged's arrays (no copies), so the separate
// projections the large forwards run cost no memory; the fields are exported
// so mlx.Collect keeps the arrays.
type MergedLinear struct {
	Merged *nn.QuantizedLinear
	Parts  []nn.LinearLayer
	Widths []int
}

// mergeLinears concatenates quantized projections with identical
// quantization (no bias, no global scale) along their output rows. It
// returns nil when they cannot be merged; callers then keep their own
// projections. Callers replace their projections with the returned Parts so
// the originals are freed.
func mergeLinears(parts ...nn.LinearLayer) *MergedLinear {
	if len(parts) < 2 {
		return nil
	}
	first, ok := parts[0].(*nn.QuantizedLinear)
	if !ok {
		return nil
	}
	var weights, scales, biases []*mlx.Array
	var widths []int
	for _, p := range parts {
		q, ok := p.(*nn.QuantizedLinear)
		if !ok || q.Bias != nil || q.GlobalScale != nil || q.Scales == nil ||
			q.Mode != first.Mode || q.Bits != first.Bits || q.GroupSize != first.GroupSize ||
			(q.QBiases == nil) != (first.QBiases == nil) ||
			q.Weight.NumDims() != 2 || q.Scales.NumDims() != 2 ||
			q.Weight.Dim(1) != first.Weight.Dim(1) || q.Scales.Dim(1) != first.Scales.Dim(1) {
			return nil
		}
		weights, scales = append(weights, q.Weight), append(scales, q.Scales)
		if q.QBiases != nil {
			biases = append(biases, q.QBiases)
		}
		widths = append(widths, q.Weight.Dim(0))
	}
	m := &MergedLinear{
		Merged: &nn.QuantizedLinear{
			Weight: mlx.Concatenate(weights, 0), Scales: mlx.Concatenate(scales, 0),
			GroupSize: first.GroupSize, Bits: first.Bits, Mode: first.Mode,
		},
		Widths: widths,
	}
	if biases != nil {
		m.Merged.QBiases = mlx.Concatenate(biases, 0)
	}
	evals := []*mlx.Array{m.Merged.Weight, m.Merged.Scales}
	if m.Merged.QBiases != nil {
		evals = append(evals, m.Merged.QBiases)
	}
	mlx.Eval(evals...)
	rows := func(a *mlx.Array, at, w int) *mlx.Array {
		if a == nil {
			return nil
		}
		return a.Slice(mlx.Slice(at, at+w), mlx.Slice())
	}
	at := 0
	for _, w := range widths {
		part := &nn.QuantizedLinear{
			Weight: rows(m.Merged.Weight, at, w), Scales: rows(m.Merged.Scales, at, w), QBiases: rows(m.Merged.QBiases, at, w),
			GroupSize: first.GroupSize, Bits: first.Bits, Mode: first.Mode,
		}
		evals = []*mlx.Array{part.Weight, part.Scales}
		if part.QBiases != nil {
			evals = append(evals, part.QBiases)
		}
		mlx.Eval(evals...)
		m.Parts = append(m.Parts, part)
		at += w
	}
	return m
}

// forward returns each projection of x [B, L, in]: one matmul and slices
// when fusion is on and the forward is small, else the separate matmuls.
func (m *MergedLinear) forward(x *mlx.Array) []*mlx.Array {
	out := make([]*mlx.Array, len(m.Parts))
	if !fuseKernels || x.Dim(0)*x.Dim(1) > mergedRowsMax {
		for i, p := range m.Parts {
			out[i] = p.Forward(x)
		}
		return out
	}
	y := m.Merged.Forward(x)
	at := 0
	for i, w := range m.Widths {
		out[i] = y.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(at, at+w))
		at += w
	}
	return out
}
