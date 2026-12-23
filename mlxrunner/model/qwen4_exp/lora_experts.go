package qwen4_exp

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"sync"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
)

// sharedExpertLoRA is one adapter on one MoE block's RAM-resident shared expert:
// In covers gate_proj and up_proj (in that order), Out covers down_proj.
type sharedExpertLoRA struct {
	id  int
	In  *sharedInput
	Out *loraPair
}

type sharedExpertLoRAs []*sharedExpertLoRA

func (ls sharedExpertLoRAs) applyInputs(x, gate, up *mlx.Array, b *batch.Batch) (*mlx.Array, *mlx.Array) {
	for _, l := range ls {
		if l.In == nil {
			continue
		}
		none, mask := rowMask(b, l.id, x.Dim(0))
		if none {
			continue
		}
		d := l.In.deltas(x)
		if d[0] != nil {
			gate = addDelta(gate, d[0], mask)
		}
		if d[1] != nil {
			up = addDelta(up, d[1], mask)
		}
	}
	return gate, up
}

func (ls sharedExpertLoRAs) applyOutput(y, act *mlx.Array, b *batch.Batch) *mlx.Array {
	for _, l := range ls {
		if l.Out == nil {
			continue
		}
		none, mask := rowMask(b, l.id, act.Dim(0))
		if none {
			continue
		}
		y = addDelta(y, act.AsType(mlx.DTypeBFloat16).Matmul(l.Out.A).Matmul(l.Out.B), mask)
	}
	return y
}

// expertLoRASlice locates a per-expert 3D tensor [E, D1, D2] inside a q4lora
// safetensors file so expertSlots can stream individual expert slices from SSD
// right alongside the quantized base expert weights.
type expertLoRASlice struct {
	file       *os.File
	dataOffset int64
	dtype      string // "F32", "BF16", or "F16"
	experts    int
	d1, d2     int
	elemBytes  int64
	rowBytes   int64 // d1 * d2 * elemBytes
}

func (sl *expertLoRASlice) readBF16Into(expert int, dst []byte, scratch []byte) error {
	if sl == nil {
		return nil
	}
	if expert < 0 || expert >= sl.experts {
		return fmt.Errorf("expert LoRA index %d out of range [0, %d)", expert, sl.experts)
	}
	wantBF16 := sl.d1 * sl.d2 * 2
	if len(dst) != wantBF16 {
		return fmt.Errorf("expert LoRA dst len %d != %d", len(dst), wantBF16)
	}
	off := sl.dataOffset + int64(expert)*sl.rowBytes
	if sl.dtype == "BF16" {
		_, err := sl.file.ReadAt(dst, off)
		return err
	}
	if int64(len(scratch)) < sl.rowBytes {
		scratch = make([]byte, sl.rowBytes)
	}
	raw := scratch[:sl.rowBytes]
	if _, err := sl.file.ReadAt(raw, off); err != nil {
		return err
	}
	n := sl.d1 * sl.d2
	switch sl.dtype {
	case "F32":
		for i := range n {
			bits := binary.LittleEndian.Uint32(raw[4*i:])
			// Round-to-nearest-even F32 -> BF16.
			rounding := uint32(0x7fff) + ((bits >> 16) & 1)
			bf := uint16((bits + rounding) >> 16)
			if bits&0x7f800000 == 0x7f800000 && bits&0x007fffff != 0 {
				bf = uint16(bits>>16) | 0x0040 // preserve NaN
			}
			binary.LittleEndian.PutUint16(dst[2*i:], bf)
		}
	case "F16":
		for i := range n {
			f := halfToFloat(binary.LittleEndian.Uint16(raw[2*i:]))
			bits := math.Float32bits(f)
			rounding := uint32(0x7fff) + ((bits >> 16) & 1)
			binary.LittleEndian.PutUint16(dst[2*i:], uint16((bits+rounding)>>16))
		}
	default:
		return fmt.Errorf("unsupported expert LoRA dtype %q", sl.dtype)
	}
	return nil
}

// expertLoRA holds one layer's routed-expert shared_h LoRA (q4lora format):
//
//	gate_up: delta = (x @ GuA) @ GuB[slot]   (GuA [H, r] pre-scaled; GuB [S, r, 2I])
//	down:    delta = (act @ DnA[slot]) @ DnB (DnA [S, I, r]; DnB [r, H] pre-scaled)
//
// When the model runs with the SSD expert cache, S == expertSlots.slots and
// GuB/DnA stay locked 1:1 with the slot bank: every slot adoption streams the
// corresponding expert's 32 KB + 16 KB BF16 slices straight into the slot's
// unified-memory HostView. Exported MLX array fields stay reachable by Collect.
type expertLoRA struct {
	id int

	GuA *mlx.Array // [H, r] BF16, pre-scaled by alpha/r
	GuB *mlx.Array // [S, r, 2I] BF16 (S = slots or E)
	DnA *mlx.Array // [S, I, r] BF16 (S = slots or E)
	DnB *mlx.Array // [r, H] BF16, pre-scaled by alpha/r

	guBSlice *expertLoRASlice
	dnASlice *expertLoRASlice

	mu       sync.Mutex
	guBView  []byte
	dnAView  []byte
	hasViews bool
	scratch  []byte
}

type expertLoRAs []*expertLoRA

// activeExpertLoRA pairs an expertLoRA with its per-request scale multiplier.
type activeExpertLoRA struct {
	l     *expertLoRA
	scale float32
}

// activeExpertLoRAs returns the routed-expert LoRAs active for batch b.
// Returns nil immediately when no routed-expert LoRA is active (the common case).
func (ls expertLoRAs) active(b *batch.Batch) []activeExpertLoRA {
	if len(ls) == 0 || b == nil || len(b.Layout) == 0 {
		return nil
	}
	var out []activeExpertLoRA
	for _, l := range ls {
		// Routed MoE runs on single-request decode/prefill batches; check row 0's
		// adapter layout (and verify uniform scale across batch rows).
		s, ok := uniformAdapterScale(b, l.id)
		if !ok {
			continue
		}
		out = append(out, activeExpertLoRA{l: l, scale: s})
	}
	return out
}

func (l *expertLoRA) views() (guBView, dnAView []byte, ok bool) {
	if l.hasViews {
		return l.guBView, l.dnAView, true
	}
	if l.GuB != nil {
		v := l.GuB.HostView()
		if v == nil {
			return nil, nil, false
		}
		l.guBView = v
	}
	if l.DnA != nil {
		v := l.DnA.HostView()
		if v == nil {
			return nil, nil, false
		}
		l.dnAView = v
	}
	l.hasViews = true
	return l.guBView, l.dnAView, true
}

func (l *expertLoRA) invalidateViews() {
	l.mu.Lock()
	l.guBView = nil
	l.dnAView = nil
	l.hasViews = false
	l.mu.Unlock()
}

// syncSlot writes expert's GuB and DnA BF16 slices from SSD into slot.
func (l *expertLoRA) syncSlot(slot, expert int) error {
	if l.guBSlice == nil && l.dnASlice == nil {
		return nil
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	guView, dnView, ok := l.views()
	if ok {
		if l.guBSlice != nil {
			stride := l.guBSlice.d1 * l.guBSlice.d2 * 2
			at := slot * stride
			if err := l.guBSlice.readBF16Into(expert, guView[at:at+stride], l.scratch); err != nil {
				return err
			}
		}
		if l.dnASlice != nil {
			stride := l.dnASlice.d1 * l.dnASlice.d2 * 2
			at := slot * stride
			if err := l.dnASlice.readBF16Into(expert, dnView[at:at+stride], l.scratch); err != nil {
				return err
			}
		}
		return nil
	}
	// Fallback when HostView is unavailable: slice-update the bank array.
	mlx.Scoped(func() {
		if l.guBSlice != nil {
			buf := make([]byte, l.guBSlice.d1*l.guBSlice.d2*2)
			if err := l.guBSlice.readBF16Into(expert, buf, l.scratch); err != nil {
				panic(err)
			}
			upd := mlx.FromBytes(buf, mlx.DTypeBFloat16, 1, l.guBSlice.d1, l.guBSlice.d2)
			l.GuB.Set(l.GuB.SliceUpdate(upd, mlx.Slice(slot, slot+1), mlx.Slice(), mlx.Slice()))
			mlx.Eval(l.GuB)
		}
		if l.dnASlice != nil {
			buf := make([]byte, l.dnASlice.d1*l.dnASlice.d2*2)
			if err := l.dnASlice.readBF16Into(expert, buf, l.scratch); err != nil {
				panic(err)
			}
			upd := mlx.FromBytes(buf, mlx.DTypeBFloat16, 1, l.dnASlice.d1, l.dnASlice.d2)
			l.DnA.Set(l.DnA.SliceUpdate(upd, mlx.Slice(slot, slot+1), mlx.Slice(), mlx.Slice()))
			mlx.Eval(l.DnA)
		}
	})
	return nil
}

// resize gathers kept slots into a resized [n, ...] bank matching expertSlots.resize.
func (l *expertLoRA) resize(idx *mlx.Array) {
	l.invalidateViews()
	if l.GuB != nil {
		mlx.Scoped(func() {
			l.GuB.Set(mlx.Take(l.GuB, idx, 0))
		})
		mlx.Eval(l.GuB)
	}
	if l.DnA != nil {
		mlx.Scoped(func() {
			l.DnA.Set(mlx.Take(l.DnA, idx, 0))
		})
		mlx.Eval(l.DnA)
	}
}

// applyGateUpLoRA adds active shared_h gate_up LoRA deltas to paired [..., 2I].
func applyGateUpLoRA(paired, x, indices *mlx.Array, sorted bool, active []activeExpertLoRA) *mlx.Array {
	if len(active) == 0 {
		return paired
	}
	xBF := x.AsType(mlx.DTypeBFloat16)
	for _, a := range active {
		if a.l.GuA == nil || a.l.GuB == nil {
			continue
		}
		h := xBF.Matmul(a.l.GuA)
		d := mlx.GatherMM(h, a.l.GuB, nil, indices, sorted)
		if a.scale != 1 {
			d = mlx.MulScalar(d, a.scale)
		}
		paired = paired.Add(d.AsType(paired.DType()))
	}
	return paired
}

// applyDownLoRA adds active shared_h down LoRA deltas to down [..., H].
func applyDownLoRA(down, hiddenAct, indices *mlx.Array, sorted bool, active []activeExpertLoRA) *mlx.Array {
	if len(active) == 0 {
		return down
	}
	actBF := hiddenAct.AsType(mlx.DTypeBFloat16)
	for _, a := range active {
		if a.l.DnA == nil || a.l.DnB == nil {
			continue
		}
		h := mlx.GatherMM(actBF, a.l.DnA, nil, indices, sorted)
		d := h.Matmul(a.l.DnB)
		if a.scale != 1 {
			d = mlx.MulScalar(d, a.scale)
		}
		down = down.Add(d.AsType(down.DType()))
	}
	return down
}

// syncLoRASlots populates every attached expertLoRA bank at slot with expert's
// SSD slices. No-op when no routed-expert LoRAs are loaded.
func (s *expertSlots) syncLoRASlots(slot, expert int) {
	for _, bank := range s.loraBanks {
		if err := bank.syncSlot(slot, expert); err != nil {
			panic(fmt.Sprintf("Qwen expert LoRA layer %d slot %d expert %d: %v", s.layer, slot, expert, err))
		}
	}
}

func (s *expertSlots) resizeLoRABanks(idx *mlx.Array) {
	for _, bank := range s.loraBanks {
		bank.resize(idx)
	}
}
