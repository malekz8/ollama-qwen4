package qwen4_exp

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/nn"
)

func writeQ4LoRASafetensors(t *testing.T, path string, meta map[string]string, tensors map[string]struct {
	shape []int
	vals  []float32
}) {
	t.Helper()
	type entry struct {
		DType   string   `json:"dtype"`
		Shape   []int    `json:"shape"`
		Offsets [2]int64 `json:"data_offsets"`
	}
	hdr := map[string]any{}
	if len(meta) > 0 {
		hdr["__metadata__"] = meta
	}
	var raw []byte
	var off int64
	for name, td := range tensors {
		nBytes := int64(len(td.vals) * 4)
		hdr[name] = entry{DType: "F32", Shape: td.shape, Offsets: [2]int64{off, off + nBytes}}
		buf := make([]byte, nBytes)
		for i, v := range td.vals {
			binary.LittleEndian.PutUint32(buf[4*i:], math.Float32bits(v))
		}
		raw = append(raw, buf...)
		off += nBytes
	}
	hb, err := json.Marshal(hdr)
	if err != nil {
		t.Fatal(err)
	}
	var lenBuf [8]byte
	binary.LittleEndian.PutUint64(lenBuf[:], uint64(len(hb)))
	out := append(lenBuf[:], hb...)
	out = append(out, raw...)
	if err := os.WriteFile(path, out, 0o600); err != nil {
		t.Fatal(err)
	}
}

func detFloats(n int, seed float32) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = float32(math.Sin(float64(i+1)*0.37+float64(seed))) * 0.15
	}
	return out
}

func TestQ4LoRASharedAndRoutedExpertsWithSSDSlots(stdT *testing.T) {
	tmpDir := stdT.TempDir()
	mlxtest.Run(stdT, func(t *mlxtest.T) {
		const (
			hidden  = 16
			inter   = 8
			experts = 6
			topK    = 2
			slots   = 3 // force SSD eviction & reload
			rank    = 4
		)
		cfg := &Config{
			HiddenSize:          hidden,
			MoeIntermediateSize: inter,
			NumExperts:          experts,
			NumExpertsPerTok:    topK,
			NumHiddenLayers:     1,
		}

		// Build a 1-layer dense MoE with unquantized BF16 banks so we can compare
		// resident vs SSD-slot routed-expert LoRA against an explicit dense merge.
		gateW := mlx.FromValues(detFloats(experts*hidden, 1), experts, hidden).AsType(mlx.DTypeBFloat16)
		guW := mlx.FromValues(detFloats(experts*2*inter*hidden, 2), experts, 2*inter, hidden).AsType(mlx.DTypeBFloat16)
		dnW := mlx.FromValues(detFloats(experts*hidden*inter, 3), experts, hidden, inter).AsType(mlx.DTypeBFloat16)
		shGateW := mlx.FromValues(detFloats(inter*hidden, 4), inter, hidden).AsType(mlx.DTypeBFloat16)
		shUpW := mlx.FromValues(detFloats(inter*hidden, 5), inter, hidden).AsType(mlx.DTypeBFloat16)
		shDnW := mlx.FromValues(detFloats(hidden*inter, 6), hidden, inter).AsType(mlx.DTypeBFloat16)
		shGatingW := mlx.FromValues(detFloats(1*hidden, 7), 1, hidden).AsType(mlx.DTypeBFloat16)

		makeMoE := func() *sparseMoE {
			return &sparseMoE{
				Gate:       &nn.Linear{Weight: gateW},
				GateUp:     &expertProjection{Weight: mlx.Transpose(guW, 0, 2, 1)},
				Down:       &expertProjection{Weight: mlx.Transpose(dnW, 0, 2, 1)},
				SharedGate: &nn.Linear{Weight: shGatingW},
				Shared: &denseMLP{
					GateProj: &nn.Linear{Weight: shGateW},
					UpProj:   &nn.Linear{Weight: shUpW},
					DownProj: &nn.Linear{Weight: shDnW},
				},
			}
		}

		m := &Model{Config: cfg, Layers: []*Layer{{MoE: makeMoE()}}}

		// Create a q4lora safetensors file targeting shared_expert + shared_h routed experts.
		guA := detFloats(rank*hidden, 11)
		guB := detFloats(experts*rank*2*inter, 12)
		dnA := detFloats(experts*inter*rank, 13)
		dnB := detFloats(hidden*rank, 14)
		shA := detFloats(rank*hidden, 15)
		shB := detFloats(inter*rank, 16)
		path := filepath.Join(tmpDir, "unbound_test.safetensors")
		writeQ4LoRASafetensors(stdT, path, map[string]string{
			"q4lora": `{"r": 4, "alpha": 8.0, "expert_mode": "shared_h"}`,
		}, map[string]struct {
			shape []int
			vals  []float32
		}{
			"model.language_model.layers.0.mlp.experts.gu_A":             {[]int{rank, hidden}, guA},
			"model.language_model.layers.0.mlp.experts.gu_B":             {[]int{experts, rank, 2 * inter}, guB},
			"model.language_model.layers.0.mlp.experts.dn_A":             {[]int{experts, inter, rank}, dnA},
			"model.language_model.layers.0.mlp.experts.dn_B":             {[]int{hidden, rank}, dnB},
			"model.language_model.layers.0.mlp.shared_expert.gate_proj.lora_A": {[]int{rank, hidden}, shA},
			"model.language_model.layers.0.mlp.shared_expert.gate_proj.lora_B": {[]int{inter, rank}, shB},
		})

		ad, err := readPEFTAdapter(path)
		if err != nil {
			t.Fatalf("readPEFTAdapter(q4lora): %v", err)
		}
		if err := m.attachLoRA("unbound", ad); err != nil {
			t.Fatalf("attachLoRA: %v", err)
		}
		defer m.Close()

		// Verify base (no adapter) matches an untouched MoE bit-for-bit.
		x := mlx.FromValues(detFloats(2*hidden, 99), 1, 2, hidden).AsType(mlx.DTypeBFloat16)
		baseRef := makeMoE().Forward(x, cfg)
		baseGot := m.Layers[0].MoE.forwardBatch(x, &batch.Batch{}, cfg)
		mlx.Eval(baseRef, baseGot)
		br, bg := baseRef.AsType(mlx.DTypeFloat32).Floats(), baseGot.AsType(mlx.DTypeFloat32).Floats()
		for i := range br {
			if br[i] != bg[i] {
				t.Fatalf("base mismatch at %d: %v != %v", i, bg[i], br[i])
			}
		}

		// Verify dense-merged reference matches runtime q4lora (scale = alpha/r = 2.0).
		scale := float32(2.0)
		// Dense merge gate_up_proj[e] += scale * (guB[e]^T @ guA) -> shape [2I, H]
		guAM := mlx.FromValues(guA, rank, hidden)
		guBM := mlx.FromValues(guB, experts, rank, 2*inter)
		guDelta := mlx.MulScalar(mlx.Matmul(mlx.Transpose(guBM, 0, 2, 1), guAM), scale) // [E, 2I, H]
		// Dense merge down_proj[e] += scale * (dnB @ dnA[e]^T) -> shape [H, I]
		dnAM := mlx.FromValues(dnA, experts, inter, rank)
		dnBM := mlx.FromValues(dnB, hidden, rank)
		dnDelta := mlx.MulScalar(mlx.Matmul(dnBM, mlx.Transpose(dnAM, 0, 2, 1)), scale) // [E, H, I]
		shDelta := mlx.MulScalar(mlx.Matmul(mlx.FromValues(shB, inter, rank), mlx.FromValues(shA, rank, hidden)), scale)

		merged := &sparseMoE{
			Gate:       &nn.Linear{Weight: gateW},
			GateUp:     &expertProjection{Weight: mlx.Transpose(mlx.Add(guW.AsType(mlx.DTypeFloat32), guDelta).AsType(mlx.DTypeBFloat16), 0, 2, 1)},
			Down:       &expertProjection{Weight: mlx.Transpose(mlx.Add(dnW.AsType(mlx.DTypeFloat32), dnDelta).AsType(mlx.DTypeBFloat16), 0, 2, 1)},
			SharedGate: &nn.Linear{Weight: shGatingW},
			Shared: &denseMLP{
				GateProj: &nn.Linear{Weight: mlx.Add(shGateW.AsType(mlx.DTypeFloat32), shDelta).AsType(mlx.DTypeBFloat16)},
				UpProj:   &nn.Linear{Weight: shUpW},
				DownProj: &nn.Linear{Weight: shDnW},
			},
		}

		layout, salt, err := m.AdapterLayout("unbound")
		if err != nil || salt == 0 {
			t.Fatalf("AdapterLayout: %v salt=%d", err, salt)
		}
		got := m.Layers[0].MoE.forwardBatch(x, &batch.Batch{Layout: []any{layout}}, cfg)
		want := merged.Forward(x, cfg)
		mlx.Eval(got, want)
		gf, wf := got.AsType(mlx.DTypeFloat32).Floats(), want.AsType(mlx.DTypeFloat32).Floats()
		var maxDiff float64
		for i := range wf {
			if d := math.Abs(float64(gf[i] - wf[i])); d > maxDiff {
				maxDiff = d
			}
		}
		if maxDiff > 2e-2 {
			t.Fatalf("q4lora runtime vs dense merge maxDiff=%g (>2e-2)", maxDiff)
		}

		// Also verify multi-LoRA composition parsing ("unbound:0.5" vs "unbound") and SSD syncSlot.
		layHalf, saltHalf, err := m.AdapterLayout("unbound:0.5")
		if err != nil || saltHalf == salt {
			t.Fatalf("scaled AdapterLayout: err=%v salt=%d vs %d", err, saltHalf, salt)
		}
		gotHalf := m.Layers[0].MoE.forwardBatch(x, &batch.Batch{Layout: []any{layHalf}}, cfg)
		mlx.Eval(gotHalf)
		if layHalf == nil || gotHalf == nil {
			t.Fatal("nil scaled output")
		}

		// Verify expertLoRA.syncSlot reads exact BF16 expert rows into a smaller [slots] bank.
		el := m.Layers[0].MoE.ExpertLoRA[0]
		slotBank := &expertLoRA{
			id:       el.id,
			GuA:      el.GuA,
			DnB:      el.DnB,
			GuB:      mlx.Zeros(mlx.DTypeBFloat16, slots, rank, 2*inter),
			DnA:      mlx.Zeros(mlx.DTypeBFloat16, slots, inter, rank),
			guBSlice: ad.experts[0].guBSlice,
			dnASlice: ad.experts[0].dnASlice,
		}
		mlx.Eval(slotBank.GuB, slotBank.DnA)
		if err := slotBank.syncSlot(1, 4); err != nil {
			t.Fatalf("syncSlot: %v", err)
		}
		gotSlice := slotBank.GuB.Slice(mlx.Slice(1, 2), mlx.Slice(), mlx.Slice()).AsType(mlx.DTypeFloat32).Floats()
		wantSlice := el.GuB.Slice(mlx.Slice(4, 5), mlx.Slice(), mlx.Slice()).AsType(mlx.DTypeFloat32).Floats()
		for i := range wantSlice {
			if gotSlice[i] != wantSlice[i] {
				t.Fatalf("syncSlot mismatch at %d: %v != %v", i, gotSlice[i], wantSlice[i])
			}
		}
	})
}
