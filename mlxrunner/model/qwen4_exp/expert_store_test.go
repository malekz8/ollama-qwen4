package qwen4_exp

import (
	"bytes"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/model"
)

// The store reads one expert's fused gate|up part (gate at 0, up at the gate
// stride) and down part byte-identical to the banks the resident loader
// builds, whole or in chunks.
func TestExpertStoreReadsFusedParts(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		f := newExpertFixture(t, dir, 2, 160, 8, 128, 64, 1)
		for _, chunk := range []int64{0, 700, 1 << 20} {
			s, err := openExpertStore(f.shape(), f.blobs, f.quant, 3)
			if err != nil {
				t.Fatal(err)
			}
			s.chunkBytes = chunk
			if got := len(s.names); got != 2*9 {
				t.Fatalf("store serves %d blob names, want 18", got)
			}
			if !slices.Contains(s.names, "model.layers.1.mlp.switch_mlp.down_proj.weight.bias") {
				t.Fatalf("names %v", s.names)
			}
			for l := range f.layers {
				src := s.layers[l]
				if src.gateUp.bits != 4 || src.down.bits != 5 || src.gateUp.groupSize != 64 || src.down.groupSize != 64 {
					t.Fatalf("layer %d bits %d/%d group %d/%d", l, src.gateUp.bits, src.down.bits, src.gateUp.groupSize, src.down.groupSize)
				}
				if src.bytes() != f.perExpert() {
					t.Fatalf("layer %d expert bytes %d, want %d", l, src.bytes(), f.perExpert())
				}
				if !slices.Equal(src.parts[0].dims, []int{2 * f.inter, f.hidden * 4 / 32}) || !slices.Equal(src.parts[3].dims, []int{f.hidden, f.inter * 5 / 32}) {
					t.Fatalf("part dims %v %v", src.parts[0].dims, src.parts[3].dims)
				}
				experts := []int{0, 7, 159, 80}
				dsts := make([][expertParts][]byte, len(experts))
				for i := range experts {
					dsts[i] = s.split(l, make([]byte, src.bytes()))
				}
				if err := s.readAll(l, experts, dsts); err != nil {
					t.Fatal(err)
				}
				want := append(f.gateUp[l][:], f.down[l][:]...)
				for i, e := range experts {
					for p, bank := range want {
						row := bank.Slice(mlx.Slice(e, e+1), mlx.Slice(), mlx.Slice())
						row = mlx.Contiguous(row, false)
						mlx.Eval(row)
						if !bytes.Equal(row.Bytes(), dsts[i][p]) {
							t.Fatalf("chunk %d layer %d expert %d part %d differs", chunk, l, e, p)
						}
					}
				}
			}
			s.Close()
		}
	})
}

// Missing banks and a gate/up quantization mismatch are refused.
func TestExpertStoreRejectsBadBanks(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		f := newExpertFixture(t, dir, 1, 16, 2, 128, 64, 2)
		blobs := map[string]string{}
		for k, v := range f.blobs {
			blobs[k] = v
		}
		delete(blobs, "model.layers.0.mlp.switch_mlp.down_proj.weight")
		if _, err := openExpertStore(f.shape(), blobs, f.quant, 1); err == nil {
			t.Fatal("opened a store without a down bank")
		}
		quant := cloneQuant(f.quant)
		quant["model.language_model.layers.0.mlp.experts.down_proj.weight"].QuantType = "int4"
		if _, err := openExpertStore(f.shape(), f.blobs, quant, 1); err == nil {
			t.Fatal("opened a 5-bit bank as 4-bit")
		}
		quant = cloneQuant(f.quant)
		quant["model.language_model.layers.0.mlp.experts.up_proj.weight"].GroupSize = 32
		if _, err := openExpertStore(f.shape(), f.blobs, quant, 1); err == nil {
			t.Fatal("opened a bank with the wrong group size")
		}
	})
}

func cloneQuant(in map[string]*model.TensorQuantInfo) map[string]*model.TensorQuantInfo {
	out := make(map[string]*model.TensorQuantInfo, len(in))
	for k, v := range in {
		c := *v
		out[k] = &c
	}
	return out
}
