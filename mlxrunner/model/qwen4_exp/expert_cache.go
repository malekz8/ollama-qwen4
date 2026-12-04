package qwen4_exp

import "github.com/ollama/ollama/mlx"

// Placeholder until the slot banks land (step 3).
type expertCache struct{}

type expertSlots struct{}

func (s *expertSlots) forward(m *sparseMoE, xFlat, indices, scores *mlx.Array, cfg *Config) (*mlx.Array, *mlx.Array) {
	panic("Qwen expert slots are not implemented")
}
