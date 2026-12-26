package qwen4_exp

import (
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/model"
)

func TestVisionCacheLRU(t *testing.T) {
	a := &VisionAdapter{}
	mkItem := func(val float32) *model.PreparedItem {
		return &model.PreparedItem{
			Dims:      []int{1, 2},
			MediaData: []float32{val, val + 1},
		}
	}
	for i := range 4 {
		it := mkItem(float32(i))
		k := visionItemHash(it)
		arr := mlx.FromValues([]float32{float32(i)}, 1)
		a.cachePut(k, arr)
	}
	k0 := visionItemHash(mkItem(0))
	if got := a.cacheGet(k0); got == nil {
		t.Fatal("expected k0 to remain in 4-entry LRU cache")
	}
	// Inserting a 5th entry should evict k1 (since k0 was just touched).
	a.cachePut(visionItemHash(mkItem(99)), mlx.FromValues([]float32{99}, 1))
	if a.cacheGet(k0) == nil {
		t.Fatal("expected recently touched k0 to survive LRU eviction")
	}
	if a.cacheGet(visionItemHash(mkItem(1))) != nil {
		t.Fatal("expected least-recently-used k1 to be evicted")
	}
}
