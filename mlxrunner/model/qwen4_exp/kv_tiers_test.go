package qwen4_exp

import (
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/mlxrunner/cache"
)

func TestChatMLPinStateMachine(t *testing.T) {
	mk := chatMarkers{
		imStart: 248045, imEnd: 248046,
		system: 8678, user: 846, assistant: 74455, tool: 13766,
		ok: true,
	}
	pin, err := ParseKVPin("system,user", 8192)
	if err != nil {
		t.Fatal(err)
	}
	step := mk.step(pin)
	// <|im_start|> system A B <|im_end|> <|im_start|> user C <|im_end|> <|im_start|> assistant D <|im_end|> <|im_start|> tool E <|im_end|>
	seq := []int32{
		mk.imStart, mk.system, 10, 11, mk.imEnd,
		mk.imStart, mk.user, 20, mk.imEnd,
		mk.imStart, mk.assistant, 30, mk.imEnd,
		mk.imStart, mk.tool, 40, mk.imEnd,
	}
	want := []bool{
		false, true, true, true, true,
		false, true, true, true,
		false, false, false, false,
		false, false, false, false,
	}
	var state uint8
	got := make([]bool, len(seq))
	for i, id := range seq {
		state, got[i] = step(state, id)
	}
	if !slices.Equal(got, want) {
		t.Fatalf("pinned = %v\nwant   = %v", got, want)
	}
}

func TestNewCachesTieredVsBF16(t *testing.T) {
	m := &Model{
		Config: &Config{
			HeadDim:             256,
			NumKeyValueHeads:    2,
			LinearConvKernelDim: 4,
			LinearNumKeyHeads:   16,
			LinearKeyHeadDim:    128,
			LinearNumValueHeads: 32,
			LinearValueHeadDim:  128,
		},
		Layers: []*Layer{
			{Linear: &linearAttention{}},
			{Attention: &fullAttention{}, indexerCache: 2},
		},
		MTP:          &MTPHead{},
		numCaches:    3,
		kvHardReject: 0.25,
	}
	cfg := cache.DefaultTierConfig()
	if err := m.SetKVTiers(&cfg); err != nil {
		t.Fatal(err)
	}
	cs := m.NewCaches()
	if _, ok := cs[0].(*cache.RecurrentCache); !ok {
		t.Fatalf("layer 0 = %T, want *cache.RecurrentCache", cs[0])
	}
	tc, ok := cs[1].(*cache.TieredKVCache)
	if !ok {
		t.Fatalf("layer 1 = %T, want *cache.TieredKVCache", cs[1])
	}
	if tc.HardBlocks() == nil {
		t.Fatal("expected HardBlocks attached to tiered full-attention cache")
	}
	if _, ok := cs[2].(*cache.KVCache); !ok {
		t.Fatalf("indexer side cache = %T, want plain *cache.KVCache", cs[2])
	}
	dcs := (*mtpDraft)(m).NewCaches()
	if _, ok := dcs[0].(*cache.TieredKVCache); !ok {
		t.Fatalf("MTP main cache = %T, want *cache.TieredKVCache", dcs[0])
	}
	if _, ok := dcs[1].(*cache.KVCache); !ok {
		t.Fatalf("MTP indexer side cache = %T, want plain *cache.KVCache", dcs[1])
	}
}

func TestSettingsTieredKV(t *testing.T) {
	clearQwen4Envs(t)
	t.Setenv(envExpertBudget, "3500")
	t.Setenv(envKV, "tiered")
	t.Setenv(envKVHardReject, "0.3")
	t.Setenv(envKVPin, "system,user")
	m := byName(Settings())
	if s := m[envKV]; s.Value != "tiered" || s.Error != "" || s.Unused != "" {
		t.Fatalf("kv: %+v", s)
	}
	if s := m[envKVHardReject]; s.Value != "0.3" || s.Error != "" || s.Unused != "" {
		t.Fatalf("hard reject: %+v", s)
	}
	if s := m[envKVPin]; s.Value != "system,user" || s.Error != "" || s.Unused != "" {
		t.Fatalf("pin: %+v", s)
	}

	t.Setenv(envKVHardReject, "1.5")
	m = byName(Settings())
	if s := m[envKVHardReject]; !strings.Contains(s.Error, envKVHardReject) {
		t.Fatalf("expected error on invalid hard reject: %+v", s)
	}
}
