package qwen4_exp

import (
	"fmt"
	"log/slog"
	"os"
	"strconv"
	"strings"

	"github.com/ollama/ollama/mlxrunner/cache"
)

// Age-tiered KV for the 10 full-attention QSA layers (and the MTP draft layer).
// Off unless OLLAMA_QWEN4_KV=tiered; the 30 Gated-DeltaNet linear layers keep
// their fixed-size recurrent state, and each QSA layer's indexer side cache
// stays bf16/int32 because it stores raw index keys and exact 3-axis positions.
const (
	envKV       = "OLLAMA_QWEN4_KV"        // bf16 (default) | tiered
	envKVRecent = "OLLAMA_QWEN4_KV_RECENT" // newest tokens kept bf16 (256)
	envKVQ8     = "OLLAMA_QWEN4_KV_Q8"     // 8-bit up to this age (4096)
	envKVQ4     = "OLLAMA_QWEN4_KV_Q4"     // 4-bit up to this age (12288)
	envKVFloor  = "OLLAMA_QWEN4_KV_FLOOR"  // bits of older tokens: 4, 3 or 2 (4)
	envKVBlock      = "OLLAMA_QWEN4_KV_BLOCK"       // demotion block in tokens (64)
	envKVGroup      = "OLLAMA_QWEN4_KV_GROUP"       // quantization group along head_dim (64)
	envKVHardReject = "OLLAMA_QWEN4_KV_HARD_REJECT" // MTP rejection rate >= this keeps a block at q8 (0.25; off disables)
	envKVBudgetMB   = "OLLAMA_QWEN4_KV_BUDGET_MB"   // optional O(1) CLS-v2 total tiered KV budget in MiB (0/off disables)
)

// kvBudgetBytesFromEnv reads OLLAMA_QWEN4_KV_BUDGET_MB (MiB). 0 or off disables
// CLS-v2 O(1) KV budget enforcement (preserving exact default behavior).
func kvBudgetBytesFromEnv() (int64, error) {
	s := strings.TrimSpace(os.Getenv(envKVBudgetMB))
	if s == "" || strings.EqualFold(s, "off") || strings.EqualFold(s, "none") || s == "0" {
		return 0, nil
	}
	mb, err := strconv.ParseInt(s, 10, 64)
	if err != nil || mb < 0 {
		return 0, fmt.Errorf("%s=%q: want a non-negative integer MiB or off", envKVBudgetMB, s)
	}
	return mb << 20, nil
}

const defaultKVHardReject = 0.25

// kvHardRejectFromEnv reads OLLAMA_QWEN4_KV_HARD_REJECT: fraction in (0, 1]
// (default 0.25), or 0 / off to disable MTP-rejection-aware q8 protection.
func kvHardRejectFromEnv() (float64, error) {
	s := strings.TrimSpace(os.Getenv(envKVHardReject))
	if s == "" {
		return defaultKVHardReject, nil
	}
	if strings.EqualFold(s, "off") || strings.EqualFold(s, "none") {
		return 0, nil
	}
	v, err := strconv.ParseFloat(s, 64)
	if err != nil || v < 0 || v > 1 {
		return defaultKVHardReject, fmt.Errorf("%s=%q: want a number in 0..1 or off", envKVHardReject, s)
	}
	return v, nil
}

// loadKVTiers reads the tier settings from the environment; nil means bf16.
func loadKVTiers() (*cache.TierConfig, error) {
	mode := strings.ToLower(strings.TrimSpace(os.Getenv(envKV)))
	switch mode {
	case "", "bf16", "off":
		return nil, nil
	case "tiered":
	default:
		return nil, fmt.Errorf("%s=%q: want bf16 or tiered", envKV, mode)
	}
	cfg, err := kvTierSettings()
	if err != nil {
		return nil, err
	}
	return &cfg, nil
}

// kvTierSettings reads the OLLAMA_QWEN4_KV_* thresholds over the defaults.
func kvTierSettings() (cache.TierConfig, error) {
	cfg := cache.DefaultTierConfig()
	for _, f := range []struct {
		env string
		dst *int
	}{
		{envKVRecent, &cfg.Recent},
		{envKVQ8, &cfg.Q8},
		{envKVQ4, &cfg.Q4},
		{envKVFloor, &cfg.FloorBits},
		{envKVBlock, &cfg.Block},
		{envKVGroup, &cfg.GroupSize},
	} {
		s := strings.TrimSpace(os.Getenv(f.env))
		if s == "" {
			continue
		}
		n, err := strconv.Atoi(s)
		if err != nil {
			return cfg, fmt.Errorf("%s=%q: %w", f.env, s, err)
		}
		*f.dst = n
	}
	return cfg, cfg.Validate(0)
}

// SetKVTiers switches the caches NewCaches makes for the full-attention layers:
// nil for bf16 KVCache, else tiered. Existing caches are unaffected.
func (m *Model) SetKVTiers(cfg *cache.TierConfig) error {
	if cfg != nil {
		headDim := 0
		if m.Config != nil {
			headDim = int(m.Config.HeadDim)
		}
		if err := cfg.Validate(headDim); err != nil {
			return err
		}
		c := *cfg
		cfg = &c
	}
	m.kvTiers = cfg
	return nil
}

// KVTiers returns the tier settings of new caches (nil: bf16).
func (m *Model) KVTiers() *cache.TierConfig { return m.kvTiers }

// KVTierUsage sums the tiered full-attention caches of one request: tokens and
// bytes per precision (16 = bf16). Empty for bf16 caches.
func KVTierUsage(caches []cache.Cache) map[int]cache.TierUsage {
	out := map[int]cache.TierUsage{}
	for _, c := range caches {
		t, ok := c.(*cache.TieredKVCache)
		if !ok {
			continue
		}
		for bits, u := range t.TierBytes() {
			s := out[bits]
			s.Tokens += u.Tokens
			s.Bytes += u.Bytes
			out[bits] = s
		}
	}
	return out
}

// FormatKVTierUsage renders a usage map as "bf16 1.2 MB (300 tok), q8 ...".
func FormatKVTierUsage(u map[int]cache.TierUsage) string {
	var parts []string
	for _, bits := range []int{16, 8, 6, 5, 4, 3, 2} {
		x, ok := u[bits]
		if !ok {
			continue
		}
		name := "bf16"
		if bits < 16 {
			name = fmt.Sprintf("q%d", bits)
		}
		parts = append(parts, fmt.Sprintf("%s %.1f MB (%d tok)", name, float64(x.Bytes)/1e6, x.Tokens))
	}
	if len(parts) == 0 {
		return "none"
	}
	return strings.Join(parts, ", ")
}

// firstTieredOffset is the offset of a forward's first tiered cache, -1 if
// none (bf16, or a batched view).
func firstTieredOffset(caches []cache.Layer) int {
	for _, l := range caches {
		if t, ok := l.(*cache.TieredKVCache); ok {
			return t.Offset()
		}
	}
	return -1
}

// logKVTiers logs the tier sizes of a request's caches each time its first
// tiered cache crosses a multiple of 4096 tokens.
func (m *Model) logKVTiers(caches []cache.Layer, before int) {
	now := firstTieredOffset(caches)
	if now < 0 || now/4096 == before/4096 {
		return
	}
	var owned []cache.Cache
	var hard *cache.HardBlocks
	var clsEvictedBlocks int
	var clsSpill bool
	var clsNoiseRatio float64
	for _, l := range caches {
		if c, ok := l.(*cache.TieredKVCache); ok {
			owned = append(owned, c)
			if hard == nil && c.HardBlocks() != nil {
				hard = c.HardBlocks()
			}
			if c.CLSController() != nil {
				st := c.CLSStats()
				clsEvictedBlocks += st.EvictedBlocks
				clsSpill = clsSpill || st.Spill
				if st.NoiseShedRatio > clsNoiseRatio {
					clsNoiseRatio = st.NoiseShedRatio
				}
			}
		}
	}
	if hard != nil {
		scored, rejected, hardBlocks := hard.Stats()
		slog.Info("qwen4 tiered KV", "tokens", now, "full_attn_caches", len(owned), "tiers", FormatKVTierUsage(KVTierUsage(owned)),
			"mtp_scored", scored, "mtp_rejected", rejected, "hard_q8_blocks", hardBlocks,
			"cls_spill", clsSpill, "cls_evicted_blocks", clsEvictedBlocks, "cls_noise_shed_ratio", clsNoiseRatio)
		return
	}
	slog.Info("qwen4 tiered KV", "tokens", now, "full_attn_caches", len(owned), "tiers", FormatKVTierUsage(KVTierUsage(owned)),
		"cls_spill", clsSpill, "cls_evicted_blocks", clsEvictedBlocks, "cls_noise_shed_ratio", clsNoiseRatio)
}
