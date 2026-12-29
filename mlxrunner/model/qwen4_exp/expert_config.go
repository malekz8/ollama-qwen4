package qwen4_exp

import (
	"fmt"
	"log/slog"
	"math"
	"os"
	"strconv"
	"strings"
)

// The SSD expert cache keeps a budgeted number of each layer's routed
// experts resident in slot banks and reads the others from the model's blob
// files on demand (ported from inkling2's expert_*.go; see INKLING.md).
const (
	envExpertMode      = "OLLAMA_QWEN4_EXPERT_MODE"
	envExpertBudget    = "OLLAMA_QWEN4_EXPERT_BUDGET_MB"
	envExpertTau           = "OLLAMA_QWEN4_EXPERT_TAU"
	envExactBoundaryLayers = "OLLAMA_QWEN4_EXACT_BOUNDARY_LAYERS"
	envThresholdRenorm     = "OLLAMA_QWEN4_THRESHOLD_RENORM"
	envExpertReaders   = "OLLAMA_QWEN4_EXPERT_READERS"
	envReadChunkKB     = "OLLAMA_QWEN4_READ_CHUNK_KB"
	envMLXCacheMB      = "OLLAMA_QWEN4_MLX_CACHE_MB"
	envDirectSlots     = "OLLAMA_QWEN4_DIRECT_SLOTS"
	envOverlap         = "OLLAMA_QWEN4_OVERLAP"
	envSkipDropped     = "OLLAMA_QWEN4_SKIP_DROPPED"

	defaultExpertBudget         = "auto:2000-5000"
	defaultExpertTau            = 0.08
	defaultExactBoundaryLayers  = 2
	// defaultMLXCacheMB caps MLX's buffer cache while the expert cache runs:
	// every slot fill allocates host-to-GPU buffers, and without a cap the
	// allocator keeps the freed ones (inkling2 saw critical memory pressure).
	defaultMLXCacheMB = 256
)

type expertMode int

const (
	// expertModeThreshold keeps the model's top-k and reads a missing expert
	// only when its renormalized weight is at least tau; lighter missing
	// routes are dropped (weight 0).
	expertModeThreshold expertMode = iota
	// expertModeExact keeps the model's routing and reads every missing
	// expert before the layer runs. Output is bit identical to the fully
	// resident model.
	expertModeExact
	// expertModeResident loads every expert into RAM (the cache is off).
	expertModeResident
)

func (m expertMode) String() string {
	switch m {
	case expertModeExact:
		return "exact"
	case expertModeResident:
		return "resident"
	}
	return "threshold"
}

func parseExpertMode(s string) (expertMode, error) {
	switch strings.ToLower(strings.TrimSpace(s)) {
	case "", "threshold":
		return expertModeThreshold, nil
	case "exact":
		return expertModeExact, nil
	case "resident", "off":
		return expertModeResident, nil
	}
	return 0, fmt.Errorf("%s=%q: want threshold, exact or resident", envExpertMode, s)
}

type expertCacheConfig struct {
	Mode expertMode
	// BudgetBytes is the RAM for resident expert slots across all layers.
	BudgetBytes int64
	// AutoBudget is set when BudgetBytes was chosen from free memory.
	AutoBudget autoBudget
	// Tau is the threshold mode's weight rule: a missing expert is read when
	// its renormalized top-k weight is >= Tau (Tau 0 reads every one, the
	// exact routing; Tau >= 1 reads none).
	Tau float64
	// ExactBoundaryLayers / ExactBoundaryTail protect the first N and last M
	// layers (e.g. "2" -> L0, L1, L38, L39; "1:0" -> L0 only; "2:1" -> L0, L1,
	// L39) from threshold expert dropping so boundary layers run exact top-k
	// routing with zero extra RAM cost.
	ExactBoundaryLayers int
	ExactBoundaryTail   int
	// Renorm scales a token's kept weights back to its full routing mass
	// when routes were dropped (inkling2's THRESHOLD_RENORM; off by default).
	Renorm bool
	// Readers is the number of parallel blob readers.
	Readers int
	// ReadChunkKB splits on-demand expert reads into jobs of this many KB
	// shared by all readers (0: one reader per expert).
	ReadChunkKB int
	// MLXCacheMB caps the MLX buffer cache.
	MLXCacheMB int
	// DirectSlots writes read experts straight into the slot banks' unified
	// memory instead of through a staging buffer and an MLX slice update.
	// Same bytes; on by default.
	DirectSlots bool
	// Overlap queues a decode visit's resident routes before its SSD reads
	// finish. Same result; on by default; needs DirectSlots.
	Overlap bool
	// SkipDropped leaves the routes the threshold drops out of a decode
	// visit's gathers instead of running them on a stand-in expert with
	// weight 0. On by default.
	SkipDropped bool
	// Prefetch is the router look-ahead (expert_prefetch.go,
	// OLLAMA_QWEN4_PREFETCH, OLLAMA_QWEN4_PREFETCH_N); needs DirectSlots.
	Prefetch prefetchConfig
	// DraftRows is the threshold mode's speculative verify policy
	// (expert_draft_rows.go, OLLAMA_QWEN4_DRAFT_TAU/ROUGH/SHARE).
	DraftRows draftRowPolicy
	// SlotPlan shares the slots among layers (expert_plan.go,
	// OLLAMA_QWEN4_SLOT_PLAN); uniform by default.
	SlotPlan slotPlan
	// Rebalance moves slots between layers at request boundaries
	// (OLLAMA_QWEN4_SLOT_REBALANCE); off by default.
	Rebalance rebalanceConfig
	// Evict picks eviction victims (expert_evict.go, OLLAMA_QWEN4_EVICT);
	// lru by default.
	Evict evictPolicy
	// LayerStatsPath receives one JSON line of per-layer counters per
	// request (OLLAMA_QWEN4_LAYER_STATS).
	LayerStatsPath string
}

func defaultExpertCacheConfig() expertCacheConfig {
	return expertCacheConfig{
		Tau: defaultExpertTau, ExactBoundaryLayers: defaultExactBoundaryLayers, ExactBoundaryTail: defaultExactBoundaryLayers, Readers: 16, ReadChunkKB: 256, MLXCacheMB: defaultMLXCacheMB,
		DirectSlots: true, Overlap: true, SkipDropped: true,
		Prefetch: defaultPrefetchConfig(), DraftRows: defaultDraftRowPolicy,
	}
}

// parseExactBoundaryLayers parses OLLAMA_QWEN4_EXACT_BOUNDARY_LAYERS: either
// a single non-negative integer N (symmetric: first N and last N layers) or
// an asymmetric pair "first:last" (e.g. "1:0", "2:1", "0:1").
func parseExactBoundaryLayers(s string) (first, last int, err error) {
	s = strings.TrimSpace(s)
	if strings.EqualFold(s, "off") {
		return 0, 0, nil
	}
	if a, b, ok := strings.Cut(s, ":"); ok {
		first, err1 := strconv.Atoi(strings.TrimSpace(a))
		last, err2 := strconv.Atoi(strings.TrimSpace(b))
		if err1 != nil || err2 != nil || first < 0 || last < 0 {
			return 0, 0, fmt.Errorf("%s=%q: want N or first:last with integers >= 0", envExactBoundaryLayers, s)
		}
		return first, last, nil
	}
	n, err := strconv.Atoi(s)
	if err != nil || n < 0 {
		return 0, 0, fmt.Errorf("%s=%q: want N or first:last with integers >= 0", envExactBoundaryLayers, s)
	}
	return n, n, nil
}

func formatExactBoundaryLayers(first, last int) string {
	if first == last {
		return strconv.Itoa(first)
	}
	return fmt.Sprintf("%d:%d", first, last)
}

// loadResidentCacheSizing parses only the expert cache settings needed for
// ResidentBytes (mode, MLX cache cap, and slot budget), avoiding disk I/O such
// as reading OLLAMA_QWEN4_SLOT_PLAN.
func loadResidentCacheSizing(getenv func(string) string) (budgetBytes int64, mlxCacheMB int, enabled bool, err error) {
	mode, err := parseExpertMode(getenv(envExpertMode))
	if err != nil {
		return 0, 0, false, err
	}
	if mode == expertModeResident {
		return 0, 0, false, nil
	}
	mlxCacheMB = defaultMLXCacheMB
	if v := getenv(envMLXCacheMB); v != "" {
		n, err := strconv.Atoi(v)
		if err != nil || n < 0 {
			return 0, 0, false, fmt.Errorf("%s=%q: want megabytes >= 0", envMLXCacheMB, v)
		}
		mlxCacheMB = n
	}
	budget := getenv(envExpertBudget)
	if budget == "" {
		budget = defaultExpertBudget
	}
	budgetBytes, _, err = parseBudget(budget, int64(mlxCacheMB)<<20)
	if err != nil {
		return 0, 0, false, err
	}
	return budgetBytes, mlxCacheMB, true, nil
}

// loadExpertCacheConfig reads the cache settings strictly. enabled is false in
// resident mode.
func loadExpertCacheConfig() (cfg expertCacheConfig, enabled bool, err error) {
	return loadExpertCacheConfigFrom(os.Getenv)
}

// loadExpertCacheConfigForLoad reads the cache settings for model load: if
// OLLAMA_QWEN4_SLOT_PLAN points to an unreadable file (e.g. macOS TCC or iCloud
// eviction), it logs a warning and falls back to uniform slots rather than
// failing model load.
func loadExpertCacheConfigForLoad() (cfg expertCacheConfig, enabled bool, err error) {
	return loadExpertCacheConfigWithOptions(os.Getenv, true)
}

// loadExpertCacheConfigFrom reads the cache settings through getenv
// (cmd/qwen4-kld validates its policies' settings without the process env).
func loadExpertCacheConfigFrom(getenv func(string) string) (cfg expertCacheConfig, enabled bool, err error) {
	return loadExpertCacheConfigWithOptions(getenv, false)
}

func loadExpertCacheConfigWithOptions(getenv func(string) string, fallbackSlotPlan bool) (cfg expertCacheConfig, enabled bool, err error) {
	cfg = defaultExpertCacheConfig()
	if cfg.Mode, err = parseExpertMode(getenv(envExpertMode)); err != nil {
		return cfg, false, err
	}
	if v := getenv(envMLXCacheMB); v != "" {
		n, err := strconv.Atoi(v)
		if err != nil || n < 0 {
			return cfg, false, fmt.Errorf("%s=%q: want megabytes >= 0", envMLXCacheMB, v)
		}
		cfg.MLXCacheMB = n
	}
	budget := getenv(envExpertBudget)
	if budget == "" {
		budget = defaultExpertBudget
	}
	if cfg.BudgetBytes, cfg.AutoBudget, err = parseBudget(budget, int64(cfg.MLXCacheMB)<<20); err != nil {
		return cfg, false, err
	}
	if v := getenv(envExpertTau); v != "" {
		tau, err := strconv.ParseFloat(strings.TrimSpace(v), 64)
		if err != nil || math.IsNaN(tau) || tau < 0 {
			return cfg, false, fmt.Errorf("%s=%q: want a number >= 0", envExpertTau, v)
		}
		cfg.Tau = tau
	}
	for _, setting := range []struct {
		name string
		dst  *bool
	}{
		{envThresholdRenorm, &cfg.Renorm},
		{envDirectSlots, &cfg.DirectSlots},
		{envOverlap, &cfg.Overlap},
		{envSkipDropped, &cfg.SkipDropped},
	} {
		switch v := strings.ToLower(strings.TrimSpace(getenv(setting.name))); v {
		case "":
		case "1", "on", "true":
			*setting.dst = true
		case "0", "off", "false":
			*setting.dst = false
		default:
			return cfg, false, fmt.Errorf("%s=%q: want on or off", setting.name, v)
		}
	}
	for _, setting := range []struct {
		name string
		dst  *int
		min  int
	}{
		{envExpertReaders, &cfg.Readers, 1},
		{envReadChunkKB, &cfg.ReadChunkKB, 0},
	} {
		if v := getenv(setting.name); v != "" {
			n, err := strconv.Atoi(v)
			if err != nil || n < setting.min {
				return cfg, false, fmt.Errorf("%s=%q: want an integer >= %d", setting.name, v, setting.min)
			}
			*setting.dst = n
		}
	}
	if v := getenv(envExactBoundaryLayers); v != "" {
		first, last, err := parseExactBoundaryLayers(v)
		if err != nil {
			return cfg, false, err
		}
		cfg.ExactBoundaryLayers, cfg.ExactBoundaryTail = first, last
	}
	if cfg.Prefetch, err = prefetchConfigFrom(getenv); err != nil {
		return cfg, false, err
	}
	if cfg.DraftRows, err = draftRowPolicyFrom(getenv); err != nil {
		return cfg, false, err
	}
	if cfg.SlotPlan, err = parseSlotPlan(getenv(envSlotPlan), getenv); err != nil {
		if fallbackSlotPlan && isSlotPlanReadError(err) {
			slog.Warn("Qwen slot plan unreadable; falling back to uniform slots", "plan", strings.TrimSpace(getenv(envSlotPlan)), "error", err)
			cfg.SlotPlan = slotPlan{}
		} else {
			return cfg, false, err
		}
	}
	if cfg.Rebalance, err = parseRebalance(getenv(envSlotRebalance)); err != nil {
		return cfg, false, err
	}
	if cfg.Evict, err = parseEvict(getenv(envEvict)); err != nil {
		return cfg, false, err
	}
	cfg.LayerStatsPath = strings.TrimSpace(getenv(envLayerStats))
	return cfg, cfg.Mode != expertModeResident, nil
}

// parseBudget reads a budget in MB or an auto spec. Auto budgets are chosen
// now from reclaimable memory.
func parseBudget(v string, mlxCacheBytes int64) (int64, autoBudget, error) {
	a, isAuto, err := parseAutoBudget(v)
	if err != nil {
		return 0, a, err
	}
	if isAuto {
		free, ferr := reclaimableMemory()
		return a.choose(free, ferr, mlxCacheBytes), a, nil
	}
	mb, err := strconv.ParseFloat(strings.TrimSpace(v), 64)
	if err != nil || math.IsNaN(mb) || mb <= 0 {
		return 0, a, fmt.Errorf("%s=%q: want megabytes > 0, auto or auto:MIN-MAX", envExpertBudget, v)
	}
	return int64(mb * 1e6), a, nil
}

// allocateSlots shares budget bytes among layers in proportion to weights.
// Each layer gets between minSlots and experts slots; perExpert holds one
// expert's bytes per layer. (inkling2's allocator.)
func allocateSlots(perExpert []int64, weights []float64, budget int64, experts, minSlots int) ([]int, error) {
	n := len(perExpert)
	slots := make([]int, n)
	total := func(s []int) int64 {
		var sum int64
		for i, v := range s {
			sum += int64(v) * perExpert[i]
		}
		return sum
	}
	for i := range slots {
		slots[i] = experts
	}
	if total(slots) <= budget {
		return slots, nil
	}
	for i := range slots {
		slots[i] = minSlots
	}
	if need := total(slots); need > budget {
		return nil, fmt.Errorf("Qwen expert budget %.0f MB is below the minimum of %d experts per layer (%.0f MB)",
			float64(budget)/1e6, minSlots, float64(need)/1e6)
	}
	at := func(k float64) []int {
		s := make([]int, n)
		for i := range s {
			s[i] = min(experts, max(minSlots, int(math.Floor(k*weights[i]))))
		}
		return s
	}
	lo, hi := 0.0, 1.0
	for total(at(hi)) <= budget && hi < 1e12 {
		hi *= 2
	}
	for range 100 {
		mid := (lo + hi) / 2
		if total(at(mid)) <= budget {
			lo = mid
		} else {
			hi = mid
		}
	}
	slots = at(lo)
	// Hand out what the rounding left, to the layers furthest below their share.
	for {
		used := total(slots)
		best, gap := -1, math.Inf(-1)
		for i := range slots {
			if slots[i] >= experts || used+perExpert[i] > budget {
				continue
			}
			if g := lo*weights[i] - float64(slots[i]); g > gap {
				best, gap = i, g
			}
		}
		if best < 0 {
			return slots, nil
		}
		slots[best]++
	}
}
