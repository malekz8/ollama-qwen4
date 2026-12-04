package qwen4_exp

import (
	"fmt"
	"os/exec"
	"regexp"
	"strconv"
	"strings"
)

// Automatic expert budget (OLLAMA_QWEN4_EXPERT_BUDGET_MB=auto[:MIN-MAX],
// the default being auto:2000-5000): at load the slot budget follows the
// memory that can be reclaimed now (total minus wired, anonymous and
// compressed pages), less what the rest of the model needs and a margin,
// clamped to [MIN, MAX] MB. Chosen once per load. (inkling2's
// expert_budget_auto.go.)
const (
	defaultAutoBudgetMinMB = 2000
	defaultAutoBudgetMaxMB = 5000
	// What the model needs besides the slots: resident non-expert weights
	// (attention, shared experts, routers, embeddings and head: 3.0 GB in the
	// qwen4:35b-a3b-q4 manifest, plus the 8-bit MTP head with its experts:
	// 0.96 GB), KV and recurrent state and scratch, and a margin for the
	// rest of the system. The Engram tables are host-mapped and not counted;
	// the MLX buffer cache is counted apart.
	autoBudgetFixedBytes  = 4_500_000_000
	autoBudgetMarginBytes = 2_000_000_000
)

type autoBudget struct {
	on         bool
	minB, maxB int64
}

// parseAutoBudget reads "auto" or "auto:MIN-MAX" (MB); ok false when v is not
// an auto spec.
func parseAutoBudget(v string) (autoBudget, bool, error) {
	v = strings.ToLower(strings.TrimSpace(v))
	if v != "auto" && !strings.HasPrefix(v, "auto:") {
		return autoBudget{}, false, nil
	}
	a := autoBudget{on: true, minB: defaultAutoBudgetMinMB * 1e6, maxB: defaultAutoBudgetMaxMB * 1e6}
	if rng, ok := strings.CutPrefix(v, "auto:"); ok {
		lo, hi, ok := strings.Cut(rng, "-")
		l, err1 := strconv.ParseFloat(lo, 64)
		h, err2 := strconv.ParseFloat(hi, 64)
		if !ok || err1 != nil || err2 != nil || l <= 0 || h < l {
			return a, true, fmt.Errorf("%s=%q: want auto or auto:MIN-MAX in MB", envExpertBudget, v)
		}
		a.minB, a.maxB = int64(l*1e6), int64(h*1e6)
	}
	return a, true, nil
}

// choose returns the budget for reclaimable bytes (err: the floor).
func (a autoBudget) choose(reclaimable int64, err error, mlxCacheBytes int64) int64 {
	if err != nil {
		return a.minB
	}
	b := reclaimable - autoBudgetFixedBytes - autoBudgetMarginBytes - mlxCacheBytes
	return min(a.maxB, max(a.minB, b))
}

var (
	vmPageSize = regexp.MustCompile(`page size of (\d+) bytes`)
	vmLine     = regexp.MustCompile(`(?m)^(.+?):\s+(\d+)\.?$`)
)

// usedFromVMStat returns the bytes of wired, anonymous and compressor pages.
func usedFromVMStat(out string) (int64, error) {
	m := vmPageSize.FindStringSubmatch(out)
	if m == nil {
		return 0, fmt.Errorf("vm_stat: no page size")
	}
	page, _ := strconv.ParseInt(m[1], 10, 64)
	pages := map[string]int64{}
	for _, l := range vmLine.FindAllStringSubmatch(out, -1) {
		n, _ := strconv.ParseInt(l[2], 10, 64)
		pages[l[1]] = n
	}
	var used int64
	for _, key := range []string{"Pages wired down", "Anonymous pages", "Pages occupied by compressor"} {
		n, ok := pages[key]
		if !ok {
			return 0, fmt.Errorf("vm_stat: no %q", key)
		}
		used += n * page
	}
	return used, nil
}

// reclaimableMemory is total memory minus wired, anonymous and compressed pages.
func reclaimableMemory() (int64, error) {
	total, err := totalMemoryBytes()
	if err != nil {
		return 0, err
	}
	out, err := exec.Command("vm_stat").Output()
	if err != nil {
		return 0, fmt.Errorf("vm_stat: %w", err)
	}
	used, err := usedFromVMStat(string(out))
	if err != nil {
		return 0, err
	}
	return total - used, nil
}
