package qwen4_exp

import (
	"fmt"
	"os"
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
	defaultAutoBudgetMaxMB = 5600
	// Base resident non-expert weights + KV/scratch with full RAM embeddings
	// (~3.0 GB non-expert + ~0.96 GB 8-bit MTP + ~0.54 GB KV/work = 4.5 GB).
	// autoFixedBytes() subtracts SSD embedding savings (~540 MB) and smaller
	// external MTP files (e.g. Q5_K saves ~320 MB) so auto-budgeting uses the
	// real footprint and allocates ~4.8-5.2 GB of experts when Chrome is closed.
	autoBudgetFixedBytes  = 4_500_000_000
	autoBudgetMarginBytes = 3_500_000_000
)

func autoFixedBytes() int64 {
	fixed := int64(autoBudgetFixedBytes)
	if ssd, err := embedFromSSD(); err == nil && ssd {
		fixed -= 540_000_000
	}
	if p := strings.TrimSpace(os.Getenv(envMTPFile)); p != "" && !strings.EqualFold(p, "off") {
		if info, err := os.Stat(p); err == nil && info.Size() < 960_000_000 {
			fixed -= 960_000_000 - info.Size()
		}
	}
	return fixed
}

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
	b := reclaimable - autoFixedBytes() - autoBudgetMarginBytes - mlxCacheBytes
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

// wiredFromVMStat returns wired bytes from vm_stat output.
func wiredFromVMStat(out string) (int64, error) {
	m := vmPageSize.FindStringSubmatch(out)
	if m == nil {
		return 0, fmt.Errorf("vm_stat: no page size")
	}
	page, _ := strconv.ParseInt(m[1], 10, 64)
	for _, l := range vmLine.FindAllStringSubmatch(out, -1) {
		if l[1] == "Pages wired down" {
			n, _ := strconv.ParseInt(l[2], 10, 64)
			return n * page, nil
		}
	}
	return 0, fmt.Errorf("vm_stat: no %q", "Pages wired down")
}

// reclaimableMemory returns physical RAM minus wired pages (matching Studio's
// preflight and Bonsai's RAM gate so macOS may compress idle app pages while
// keeping the resident expert bank at normal memory pressure).
func reclaimableMemory() (int64, error) {
	total, err := totalMemoryBytes()
	if err != nil {
		return 0, err
	}
	out, err := exec.Command("vm_stat").Output()
	if err != nil {
		return 0, fmt.Errorf("vm_stat: %w", err)
	}
	wired, err := wiredFromVMStat(string(out))
	if err != nil {
		return 0, err
	}
	return total - wired, nil
}
