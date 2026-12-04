package main

import (
	"fmt"
	"os"
	"os/exec"
	"regexp"
	"strconv"
	"time"
)

// Floors of the RAM gate for qwen4:35b-a3b-q4 (2026-12-04 import): dense
// weights 3.0 GB and the MTP head 0.96 GB load into RAM whatever the
// manifest sum says, and 2.5 GB of reclaimable memory must stay free.
const (
	denseFloor = 3.0e9
	mtpFloor   = 0.96e9
	marginGate = 2.5e9
)

// gate is the RAM check before loading: the dense weights and MTP head, the
// expert budget, the MLX buffer cache cap, the caches, scratch and a margin
// must fit in the memory that can be reclaimed (total minus wired,
// anonymous and compressed pages).
type gate struct {
	reclaimable, fixed, budget, mlxCache, kv, scratch, margin int64
}

func (g gate) need() int64 { return g.fixed + g.budget + g.mlxCache + g.kv + g.scratch + g.margin }
func (g gate) ok() bool    { return g.reclaimable >= g.need() }

var (
	vmPageSize = regexp.MustCompile(`page size of (\d+) bytes`)
	vmLine     = regexp.MustCompile(`(?m)^(.+?):\s+(\d+)\.?$`)
)

// parseVMStat returns the bytes of wired, anonymous and compressor pages from
// vm_stat output.
func parseVMStat(out string) (used int64, err error) {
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
	for _, key := range []string{"Pages wired down", "Anonymous pages", "Pages occupied by compressor"} {
		n, ok := pages[key]
		if !ok {
			return 0, fmt.Errorf("vm_stat: no %q", key)
		}
		used += n * page
	}
	return used, nil
}

func reclaimableBytes() (int64, error) {
	total, err := totalMemory()
	if err != nil {
		return 0, err
	}
	out, err := exec.Command("vm_stat").Output()
	if err != nil {
		return 0, fmt.Errorf("vm_stat: %w", err)
	}
	used, err := parseVMStat(string(out))
	if err != nil {
		return 0, err
	}
	return total - used, nil
}

func pressureName(level uint32) string {
	switch {
	case level >= 4:
		return "critical"
	case level >= 2:
		return "warning"
	}
	return "normal"
}

// The watchdog aborts when memory pressure stays at warning (2) or worse
// for warnHold, or critical (4) for criticalHold: stricter than inkling-kld
// (critical for 5 s), after a red-pressure episode on the 16 GB Mac.
const (
	warnHold     = 2 * time.Second
	criticalHold = time.Second
	watchEvery   = 250 * time.Millisecond
)

// pressureWatch tracks how long pressure has stayed high.
type pressureWatch struct {
	warnSince, criticalSince time.Time
}

// observe records a pressure level read at now and reports whether to
// abort, and why.
func (w *pressureWatch) observe(level uint32, now time.Time) (bool, string) {
	if level >= 4 {
		if w.criticalSince.IsZero() {
			w.criticalSince = now
		}
		if now.Sub(w.criticalSince) >= criticalHold {
			return true, fmt.Sprintf("memory pressure critical for %s", now.Sub(w.criticalSince).Round(time.Millisecond))
		}
	} else {
		w.criticalSince = time.Time{}
	}
	if level >= 2 {
		if w.warnSince.IsZero() {
			w.warnSince = now
		}
		if now.Sub(w.warnSince) >= warnHold {
			return true, fmt.Sprintf("memory pressure %s (level %d) for %s", pressureName(level), level, now.Sub(w.warnSince).Round(time.Millisecond))
		}
	} else {
		w.warnSince = time.Time{}
	}
	return false, ""
}

// watchdog polls the memory pressure level and exits the process when
// pressureWatch says so: MLX state cannot be released safely from another
// goroutine, and exiting frees everything at once.
func watchdog(every time.Duration) (stop func()) {
	done := make(chan struct{})
	go func() {
		ticker := time.NewTicker(every)
		defer ticker.Stop()
		var w pressureWatch
		last := uint32(1)
		for {
			select {
			case <-done:
				return
			case <-ticker.C:
			}
			level, err := pressureLevel()
			if err != nil {
				continue
			}
			if level != last {
				fmt.Fprintf(os.Stderr, "%s memory pressure %s (level %d)\n", time.Now().Format(time.TimeOnly), pressureName(level), level)
				last = level
			}
			if abort, why := w.observe(level, time.Now()); abort {
				fmt.Fprintf(os.Stderr, "%s WATCHDOG: %s, aborting\n", time.Now().Format(time.TimeOnly), why)
				os.Exit(3)
			}
		}
	}()
	return func() { close(done) }
}
