package qwen4_exp

import (
	"fmt"
	"log/slog"
	"os"
	"slices"
	"strconv"
	"strings"

	"github.com/ollama/ollama/mlx"
)

// Policy is one SSD expert cache setting for offline evaluation
// (cmd/qwen4-kld): OLLAMA_QWEN4_* assignments applied over the run's
// baseline environment, and Block > 0 to run the scored positions as
// speculative verify forwards of Block+1 rows (every draft accepted,
// teacher-forced; the draft-row policy applies to rows 1..Block).
type Policy struct {
	Name  string
	Env   [][2]string // ordered (name, value) pairs
	Block int
}

func (p Policy) String() string { return p.Name }

// policyEnv are the settings a policy may change between runs on the loaded
// model. The budget, the reader count and the MLX cache cap are fixed for a
// whole run (the RAM gate counts them).
var policyEnv = []string{
	envExpertMode, envExpertTau, envExactBoundaryLayers, envThresholdRenorm, envReadChunkKB, envDirectSlots, envOverlap, envSkipDropped,
	envPrefetch, envPrefetchN, envDraftTau, envDraftTauStep, envDraftRough, envDraftShare, envSlotPlan, envSlotRebalance, envEvict,
}

// ParsePolicy reads terms joined by '+':
//
//	exact                      OLLAMA_QWEN4_EXPERT_MODE=exact
//	thr:T (threshold:T)        EXPERT_MODE=threshold, EXPERT_TAU=T
//	renorm[:on|off]            THRESHOLD_RENORM
//	prefetch:off|tau|router[:N]  PREFETCH (and PREFETCH_N)
//	draft:off|T                DRAFT_TAU (draft-row policy)
//	rough:M                    DRAFT_ROUGH
//	share:off|S                DRAFT_SHARE
//	skip:on|off                SKIP_DROPPED
//	overlap:on|off             OVERLAP
//	direct:on|off              DIRECT_SLOTS
//	chunk:KB                   READ_CHUNK_KB
//	block:K                    verify forwards of K+1 rows (draft-row mode)
//	plan:SPEC                  SLOT_PLAN (uniform, l0-5=2;l30-39=0.5 with ';'
//	                           between items, auto:PATH or PATH; case kept)
//	rebalance[:on|off|N]       SLOT_REBALANCE (moves at window boundaries)
//	OLLAMA_QWEN4_NAME=value    any of the settings above by name
//
// e.g. exact, thr:0.08, thr:0.12+prefetch:off, thr:0.08+block:2+draft:0.3.
// The values are checked the way the expert cache reads them.
func ParsePolicy(spec string) (Policy, error) {
	spec = strings.TrimSpace(spec)
	p := Policy{Name: spec}
	if spec == "" {
		return p, fmt.Errorf("empty policy")
	}
	set := func(name, value string) {
		for i := range p.Env {
			if p.Env[i][0] == name {
				p.Env[i][1] = value
				return
			}
		}
		p.Env = append(p.Env, [2]string{name, value})
	}
	onOff := func(term, name string, args []string) error {
		switch {
		case len(args) == 0:
			set(name, "on")
		case len(args) == 1 && (args[0] == "on" || args[0] == "off"):
			set(name, args[0])
		default:
			return fmt.Errorf("policy %q: want %s[:on|off]", spec, term)
		}
		return nil
	}
	one := func(term, name string, args []string) error {
		if len(args) != 1 || args[0] == "" {
			return fmt.Errorf("policy %q: want %s:<value>", spec, term)
		}
		set(name, args[0])
		return nil
	}
	for _, raw := range strings.Split(spec, "+") {
		raw = strings.TrimSpace(raw)
		if len(raw) > 5 && strings.EqualFold(raw[:5], "plan:") {
			set(envSlotPlan, raw[5:])
			continue
		}
		if name, value, ok := strings.Cut(raw, "="); ok {
			name = strings.ToUpper(strings.TrimSpace(name))
			if !slices.Contains(policyEnv, name) {
				return p, fmt.Errorf("policy %q: %s is not a per-policy setting (want one of %s)", spec, name, strings.Join(policyEnv, ", "))
			}
			set(name, strings.TrimSpace(value))
			continue
		}
		term := strings.ToLower(raw)
		parts := strings.Split(term, ":")
		args := parts[1:]
		var err error
		switch parts[0] {
		case "exact":
			if len(args) != 0 {
				return p, fmt.Errorf("policy %q: exact takes no value", spec)
			}
			set(envExpertMode, "exact")
		case "thr", "threshold", "tau":
			set(envExpertMode, "threshold")
			if len(args) > 1 {
				return p, fmt.Errorf("policy %q: want thr:<tau>", spec)
			}
			if len(args) == 1 {
				set(envExpertTau, args[0])
			}
		case "renorm":
			err = onOff("renorm", envThresholdRenorm, args)
		case "skip":
			err = onOff("skip", envSkipDropped, args)
		case "overlap":
			err = onOff("overlap", envOverlap, args)
		case "direct":
			err = onOff("direct", envDirectSlots, args)
		case "prefetch":
			if len(args) < 1 || len(args) > 2 {
				return p, fmt.Errorf("policy %q: want prefetch:off|tau|router[:N]", spec)
			}
			set(envPrefetch, args[0])
			if len(args) == 2 {
				set(envPrefetchN, args[1])
			}
		case "draft":
			err = one("draft", envDraftTau, args)
		case "rough":
			err = one("rough", envDraftRough, args)
		case "share":
			err = one("share", envDraftShare, args)
		case "chunk":
			err = one("chunk", envReadChunkKB, args)
		case "rebalance":
			switch {
			case len(args) == 0:
				set(envSlotRebalance, "on")
			case len(args) == 1:
				set(envSlotRebalance, args[0])
			default:
				return p, fmt.Errorf("policy %q: want rebalance[:on|off|N]", spec)
			}
		case "block":
			if len(args) != 1 {
				return p, fmt.Errorf("policy %q: want block:K", spec)
			}
			if p.Block, err = strconv.Atoi(args[0]); err != nil || p.Block < 1 || p.Block > 15 {
				return p, fmt.Errorf("policy %q: want block:K with 1 <= K <= 15", spec)
			}
		default:
			return p, fmt.Errorf("policy %q: unknown term %q", spec, raw)
		}
		if err != nil {
			return p, err
		}
	}
	// Check the values as the cache reads them (budget: any valid number).
	env := map[string]string{envExpertBudget: "1"}
	for _, kv := range p.Env {
		env[kv[0]] = kv[1]
	}
	if _, _, err := loadExpertCacheConfigFrom(func(name string) string { return env[name] }); err != nil {
		return p, fmt.Errorf("policy %q: %w", spec, err)
	}
	return p, nil
}

// referencePolicy is the exact model the reference runs: exact routing,
// no prefetch (exact is bit identical either way).
var referencePolicy = Policy{Name: "exact", Env: [][2]string{{envExpertMode, "exact"}, {envPrefetch, "off"}}}

// envBaseline is the process environment of the per-policy settings,
// restored around each policy.
type envBaseline map[string]*string

func captureEnv() envBaseline {
	b := envBaseline{}
	for _, name := range policyEnv {
		if v, ok := os.LookupEnv(name); ok {
			b[name] = &v
		} else {
			b[name] = nil
		}
	}
	return b
}

func (b envBaseline) restore() {
	for name, v := range b {
		if v == nil {
			os.Unsetenv(name)
		} else {
			os.Setenv(name, *v)
		}
	}
}

// applyPolicy sets the policy's environment over the baseline and
// reconfigures the expert cache from it: the slot banks go back to their
// load-time contents and the prefetcher and verify state start empty. The
// budget and the reader count stay as loaded.
func (m *Model) applyPolicy(p Policy, base envBaseline) error {
	if m.experts == nil {
		return fmt.Errorf("the Qwen SSD expert cache is off")
	}
	base.restore()
	for _, kv := range p.Env {
		os.Setenv(kv[0], kv[1])
	}
	cfg, _, err := loadExpertCacheConfigFrom(func(name string) string {
		if name == envExpertBudget {
			return "1" // kept as loaded; an auto budget would re-measure memory
		}
		return os.Getenv(name)
	})
	if err != nil {
		return fmt.Errorf("policy %s: %w", p, err)
	}
	return m.experts.reconfigure(cfg)
}

// reconfigure switches the cache to cfg's runtime settings (mode, tau,
// renorm, read chunks, direct slots, overlap, skip, prefetch, draft rows,
// slot plan, rebalance, MLX cache cap), resizes the banks to the plan and
// resets every slot bank to its load-time contents.
func (c *expertCache) reconfigure(cfg expertCacheConfig) error {
	c.pf.settleAll()
	cfg.BudgetBytes, cfg.AutoBudget, cfg.Readers = c.cfg.BudgetBytes, c.cfg.AutoBudget, c.cfg.Readers
	if cfg.MLXCacheMB != c.cfg.MLXCacheMB {
		mlx.SetCacheLimit(cfg.MLXCacheMB << 20)
	}
	c.store.chunkBytes = int64(cfg.ReadChunkKB) << 10
	if cfg.Prefetch.Predictor != prefetchOff && !cfg.DirectSlots {
		slog.Warn("Qwen expert prefetch needs direct slot writes; it is off", "setting", envDirectSlots)
		cfg.Prefetch.Predictor = prefetchOff
	}
	cfg.LayerStatsPath = c.cfg.LayerStatsPath
	slots, _, err := c.planSlots(cfg.SlotPlan)
	if err != nil {
		return err
	}
	c.cfg = cfg
	c.pf = newPrefetcher(c, cfg.Prefetch, len(c.layers))
	c.verify = verifyState{}
	if err := c.resizeLayers(slots); err != nil {
		return err
	}
	c.baseSlots = slots
	c.boundary.Store(false)
	c.statsMu.Lock()
	c.stats.Mode, c.stats.Prefetch = cfg.Mode.String(), cfg.Prefetch.String()
	c.statsMu.Unlock()
	for _, s := range c.layers {
		if err := s.reset(); err != nil {
			return err
		}
		s.recency.reset()
	}
	c.clock = 0
	c.rebal.reset(c)
	return nil
}

// reset puts expert i back in slot i for every slot, as attach filled the
// bank, reading only the slots that hold something else.
func (s *expertSlots) reset() error {
	c := s.cache
	s.waitIdle()
	clear(s.lastUse)
	s.uses.reset()
	var missing []int
	for slot := range s.slots {
		if s.slotExpert[slot] != slot {
			missing = append(missing, slot)
		}
	}
	if len(missing) == 0 {
		return nil
	}
	for _, slot := range missing {
		if old := s.slotExpert[slot]; old >= 0 {
			s.expertSlot[old] = -1
			s.resident--
		}
		s.slotExpert[slot] = -1
	}
	if views, ok := s.slotViews(); ok {
		parts := c.store.layers[s.layer].parts
		dsts := make([][expertParts][]byte, len(missing))
		for i, slot := range missing {
			for p := range views {
				dsts[i][p] = slotPart(views[p], slot, parts[p].stride)
			}
		}
		if err := c.readAll(s.layer, missing, dsts); err != nil {
			return err
		}
	} else {
		bufs, data, err := c.fetchExperts(s.layer, missing)
		if err != nil {
			return err
		}
		for i, slot := range missing {
			s.writeSlot(slot, data[i])
			c.release(bufs[i])
		}
		banks := s.arrays()
		mlx.Eval(banks[:]...)
	}
	for _, slot := range missing {
		s.adopt(slot, slot)
	}
	return nil
}
