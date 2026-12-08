package qwen4_exp

import (
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"

	"github.com/ollama/ollama/api"
)

// Settings reports every OLLAMA_QWEN4_* setting as this process would apply
// it at the next Qwen 4 load (after inkling2's settings_report.go). Values
// come from this package's own parsers, so the report cannot drift from
// what a load does. Groups are prefixed "qwen4 " so a client can tell them
// from the OLLAMA_INKLING_* rows of the same reply.
//
// Error marks a value that makes the load fail. A value the runner ignores
// (it warns and applies a default) is shown as the value that applies, with
// Unused saying why.
func Settings() []api.InklingSetting {
	var out []*api.InklingSetting // pointers: rows are amended after they are added
	add := func(group, env, value, def, help string) *api.InklingSetting {
		src := "default"
		if envSet(env) {
			src = "env"
		}
		out = append(out, &api.InklingSetting{Group: group, Name: env, Value: value, Default: def, Source: src, Help: help})
		return out[len(out)-1]
	}
	raw := func(env string) string { return strings.TrimSpace(os.Getenv(env)) }
	// fail marks a value that stops the load.
	fail := func(s *api.InklingSetting, err error) {
		if err != nil {
			s.Value, s.Error = raw(s.Name), err.Error()
		}
	}
	// ignored marks a value the runner replaces by applied.
	ignored := func(s *api.InklingSetting, err error, applied string) {
		if err != nil {
			s.Unused = err.Error() + "; " + applied + " applies"
		}
	}
	path := func(env string) string {
		if v := raw(env); v != "" && !strings.EqualFold(v, "off") {
			return v
		}
		return "off"
	}

	// --- SSD expert cache ---------------------------------------------------
	const ex, pf, spec = "qwen4 experts", "qwen4 prefetch", "qwen4 speculation"
	def := defaultExpertCacheConfig()
	cfg, enabled, cfgErr := loadExpertCacheConfig()
	if cfgErr != nil {
		enabled = cfg.Mode != expertModeResident // the parse stopped early; the mode is read first
	}
	// Expert rows: after a parse error the config is partial, so a set
	// variable shows its raw value and the failing one carries the error.
	expert := func(group, env, value, def, help string) *api.InklingSetting {
		if cfgErr != nil && envSet(env) {
			value = raw(env)
		}
		s := add(group, env, value, def, help)
		if errNames(cfgErr, env) {
			s.Error = cfgErr.Error()
		}
		return s
	}
	noCache := ""
	if !enabled {
		noCache = "expert mode is resident (the SSD expert cache is off)"
	}
	unless := func(reason string, cond bool) string {
		if noCache != "" {
			return noCache
		}
		if cond {
			return reason
		}
		return ""
	}

	expert(ex, envExpertMode, cfg.Mode.String(), def.Mode.String(), "threshold, exact (bit identical to resident) or resident (every expert in RAM, no SSD cache)")
	budget := expert(ex, envExpertBudget, formatMB(cfg.BudgetBytes), defaultExpertBudget, "RAM for resident expert slots: MB, auto or auto:MIN-MAX (from free memory at each load)")
	if a := cfg.AutoBudget; a.on && cfgErr == nil {
		// The runner picks it when it loads; this report runs in the server
		// and shows what a load would pick now. Leading number: launchers parse it.
		budget.Value = fmt.Sprintf("%s (auto %s-%s, chosen at each load from free memory; the runner log has the loaded value)",
			formatMB(cfg.BudgetBytes), formatMB(a.minB), formatMB(a.maxB))
	}
	budget.Unused = noCache

	notThreshold := unless("expert mode is "+cfg.Mode.String(), cfg.Mode != expertModeThreshold)
	expert(ex, envExpertTau, fmtFloat(cfg.Tau), fmtFloat(def.Tau), "read a missing expert at or above this routing weight (lower: more exact, slower)").Unused = notThreshold
	expert(ex, envThresholdRenorm, onOff(cfg.Renorm), onOff(def.Renorm), "on rescales the kept weights of a token with dropped experts").Unused = notThreshold
	expert(ex, envSkipDropped, onOff(cfg.SkipDropped), onOff(def.SkipDropped), "leave dropped routes out of a decode visit's gathers (same result)").Unused = notThreshold
	expert(ex, envExpertReaders, strconv.Itoa(cfg.Readers), strconv.Itoa(def.Readers), "threads reading experts from the SSD").Unused = noCache
	expert(ex, envReadChunkKB, strconv.Itoa(cfg.ReadChunkKB), strconv.Itoa(def.ReadChunkKB), "on-demand expert reads split into jobs of this many KB across all readers (0: one reader per expert)").Unused = noCache
	expert(ex, envDirectSlots, onOff(cfg.DirectSlots), onOff(def.DirectSlots), "write read experts straight into the slot banks (same bytes, fewer copies)").Unused = noCache
	noDirect := unless("direct slots are off", !cfg.DirectSlots)
	expert(ex, envOverlap, onOff(cfg.Overlap), onOff(def.Overlap), "run a visit's resident experts on the GPU while its missing ones are read (same result)").Unused = noDirect
	gpu := add(ex, envGPUSlots, onOff(parseGPUSlots(os.Getenv(envGPUSlots))), "off", "on starts a visit's resident gathers on the GPU before its reads (needs direct slots and overlap)")
	gpu.Unused = firstNonEmpty(noDirect, unless("overlap is off", !cfg.Overlap))
	expert(ex, envEvict, cfg.Evict.String(), def.Evict.String(), "eviction: lru, lfu or lfu:DECAY").Unused = noCache
	expert(ex, envSlotPlan, cfg.SlotPlan.String(), def.SlotPlan.String(), "slots per layer: uniform, lA-B=weight+..., auto[:PATH] or a slot_plan.py file").Unused = noCache
	expert(ex, envSlotRebalance, cfg.Rebalance.String(), def.Rebalance.String(), "move slots between layers at request boundaries: off, on or on:N").Unused = noCache
	emb, embErr := embedFromSSD()
	es := add(ex, envEmbed, map[bool]string{true: "ssd", false: "ram"}[emb], "ssd", "token embedding rows read from the blob (ssd, frees ~540 MB for expert slots) or the table in RAM")
	es.Unused = noCache
	if noCache == "" {
		fail(es, embErr)
	}

	// --- prefetch -------------------------------------------------------------
	pfOff := firstNonEmpty(noDirect, unless("prefetch is off", cfg.Prefetch.Predictor == prefetchOff))
	expert(pf, envPrefetch, cfg.Prefetch.Predictor.String(), def.Prefetch.Predictor.String(), "preload the next layer's experts: off, router or tau (per-row, threshold-aware)").Unused = noDirect
	expert(pf, envPrefetchN, strconv.Itoa(cfg.Prefetch.N), strconv.Itoa(def.Prefetch.N), "experts preloaded per row and layer").Unused = pfOff

	// --- speculation ----------------------------------------------------------
	draftTau, draftRough, draftShare := "off", fmtFloat(defaultDraftRough), "off"
	if cfg.DraftRows.On {
		draftTau, draftRough = fmtFloat(cfg.DraftRows.Tau), fmtFloat(cfg.DraftRows.RoughMass)
		if cfg.DraftRows.Share > 0 {
			draftShare = fmtFloat(cfg.DraftRows.Share)
		}
	}
	noDraftRows := firstNonEmpty(notThreshold, unless("draft rows are off", !cfg.DraftRows.On))
	expert(spec, envDraftTau, draftTau, fmtFloat(defaultDraftTau), "a verify forward's draft row reads an expert no earlier row reads only at or above this weight (off: like row 0)").Unused = notThreshold
	expert(spec, envDraftRough, draftRough, fmtFloat(defaultDraftRough), "stop accepting at a draft row that drops more than this extra mass per visit").Unused = noDraftRows
	expert(spec, envDraftShare, draftShare, "off", "a draft row adds a resident expert no earlier row uses only at or above this weight").Unused = noDraftRows

	lenient, lenientSet, lenientErr := parseQwen4SpecLenient(os.Getenv(envQwen4SpecLenient))
	runnerWide := "runner-wide"
	if v := raw("OLLAMA_SPEC_LENIENT"); v != "" {
		runnerWide += " (OLLAMA_SPEC_LENIENT=" + v + ")"
	}
	lv := runnerWide
	if lenientSet {
		lv = "off"
		if lenient > 0 {
			lv = fmtFloat(lenient)
		}
	}
	ls := add(spec, envQwen4SpecLenient, lv, "runner-wide", "lenient draft acceptance delta for Qwen 4 (off or 0-1; lossy), in place of OLLAMA_SPEC_LENIENT")
	ignored(ls, lenientErr, "the runner-wide setting")
	slack, slackErr := parseQwen4SpecSlack(os.Getenv(envQwen4SpecSlack))
	sv := "off"
	if slack > 0 {
		sv = fmtFloat(slack)
	}
	ignored(add(spec, envQwen4SpecSlack, sv, "off", "accept a draft with min(1, (1+eps) p/q): off or eps > 0 (lossy at T > 0)"), slackErr, "off")

	mtpFile := add(spec, envMTPFile, path(envMTPFile), "off", "safetensors file replacing the checkpoint's MTP head (with PATH.quant.json)")
	if p := raw(envMTPFile); p != "" {
		_, err := os.Stat(p)
		if err == nil {
			_, err = readMTPFileQuant(p + ".quant.json")
		}
		if err != nil {
			fail(mtpFile, fmt.Errorf("%s: %w", envMTPFile, err))
		}
	}
	idFile := func(env, help string) {
		s := add(spec, env, path(env), "off", help)
		if p := s.Value; p != "off" {
			if _, err := loadDraftVocabIDs(p, math.MaxInt32); err != nil {
				fail(s, fmt.Errorf("%s: %w", env, err))
			}
		}
	}
	idFile(envMTPExperts, "JSON {\"ids\": [...]}: the MTP head keeps only these experts")
	idFile(envDraftVocab, "JSON {\"ids\": [...]}: the MTP drafter proposes only these tokens")

	// --- adapters -------------------------------------------------------------
	lora := add("qwen4 adapters", envLoRA, path(envLoRA), "off", "runtime LoRA adapters: name=dir[,name=dir...] (PEFT directories)")
	if spec := raw(envLoRA); spec != "" && spec != "off" {
		entries, err := parseLoRASpec(spec)
		for _, e := range entries {
			if err == nil {
				if _, serr := os.Stat(e.path); serr != nil {
					err = fmt.Errorf("%s adapter %q: %w", envLoRA, e.name, serr)
				}
			}
		}
		fail(lora, err)
	}

	// --- kernels --------------------------------------------------------------
	const kern = "qwen4 kernels"
	fuseOn, fuseErr := fuseFromEnv()
	ignored(add(kern, envFuse, onOff(fuseOn), "on", "merged decode projections and fused small kernels (bit identical); off runs the unfused graph"), fuseErr, "on")
	add(kern, envEagerCache, onOff(parseEagerCache(os.Getenv(envEagerCache))), "on", "evaluate each layer's cache writes as it goes; off leaves them to the forward's final evaluation")

	// --- memory ---------------------------------------------------------------
	const mem, dbg = "qwen4 memory", "qwen4 debug"
	expert(mem, envMLXCacheMB, strconv.Itoa(cfg.MLXCacheMB)+" MB", strconv.Itoa(def.MLXCacheMB)+" MB", "cap on MLX's reusable buffer pool").Unused = noCache
	pc := prefillChunkCap(raw(envPrefillChunk))
	pcv := strconv.Itoa(pc)
	if pc == 0 {
		pcv = "off"
	}
	pcs := add(mem, envPrefillChunk, pcv, strconv.Itoa(defaultPrefillChunk), "largest prefill chunk in tokens (smaller: less scratch memory); off: the runner's default")
	if v := raw(envPrefillChunk); v != "" && v != "off" && v != "0" {
		if n, err := strconv.Atoi(v); err != nil || n <= 0 {
			ignored(pcs, fmt.Errorf("%s=%q: want a token count > 0 or off", envPrefillChunk, v), strconv.Itoa(defaultPrefillChunk))
		}
	}

	// --- debugging --------------------------------------------------------------
	evOn, evAlways := parseExpertEvents(os.Getenv(envExpertEvents))
	ev := onOff(evOn)
	if evAlways {
		ev = "always"
	}
	add(dbg, envExpertEvents, ev, "on", "live per-token expert events at /api/inkling/experts, recorded only while read (off, or always: record without readers)").Unused = noCache
	expert(dbg, envLayerStats, path(envLayerStats), "off", "append per-layer cache counters as one JSON line per request to this file").Unused = noCache
	add(dbg, envRouteTrace, path(envRouteTrace), "off", "binary routing trace file").Unused = noCache
	depth, depthErr := routeTraceDepthFrom(os.Getenv)
	if depthErr != nil {
		depth = 3
	}
	rd := add(dbg, envRouteTraceDepth, strconv.Itoa(depth), "3", "look-ahead depth the route trace records (0-4)")
	rd.Unused = unless("no route trace", path(envRouteTrace) == "off")
	if rd.Unused == "" {
		ignored(rd, depthErr, "3")
	}
	add(dbg, envMTPRouteStats, path(envMTPRouteStats), "off", "count the experts the MTP head routes to, written to this file")
	add(dbg, envMemlog, onOff(parseMemlog(os.Getenv(envMemlog))), "off", "1 logs MLX memory at each layer of every prefill forward")
	prof := raw(envProfile)
	if prof == "" {
		prof = "off"
	}
	add(dbg, envProfile, prof, "off", "split times each layer stage; draft times the MTP drafter (both slow decoding)")
	add(dbg, envCPUProfile, path(envCPUProfile), "off", "write a Go CPU profile of the runner to this file").Unused = noCache
	add(dbg, envCPUProfileSeconds, strconv.Itoa(cpuProfileSeconds(os.Getenv(envCPUProfileSeconds))), strconv.Itoa(defaultCPUProfileSeconds),
		"seconds the CPU profile runs").Unused = unless("no CPU profile", path(envCPUProfile) == "off")
	add(dbg, envLayerProbe, path(envLayerProbe), "off", "analysis: write intermediate activations of the first rows to this file")
	probeRows := add(dbg, envLayerProbeRows, strconv.Itoa(layerProbeRows(os.Getenv(envLayerProbeRows))), strconv.Itoa(defaultLayerProbeRows), "token rows the layer probe captures")
	if path(envLayerProbe) == "off" {
		probeRows.Unused = "no layer probe"
	}
	add(dbg, envRenormProbe, path(envRenormProbe), "off", "analysis (exact mode): per-layer renorm-vs-drop error sums written to this file")

	rows := make([]api.InklingSetting, len(out))
	for i, s := range out {
		rows[i] = *s
	}
	return rows
}

// errNames reports whether err is about env: the expert cache parsers start
// every message with the variable's name.
func errNames(err error, env string) bool {
	if err == nil {
		return false
	}
	rest, ok := strings.CutPrefix(err.Error(), env)
	if !ok {
		return false
	}
	return rest == "" || !(rest[0] == '_' || rest[0] >= 'A' && rest[0] <= 'Z' || rest[0] >= '0' && rest[0] <= '9')
}

func envSet(name string) bool { return strings.TrimSpace(os.Getenv(name)) != "" }

func onOff(b bool) string {
	if b {
		return "on"
	}
	return "off"
}

func fmtFloat(f float64) string { return strconv.FormatFloat(f, 'g', -1, 64) }

func formatMB(bytes int64) string {
	if bytes%(1<<20) == 0 && bytes%1e6 != 0 {
		return strconv.FormatInt(bytes>>20, 10) + " MiB"
	}
	return strconv.FormatFloat(float64(bytes)/1e6, 'g', -1, 64) + " MB"
}

func firstNonEmpty(s ...string) string {
	for _, v := range s {
		if v != "" {
			return v
		}
	}
	return ""
}
