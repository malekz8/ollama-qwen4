package qwen4_exp

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/sample"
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
	expert(ex, envExactBoundaryLayers, formatExactBoundaryLayers(cfg.ExactBoundaryLayers, cfg.ExactBoundaryTail), formatExactBoundaryLayers(def.ExactBoundaryLayers, def.ExactBoundaryTail), "protect boundary layers with exact top-8 routing: N (first & last N) or first:last (0/off disables)").Unused = notThreshold
	expert(ex, envThresholdRenorm, onOff(cfg.Renorm), onOff(def.Renorm), "on rescales the kept weights of a token with dropped experts").Unused = notThreshold
	expert(ex, envSkipDropped, onOff(cfg.SkipDropped), onOff(def.SkipDropped), "leave dropped routes out of a decode visit's gathers (same result)").Unused = notThreshold
	expert(ex, envExpertReaders, strconv.Itoa(cfg.Readers), strconv.Itoa(def.Readers), "threads reading experts from the SSD").Unused = noCache
	expert(ex, envReadChunkKB, strconv.Itoa(cfg.ReadChunkKB), strconv.Itoa(def.ReadChunkKB), "on-demand expert reads split into jobs of this many KB across all readers (0: one reader per expert)").Unused = noCache
	expert(ex, envDirectSlots, onOff(cfg.DirectSlots), onOff(def.DirectSlots), "write read experts straight into the slot banks (same bytes, fewer copies)").Unused = noCache
	noDirect := unless("direct slots are off", !cfg.DirectSlots)
	expert(ex, envOverlap, onOff(cfg.Overlap), onOff(def.Overlap), "run a visit's resident experts on the GPU while its missing ones are read (same result)").Unused = noDirect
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
	expert(pf, envPrefetchMargin, fmtFloat(cfg.Prefetch.Margin), fmtFloat(def.Prefetch.Margin), "multiplier on prefetch tau threshold (>1.0 trims borderline prefetches to cut wasted SSD reads)").Unused = firstNonEmpty(pfOff, unless("predictor is router", cfg.Prefetch.Predictor != prefetchTau))

	// --- speculation ----------------------------------------------------------
	draftTau, draftStep, draftRough, draftShare := "off", "off", fmtFloat(defaultDraftRough), "off"
	if cfg.DraftRows.On {
		draftTau, draftRough = fmtFloat(cfg.DraftRows.Tau), fmtFloat(cfg.DraftRows.RoughMass)
		if cfg.DraftRows.TauStep > 0 {
			draftStep = fmtFloat(cfg.DraftRows.TauStep)
		}
		if cfg.DraftRows.Share > 0 {
			draftShare = fmtFloat(cfg.DraftRows.Share)
		}
	}
	noDraftRows := firstNonEmpty(notThreshold, unless("draft rows are off", !cfg.DraftRows.On))
	expert(spec, envDraftTau, draftTau, fmtFloat(defaultDraftTau), "a verify forward's draft row reads an expert no earlier row reads only at or above this weight (off: like row 0)").Unused = notThreshold
	expert(spec, envDraftTauStep, draftStep, "off", "optional per-depth draft-row tau increment for deeper speculative rows (0/off: constant tau)").Unused = noDraftRows
	expert(spec, envDraftRough, draftRough, fmtFloat(defaultDraftRough), "stop accepting at a draft row that drops more than this extra mass per visit").Unused = noDraftRows
	expert(spec, envDraftShare, draftShare, "off", "a draft row adds a resident expert no earlier row uses only at or above this weight").Unused = noDraftRows
	maxDraftVal := "off"
	if v := raw(envMaxDraft); v != "" && !strings.EqualFold(v, "off") {
		if n, err := strconv.Atoi(v); err == nil && n > 0 {
			maxDraftVal = strconv.Itoa(n)
		}
	}
	add(spec, envMaxDraft, maxDraftVal, "off", "optional cap on MTP speculative draft depth (off: adaptive unbounded)")
	treeSpecVal := "off"
	if v := raw("OLLAMA_QWEN4_TREE_SPEC"); v != "" && !strings.EqualFold(v, "off") && v != "0" {
		if strings.EqualFold(v, "on") {
			treeSpecVal = "8"
		} else if n, err := strconv.Atoi(v); err == nil && n >= 2 {
			treeSpecVal = strconv.Itoa(min(n, 12))
		}
	}
	add(spec, "OLLAMA_QWEN4_TREE_SPEC", treeSpecVal, "off", "optional compact tree speculative decoding node count (off/0, on=8, or 2..12)")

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
	klMu, klMuErr := parseQwen4KLMu(os.Getenv(envQwen4KLMu))
	kmv := "off"
	if klMu > 0 {
		kmv = fmtFloat(klMu)
	}
	ignored(add(spec, envQwen4KLMu, kmv, "off", "KKT KL-optimal speculative acceptance penalty mu: off or mu > 0 (smaller mu = higher acceptance/KLD)"), klMuErr, "off")
	klTarget, klTargetErr := parseQwen4KLTarget(os.Getenv(envQwen4KLTarget))
	ktv := "off"
	if klTarget > 0 {
		ktv = fmtFloat(klTarget)
	}
	ignored(add(spec, envQwen4KLTarget, ktv, "off", "closed-loop per-token speculative KLD target in nats: off or t > 0"), klTargetErr, "off")

	dfDir := dflashDirFromEnv()
	dfVal := "off"
	if dfDir != "" {
		dfVal = dfDir
	}
	dfItem := add(spec, envDFlashDir, dfVal, "off", "external DFlash/DFlash2 draft checkpoint directory (replaces MTP when set)")
	if dfDir != "" {
		if _, err := os.Stat(filepath.Join(dfDir, "config.json")); err != nil {
			fail(dfItem, fmt.Errorf("%s: %w", envDFlashDir, err))
		}
	}
	mtpFile := add(spec, envMTPFile, path(envMTPFile), "off", "safetensors file replacing the checkpoint's MTP head (with PATH.quant.json)")
	if dfDir != "" {
		mtpFile.Unused = "external DFlash drafter is active"
	} else if p := mtpFilePathFromEnv(); p != "" {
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
	dfConfVal := "off"
	if v := raw("OLLAMA_QWEN4_DFLASH_CONF"); v != "" && !strings.EqualFold(v, "off") && v != "0" {
		if f, err := strconv.ParseFloat(v, 64); err == nil && f > 0 && f < 1 {
			dfConfVal = fmtFloat(f)
		}
	}
	dfConfItem := add(spec, "OLLAMA_QWEN4_DFLASH_CONF", dfConfVal, "off", "optional DFlash/DFlash2 confidence-gated block truncation threshold in (0, 1) (off/0 disables)")
	if dfDir == "" {
		dfConfItem.Unused = "external DFlash drafter is off"
	}
	idFile(envMTPExperts, "JSON {\"ids\": [...]}: the MTP head keeps only these experts")
	idFile(envDraftVocab, "JSON {\"ids\": [...]}: the MTP/DFlash drafter proposes only these tokens")
	draftVocabOff := ""
	if path(envDraftVocab) == "off" {
		draftVocabOff = "draft vocab restriction is off"
	}
	dvLimVal := "off"
	if v := raw(envDraftVocabLimit); v != "" && !strings.EqualFold(v, "off") && v != "0" {
		if n, err := strconv.Atoi(v); err == nil && n > 0 {
			dvLimVal = strconv.Itoa(n)
		}
	}
	add(spec, envDraftVocabLimit, dvLimVal, "off", "optional cap on restricted draft vocabulary size (off: use all ids in file)").Unused = draftVocabOff
	dvBitsVal := "off"
	if v := raw(envDraftVocabBits); v != "" && !strings.EqualFold(v, "off") && v != "0" {
		if b, err := strconv.Atoi(v); err == nil && (b == 4 || b == 8) {
			dvBitsVal = strconv.Itoa(b)
		}
	}
	add(spec, envDraftVocabBits, dvBitsVal, "off", "optional drafter-only lm_head bit width (4 or 8; off keeps target lm_head bits)").Unused = draftVocabOff

	// --- kv cache -------------------------------------------------------------
	const kv = "qwen4 kv cache"
	tiers, tierErr := loadKVTiers()
	ts, tsErr := kvTierSettings()
	dt := cache.DefaultTierConfig()
	kvModeVal := "bf16"
	if tiers != nil {
		kvModeVal = "tiered"
	}
	kvMode := add(kv, envKV, kvModeVal, "bf16", "KV cache of the 10 full-attention layers and MTP head: bf16 or tiered (age-quantized q8/q4)")
	notTiered := ""
	if tiers == nil {
		notTiered = "KV is bf16"
	}
	for _, f := range []struct {
		env       string
		val, dflt int
		help      string
	}{
		{envKVRecent, ts.Recent, dt.Recent, "newest tokens kept bf16"},
		{envKVQ8, ts.Q8, dt.Q8, "tokens younger than this are 8-bit"},
		{envKVQ4, ts.Q4, dt.Q4, "tokens younger than this are 4-bit; older ones use the floor"},
		{envKVFloor, ts.FloorBits, dt.FloorBits, "bits of the oldest tokens: 4, 3 or 2"},
		{envKVBlock, ts.Block, dt.Block, "demotion block (tokens)"},
		{envKVGroup, ts.GroupSize, dt.GroupSize, "quantization group along head_dim"},
	} {
		s := add(kv, f.env, strconv.Itoa(f.val), strconv.Itoa(f.dflt), f.help)
		s.Unused = notTiered
		if err := firstErr(tierErr, tsErr); err != nil && strings.Contains(err.Error(), f.env) {
			s.Value, s.Error = os.Getenv(f.env), err.Error()
		}
	}
	if tierErr != nil && strings.Contains(tierErr.Error(), envKV+"=") {
		kvMode.Value, kvMode.Error = os.Getenv(envKV), tierErr.Error()
	} else if tsErr != nil && !strings.Contains(tsErr.Error(), envKV+"_") {
		kvMode.Value, kvMode.Error = os.Getenv(envKV), tsErr.Error()
	}
	hr, hrErr := kvHardRejectFromEnv()
	kvBudget, kvBudgetErr := kvBudgetBytesFromEnv()
	kvBudgetVal := "off"
	if kvBudget > 0 {
		kvBudgetVal = fmt.Sprintf("%d", kvBudget>>20)
	}
	kb := add(kv, envKVBudgetMB, kvBudgetVal, "off", "optional CLS-v2 O(1) total tiered KV budget in MiB (off/0 disables)")
	kb.Unused = notTiered
	fail(kb, kvBudgetErr)
	hrVal := "off"
	if hr > 0 {
		hrVal = fmtFloat(hr)
	}
	hrs := add(kv, envKVHardReject, hrVal, fmtFloat(defaultKVHardReject), "keep a demotion block at q8 (never q4) when its MTP rejection rate is at least this fraction (0/off: disable)")
	hrs.Unused = notTiered
	fail(hrs, hrErr)

	pin, pinErr := KVPinFromEnv()
	pinRoles, pinMax := "none", strconv.Itoa(pin.Max)
	if pin.Enabled() {
		pinRoles, _, _ = strings.Cut(pin.String(), ":")
		pinRoles = strings.ReplaceAll(pinRoles, "+", ",")
	}
	p1 := add(kv, envKVPin, pinRoles, "system,user", "ChatML roles kept bf16: any of system, user, tool, or none")
	p2 := add(kv, envKVPinMax, pinMax, strconv.Itoa(DefaultKVPinMax), "pinned tokens per sequence before the oldest may be demoted (0: no cap)")
	p1.Unused, p2.Unused = notTiered, notTiered
	if pinErr != nil {
		if strings.Contains(pinErr.Error(), envKVPinMax) {
			p2.Value, p2.Error = os.Getenv(envKVPinMax), pinErr.Error()
		} else {
			p1.Value, p1.Error = os.Getenv(envKVPin), pinErr.Error()
		}
	}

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
	add(kern, "OLLAMA_QWEN4_HC_METAL", onOff(hcMetalKernels), "on", "fused Metal kernels for StreamRMSNorm, HCMix, and HCInject")
	add(kern, envEagerCache, onOff(parseEagerCache(os.Getenv(envEagerCache))), "on", "evaluate each layer's cache writes as it goes; off leaves them to the forward's final evaluation")

	// --- thinking ---------------------------------------------------------------
	const th = "qwen4 thinking"
	tb, tbErr := thinkBiasFromEnv()
	bias := add(th, envThinkBias, sample.FormatThinkMarkerBias(tb.Bias), sample.FormatThinkMarkerBias(sample.DefaultThinkMarkerBias), "logit bias on hesitation words inside <think>; off or 0 disables")
	markers := "paper+line"
	if !tb.LineStart {
		markers = "paper"
	}
	mk := add(th, envThinkMarkers, markers, "paper+line", "penalized words: paper, or paper+line (adds line-start Wait, Hmm, ...)")
	if tb.Bias == 0 {
		mk.Unused = "think bias is off"
	}
	if tbErr != nil {
		if strings.Contains(tbErr.Error(), envThinkMarkers) {
			mk.Value, mk.Error = os.Getenv(envThinkMarkers), tbErr.Error()
		} else {
			bias.Value, bias.Error = os.Getenv(envThinkBias), tbErr.Error()
		}
	}
	dryCfg, dryErr := sample.ParseDRYSpec(drySpecFromEnv())
	dryVal := "off"
	if dryCfg != nil {
		dryVal = dryCfg.String()
	}
	dryItem := add(th, envDRY, dryVal, "off", "DRY n-gram loop breaker: off, on, or mult[:base[:allowed[:last_n]]]")
	fail(dryItem, dryErr)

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
	add(dbg, envMTPRouteStats, path(envMTPRouteStats), "off", "count the experts the MTP head routes to, written to this file")
	prof := raw(envProfile)
	if prof == "" {
		prof = "off"
	}
	add(dbg, envProfile, prof, "off", "split times each layer stage; draft times the MTP drafter (both slow decoding)")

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

func firstErr(errs ...error) error {
	for _, e := range errs {
		if e != nil {
			return e
		}
	}
	return nil
}
