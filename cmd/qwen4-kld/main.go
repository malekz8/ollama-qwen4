// Command qwen4-kld measures how far SSD expert cache policies of
// qwen4:35b-a3b-q4 move its next-token distribution from the exact model,
// and what lenient MTP draft acceptance adds on top.
//
// It loads the model from the local Ollama store through the runner's code
// path (model.Open, model.New, LoadManifestTensors, LoadWeights) with the
// expert cache on (-budget-mb sets OLLAMA_QWEN4_EXPERT_BUDGET_MB), runs the
// text teacher-forced one token per forward (decode steps, so the cache
// policy is what is measured; any unscored -prefill runs in chunks of at
// most 512 tokens) in exact mode, saves each position's top-K reference
// log-probabilities to <out>/ref.bin (reused when tokens and settings
// match), then replays the same tokens under each policy and reports
// KL(exact || policy) (top-K plus a tail bucket), top-1 agreement, NLL and
// its change, misses / dropped routes per token, hit rate and ms per token.
//
// Policies (-policies, comma-separated) are OLLAMA_QWEN4_* settings joined
// by '+': exact, thr:0.08, thr:0.12+prefetch:off, thr:0.08+block:2 (verify
// forwards of 3 rows, all drafts accepted, the draft-row policy on rows
// 1..2: kld_all / kld_kept), ... (see qwen4_exp.ParsePolicy). Slot plans:
// thr:0.03+plan:l0-5=2;l30-39=0.5 (';' between plan items),
// thr:0.03+plan:runs/qwen4/plan.json, thr:0.03+plan:auto:<layer-stats>;
// thr:0.03+rebalance:8 moves slots at window boundaries.
//
// -lenient 0,0.05,0.1 runs the MTP head teacher-forced at depth 1 and
// reports KL(exact_T || p') where p' is the one-token output distribution
// the runner's speculative step induces at temperature -temp with lenient
// delta (0: standard rejection sampling, lossless; see
// qwen4_exp/kld_math.go for the rule and the approximations).
//
// Before loading it checks free memory (a RAM gate: dense + MTP + budget +
// MLX cache + KV + scratch + 2.5 GB) and while running it exits when macOS
// memory pressure stays at warning for 2 s or critical for 1 s. -dry-run
// checks the gate and the inputs without loading weights. Build it outside
// the repo root binary and run it from the repository (MLX via ./build):
//
//	go build -o runs/qwen4-kld ./cmd/qwen4-kld
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"log/slog"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxthread"
	"github.com/ollama/ollama/mlxrunner/model/qwen4_exp"
)

type options struct {
	model, text, out, ref, policies, lenient     string
	slack                                        string
	slackVals                                    []float64
	dumpTokens, dumpLogprobs                     string
	ctx, prefill, prefillChunk, topK, maxTokens  int
	dumpFull, refBlock                           int
	budgetMB, scratchMB, temp, bf16KLD, marginGB float64
	dryRun                                       bool
}

func main() {
	var o options
	flag.StringVar(&o.model, "model", "qwen4:35b-a3b-q4", "model name in the local Ollama store")
	flag.StringVar(&o.text, "text", "", "text file to score; a line holding only %%% starts a new document")
	flag.IntVar(&o.ctx, "ctx", 512, "context window: documents are cut into windows of this many tokens, each with fresh caches")
	flag.IntVar(&o.prefill, "prefill", 0, "tokens of each window run unscored (in chunks of -prefill-chunk) before the scored decode steps")
	flag.IntVar(&o.prefillChunk, "prefill-chunk", 512, "unscored prefill forward width, at most 512")
	flag.IntVar(&o.maxTokens, "max-tokens", 0, "use at most this many tokens in all (0: all)")
	flag.IntVar(&o.topK, "topk", 256, "reference log-probabilities kept per position")
	flag.Float64Var(&o.budgetMB, "budget-mb", 2000, "resident expert budget in MB (sets OLLAMA_QWEN4_EXPERT_BUDGET_MB)")
	flag.StringVar(&o.policies, "policies", "", "comma-separated policies after the exact reference, each OLLAMA_QWEN4_* settings joined by '+', e.g. thr:0.08,thr:0.12+prefetch:off,thr:0.08+block:2")
	flag.StringVar(&o.lenient, "lenient", "", "comma-separated lenient deltas (0 = standard acceptance), e.g. 0,0.05,0.1,0.2: runs the MTP head and reports the induced KLD")
	flag.StringVar(&o.slack, "slack", "", "comma-separated slack values eps > 0 (OLLAMA_QWEN4_SPEC_SLACK: accept with min(1, (1+eps) p/q)), scored like -lenient with lenient off")
	flag.Float64Var(&o.temp, "temp", 1.0, "sampling temperature of the lenient KLD (top_k / top_p off)")
	flag.Float64Var(&o.bf16KLD, "bf16-kld", 0.04, "KLD of the exact 4-bit model vs bf16, for the additive total_vs_bf16 estimate")
	flag.StringVar(&o.out, "out", "runs/qwen4/kld", "output directory (results.jsonl, reference file)")
	flag.StringVar(&o.dumpTokens, "dump-tokens", "", "write the scored windows and reference header fields as JSON to this file and exit (no weights loaded): for an external reference scorer")
	flag.StringVar(&o.dumpLogprobs, "dump-logprobs", "", "write the exact reference pass's full log-probabilities (hash and argmax per position, whole vectors for the first -dump-full) to this file, for runs/qwen4/logit_diff.py; needs a fresh -out (the reference must run)")
	flag.IntVar(&o.dumpFull, "dump-full", 32, "positions whose whole log-prob vector -dump-logprobs keeps")
	flag.IntVar(&o.refBlock, "ref-block", 0, "run the exact reference in verify forwards of N+1 rows (all drafts accepted), as the runner verifies MTP drafts")
	flag.StringVar(&o.ref, "ref", "", "reference file (default <out>/ref.bin); reused when it matches the tokens and settings")
	flag.Float64Var(&o.scratchMB, "scratch-mb", 800, "RAM gate: MLX scratch and load-time buffers")
	flag.Float64Var(&o.marginGB, "margin-gb", marginGate/1e9, "RAM gate: reclaimable memory that must stay free, GB")
	flag.BoolVar(&o.dryRun, "dry-run", false, "check the RAM gate and the inputs, do not load the weights")
	flag.Parse()
	slog.SetDefault(slog.New(slog.NewTextHandler(os.Stderr, &slog.HandlerOptions{Level: slog.LevelInfo})))
	if err := run(o); err != nil {
		fmt.Fprintln(os.Stderr, "qwen4-kld:", err)
		os.Exit(1)
	}
}

// parsePolicies reads -policies: comma-separated qwen4_exp policies.
func parsePolicies(s string) ([]qwen4_exp.Policy, error) {
	var out []qwen4_exp.Policy
	seen := map[string]bool{}
	for _, spec := range strings.Split(s, ",") {
		if spec = strings.TrimSpace(spec); spec == "" {
			continue
		}
		p, err := qwen4_exp.ParsePolicy(spec)
		if err != nil {
			return nil, err
		}
		if seen[p.Name] {
			return nil, fmt.Errorf("policy %q given twice", p.Name)
		}
		seen[p.Name] = true
		out = append(out, p)
	}
	return out, nil
}

// parseDeltas reads -lenient: numbers in [0, 1], 0 = lenient off.
func parseDeltas(s string) ([]float64, error) {
	var out []float64
	for _, f := range strings.Split(s, ",") {
		if f = strings.TrimSpace(f); f == "" {
			continue
		}
		d, err := strconv.ParseFloat(f, 64)
		if err != nil || math.IsNaN(d) || d < 0 || d > 1 {
			return nil, fmt.Errorf("-lenient %q: want deltas in [0, 1] (0: standard acceptance)", s)
		}
		out = append(out, d)
	}
	return out, nil
}

func run(o options) error {
	policies, err := parsePolicies(o.policies)
	if err != nil {
		return err
	}
	deltas, err := parseDeltas(o.lenient)
	if err != nil {
		return err
	}
	for _, f := range strings.Split(o.slack, ",") {
		if f = strings.TrimSpace(f); f == "" {
			continue
		}
		e, err := strconv.ParseFloat(f, 64)
		if err != nil || math.IsNaN(e) || e <= 0 {
			return fmt.Errorf("-slack %q: want numbers > 0", o.slack)
		}
		o.slackVals = append(o.slackVals, e)
	}
	if len(o.slackVals) > 0 && len(deltas) == 0 {
		deltas = []float64{0} // the lossless baseline row
	}
	if o.text == "" {
		return fmt.Errorf("give -text")
	}
	if len(deltas) > 0 && !(o.temp > 0) {
		return fmt.Errorf("-temp must be > 0 with -lenient")
	}
	if !(o.budgetMB > 0) {
		return fmt.Errorf("-budget-mb must be > 0")
	}
	if o.prefillChunk <= 0 || o.prefillChunk > 512 {
		return fmt.Errorf("-prefill-chunk must be in 1..512")
	}
	if err := os.MkdirAll(o.out, 0o755); err != nil {
		return err
	}
	if o.ref == "" {
		o.ref = filepath.Join(o.out, "ref.bin")
	}
	os.Setenv("OLLAMA_QWEN4_EXPERT_BUDGET_MB", fmt.Sprint(o.budgetMB))
	// Policies start from exact; the reference is exact with prefetch off.
	os.Setenv("OLLAMA_QWEN4_EXPERT_MODE", "exact")

	if level, err := pressureLevel(); err == nil && level >= 2 {
		return fmt.Errorf("memory pressure is already %s (level %d); free memory first", pressureName(level), level)
	}

	worker, err := mlxthread.Start("qwen4-kld", func() error {
		if err := mlx.CheckInit(); err != nil {
			return fmt.Errorf("MLX not available: %w", err)
		}
		if mlx.GPUIsAvailable() {
			mlx.SetDefaultDeviceGPU()
		}
		return nil
	})
	if err != nil {
		return err
	}
	defer worker.Stop(context.Background(), mlx.ClearCache)
	return worker.Do(context.Background(), func() error { return evaluate(o, policies, deltas) })
}

func evaluate(o options, policies []qwen4_exp.Policy, deltas []float64) error {
	tf, err := qwen4_exp.OpenTeacherForced(o.model)
	if err != nil {
		return err
	}
	defer tf.Close()

	data, err := os.ReadFile(o.text)
	if err != nil {
		return err
	}
	tok := tf.Tokenizer()
	var docs [][]int32
	for _, doc := range qwen4_exp.SplitDocuments(string(data)) {
		docs = append(docs, tok.Encode(doc, tok.AddBOS()))
	}
	docs = capTokens(docs, o.maxTokens)
	total := 0
	for _, d := range docs {
		total += len(d)
	}
	if total == 0 {
		return fmt.Errorf("no tokens to score")
	}
	opts := qwen4_exp.TeacherForcedOptions{
		Docs: docs, Context: o.ctx, Prefill: o.prefill, PrefillChunk: o.prefillChunk, TopK: o.topK, RefPath: o.ref,
		Policies: policies, Lenient: deltas, Slack: o.slackVals, Temperature: o.temp, Progress: os.Stderr,
		Dump: o.dumpLogprobs, DumpFull: o.dumpFull, RefBlock: o.refBlock,
	}
	if o.dumpLogprobs != "" {
		if _, err := os.Stat(o.ref); err == nil {
			return fmt.Errorf("-dump-logprobs needs the reference pass, but %s exists (would be reused): give a fresh -out", o.ref)
		}
	}
	if o.dumpTokens != "" {
		spec, err := json.Marshal(opts.Spec(tf.Vocab()))
		if err != nil {
			return err
		}
		if err := os.WriteFile(o.dumpTokens, spec, 0o644); err != nil {
			return err
		}
		fmt.Fprintf(os.Stderr, "wrote %s: %d positions\n", o.dumpTokens, opts.Positions())
		return nil
	}
	blocks := max(0, o.refBlock)
	for _, p := range policies {
		blocks = max(blocks, p.Block)
	}
	fmt.Fprintf(os.Stderr, "input: %d documents, %d tokens, context %d, prefill %d, %d scored positions, %d policies after the reference, lenient %v slack %v at T=%g\n",
		len(docs), total, o.ctx, o.prefill, opts.Positions(), len(policies), deltas, o.slackVals, o.temp)

	g, err := ramGate(o, tf, min(o.ctx, maxLen(docs)), blocks)
	if err != nil {
		return err
	}
	if !g.ok() {
		return fmt.Errorf("RAM gate refused: %.2f GB reclaimable < %.2f GB needed; quit other apps or lower -budget-mb", gb(g.reclaimable), gb(g.need()))
	}
	if o.dryRun {
		fmt.Fprintln(os.Stderr, "dry run: gate passed, not loading")
		return nil
	}
	stop := watchdog(watchEvery)
	defer stop()

	start := time.Now()
	if err := tf.Load(); err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "loaded in %.1f s (MLX active %.2f GB)\n", time.Since(start).Seconds(), gb(int64(mlx.ActiveMemory())))
	if len(deltas) > 0 && !tf.HasMTP() {
		return fmt.Errorf("-lenient needs the MTP head, which %s does not ship", o.model)
	}

	f, err := os.OpenFile(filepath.Join(o.out, "results.jsonl"), os.O_WRONLY|os.O_APPEND|os.O_CREATE, 0o644)
	if err != nil {
		return err
	}
	defer f.Close()
	stamp := time.Now().UTC().Format(time.RFC3339)
	var results []qwen4_exp.PolicyResult
	err = tf.Run(opts, func(r qwen4_exp.PolicyResult) error {
		results = append(results, r)
		line := map[string]any{
			"time": stamp, "model": o.model, "input": o.text, "ctx": o.ctx, "prefill": o.prefill,
			"bf16_kld": o.bf16KLD, "total_vs_bf16_est": o.bf16KLD + r.KLDMean,
		}
		data, _ := json.Marshal(r)
		json.Unmarshal(data, &line)
		data, _ = json.Marshal(line)
		fmt.Fprintf(os.Stderr, "%s: kld mean %.4g p99 %.4g, top-1 %.3f, NLL %.4f (%+.4f), %.1f misses/token, %.1f dropped/token, hit %.3f, %.0f ms/token\n",
			r.Policy, r.KLDMean, r.KLDP99, r.Top1Agree, r.NLL, r.NLLDelta, r.MissesPerToken, r.DroppedPerToken, r.HitRate, r.MsPerToken)
		_, err := f.Write(append(data, '\n'))
		return err
	})
	printSummary(os.Stdout, results, o.bf16KLD)
	return err
}

func capTokens(docs [][]int32, limit int) [][]int32 {
	if limit <= 0 {
		return docs
	}
	var out [][]int32
	for _, d := range docs {
		if limit <= 0 {
			break
		}
		d = d[:min(len(d), limit)]
		limit -= len(d)
		out = append(out, d)
	}
	return out
}

func maxLen(docs [][]int32) int {
	n := 0
	for _, d := range docs {
		n = max(n, len(d))
	}
	return n
}

// ramGate prints the parts of the memory estimate and checks it.
func ramGate(o options, tf *qwen4_exp.TeacherForced, ctx, block int) (gate, error) {
	fixed, mtp := tf.FixedBytes(), tf.MTPBytes()
	// The floor is the measured dense weights; an embedding read from the
	// SSD leaves them.
	dense := max(fixed-mtp, int64(denseFloor)-tf.EmbedSSDBytes())
	mtp = max(mtp, int64(mtpFloor)) - tf.MTPFreedBytes()
	g := gate{
		fixed: dense + mtp, budget: tf.BudgetBytes(), mlxCache: tf.MLXCacheBytes(), kv: tf.KVBytes(ctx + block),
		scratch: int64(o.scratchMB * 1e6), margin: int64(o.marginGB * 1e9),
	}
	var err error
	if g.reclaimable, err = reclaimableBytes(); err != nil {
		return g, fmt.Errorf("RAM gate: %w", err)
	}
	fmt.Fprintf(os.Stderr, "RAM gate: need %.2f GB (dense %.2f + MTP %.2f + experts %.2f + MLX cache %.2f + KV %.3f + scratch %.2f + margin %.2f), reclaimable %.2f GB\n",
		gb(g.need()), gb(dense), gb(mtp), gb(g.budget), gb(g.mlxCache), gb(g.kv), gb(g.scratch), gb(g.margin), gb(g.reclaimable))
	return g, nil
}

func gb(b int64) float64 { return float64(b) / 1e9 }
