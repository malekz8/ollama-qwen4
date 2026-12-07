# Qwen4-35B-A3B (unsloth MLX 4-bit) on the fork: notes

## 2026-12-04: first real loads (branch qwen4-ssd @ 3a85396)
Scratch server: `runs/qwen4/guarded_serve_qwen4.sh 11510 <budget> <mode> <log>` (watchdog, :11510).
Tag `qwen4:35b-a3b-q4` (~/.ollama/models, manifests-v2). User OK'd a 1000 MB budget below the RAM gate
(reclaimable 6.8 GB); wired ~7.7 GB, pressure level stayed 1 (normal).

Fixes needed on real weights (the synthetic tests could not catch them):
- 9cf46c6 config model_type `qwen4_moe_text` (unsloth text_config).
- 3a85396 the export stores zero-centered RMSNorm weights as 1+w (mlx-lm sanitize): every hc_norm, the mixer
  hc_norm, PLE norm_conv/key/query, q/k norms, indexer q/k layernorm. linear_attn.norm and MTP (publisher)
  are not shifted. Checked byte-wise against Qwen/Qwen4-35B-A3B by range reads. Before: garbage output.

Greedy, think off, no prefetch, no MTP drafting yet, budget 1000 MB (13-14 slots/layer):
| mode | 17x23 | 186-token answer | hit rate | misses/tok | dropped/tok |
|---|---|---|---|---|---|
| exact | 391 | 9.02 tok/s | 0.49 | ~164 | 0 |
| threshold 0.08 | 391 | 9.72 tok/s | 0.50 | - | 22.3 (mass 1.53 over 40 layers) |

Read-bound: ~164 misses x 1.9 MB ≈ 0.3 GB/token. Next levers: budget 2000/2750 (needs RAM),
Stage B prefetch (router look-ahead + tau), MTP drafting + lenient accept, then KLD/GSM8K gates.

## Stage B on real weights (452903f), 1000 MB exact, `runs/qwen4/bench1.sh`
| prefetch | 186-tok answer | hit | misses/tok | read wait ms/tok | prefetch used/wasted/late per tok | recall | spec accept |
|---|---|---|---|---|---|---|---|
| off | 8.99 tok/s | 0.49 | 163 | 55.3 | - | - | 0.68 |
| tau (default) | 8.87 tok/s | 0.69 | 99 | 45.4 | 61 / 23 / 16 | 0.49 | 0.68 |
Same output text and token count (exact is exact). No speedup: total SSD reads per token barely change at
13 slots/layer, so reads just move to prefetch. Expect the budget (2000/2750) to be the lever; then re-try
PREFETCH_N=4 to cut waste. Measured model-side wired at 1000 MB: ~5.1 GB (system wired 7.7 - 2.6 base).

## Budgets 2000/2750 (user OK'd despite the RAM margin; pressure stayed 1), greedy, think off, Chrome closed
| budget | mode / extras | 186-tok prompt | hit | misses/tok | dropped/tok | spec accept |
|---|---|---|---|---|---|---|
| 2000 | exact | 11.68 | 0.79 | 68 | 0 | 0.60 |
| 2000 | threshold (draft rows on) | 15.12 | 0.73 | 86 | 56 | 0.42 |
| 2000 | threshold, DRAFT_TAU=off | 12.42 | 0.78 | 69 | 15 | 0.61 |
| 2000 | threshold, PREFETCH_N=4, LENIENT=0.1 | 15.51 | 0.70 | 97 | 55 | 0.49 |
| 2750 | exact | 12.81 | 0.83 | 54 | 0 | 0.65 |
| 2750 | threshold | 16.05 | 0.78 | 72 | 44 | 0.47 |
| 2750 | threshold, PREFETCH_N=4 | 16.12 | 0.75 | 81 | 48 | 0.45 |
| **2750** | **threshold, PREFETCH_N=4, LENIENT=0.1** | **21.2** | 0.74 | 82 | 48 | 0.70 |
PREFETCH_N=4 cuts wasted prefetch reads 8 -> 1.6/token at equal speed.

## GSM8K-30 gate (1,500-token cap, greedy, effort none; `runs/qwen4/gate.sh`, `runs/qwen4/gate/`)
- 2750 threshold + PREFETCH_N=4 + LENIENT=0.1: **29/30**, 1 capped, mean 133 tokens (passes >= 28/30).
  Pressure reached 2 (warn) late in the run, never critical.

## Where the time goes at 2000 MB (from existing logs, no new runs)
thr 0.08 + PREFETCH_N=4 + LENIENT=0.1 at 15.5 tok/s ≈ 64.5 ms per token:
read wait 17.1 + routing sync wait 16.8 + prefetch wait 1.3 + host 1.9 ≈ 37 ms; the rest (~27 ms) is GPU compute.
Tokens per verify round: 1.84 at 2000 MB vs 2.51 at 2750 MB (same settings): the 2750 speedup is mostly MTP
acceptance (0.49 -> 0.70), not reads. To reach 20 tok/s (50 ms/token) at 2000 MB:
1. raise tokens per round (draft depth/policy; acceptance of rough-routed draft rows: rough_caps 22 at 2000 vs 9 at 2750),
2. cut read wait (per-layer slot allocation by miss rate, as Inkling's uneven slots), 3. fewer routing syncs.
Each must be KLD-checked with cmd/qwen4-kld (needs the user's OK on the RAM margin, see session 2026-12-04).

## KLD vs exact at 2000 MB (cmd/qwen4-kld, 1,000 tokens of runs/eval_text.txt, ctx 512, top-256 + tail; 2026-12-04)
User OK'd a 2.0 GB RAM margin. Peak MLX 6.09 GB; one 1 s warn reading at load.
| setting | KLD vs exact | top-1 | dNLL | total vs bf16 (0.04 + KLD, additive estimate) |
|---|---|---|---|---|
| exact | 0 | 1.000 | 0 | ≈ 0.040 |
| thr 0.08 + prefetch tau:4 | 0.0181 (p99 0.18) | 0.950 | +0.0021 | ≈ 0.058 |
| + draft-row policy (block:2, DRAFT_TAU 0.15 / ROUGH 0.2), all rows | 0.0881 (p99 0.80) | 0.897 | +0.0106 | ≈ 0.128 |
Lenient (MTP depth 1, T=1, induced one-token distribution): exact + delta 0.1 = 0.0363 (accept 0.834 -> 0.888);
thr 0.08 + lenient 0.1 = 0.0535 (total ≈ 0.094). delta 0 is lossless (= policy KLD).
=> The 21 tok/s (2750) / 15.5 tok/s (2000) settings are ~0.13-0.17 total vs bf16, far over the 0.05 target.
The 0.05 total leaves ~0.01 for our changes: no draft-row rough routing, lenient off or tiny, tau well below 0.08.

## KLD sweep at 2000 MB (same harness/reference; user OK'd)
| setting | KLD vs exact | top-1 | dNLL | dropped/tok | total vs bf16 (additive est.) |
|---|---|---|---|---|---|
| thr 0.02 + prefetch tau:4 | 0.0001 | 0.999 | -0.0001 | 0.0 | ≈ 0.0401 |
| **thr 0.03 + prefetch tau:4** | **0.0055** (p99 0.069) | 0.979 | +0.0019 | 0.1 | **≈ 0.0455** |
| thr 0.05 + prefetch tau:4 | 0.0127 (p99 0.167) | 0.968 | +0.0084 | 0.9 | ≈ 0.0527 |
| thr 0.08 + prefetch tau:4 (run 1) | 0.0181 | 0.950 | +0.0021 | 14.3 | ≈ 0.058 |
Lenient: smaller delta = MORE lenient (accept if p(d) >= delta * max p). At thr 0.02: delta 0.02 -> 0.061, 0.05 -> 0.045,
0.1 -> ~0.036 (exact). All far over budget; lenient is out unless delta >= ~0.3 proves cheap (not measured).
MTP depth-1 acceptance under sampling (T=1, standard rule) is 0.83 on every policy: drafting itself is lossless and good.
=> Compliant config: thr 0.03 (or 0.02), prefetch tau:4, DRAFT_TAU off, lenient off. In decode it drops ~0 routes,
so speed is ~exact-mode speed (exact 2000 greedy chat: 11.7 tok/s). 20 tok/s at 2000 MB needs lossless speedups.

## Compliant setting speed + slot plan (2000 MB, tau 0.03, DRAFT_TAU off, PREFETCH_N=4, lenient off; greedy, Chrome closed)
| slots | 200-tok answer | misses/tok | read wait ms/tok | sync wait ms/tok | spec accept |
|---|---|---|---|---|---|
| uniform (26/layer) | 12.21 tok/s | 76.9 | 31.9 | 19.1 | 0.65 |
| fitted plan (slot_plan.py from the uniform run) | 11.75 tok/s | 76.6 | 30.2 | 17.2 | 0.53 |
The plan's own LRU model predicted only 61.9 -> 59.0 decode misses/token (-5%); measured change is ~0, speed within noise.
Uneven slots are not a lever here (the miss profile is flat-ish across layers). NB: EXTRA values must not contain spaces
(the launcher splits on spaces; the worktree path has spaces), so stats/plan files go in the scratchpad.
Read wait (~32 ms of ~82 ms/token) dominates at the compliant setting.

## 20 tok/s push with Inkling's lossless features (2026-12-04, commits f6b4ed8, aa69975; plan-approved runs R1-R5)
Target (user): 20 tok/s at 2000 MB-equivalent footprint, total KLD < 0.05. Compliant base: tau 0.03, prefetch tau:4, DRAFT_TAU off, lenient off.

**What each feature turned out to be for Qwen 4**
- #27 DECODE_TILE=1: already how Qwen 4 runs (projections are never padded to an 8-row tile). Nothing to port.
- #23 embedding from SSD (`OLLAMA_QWEN4_EMBED=ssd`, default): 540 MB less resident, bit-identical (embed_store_test). Budget raised 2000 -> 2540 MB at the same footprint.
- #6 prefetch: route trace (`OLLAMA_QWEN4_ROUTE_TRACE`, depth-3 look-ahead) + `runs/qwen4/trace_sim.py`.
  Recall (decode visits, union over rows): router look-ahead top-8 depth 1/2/3 = 0.78/0.66/0.58; co-occurrence top-8 = 0.36 at any depth
  (= the previous token's routing, 0.48). Simulated stall (low-priority prefetch queue, 0.75 ms GPU/layer, 5.4 GB/s): router depth 1 N 4
  (current) 25.5 ms/tok at 2000 MB is the best; deeper look-ahead or cooc/both are worse (more waste, evictions). => cooc not ported.
  Eviction instead: LRU 83.2 misses/tok, decayed LFU (0.9) 78.3 (-6%), Belady OPT 59.2 at 26 slots/layer. Added `OLLAMA_QWEN4_EVICT=lfu[:d]`.
- #25 fusion (`OLLAMA_QWEN4_FUSE`, default on): DeltaNet qkv/z/b/a and shared gate/up/gate-scalar each one matmul for <= 4-row forwards
  (MLX qmv bit-identical up to 5 rows, not at 8; parts are row views, no extra memory); hyper-connection count/eps scalars made at load
  (was 3 cast kernels per call); shared expert queued right after the routing read. All bit-identical (fuse_test end-to-end incl. MTP verify).
- #24 attention kernels: split profile says QSA 2.4 ms/tok (10 layers) and DeltaNet 6.7 ms/tok incl. its projections; DeltaNet already uses
  MLX's fused gated-delta kernel. Below the plan's 5 ms bar for a custom kernel at chat lengths => not built.

**R1 split profile** (2000 MB compliant, ms per token row, inflated by one sync per stage; use shares):
embed 0.10, ple 0.27, attn_prep 3.62, deltanet 6.71, qsa 2.42, attn_inject 2.96, mlp_prep 3.56, router 3.14, experts 6.92, mlp_inject 2.78,
tail 0.08, head 4.10 (lm_head 540 MB per call, ~4.5 ms; the MTP drafter calls it per draft step). Total 36.7.
Hyper-connections (4 stages) ~13 ms: small tensors, launch-bound.

**R3 bench** (bench1.sh, 2540 MB, EMBED=ssd, EVICT=lfu, FUSE=on, compliant tau settings; greedy, Chrome closed; second prompt):
| run | tok/s | misses/row | read wait ms/row | sync wait ms/row | accept |
|---|---|---|---|---|---|
| base 2000 MB (earlier) | 12.21 | 76.9 | 31.9 | 19.1 | 0.65 |
| R2 trace run 2000 MB (trace overhead) | 11.78 | 76.3 | 31.1 | 21.0 | 0.57 |
| R3 stack 2540 | 12.80 | 61.4 | 24.9 | 13.8 | 0.51 |
| R3b stack + shared-expert overlap | 12.81 | 62.0 | 25.1 | 13.7 | 0.51 |
Per generated token the stats are x~1.47 (verify rows / generated). Reads are SSD-bandwidth bound (~170 MB per generated token at ~5.4 GB/s).

**R4 KLD** (cmd/qwen4-kld, same 1,000 tokens/ctx 512/top-256 harness, 2540 MB, EMBED=ssd, FUSE=on, margin 2.0 GB; gate need 8.63 GB):
thr:0.03 + prefetch tau:4 + EVICT=lfu: **KLD 0.00557** (p99 0.069), top-1 0.977, dNLL +0.0062, 65.0 misses/token -> total vs bf16 **≈ 0.0456** (compliant;
same as the 2000 MB LRU base 0.0055). Pressure warn for 2 s at load only.

**R5 GSM8K-30** (gate.sh, 2540 MB final stack): **28/30** (passes >= 28/30; misses gsm8k/87, gsm8k/835), 0 capped, mean 90 tokens,
10.2 tok/s mean per answer (short answers include prefill). Exact-mode reference earlier: 28/30. Pressure warn (2) at the end, never critical.
=> Final lossless stack: 12.8 tok/s (from 12.2), total KLD ≈ 0.0456, gate 28/30. 20 tok/s not reached; SSD reads (~170 MB/generated token) bound it.
Open idea: draft-only reduced-vocab head (~3 ms/token of drafter lm_head calls), lossless for the output but may lower acceptance.

## True KLD vs bf16 (2026-12-04 evening, lab PC 4090 reference)
bf16 reference: official Qwen/Qwen4-35B-A3B (113.7 GB) on the lab PC (prune/jobs/42_qwen4_bf16_ref.py: meta skeleton, per-layer
streaming from safetensors with plain reads (mmap copy-on-write hit the Windows commit limit), n-gram rows read from the 128 shards),
same 1,000 tokens/windows (cmd/qwen4-kld -dump-tokens; header hash identical). bf16 NLL 0.9097. File runs/qwen4/kld/ref_bf16.bin.
Mac: cmd/qwen4-kld -ref runs/qwen4/kld/ref_bf16.bin -bf16-kld 0, 2540 MB, EMBED=ssd, FUSE=on.
| vs bf16 | KLD | p99 | top-1 | dNLL |
|---|---|---|---|---|
| 4-bit exact (unsloth MLX) | **0.0214** | 0.255 | 0.949 | +0.0056 |
| final stack thr 0.03 + tau:4 + lfu | **0.0225** | 0.208 | 0.949 | +0.0119 |
=> The 4-bit build is ~0.021 vs bf16, not ~0.04: ~0.0275 of headroom under the 0.05 cap. Lossy levers (higher tau, lenient)
can be re-measured directly against ref_bf16.bin.
DFly2 (Tencent AngelSpec): fits Qwen4's architecture (GDN + indexed sparse attention, like GLM-5.3-Flash) but has no Qwen4
drafter; released targets are 328-510 GB and inference/training run on vLLM/SGLang multi-GPU Linux: not runnable on the lab PC.

### Retune vs bf16 (user OK'd): KLD sweep (cmd/qwen4-kld -ref ref_bf16.bin, 2540 MB, EMBED=ssd, FUSE=on, prefetch tau:4, EVICT=lfu)
| policy | KLD vs bf16 | +lenient 0.5 | 0.3 | 0.2 | dNLL | drop/t |
|---|---|---|---|---|---|---|
| thr 0.05 | 0.0233 | 0.0365 | 0.0426 | 0.0454 | +0.018 | 0.8 |
| thr 0.08 | 0.0250 | 0.0394 | 0.0448 | 0.0494 | +0.001 | 12.5 |
| thr 0.05 + block:2 + draft 0.1 | 0.0284 | 0.0433 | 0.0477 | 0.0529 | +0.003 | 24.7 |
| thr 0.08 + block:2 + draft 0.15 (+rough 0.2) | 0.0757 | 0.0893 | 0.0934 | 0.0987 | +0.023 | 62.0 |
Lenient KLD at T=1, MTP depth 1 (accept 0.833 -> 0.86-0.875). Block-2 draft-row KLD is with every draft accepted.
Speed (bench1, 2540 MB, lfu, fuse, embed ssd, PREFETCH_N=4; one greedy 200-token answer, ±0.5 tok/s):
| setting | tok/s | KLD vs bf16 | accept |
|---|---|---|---|
| thr 0.03 (previous stack) | 12.8 | 0.0225 | 0.51 |
| thr 0.08 | 14.17 | 0.0250 | 0.67 |
| thr 0.05 + DRAFT_TAU 0.1 | 14.89 | 0.0284 | 0.58 |
| thr 0.08 + LENIENT 0.3 | 15.02 | 0.0448 | 0.67 |
| thr 0.05 + DRAFT_TAU 0.1 + LENIENT 0.5 | 14.64 | 0.0433 | 0.59 |
| **thr 0.05 + DRAFT_TAU 0.1 + LENIENT 0.3** | **15.90** | **0.0477** | 0.60 |
GSM8K-30 on thr 0.05 + DRAFT_TAU 0.1 + LENIENT 0.3 (2540 MB stack): **29/30**, 0 capped, mean 86 tokens, accept 0.81 (sampling gate);
pressure warn (2) at the end, never critical. => New best compliant setting: **15.9 tok/s, KLD 0.0477 vs bf16 (measured), 29/30**.
Safer margin alternative: thr 0.05 + DRAFT_TAU 0.1, 14.9 tok/s at 0.0284. Not yet in the installed service or the studio launcher.

## Push to 20 tok/s at the 2750 floor (2026-12-04 night; user: footprint up to the 2750 floor = 3290 MB experts with EMBED=ssd; MMLU-Pro 100 as the new gate)
- New gate: `runs/qwen4/mmlupro_gate.py` + `runs/qwen4/mmlu.sh` (fixed 100-question category-proportional sample,
  tasks-data/mmlu_pro/sample100.jsonl, seed 20261204; think off, greedy, 1200-token cap). NOT RUN YET (no baseline).
- New lossless lever: `OLLAMA_QWEN4_DRAFT_VOCAB=~/models/Qwen4-35B-A3B-mtp-bf16/draft_vocab.json` (36,762 ids: top-24,576 by
  frequency on MMLU-Pro+GSM8K+eval_text, ids<16,384, letterless tokens, ids>=248,000; 99.1% coverage of the model's GSM8K answers).
  Commit c307df3; draft_vocab_test: speculative == greedy.
- New bench: `runs/qwen4/bench4.sh` (4 different greedy 200-token prompts, aggregate tok/s; much steadier than bench1).
Single-prompt bench1 at 3290 MB: t05d10l03 15.82, t05d10 16.47, t08d10 16.28, t08d10l05 17.44 (acceptance swings 0.52-0.68).
bench4 at 3290 MB (EVICT=lfu, FUSE, EMBED=ssd, PREFETCH_N=4):
| setting | aggregate tok/s | accept | KLD vs bf16 |
|---|---|---|---|
| thr 0.08 + DRAFT_TAU 0.1 | 17.12 | 0.63 | not measured at 3290 (2540: thr 0.08 alone 0.0250; + draft 0.1 est. ~0.03) |
| **thr 0.08 + DRAFT_TAU 0.1 + DRAFT_VOCAB** | **18.00** | 0.42 | same as above (draft vocab is lossless) |
| thr 0.08 + DRAFT_TAU 0.1 + LENIENT 0.5 | 16.61 | 0.75 | (2540: thr 0.08 + lenient 0.5 = 0.0394) |
Stopped by the user ("wrap it up safely") before t08d10l05-dv and t05d10-dv. Open next steps: KLD vs bf16 at 3290 for
thr 0.08 + DRAFT_TAU 0.1 (cmd/qwen4-kld -ref runs/qwen4/kld/ref_bf16.bin -budget-mb 3290; check the RAM gate: need ~9.4 GB),
MMLU-Pro on exact (baseline) and on the winner, the two unfinished benches. 20 tok/s not reached yet (best 18.0).

### Continued (same night): KLD vs bf16 at 3290 MB + finished benches
KLD (cmd/qwen4-kld -ref ref_bf16.bin -budget-mb 3290, block:2 draft rows, lenient at T=1 depth 1):
| policy | KLD | + lenient 0.5 | + lenient 0.3 |
|---|---|---|---|
| thr 0.08 + DRAFT_TAU 0.1 | 0.0328 | 0.0467 | 0.0525 (over) |
| thr 0.05 + DRAFT_TAU 0.1 | 0.0325 | 0.0483 | 0.0535 (over) |
bench4 (3290 MB): thr 0.08 + DRAFT_TAU 0.1 + LENIENT 0.5 + DRAFT_VOCAB **18.46**; thr 0.05 + DRAFT_TAU 0.1 + DRAFT_VOCAB 17.02;
thr 0.08 + DRAFT_TAU 0.1 + DRAFT_VOCAB repeat 16.69 (first run 18.00): run-to-run spread ~±1 tok/s even over 4 prompts.
MMLU-Pro 100 (mmlupro_gate.py, greedy, think off): **exact 74/100**, thr 0.08 + DRAFT_TAU 0.1 + LENIENT 0.5 + DRAFT_VOCAB (3290 MB) **76/100**
(same letter on 78; exact-only correct 6, winner-only 8) => no measurable loss.

### Lossless levers after the brainstorm subagent (commits e52bffc, 8fc31dd, fb8d91b)
- trace_sim at 3290 MB: prefetch N=8 beats N=4 (stall 13.0 vs 14.2 ms/row, LFU 0.95); confidence gating and depth-2 look-ahead lose.
- Host path: top-k prefetch ranking (no 256-way sort), LFU counts once per sort, visit bookkeeping + next-layer predict run while the
  visit's reads proceed (readAll hook). OLLAMA_QWEN4_CPUPROFILE for a 90 s Go profile.
- OLLAMA_QWEN4_MTP_EXPERTS (subset of the MTP head's 8-bit experts, ~3.3 MB each) + OLLAMA_QWEN4_MTP_ROUTE_STATS. Calibration
  (bench4 prompts, 9,160 MTP routes): 247/256 experts used; top-64 covers 58.5%, top-96 74.4%, top-128 85.6% (flat).
bench4 at the 2750 floor (new build e52bffc+8fc31dd: N=8, LFU 0.95, host path): full MTP 3290 MB 17.33; MTP top-128 3710 MB 17.99;
MTP top-96 3818 MB 17.91. Per row: read wait 15.6 -> ~9 ms, host 2.4 -> 1.4 ms; tok/s hid it because ~38 ms/round sat outside the stats.
Round profile (OLLAMA_QWEN4_PROFILE=draft): propose 5.9 + drafter flush 2.3 + verify forward 118 + accept 0.7 ms. Forward wall ~98 ms
(accounted by visit stats + Engram lookup 2.6 ms/row); ~16 ms of lazy per-layer cache writes ran after the last layer.
Fixes (a1c7617): OLLAMA_QWEN4_EAGER_CACHE queues each layer's cache State() after the layer (verify forward 119.9 -> 113.5 ms);
parallel Engram row reads (2.6 -> 0.55 ms/row). Combined build, MTP top-128, 3710 MB: 18.27 / 18.39 tok/s (two runs; avg draft 3, accept ~0.36).
MLX_MAX_OPS_PER_BUFFER/MB 200/2000 and 100/500: no clear change (17.74 / 18.09; acceptance noise 0.32-0.40 dominates tok/s).
KLD vs bf16 at 3710 MB (MTP top-128; block:2 draft 0.1, prefetch tau:8, lfu 0.95): thr 0.08 0.0285 (lenient 0.5: 0.0434 with the trimmed
drafter); **renorm hurts**: thr 0.08+renorm 0.0435, thr 0.10+renorm 0.0462, thr 0.12+renorm 0.0945 => renorm dropped.
User: trimming the drafter was not a good idea -> full drafter (all 256 MTP experts, 8-bit), every other improvement, 3290 MB:
bench4 18.07 and 17.26 tok/s (mean ~17.7; single prompts 15.5-20.9); per row read 10.0-10.2, sync 13.1-13.5, host 1.55, prefetch wait
2.8-3.1, Engram 0.65-0.68 ms. (Trimmed top-128 at 3710 MB: 18.27/18.39.)
GPU-side slot table (OLLAMA_QWEN4_GPU_SLOTS, user's pick; bit identical): bench4 full drafter 3290 MB on 17.99/17.95 vs off 18.24/18.15;
sync wait -2 ms/row but forward wall/row unchanged (30.0 vs 30.1) -> kept off by default (commit after a1c7617).

### Renorm probe on real activations (2026-12-05, user OK'd; commit 99bb9e6; runs/qwen4/kld/renorm_probe.json)
Exact mode, 3290 MB, bench4 prompts, 47,240 (token row, layer) visits; drops simulated for every route below tau (residency ignored):
| tau | rows with drops | renorm closer | renorm err / drop err | cos(D,K) | energy ratio (1/(1-m)) | err/whole MoE out: drop, renorm |
|---|---|---|---|---|---|---|
| 0.05 | 1.4% | 0.2% | 3.40 | 0.076 | 1.27 (1.13) | 0.049, 0.116 |
| 0.08 | 30.1% | 0.2% | 1.86 | 0.073 | 1.41 (1.21) | 0.139, 0.231 |
| 0.12 | 100% | 0.2% | 2.17 | 0.103 | 2.68 (1.90) | 0.371, 0.741 |
Per layer at tau 0.08: renorm never ahead; cos(D,K) highest in layer 0 (0.32, ratio 3.68), 0.015-0.13 elsewhere.
=> Dropped and kept expert outputs are nearly orthogonal, so renorm (needs cos > ||kbar||/(2||dbar||), ~0.5 at equal norms) adds error
along the kept direction; the energy ratio exceeds RScale's 1/(1-m) bound. The best uniform rescale is ~1 + cos*||D||/||K|| ≈ 1.01,
i.e. plain dropping is close to optimal among uniform rescalings. Matches the KLD result (0.0285 -> 0.0435).

## Real-weight bit-identity check (2026-12-05; answers the expert review's §5)
cmd/qwen4-kld -dump-logprobs (kld_dump.go): exact-mode reference pass writes per position an FNV-1a hash of the full
log-prob vector + argmax, and the whole vector for the first 32 positions; runs/qwen4/logit_check.sh runs one setting per
process, runs/qwen4/logit_diff.py compares. 1,000 tokens of runs/eval_text.txt, ctx 512, 1500 MB (RAM gate: only 7.8 GB
reclaimable, so not 3290; budget does not change bits, see resid). Dumps in runs/qwen4/logit/<name>/.
| vs base (all defaults, decode steps) | positions bit identical | argmax | full-vocab elements differing (32 pos) |
|---|---|---|---|
| FUSE=off (merged projections, hoisted scalars, shared-expert order) | 1000/1000 | 1000/1000 | 0 / 7.9M |
| EMBED=ram (vs SSD embedding; budget 960 for the same footprint) | 1000/1000 | 1000/1000 | 0 |
| EAGER_CACHE=off | 1000/1000 | 1000/1000 | 0 |
| GPU_SLOTS=on | 1000/1000 | 1000/1000 | 0 |
| 1000 MB + EVICT=lru (residency) | 1000/1000 | 1000/1000 | 0 |
| verify forwards (-ref-block 3, 4 rows) FUSE on vs FUSE=off | 1000/1000 | 1000/1000 | 0 |
=> Every lossless change is bit identical on the real weights, in decode steps and 4-row verify forwards (the MLX <=5-row
matvec invariant holds on this MLX build; re-run logit_check.sh after an MLX upgrade).
Finding: 4-row verify forwards are NOT bit identical to 1-row decode steps (pre-existing, independent of our changes):
KL(decode || verify) ~0.014 (full vocab, 32 pos: 0.0073), top-1 agree 0.967, same on rows 0..3 (not a row-index bug).
Against bf16: approx KL(bf16 || .) 0.0213 decode vs 0.0238 verify, NLL 0.9153 vs 0.9270 (bf16 0.9097), BUT a paired block
bootstrap (blocks of 25) gives verify - decode = +0.0025 KL, 95% CI [-0.0001, 0.0054], NLL +0.012 CI [-0.004, 0.021], and
verify is closer to bf16 at 45.5% of positions: not significant, i.e. NOT shown to be worse.

### Cause (OLLAMA_QWEN4_LAYER_PROBE, layer_probe.go + runs/qwen4/layer_probe.sh + layer_diff.py, 64 tokens, first 32 rows)
Stage-by-stage capture of decode vs 4-row verify: the first ops whose output differs with bit-identical inputs are the
quantized matmuls (layer 0 Gated DeltaNet merged in_proj qkv/z on 21 / 9 of 32 rows, its out_proj, MoE expert matmuls,
hyper-connection / PLE projections at single rows); conv, the gated-delta scan (same Metal kernel for any T, fp32 state)
and the norms/gates add nothing. MLX (build/_deps/mlx-src metal/quantized.cpp dispatch_qmm_t / dispatch_qmv) routes
M = 1 to qmv, 2 <= M to qmv_wide (affine on gen >= 15), and M >= 4-6 to qmv_mma: different reduction orders. rowcount_test.go
on Qwen 4 shapes (4-bit affine, g64): M = 2..5 differ from the 1-row results at 0-5 of 1e3-6e4 outputs (one bf16 ULP);
M >= 6 at ~40%. Those rare ULP flips at layer 0 grow through 40 layers (residual rel diff 1.6e-3 at layer 0 -> ~9e-2 by
layer 17) into KL ~0.007-0.014 between the two trajectories. So it is not a bug: two equally valid kernel choices; the
model's numerical noise floor between equivalent implementations is ~0.01 nats of per-position KL. Implications: exact
output under MTP serving is a different-but-equivalent rounding of the decode path; KLD differences below ~0.005 between
configurations that change kernel shapes are within this floor. Making verify bit identical to decode would need M = 1
projections per row (reads every dense weight once per row): not worth it.

## Service install + long-prompt memory fix (2026-12-05; user OK'd reinstall at 2540 MB)
Service reinstalled from qwen4-ssd (backup ~/.local/ollama-inkling-baa539a.bak with its plist). Qwen 4 settings: budget 2540,
OLLAMA_QWEN4_EXPERT_TAU 0.05, DRAFT_TAU 0.1, OLLAMA_QWEN4_SPEC_LENIENT 0.5 (new, per model: Inkling keeps OLLAMA_SPEC_LENIENT
0.1), DRAFT_VOCAB, PREFETCH_N 8, EVICT lfu:0.95 = the measured 2540 MB setting with KLD 0.0433 vs bf16 (tau 0.08 was only
measured at 3290 and has more drops at 2540). Experts feed (8f7e483) live: 40x256, 4,200 records / 105 forwards, partition holds,
poll 3.4 ms. bench (4 prompts through the service, feed idle): 14.04 tok/s (12.9-15.3), pressure normal.
**Long prompts were unsafe:** a 5K-token prompt swung wired memory 8.4 <-> 13.7 GB with pressure flipping to critical for ~4 min
(user's Activity Monitor). OLLAMA_QWEN4_MEMLOG showed MLX's own memory flat (6.5-7.2 GB) until the first sparse layer after the
prompt passed 2,048 tokens. Cause: mlx.IndexedBlockScaledDotProductAttention took the graph path for query length < 1,024 (a speed
cutoff), and the graph gathers every query's selected K/V in FP32: 2 x 512 x 2,051 x 256 floats ~ 2 GB per tensor per sparse layer.
The 512-token prefill cap (af5dd1f) put every chunk there. Fix (c15d98a): the Metal kernel runs whenever the graph's gather would
exceed 64 MB (decode and verify keep the graph, so their outputs are unchanged); tested kernel == graph at L 64. Measured: 3.5K-token
prefill peak wired 7.5 GB, ~4 s per chunk (was ~25 s); 7.2K-token prompt through the service: 58 s prefill (124 tok/s), peak
wired 9.3 GB, pressure normal throughout, correct answer.

## Dec 7 official MTP update: GGUF quant sweep (2026-12-07)
Qwen pushed new MTP weights to Qwen/Qwen4-35B-A3B ("Update MTP weights (1207)"); unsloth/Qwen4-35B-A3B-GGUF MTP/ has them as
standalone GGUFs (blk.40.* + a Q8_0 copy of embed/head that we skip). A fine-tune of the old head (cos 0.95-0.998 per tensor).
- Converter runs/qwen4/mtp1207/gguf_mtp_to_mlx.py: Q8_0/Q5_K/Q4_K -> MLX affine 8/5/4-bit g32 keeping the codes (only the fp32
  scale d*sc and bias -dmin*m are rounded to bf16; fp16 scales would promote MLX outputs to fp32). Q6_K (16-wide sub-blocks) has no
  MLX layout (group 32/64/128 only). Layout from check_mapping.py vs the old bf16 head: eh_proj = [fc_embedding | fc_hidden] on the
  input axis, indexer qk = [q; k], experts gate before up, hc_*_down_inject = packed [256 + 4 block_inject rows] (loader accepts it),
  all 9 norms stored as 1+w by llama.cpp (subtracted). test_convert.py (synthetic, vs gguf-py dequant) + verify_converted.py
  (every tensor of the real file: rel err 0.2% Q8_0, 0.75% Q5_K/Q4_K vs gguf dequant; names/shapes = old layout).
- Engine: OLLAMA_QWEN4_MTP_FILE=<file.safetensors> (+ <file>.quant.json) replaces the blob's mtp.* at load (mtp_file.go).
- Sweep (sweep_run.sh; service settings tau 0.05, DRAFT_TAU 0.1, QWEN4 lenient 0.5, DRAFT_VOCAB, PREFETCH_N 8, lfu:0.95; same total
  footprint = 2800 MB experts + 0.97 GB MTP, smaller MTPs give the difference to the expert budget; 8 greedy 200-token prompts):
  | MTP | budget | tok/s (8 prompts) | mean of first 7 | tokens/verify | drafts/iter |
  | old (blob, 8-bit experts) | 2800 | 15.57 | 15.36 | 2.28 | 2.37 |
  | new Q8_0 (0.968 GB) | 2800 | 16.63 (stopped by monitor at 7/8) | 17.17 | 2.95 | 4.22 |
  | new Q5_K (0.646 GB) | 3124 | **18.15** | 18.83 | 2.65 | 3.27 |
  | new Q4_K (0.539 GB) | 3231 | 17.30 | 19.09 | 2.50 | 3.66 |
  Winner Q5_K (+17% vs old MTP). Q4_K vs Q5_K split 4-4 by prompt; Q4_K loses on the two stories (12.9/13.3 vs 16.8/16.0).
  Kept: ~/models/Qwen4-35B-A3B-mtp-1207/mtp-Q5_K.safetensors (+ GGUF in ~/models/Qwen4-35B-A3B-mtp-1207-gguf). Q8_0/Q4_K deleted.
- NOT done: KLD with the new drafter (lenient 0.5 acceptance depends on the draft distribution; service policy was 0.0457 with
  the old MTP vs the 0.05 cap), service install. Q5_K run was below the RAM gate (user override); pressure peaked at warning.
- KLD vs bf16 with the Q5_K MTP (2026-12-07; qwen4-kld -ref ref_bf16.bin copy (sha256 unchanged) -bf16-kld 0 -max-tokens 1000,
  2864 MB = service footprint, policy thr:0.05+block:2+draft:0.1+prefetch:tau:8, EVICT lfu:0.95, margin 1.5, scratch 300;
  runs/qwen4/mtp1207/kld/): standard **0.0322** (p99 0.35, depth-1 accept 0.822) - same as the old MTP's 0.0314 at 2540 within
  the ~0.01 noise floor. Lenient 0.5: **0.0695 (OVER the 0.05 cap)**, accept 0.863; the old MTP's lenient 0.5 was 0.0457 (+0.014),
  the new drafter's lenient adds +0.037. So the service's QWEN4 lenient 0.5 must not be kept with the new MTP: options are lenient
  off (0.0322) or a larger delta (less lenient; delta <= 1), each needing a KLD + speed re-check. The sweep's tok/s used lenient 0.5.
- Compliant setting search (same day): KLD vs bf16 at 2864 MB, Q5_K, lenient deltas in one run: off 0.0317 (accept 0.823),
  0.6 0.0647, 0.7 0.0610, 0.8 0.0599, 0.9 0.0588, 1.0 0.0588 => every lenient delta is over 0.05 with the new MTP; lenient OFF
  is the only compliant choice (exact 4-bit is already 0.0214 vs bf16, so tightening tau cannot make room for lenient).
  Speed at the service footprint, back to back (sweep_run.sh, 8 prompts):
  | setup | budget | tok/s | tokens/verify | max pressure | KLD vs bf16 |
  | current service: old MTP + QWEN4 lenient 0.5 | 2540 | 15.28 | 2.17 | warning | ~0.046 (Dec 5) |
  | **new Q5_K MTP + lenient off** | 2864 | **17.38** (+14%, 7/8 prompts) | 2.68 | normal | **0.0317** |
  Install would need: new binary (mtp_file.go), OLLAMA_QWEN4_MTP_FILE=~/models/Qwen4-35B-A3B-mtp-1207/mtp-Q5_K.safetensors,
  OLLAMA_QWEN4_SPEC_LENIENT=off, OLLAMA_QWEN4_EXPERT_BUDGET_MB=2864. Not installed (needs the user's OK).
- **Slack acceptance (new, OLLAMA_QWEN4_SPEC_SLACK=eps, 2026-12-07):** accept a draft with min(1, (1+eps) p/q) instead of lenient's
  a = 1 near the top; residual max(0, p - q) is unchanged (it equals max(0, p - q a)); KL ~ m^2/2p so capping extra mass at eps*p is the
  KL-cheapest acceptance. Code: kld_math.go inducedDistSlack + kld_slack_test.go, qwen4-kld -slack, spec_lenient.go SpecSlack,
  mlxrunner/speculate.go sampleAcceptedMask (Qwen 4 only; no-op at greedy). KLD vs bf16 (Q5_K, 2864 MB, same policy; this run off = 0.0297):
  | rule | KLD | depth-1 accept | p99 |  off 0.0297/0.822/0.26; lenient 0.5 0.0660/0.862/0.85; lenient 1.0 0.0571/0.850/0.69;
  slack 0.05 0.0316/0.832; 0.1 0.0340/0.840; 0.2 0.0388/0.851/0.32; **0.3 0.0449/0.861/0.36**; 0.5 0.0565/0.875/0.47; 1.0 0.0779/0.896/0.62.
  Real chats sample (model defaults T=1, top_k 20, top_p 0.95; studio sets none), so benched SAMPLED=1 seed 7, 3 rounds x 4 prompts:
  off 16.17 tok/s (2.37 tok/verify), **slack 0.3 17.08 (2.75)**, lenient 0.5 16.35 (2.77, drafts deeper 4.41/iter). One run each;
  per-prompt spread is large when sampling, tokens/verify is the steadier signal (slack 0.3 = lenient 0.5 as the KLD tool predicted).
  Candidate install: Q5_K MTP_FILE + QWEN4_SPEC_LENIENT=off + QWEN4_SPEC_SLACK=0.3 + budget 2864 (KLD 0.045). Not installed/committed.
- **Installed 2026-12-07 (user OK):** service binary = c15d98a + the already-installed uncommitted adapters work + mtp_file.go + slack
  (VERSION "c15d98a+adapters+mtp1207-slack"); backup ~/.local/ollama-inkling-c15d98a-adapters.bak (with plist). install.sh gained
  QWEN4_MTP_FILE and QWEN4_SLACK. Plist diff: QWEN4 budget 2540 -> 2864, + OLLAMA_QWEN4_MTP_FILE (Q5_K), QWEN4_SPEC_LENIENT 0.5 -> off,
  + OLLAMA_QWEN4_SPEC_SLACK 0.3; Inkling untouched. Checks: Qwen4 request through :11435 loads the Q5_K head (log), correct answer,
  14.1 tok/s on a 75-token sampled reply; Inkling oq4e-mtp correct answer 13.8 tok/s. Studio models.json note updated
  (backup models.json.bak-mtp1207); its preflight reads the budget from the plist.
