# Inkling-2-Mini in the Ollama fork: findings (2026-11-21)

> Design findings from 2026-11-21/22. For the current state (service build, settings, speed, quality), see `REPORT.md` → "Current state"; for later work, see `runs/NOTES-profile.md`, `runs/NOTES-20toks.md` and `runs/NOTES-fast.md`.

Fork: `ollama-inkling/` at tag v0.40.17, branch `inkling-ssd`. Model: `~/models/Inkling-2-Mini-oQ2.5e-mtp`
(mlx-community, made by oMLX v0.8.1 "oQ", all files sha256-checked against the Hub).

## Model sizes (oQ2.5e, measured from the safetensors headers)
- Experts: 8.45 GB in all; 128 experts x 24 layers = 3,072. Per expert 2.49 MB (2-bit layers 3-5, 20, 22)
  or 2.82 MB (mixed 2/3-bit, the other 19 layers). Per layer 319-361 MB.
- Everything else (text): 1.82 GB (attention, embedding and lm_head 8-bit g64, norms, router fp32).
  Vision tower 0.64 GB bf16, never loaded. `mtp.safetensors` 636 MB bf16 (same bytes as the oQ3e repo's).
- RAM cap 8.5 GB total (user, 2026-11-20; kept 2026-11-21) -> roughly 2,150 experts resident (~70%),
  vs ~1,650 (~54%) for oQ3e.

## What stock v0.40.17 supports
- `mlxrunner/model/inkling2/` reads only the publisher layout (`model.llm.*`): experts as NVFP4
  (`*_weight`, `_scale`, `_amax`, `_outer_scale_denominator`), MXFP8 or plain bf16. No affine experts,
  no mlx-community names. `experts.go` has fast NVFP4 paths (GatherNVFP4QMV/QMM, compiled epilogue).
- Draft/MTP path exists: `draft.go`, `mlxrunner/mtp.go`, `speculate*.go`.
- Generic affine support exists in `mlxrunner/nn` (QuantizedLinear, QuantizedEmbedding) and other MoE
  models use `mlx.GatherQMM` with affine.

## oQ layout -> publisher layout (from omlx v0.8.1 `omlx/patches/inkling2/oq_layout.py`, `loader.py`)
All steps are invertible (concat / reshape / transpose / cast), then oQ quantizes affine (g64).
- `model.embed.*` = `model.llm.embed` (8-bit), `lm_head.*` = `model.llm.unembed` (6-bit), `model.norm`,
  `model.embed_norm`, `model.final_input.query` = `attn_res.output_query` (fp32, [1,H]).
- `model.layers.{i}.attn_input.query` = `attn_res.attn_queries.{i-1}`; `mlp_input.query` = `mlp_queries.{i}`.
- Local (sliding) layers: `attn.in_proj` = rows concat [wq_du, wk_dv, wv_dv, wr_du, gate_attn, attn_sink_proj];
  `attn.k_conv` / `v_conv` = k/v_sconv.weight reshaped [-1, kernel]; `attn_norm`.
- Global layers (5, 11, 17, 23): `attn.q_proj` = [wq_du, wr_du, gate_attn, attn_sink_proj];
  `attn.k_proj` = [wk_dv, k_sconv.weight_proj]; `attn.v_proj` = [wv_dv, v_sconv.weight_proj];
  `attn.k_static` / `v_static` = static_w; q/k/v_input_norm.
- All layers: `attn.o_proj` = wo_ud; `attn.q_scale` / `r_scale` = q_l2_clip.scale / rel_l2_clip.scale;
  `attn.rel_proj` = rel_logits_proj.proj; `attn_conv` / `mlp_conv` = sconv weights [H, kernel];
  `mlp.router_weight` / `router_bias` = mlp.gate.weight / bias (fp32); experts `w13` / `w2` (row order
  unchanged, so gate/up stay interleaved even/odd).
- Core layers 6-17: `loop_down` = stack over (attn, k, v, mlp) of down [r, 2H] -> [2, H, r];
  `loop_gain_forget` = stack of concat[gain.T, forget.T] ([r, 2H]); `loop_message.query` = rows
  [q[2i], kv[2i], kv[2i+1], q[2i+1]].
- Splitting a quantized row-concat is exact: affine groups run along the input axis, so rows split cleanly.

## Plan changes this causes
- Step 2 grows: add an oQ-layout loader (`weights_oq.go`) plus an affine expert path (GatherQMM affine,
  2/3-bit g64, per-layer bits from config.json `quantization`). The NVFP4 fast paths stay for the library model.
- Reference for the identity test: oMLX's Inkling model (`omlx/patches/inkling2/model.py`), since it is
  the code that produced and runs this checkpoint. Installing it (or the mlx-lm PR branch) into a venv was
  blocked by the auto-mode classifier on 2026-11-21; needs the user's decision.

## Import test (2026-11-21, fork binary)
- `ollama create inkling2-mini:oq25e` with `FROM ~/models/Inkling-2-Mini-oQ2.5e-mtp` works on stock v0.40.17
  ("preserving source quantization", 886 tensor blobs + 6 json). NOTE: the CLI does safetensors imports
  itself, so OLLAMA_MODELS must be set for the CLI process, not only the server. This import went into the
  real store `~/.ollama/models` (manifest `manifests-v2/ollama.com/library/inkling2-mini/oq25e`).
- Stored form: one blob per quantized weight with `X.weight` (U32), `X.weight.scale`, `X.weight.bias`
  (BF16, g64); no per-tensor metadata, bits come from shapes. Examples: experts w13 [128,2304,144] = 2-bit,
  w2 [128,2304,72] = 2-bit (layer 3); attn.in_proj [8600,576] = 8-bit; embed / lm_head [201024,576] = 8-bit.
- `mtp.safetensors` was NOT imported (0 draft tensors). Vision tensors were (422), loader must skip them.

## SSD expert cache (Step 3, 2026-11-21, uncommitted)
oQ checkpoints only; the publisher NVFP4 path is unchanged (cache never on). Code:
`mlxrunner/model/inkling2/expert_{config,store,cache,slots}.go`, `expert_nocache_{darwin,other}.go`,
helpers in `mlx/host_update.go` (FromBytes, Depends, Available, Bytes, DataPointer).
- **On/off:** enabled when `OLLAMA_INKLING_EXPERT_BUDGET_MB` (total MB of resident experts, all layers) is set,
  or when the plan has `budget_mb`. Off otherwise: all experts load into RAM as before.
- **Load:** the expert banks (`model.layers.N.mlp.experts.{w13,w2}.weight` + `.scale` / `.bias`) are added to
  `SkippedTensorNames()`. The cache opens their blobs itself (offsets from the safetensors header), reads with
  `ReadAt` (pread) on files opened once with `F_NOCACHE` (macOS), through a reader pool
  (`OLLAMA_INKLING_EXPERT_READERS`, default 4). Per layer one slot bank per tensor ([S_l, rows, ...]) plus an
  expert->slot map, both on the GPU and in Go; a core layer's bank serves its 3 passes. All slots are filled at
  load (pinned, then warm, then ids in order). Final slot counts and MB are logged at INFO.
- **Mode:** `OLLAMA_INKLING_EXPERT_MODE=exact|fast`, else Modelfile `PARAMETER expert_mode exact|fast`
  (new `api.Options.ExpertMode`, read from the model's params layer at load; per-request values do nothing),
  else `fast`.
  - `exact`: model routing; per layer visit the chosen ids are read on the CPU, missing experts are read and
    written into LRU unpinned slots, then the gather runs on slot ids. Visits needing more experts than the
    unpinned slots (prefill) run in segments; each route is computed by the same kernel as in the full model
    (sorted gathers are padded so MLX keeps its sorted kernel) and summed in the original order. Logits are bit
    identical to the cache-off model (tests). Fully resident layers never sync.
  - `fast`: forwards with <= `OLLAMA_INKLING_EXPERT_FAST_TOKENS` (default 8) tokens per sequence route top-k among
    resident experts (selection + 0/-inf mask, weights renormalised by the model's formula); the true top-k is
    computed alongside and per-expert route / miss counts and mass go to GPU arrays tied to the output with
    `mlx.depends` (no sync). Between tokens the finished counters are read; an EMA of routing mass (decay 0.9)
    picks experts to promote (must beat the weakest unpinned resident by 25%), at most
    `OLLAMA_INKLING_EXPERT_PROMOTE` (default 4) reads started per token. Finished reads are installed in batches
    (4 reads, or one 8 forwards old) after one stream sync. Longer forwards (prefill) route exactly.
- **In-place slot writes (spike, M5, `expert_spike_test.go`, INKLING_SPIKE=1 for a 360 MB bank):** SliceUpdate
  + Set on a bank nothing else holds updates in place: 0.25-0.5 ms per 2.81 MB expert (host bytes -> slot,
  incl. eval). With a second handle, an unevaluated graph or an in-flight GPU read on the bank, MLX copies the
  whole bank: 6-10 ms and +362 MB peak per write (16-slot chunks: ~1 ms, +48 MB). Writing right after the
  bank's last reader completes still copies sometimes (up to ~40% of writes), because the finished command buffer
  releases the bank slightly later; after `Stream.Synchronize()` 0 of 256 writes copied. So: one bank per
  tensor (no chunks), and every slot write waits for the bank's last reader and syncs the stream first
  (tests count buffer moves via DataPointer: 0).
- **SSD reads (`expert_read_bench_test.go`, 299 MB file written and read with F_NOCACHE, 2.82 MB expert in 6
  ranges):** 1 reader 1.17 ms median per expert (~2.4 GB/s); 4 readers 0.53 ms per expert (~5.3 GB/s);
  8 readers 0.40-0.45 ms (~6.3-7.0 GB/s).
- **Budget:** slots per layer proportional to plan `slots` (weights), else to visits per token (core layers 3x);
  each layer gets top-k..128 slots; the budget must cover top-k slots per layer.
- **plan.json** (`~/.ollama/inkling/plan.json` or `OLLAMA_INKLING_EXPERT_PLAN`):
  `{"version":1, "experts":128, "budget_mb":6000, "layers":[{"layer":0, "slots":40, "pinned":[3,17], "warm":[5]}]}`.
  `experts` and `budget_mb` optional; `slots` are relative weights; `pinned` experts are loaded at load and never
  evicted (at most slots-1 in a partly resident layer); `warm` fill the remaining slots at load.
- **Route log:** `OLLAMA_INKLING_ROUTE_LOG=<path>` appends one JSON line every
  `OLLAMA_INKLING_ROUTE_LOG_EVERY` tokens (default 64): `{"time","mode","tokens","forwards","visits":[{"layer",
  "pass","count":[128],"mass":[128]}]}` (true routing: the model's choice, also in fast mode). The runner process
  is killed at unload, so the last partial interval is lost (a flush runs in `expertCache.Close`, which nothing
  in the runner calls yet).
- **Stats:** `targetModel.ExpertCacheStats()` (hit rate, routes, misses, miss mass, loads, MB read, slot bytes,
  syncs); logged at DEBUG every 64 forwards.

## First real-weights runs (2026-11-21, 600 MB expert budget = 217 slots, 7% of experts; num_ctx 1024)
RAM gate allowed only ~3.3 GB (5.8 GB reclaimable with other apps open), so the budget was the minimum.
| mode | decode tok/s | prefill tok/s | hit rate | experts read / token | quality |
|---|---|---|---|---|---|
| exact | 4.2-4.4 | 6-10 | 49% | ~195 (~550 MB) | correct, coherent reasoning (Fibonacci, Paris) |
| fast | 18.8 | 11.5 | 43% of routes; 45% of routing mass missed | promotions only | broken: empty output |
- Load 2.9 s. Pressure stayed normal in exact mode, went to "warning" in fast mode; no watchdog trip.
- The first import had `TEMPLATE {{ .Prompt }}`; tags were recreated with `RENDERER inkling2` / `PARSER inkling2`
  (`inkling2-mini:oq25e` = fast default, `inkling2-mini:oq25e-exact`). Env `OLLAMA_INKLING_EXPERT_MODE` overrides the tag.
- Next: larger budgets need more free RAM (quit other apps); calibrate (route log) to build plan.json; fast mode
  must be gated on miss mass.

## Threshold mode, route trace, KLD tool (2026-11-21, uncommitted, tests on the tiny oQ model only)
- **Threshold mode** `OLLAMA_INKLING_EXPERT_MODE=threshold` (or `PARAMETER expert_mode threshold`): the exact path
  (true top-k, per-layer sync, LRU refill, segments), but per token row a chosen expert that is not resident is read
  only if `OLLAMA_INKLING_THRESHOLD_RULE` says so, else its route is dropped (weight 0, slot 0, as fast `drop`). Weights
  are the model's normalized top-k weights (softmax over the chosen experts, before route_scale; sum 1).
  `weight`: fetch iff w >= tau; `mass`: fetch heaviest missing first until resident+fetched mass >= 1-tau;
  `rank`: fetch iff rank < r. `OLLAMA_INKLING_THRESHOLD` = tau or r (default `weight` 0.05, a placeholder);
  `OLLAMA_INKLING_THRESHOLD_RENORM=1` rescales kept weights as drop-renorm. A visit reads the union of its rows' kept
  experts. Applies to every forward (prefill too). Tests: tau 0 / r >= k is bit identical to the resident model
  (decode, short and grouped/segmented prefill); tau 1 / r 0 is bit identical to fast drop (and drop-renorm) without
  promotions. Stats: `loads_per_token` (fetched), `dropped_per_token`, `dropped_mass_per_token` (sum over 48 visits).
- **Route trace** `OLLAMA_INKLING_ROUTE_TRACE=<path>`: binary, one 60-byte record per (token row, MoE visit); format in
  `route_trace.go` (header 32 + 4*layers bytes incl. per-layer expert bytes). True top-k heaviest first, normalized
  weights, resident and kept bits, seq/pos/forward. Appends to an existing file of the same model; flushed every
  forward. Forces a CPU read per visit where none happens otherwise (fully resident layers, fast mode).
- **`runs/trace_tools.py`** (stdlib): `summary`, `concentration`, `locality`, `loop`, `crosslayer`, `skew`, `all`,
  `simulate` (replay against a resident set: plan.json / ids / hot set by mass from `--calib`; policies exact, drop,
  weight:, mass:, rank:; refill lru (runner) / lfu / static; budgets via the runner's allocateSlots), `plan` (greedy
  mass-per-byte slots, pinned + warm). The replay reproduces the runner's loads, drops, dropped mass and hit rate exactly
  on tiny decode traces (test `TestRouteTraceToolsReplay`); it assumes routing does not change under the policy.
- **`cmd/inkling-kld`** (`go build -o runs/inkling-kld ./cmd/inkling-kld`, run from the repo root): loads via
  model.Open / model.New / `model.LoadManifestTensors` (moved from the runner, same code) / LoadWeights; RAM gate
  (hw.memsize - vm_stat wired/anonymous/compressor >= weights + budget + KV + scratch 0.8 GB + margin 2.5 GB; refuses
  at pressure >= warning) and a watchdog exiting at pressure 4. Teacher-forced decode steps, exact reference first
  (top-256 float32 log-probs + tail per position, 2 KB/position; `-topk 0` = full vocabulary), reused when tokens and
  settings match; each policy starts from the load-time slots (`SetExpertPolicy` resets banks and counters).
  Output: `<out>/results.jsonl` + table. KLD = KL(exact || policy) over top-256 + one tail bucket (a lower bound,
  exact when the tail is tiny; `ref_tail_mass_mean` reports it).

## Next-visit expert prefetch (2026-11-21, uncommitted, tiny-model tests only; design: PREFETCH-DESIGN.md)
- Code: `expert_prefetch.go` (predictors, staging pool, cooc table, stats), store priority queue in `expert_store.go`.
  Exact and threshold modes only. Env: `OLLAMA_INKLING_PREFETCH=off|router|cooc|both` (default both), `_N` 16,
  `_DEPTH` 1, `_MB` 128 (staging pool, all its buffers), `_COOC` warm start from
  `python3 -I runs/trace_tools.py cooc <trace> --depth 1 --out cooc.json`. Cooc counts halve every 128 tokens.
- Prefetch never changes residency or threshold decisions (a staged expert is still a miss and is written to a slot only
  when the visit needs it), so logits are bit identical to prefetch off (tests). Router look-ahead scores and the routing
  weights are evaluated in the visit's existing sync. Readers serve on-demand reads first and run at most readers-1
  prefetch reads at once; an on-demand read takes over a queued prefetch of the same expert or waits for a running one;
  queued prefetches for visits already run, and all queued at a new forward, are cancelled.
- Stats (`ExpertCacheStats.ReadWait`, `.PrefetchStats`; KLD JSON): read wait, prefetch reads/MB, staged hits (finished,
  in flight, taken over), wasted reads (left the pool unused), pool-full skips, predicted per visit, recall of the read
  misses per predictor (count, mass). `inkling-kld -prefetch off,router,cooc,both -prefetch-n 8,16` runs every policy once
  per setting (reference without prefetch); `-prefetch-depth`, `-prefetch-cooc`, `-prefetch-mb`.
- Tiny-model benchmark (`INKLING_PREFETCH_BENCH=1 go test -run TestPrefetchLatency -v`, 2 ms per read, 3 slots, cooc
  warmed on the same prompt): exact 72.9 ms/token off -> 26.1 both:3, 19.5 both:4:2; read wait 16.8 -> 4.3 / 2.5 ms/token.
  Real-weights numbers are still to be measured.

## Tiered KV, phase 1 (2026-11-21, uncommitted, tiny-model tests only)
**How the stock KV works for the global layers (investigation).**
- `NewCaches` gives every plan visit 5 caches: attention, K-conv, V-conv (RecurrentCache, the short convs' tails),
  attention-output conv, FFN-output conv. Local visits use `OrderedWindowKVCache(1024)`, global visits `KVCache`. Each
  visit has its own caches, so the 3 loop passes of layers 11 and 17 never share KV (8 global caches per request).
- K/V are written after the short convs, the qk L2 clip (keys) and the RMSNorm (values), as bf16 `[1, 8, L, 128]`;
  `KVCache` appends with `SliceUpdate` into a buffer grown in 256-token steps; history = buffer slice `[0, offset)`.
  The token index in the history is its absolute position (`SeqOffsets` start at 0).
- Scores: `relativeSDPA` -> `relativeCachedSDPA`. Prefill (>8 queries) and long decode try the custom Metal kernels
  (`mlx.RelativePositionAttention`: bias from the relative table read per key, per-query sink as a zero-value sink);
  these need M5 Pro/Max/Ultra (or M2/M3 Ultra, M4 Pro). **On the base M5 both return nil**, so attention is the fallback:
  K/V widened to fp32, a dense bias `[1, 24, Q, keys]` fp32 (`relativeBiasGraph`, relative logits minus sink, causal
  mask) and MLX fast SDPA with a zero sink. Log scaling (tau) and the clips act on q/k/r before the cache, from
  `SeqOffsets`. Consequence (stock, not tiering): a 2048-token prefill chunk at 32K context builds 24 x 2048 x 32K x 4 B
  = 6.4 GB per bias tensor on this Mac; long-context serving needs smaller prefill chunks here.
- Rollback paths: speculation (`commitSpeculation`: `Restore(nil, target)` else the per-token scheduled snapshot, panics
  if both fail), MTP draft caches (own `KVCache`s, untouched), prefix cache (`switchToPath`: live rewind
  `Restore(nil)`, else `Free`; page-in from trie snapshots; `alignCaches` to the minimum offset), snapshots scheduled
  during prefill (`PrepareSnapshots`) and taken lazily from the live buffer, `Merge`/`Split` of trie edges,
  `EstimateMemory` / `CopyBytes` / `CanMergeWithoutCopy` type switches, `cache.Batch` for parallel rows.

**Representation chosen: (a) dequantize per step.** Old tokens are kept as MLX affine quantized K and V (groups of 64
along head_dim, 8/4/3 bits, bf16 scales and biases); each forward dequantizes every quantized run to bf16 and joins
them with the bf16 tail, then the unchanged attention code runs on that history. With no quantized run the history
is the bf16 buffer itself, laid out like `KVCache`'s, so all-bf16 tiers are bit-identical (test), and in tiered runs the
relative logits, sinks, log scaling and clips are computed by exactly the same kernels; KLD measures only the
quantization. (b) quantized matmuls would need a hand-written joint softmax with relative bias and sinks (different
rounding from the stock kernels even at bf16, so not bit-identical), GQA reshapes, and is a later speed step.
Cost of (a) per decode token at 32K (8 global visits): read ~42 MB of packed K/V per visit and write a 128 MB bf16
history (plus a join copy), vs reading 128 MB for bf16; on this Mac the fallback then widens it to fp32 anyway (stock).
Rough estimate +2-3 GB of memory traffic per token (~15-25 ms at ~120 GB/s), not measured. Transient scratch: one
visit's bf16 history + fp32 copy (~0.4 GB at 32K).

**Code.** `mlxrunner/cache/tiered.go` (`TieredKVCache`, `TierConfig`), `mlxrunner/model/inkling2/kv_tiers.go` (env,
`SetKVTiers`, per-tier usage + INFO log every 4096 tokens), `NewCaches` uses it for global visits when enabled.
- Env: `OLLAMA_INKLING_KV=tiered` (default bf16), `_KV_RECENT` 256, `_KV_Q8` 4096, `_KV_Q4` 12288, `_KV_FLOOR` 4 (3 or 2
  allowed), `_KV_BLOCK` 64, `_KV_GROUP` 64. Tier of a block = by the age of its newest token (offset - blockEnd):
  < recent bf16, < q8 8-bit, < q4 4-bit, else floor.
- Demotion is lazy, at the start of each `Update` (before the append): the forward's own tokens are bf16 for that
  forward, older ones move down in whole blocks. A prefill chunk is tiered by age at the next forward (its old tokens
  go straight from bf16 to their tier, quantized once). Within a chunk, the chunk's own keys are bf16.
- Source of each demotion: from bf16 when the token is still bf16 (quantized once into its tier); else from the
  dequantized higher tier (q8 -> q4 -> floor). Requantizing adds the higher tier's rounding: worst case about
  s4/2 + s8/2 ~ 1.07x the direct q4 error, and for floor 3 from q4 up to s3/2 + s4/2 ~ 1.5x the direct q3 error
  (s_b = group range / (2^b - 1)). Keeping a bf16 or q8 copy to avoid this would cost the memory tiering saves.
- Runs of equal precision are joined (one dequantize per tier per forward); the bf16 tail buffer is compacted after
  each demotion.
- Rollback: `Restore(nil, t)` always succeeds. At or after the start of the last `Update` (rejected drafts) the state is
  exactly that of a run that stopped at t (test, model level, via `commitSpeculation`'s logic). Deeper rewinds
  (prefix reuse across turns) cut the quantized runs; tokens never return to a higher precision (monotone), so they can
  differ from a fresh run by tier timing only (test: within quantization tolerance).
- **Disabled / limits:** snapshots are not supported: `Snapshot`/`TakeSnapshots` return nil (one entry per scheduled
  offset), `Restore` with a snapshot fails, `Merge`/`Split` return nil, `CanMergeWithoutCopy` true. So the prefix cache
  can reuse the live cache of the same slot (multi-turn) but cannot page a branch back in from the trie or share a
  prefix with another slot for these caches: it recomputes from the common ancestor. Speculation works (live rewind).
  MTP draft caches stay bf16 (and the oQ manifest has no draft tensors). Local windows stay bf16.
- Memory: `EstimateMemory` knows the tiers (live tiered bytes + a spare bf16 tail); `cmd/inkling-kld` gate uses
  `KVBytesFor` (tier-aware) plus attention scratch. The expert cache has no automatic RAM estimate (its budget is set
  explicitly), so nothing to change there. At 32K the global KV is 1.07 GB bf16 vs 0.35 GB tiered (floor 4) / 0.31 GB
  (floor 3); the 40 local visits add 0.17 GB either way.
- Tests (tiny model, global head_dim 32, group 32, tiers 16/64/128, block 8, all experts routed so logits move
  smoothly): `go test ./mlxrunner/cache -run Tiered` (bit-identical to KVCache at all-bf16 tiers incl. rewinds;
  streamed tier sizes = `TierCounts`; per-tier error bounds; draft rewinds == fresh run; deep rewinds; nil snapshots;
  batched rows) and `go test ./mlxrunner/model/inkling2 -run 'TieredKV|KLDTieredKV|LoadKVTiers'` (all-bf16 tiers
  bit-identical logits through chunked prefill + short blocks + decode; q8 1.1% / q4 2.2% / q3 3.1% max |dlogit| of
  max |logit| vs bf16, where bf16 itself moves ~1% from prefill chunking alone on this tiny model; the 5 global caches,
  loop passes included, each hold the expected tiers; speculation rollback bit-identical to a fresh run; prefix reuse
  within tolerance; KLD engine with tiered KV, score islands, buckets, tier report; greedy generation).

**KLD tool (long context).** `-kv bf16,tiered` (each policy once per KV setting; reference always bf16 KV),
`-kv-recent/-kv-q8/-kv-q4/-kv-floor/-kv-block/-kv-group`, `-score-last M` (+ `-score-at 4096,12288`: islands of M decode
steps ending at those offsets and at the window end, chunked unscored prefill between them), `-prefill-chunk` (0 = auto:
largest power of two <= 2048 whose dense attention buffers, ~3 x 24 heads x chunk x keys x 4 B, fit
`-chunk-scratch-mb`, default 512), `-buckets 4096,12288` (per-bucket KLD, top-1, dNLL, perplexity change). Results add
`kv`, `ppl_change` (exp(dNLL) - 1), `buckets`, `kv_tiers` / `kv_mb` (global KV per precision at the largest window).
`-generate segments.json` = greedy generation through the engine (no server) for `runs/needle.py`.
`runs/build_long_text.py` -> `runs/long_text.txt` (docs/ markdown + Go sources with file headers, 100K chars, ~30-33K
tokens). `runs/needle.py`: 5 synthetic 7-digit vault codes at depths 0.05-0.95, questions at the end, answers kept in
context, recall per needle, bf16 then tiered per floor (`--self-test` checks the script without a model).

## Tiered KV, phase 2: pinned system/user tokens (2026-11-21, uncommitted, tiny-model tests only)
- Roles are tracked in the model, no server plumbing: the chat markers' ids are read from the tokenizer at load
  (`<|message_system|>` 200002, `<|message_user|>` 200000, `<|message_model|>` 200001, `<|message_tool|>` 200003,
  `<|end_message|>` 200010, `<|content_model_end_sampling|>` 200006). `Forward` hands each row's ids (`InputIDs`,
  `SeqOffsets`, `SeqQueryLens`) to the sequence's `cache.Pins` (one per `NewCaches`, shared by its 8 tiered caches)
  before the caches update. State machine: a role marker opens its role, `<|end_message|>` closes it (markers belong
  to the message), end-of-sampling closes an assistant turn; other tokens take the open role. Ids are read back
  lazily (at the next forward or when a demotion needs them), so pipelined decode is not synchronized.
- Pins keep the state after every position (1 byte/token) plus merged pinned spans; `Restore`/`Free` truncate, so a
  rewind resumes from the role at the rewind point; prefix reuse in the same slot keeps the pins below it.
- Demotion: a pinned position targets bf16; ranges split at pin boundaries, so a pinned range older than the tail
  becomes a bf16 run between quantized runs (no second copy; unpinned neighbours in the same block are demoted exactly
  as without pins, quantization being per token). Attention joins one array per run: about 2 per pinned island + tiers.
- Env: `OLLAMA_INKLING_KV_PIN` = `system,user` (default) | any of `system`, `user`, `tool` | `none`;
  `OLLAMA_INKLING_KV_PIN_MAX` 8192 (0: no cap): beyond it the oldest pinned tokens become demotable (logged once).
- KLD: `-chat FILE.jsonl` (Ollama's inkling2 renderer, `-score-role assistant`, only `"score": true` lines if any),
  `-kv-pin none,system+user` (each tiered setting once per pin setting), `-kv-pin-max`. `runs/build_chat_eval.py`
  writes `runs/chat_eval.jsonl` (synthetic, 7,223 tokens: system 141, user 260, tool 6,164; 4 late answers = 147
  scored positions that need the early facts). The RAM gate counts the pin budget as bf16 (worst case).
- Tests: `go test ./mlxrunner/cache -run 'Pin|Tiered'`, `go test ./mlxrunner/model/inkling2 -run 'KVPin|KLDTieredKV'`,
  `go test ./cmd/inkling-kld` (+ `INKLING_TOKENIZER_DIR=~/models/Inkling-2-Mini-oQ2.5e-mtp` for the real tokenizer).

## Thinking-only penalties (2026-11-21)
- `mlxrunner/sample/think.go`: a generic `sample.ThinkBias{Open, Close, Tokens, Bias}` in the sampler. Each slot
  keeps a lazy [1,1] gate (1 inside thinking): seeded from the prompt at `Add`, advanced on the device by sampled
  tokens (`Sample`, uniform and serial paths), on the host by `Commit` (accepted speculative tokens), and per
  verification row by a scan over the draft chain (`Distribution`, `SpeculativeScores`), so speculative decoding
  samples exactly from the biased target. No device sync is added. It survives `Free`.
- `mlxrunner/model/inkling2/think_bias.go`: the hook `ThinkBias()` (runner.go installs it on the sampler).
  Open `<|content_thinking|>` (200008); close `<|end_message|>`, `<|content_text|>`, end-of-sampling and every
  role marker. Tokens: the studio's 49 overthinking markers (40 are single Inkling tokens; " Hmm", " hmm",
  " Alternatively", " alternatively", " unsure", " reconsider", " rethink", " backtrack", " revisit" are not)
  plus line-start forms Wait, Hmm, Hmmm, Actually, Maybe, Perhaps: 46 tokens at -2.
- Env: `OLLAMA_INKLING_THINK_BIAS` (default -2; `off`/0 disables), `OLLAMA_INKLING_THINK_MARKERS=paper|paper+line`.
  No per-request switch (the studio's `think_bias` field is ignored by the shim).
- Real weights: markers per 100 thinking words 2.31 -> 1.43 (trains), 3.95 -> 2.37 (code, which also finished in
  425 tokens instead of hitting the 1000 cap), no change on a puzzle whose wording is full of marker words; answers
  outside thinking byte-identical (`runs/raw_identity.sh`). Inkling thinks even with think=false (hidden segment).
- Tests: `mlxrunner/sample/think_test.go` (prompt gate, sampled transitions, draft-chain rows with and without
  history, Commit, Free, off), `think_bias_test.go` (real Inkling tokenizer when present, env parsing).

## MTP import (2026-11-21)
Stock v0.40.17 already has the Inkling DSpark drafter (`draft.go`, arch `Inkling2ForConditionalGenerationMTP`) and
the block speculation path (`dflash.go`, `speculate*.go`); only the import was missing. Draft dir
`<work>/mtp-draft/`: `config.json` = the checkpoint's `mtp_config` + `architectures`, and
`model.safetensors` -> symlink to `mtp.safetensors` (tensor names already match). Modelfile
`<work>/Modelfile.mtp` (`FROM inkling2-mini:oq25e`, `DRAFT <dir>`, RENDERER/PARSER inkling2) ->
tag `inkling2-mini:oq25e-mtp` (54 draft tensors, bf16, 0.64 GB new blobs; the target is not re-imported). The
CLI must run from the repo root (it looks for the MLX dylibs under ./build/lib/ollama).
Result (runs/NOTES-sweeps.md): works (acceptance ~0.5, first token ~0.78) but only +3% decode at a 1.2 GB budget,
because every extra verify row pulls more experts off the SSD (verify cost 123 ms -> 204 ms for one draft).

## Install beside stock Ollama (2026-11-21)
`install/install.sh`: copies the binary and build/lib/ollama to `~/.local/ollama-inkling/`, LaunchAgent
`com.locallama.ollama-inkling` runs `run-service.sh` (`ollama serve` on 127.0.0.1:11435 + a watchdog that stops
only the model runner after 5 s of critical pressure). Env in the plist: budget 2500 MB (1500 until 2026-11-22), ctx 32768, one model,
one slot, keep-alive 5m, no prune; options `PORT BUDGET_MB CTX KV=tiered`. Same store as stock
(`~/.ollama/models`); Ollama.app on 11434 untouched. `install/uninstall.sh` removes the agent and the copy (keeps
models). Re-run install.sh after rebuilding.

## Settings report (2026-11-22)
`GET /api/inkling/settings[?model=name]` or `POST {"model": name}` returns every `OLLAMA_INKLING_*` setting plus the
service's own (`OLLAMA_HOST`, `_CONTEXT_LENGTH`, `_KEEP_ALIVE`, `_NUM_PARALLEL`, `_MAX_LOADED_MODELS`, `_LOAD_TIMEOUT`,
`_MODELS`, `_NOPRUNE`) as the server process would apply them at the next load: value, default, source (env, model,
plan, default), why the current setup ignores it, and parse errors (the load would fail). Values come from the runner's
own parsers (`inkling2.Settings`, `settings_report.go`), so they cannot drift; the test fails if a variable is missing.
`ollama run` gets `/settings [group]` (`cmd/inkling_settings.go`): session (think, verbose, keepalive, system,
`/set parameter` values), the Modelfile parameters, the loaded model (size, context, unload time), then the server's
groups. A stock server answers 404 and the command says so.

## qwenara studio entry (2026-11-21; the author's local coding-agent UI, not in this repo)
`qwenara-studio/serve-inkling-ollama.sh --mode threshold|mtp|exact` (tags oq25e / oq25e-mtp / oq25e-exact): RAM
preflight like the other launchers (`--preflight-json`), loads the tag in the service, writes `.server.json`, runs
`inkling_shim.py` on :8111 and unloads the model from the service on exit. The shim maps the studio's
llama.cpp/mlx dialect onto Ollama's /v1 (model name, `enable_thinking`/`reasoning_effort` -> `reasoning_effort`,
`reasoning_content` <-> `reasoning`, `/health`, `/props`; 404 on `/apply-template` so the studio estimates token
counts). Entry `inkling2-mini` in models.json (backup models.json.bak-inkling). Tests:
`tests/test_inkling_shim.py` (fake upstream).

## oQ4e: NVFP4 experts (2026-11-22)
`mlx-community/Inkling-2-Mini-oQ4e-mtp` (16.85 GB, rev 3eea042751) keeps the publisher's NVFP4 experts in layers
0-19 and requantizes the MXFP8 experts of layers 20-23 to affine 4-bit g64; attention, embeddings and head are
affine 8-bit as in oQ2.5e (so the resident non-expert weights stay ~1.8 GB). Both expert formats are 4.5 bits:
~4.48 MB per expert per layer (oQ2.5e: ~2.5-3.5 MB), so a budget holds ~45% fewer experts and each miss reads
~1.5-1.8x the bytes. mtp.safetensors is byte-identical to oQ2.5e's (sha256 7c3b6513...).
- Layout: `model.layers.N.mlp.experts.{w13,w2}.{weight (U32), scales (U8 = E4M3, one per 16 inputs),
  global_scale (F32 [128])}`, no biases. The importer's MLX pattern fuses weight + scales into one blob and keeps
  `global_scale` as its own blob (`create/inkling_oq_test.go`).
- oMLX's global scale is amax * 2688 / outer_scale_denominator (`omlx/patches/inkling2/oq_virtual.py`), applied
  after the matmul as global_scale / 2688. Loading it as the publisher bank with Maxima = global scale and
  Denominator = 2688 keeps the publisher's outer scale (activation_max * amax / (denominator * 1536)) and its
  4-over-6 activation quantization, so the tuned NVFP4 kernels and the fused gate/up epilogue are reused.
  `OLLAMA_INKLING_NVFP4=weight` runs the banks as MLX weight-only nvfp4 on BF16 activations instead (how oMLX runs
  oQ4e). Code: `weights_oq.go` (`oqNVFP4Experts`), `nvfp4_oq.go`, `experts.go` (`WeightOnly`).
- SSD cache: an NVFP4 bank's third per-expert part is the global scale (4 bytes) instead of affine biases; slot
  banks keep it as a [slots] array updated in place with the slot (`expert_store.go`, `expert_cache.go`
  `slotBank`, `expert_slots.go`). Mixed NVFP4/affine tiny model: exact cache bit-identical to resident in both
  modes, prefetch off and router (`nvfp4_oq_test.go`).

## Web tools (2026-11-22)
Ollama's own web search (`/api/experimental/web_search`, cloud) now needs usage credits on the signed-in account
("Add usage credits to use web search" on the free plan), so the fork has its own:
- `POST /api/inkling/web_search {"query", "max_results"}` -> `{"results": [{"title", "url", "content"}]}` from
  DuckDuckGo's HTML endpoint (no key); `POST /api/inkling/web_fetch {"url", "max_chars"}` -> `{"title", "url",
  "content", "links", "truncated"}`: public pages only (loopback, private, link-local, CGNAT and multicast
  addresses are refused at connect time, also after redirects and DNS rebinding), 4 MB body cap, HTML reduced to
  text with headings, lists and table rows kept, 8000 characters by default. `OLLAMA_INKLING_WEB=duckduckgo|
  ollama|off` (ollama: the cloud proxy). Code: `inklingweb/`, `server/inkling_web.go`.
- `ollama run`: `/web on|off`. The CLI offers both tools, runs the calls through the server and continues;
  at most 4 tool rounds, the last request goes without tools (`cmd/inkling_web.go`).
- qwenara studio shim: adds the tools unless the studio defines tools of those names, runs web calls itself and
  continues in the same response (stream and non-stream); a round that mixes web and studio calls returns only
  the studio's calls; the studio sees `[web_search] query` lines in the reasoning. `--no-web` / `WEB=0`.
- Pi: `install/pi-inkling-web.ts`, copied into `~/.pi/inkling/extensions` by `pi-inkling.sh` (`WEB=0` removes
  it); it calls the server, so the sandbox stays localhost-only.
