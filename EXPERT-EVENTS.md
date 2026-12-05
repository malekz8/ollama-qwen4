# Live expert event feed (2026-11-22)

What the SSD expert cache did at each MoE visit of each decode token, served over HTTP for the qwenara studio's
Experts panel. Code: `mlxrunner/model/inkling2/expert_events.go` (ring), `mlxrunner/server.go` (runner route),
`server/inkling_experts.go` (server proxy), types in `api/inkling.go`.

## Qwen4-35B-A3B (2026-12-05)
The same feed and schema serve Qwen 4 (`mlxrunner/model/qwen4_exp/expert_events.go`, env `OLLAMA_QWEN4_EXPERT_EVENTS`):
`layers` 40, `experts` 256, `top_k` 8, `passes` 1, and `plan` is one visit per layer (`visit` = `layer`). Qwen 4's
prefetcher installs a layer's look-ahead reads when the visit starts, before it looks at its slots; those experts are
reported in `prefetched_ids` (and `loaded_ids`), not in `hit_ids`, and `resident_ids` leaves them out. `waited_ids` are
the kept experts that were not resident; `loads` counts them. `stats.prefetch_reads`/`served`/`wasted`/`cancelled` map to
the cache's PrefetchQueued/Used/Wasted/Late. Every Qwen 4 visit syncs its routing anyway, so recording adds no GPU sync;
outputs are bit identical with the feed on and off (`TestExpertEventsBitIdentical`, tiny model, threshold + prefetch,
decode and verify forwards).

## Endpoints
- **Server:** `GET /api/inkling/experts?since=<forward>&limit=<n>&resident=0|1&model=<name>` (for example
  `http://127.0.0.1:11435/api/inkling/experts?since=0`). The server finds the loaded MLX runner whose model has the
  SSD expert cache, proxies to that runner and adds `model`. When no such model is loaded, it answers
  `{"available": false, "note": "..."}` with HTTP 200 and the other fields at zero values. A model loads on its first
  chat request and unloads after the keep-alive (5 min on the service), so poll and expect `available` to change.
- **Runner:** `GET /v1/inkling/experts` on the runner's own port takes the same parameters, without `model`.
- Parameters:
  - `since` (default 0): return decode forwards whose `forward` is greater than this. Pass the last response's
    `forward` to get only what is new.
  - `limit` (default 64, max 1024): return at most this many decode forwards, the most recent ones.
  - `resident=0` leaves out every record's `resident_ids`. That list holds up to 128 ids per record, so most of the
    response size goes away. The top-level `resident` is always sent.
- Env `OLLAMA_INKLING_EXPERT_EVENTS` is on by default; `0` turns it off and the endpoint answers `available: false`.
  `/api/inkling/settings` lists it in the debug group.
- **Only while watched.** Decode visits are recorded only within 10 s of the last read of the feed. With no reader
  (the studio's Experts panel closed, or its Live switch off) a forward only adds to the `decode`/`prefill` totals:
  no records, no copies, no extra routing sync. Reading starts recording from the next forward, so the first poll
  after a pause has no new records. `OLLAMA_INKLING_EXPERT_EVENTS=always` records without readers (checks, tests).
- Cost: one record per visit (48 per token on the real model) is built on the CPU from data the visit already reads
  back. A layer that holds all 128 experts adds one routing sync per decode visit. Outputs are bit-identical with the
  feed on and off (test `TestExpertEventsBitIdentical`). The ring holds 1,024 decode forwards, about 5 MB.
- Fast mode records no visits (it never reads routing on the CPU), so `records` stays empty there.
- Measured cost (2026-11-22, M5, `go test -bench ExpertEvents`, Inkling-shaped: 48 visits, top-8, 128 experts):
  - Watched: 16.7 µs of CPU per decode token. Unwatched (paused): 3.2 µs per token, counters only. A real
    token takes ~135 ms, so both are below 0.02%.
  - One poll of the last 2 forwards: 117 µs to build and encode (45.7 KB with `resident=0`). That is 0.5 ms
    per second at the studio's 4 Hz, on an HTTP goroutine, not the model's.
  - Threshold and exact modes (prefetch on) read routing back anyway, so recording adds no GPU sync. The
    exception is a layer that holds all 128 experts.
  - Real weights, end to end (2026-11-22, `runs/expert_events_bench.py`, raw rows in
    `runs/expert_events_bench_20261122.json`, kept locally: runs/ outputs are not tracked):
    - Setup: oQ4e, threshold 0.08, prefetch on, 1000 MB expert budget (all the RAM gate allowed), 128 greedy
      tokens, 3 interleaved rounds.
    - Unwatched decode: 5.73 tok/s median (5.69–5.78). Watched with a 4 Hz poller: 5.69 tok/s median
      (5.61–5.78), -0.7%, inside the run-to-run spread.
    - Outputs were byte-identical in all 6 runs.
    - Polls took 1.2 ms median (37 ms worst) and 24 KB each.

## Polling
```js
let since = 0;
setInterval(async () => {
  const r = await (await fetch("http://127.0.0.1:11435/api/inkling/experts?resident=0&since=" + since)).json();
  if (!r.available) return;               // no Inkling model loaded (yet)
  if (r.forward < since) since = 0;        // the model was reloaded: forward numbers restart at 1
  for (const rec of r.records) draw(rec);  // r.truncated: some forwards after since were dropped
  since = r.forward;
}, 250);
```
A runner restart (unload and reload) restarts `forward` at 1, and `decode`, `prefill` and `stats` restart at 0.

## Top-level fields
| field | meaning |
|---|---|
| `available` | false: no loaded Inkling model with the SSD cache, or the feed is off (`note` says why) |
| `model` | loaded model name (server only) |
| `forward` | latest finished forward (decode or prefill), counted from 1 since load |
| `since`, `oldest`, `capacity` | the request's `since`; oldest decode forward still held; ring size (1024) |
| `truncated` | decode forwards after `since` are missing: cut by `limit` or dropped from the ring |
| `layers`, `experts`, `top_k`, `passes` | 24, 128, 8, 3 on Inkling-2-Mini |
| `mode`, `threshold`, `prefetch` | `exact`, `threshold` or `fast`; the rule (e.g. `weight:0.08`, threshold mode only); the prefetch setting (e.g. `both:4:1` = predictor:N:depth, or `off`) |
| `plan` | `{layer, pass}` of each visit index (48 visits; the middle 12 layers run 3 passes) |
| `slots` | expert slots per layer (how many experts each layer can hold) |
| `prefill_tokens` | tokens of all prefill forwards since load (= `prefill.tokens`) |
| `decode`, `prefill` | cumulative counters since load, split by forward kind: `forwards, tokens, routes, hits, misses, dropped, loads, read_wait_us` |
| `records` | one per (decode forward, visit), in execution order; `[]` when nothing is new |
| `stats` | the cache counters (`ExpertCacheStats`), cumulative since load and copied at the end of forward `stats.at_forward` (= `forward`), so they match the records exactly. Diff two responses for a delta |
| `resident`, `resident_count` | per layer: resident expert ids after `forward`, and how many |

A decode forward has at most 8 tokens per sequence. That covers single steps and MTP verify steps. Longer forwards
are prefill and only add to `prefill`. Identities: `decode.X + prefill.X == stats.X` for X in routes, misses, loads,
dropped, tokens and forwards (exact and threshold modes), and the sum of `records[].X` over a forward range equals the
`decode.X` delta.

## Record fields
Expert sets are ascending id lists.
| field | meaning |
|---|---|
| `forward`, `visit`, `layer`, `pass` | which token step and which MoE visit (`visit` indexes `plan`) |
| `tokens`, `rows` | tokens in the forward; token rows in this visit (1 for a plain decode step) |
| `ids`, `w` | row 0's chosen experts, heaviest first, and their normalized routing weights (sum 1, before route_scale) |
| `chosen_ids` | experts any row chose (= sorted `ids` when `rows` is 1) |
| `resident_ids` | the layer's resident experts before this visit's reads (left out with `resident=0`) |
| `hit_ids` | chosen and already resident |
| `loaded_ids` | chosen, not resident, read into a slot by this visit (= `prefetched_ids` ∪ `waited_ids`) |
| `prefetched_ids` | loaded from the prefetch staging pool (router look-ahead or co-occurrence). The bytes were already read, or a read was in flight or queued and taken over |
| `waited_ids` | loaded by an on-demand SSD read that the model waited on: a true miss |
| `skipped_ids` | chosen, not resident, not read: the threshold rule dropped it (weight < 0.08 for every row that chose it) |
| `predicted_ids` | experts the prefetcher queued for this visit (predicted at the visit before) |
| `wasted_ids` | predicted but not used by this visit (not chosen, or chosen and skipped) |
| `routes`, `hits`, `misses`, `dropped`, `loads` | counts as in `stats`: routes = rows × top_k; misses = routes on non-resident experts (dropped ones included); loads = experts read into slots |
| `read_wait_us` | time the visit waited for missing experts' bytes (measured around `fetchExperts`) |

For the panel's categories:
- **hit:** `hit_ids` ∪ `prefetched_ids` (resident, or prefetched and chosen).
- **miss:** `waited_ids`.
- **skipped:** `skipped_ids`.
- **prefetched but unused:** `wasted_ids`.

Every chosen expert is in exactly one of `hit_ids`, `loaded_ids` and `skipped_ids`.

## Example
Below is a real response from the tiny test model: 6 layers, 8 experts, top-2, 3 slots per layer, threshold
`weight:0.45`. It shows `?since=53&limit=1` with the first 3 of 10 records. The server added `model` for
illustration. On Inkling-2-Mini the response has 24 layers, 128 experts, top-8, 48 records per token and threshold
`weight:0.08`.
```json
{
  "available": true,
  "model": "inkling2-mini:oq4e",
  "forward": 54,
  "since": 53,
  "oldest": 1,
  "capacity": 1024,
  "truncated": false,
  "layers": 6,
  "experts": 8,
  "top_k": 2,
  "passes": 3,
  "mode": "threshold",
  "threshold": "weight:0.45",
  "prefetch": "both:8:1",
  "plan": [
    {"layer": 0, "pass": 0},
    {"layer": 1, "pass": 0},
    {"layer": 2, "pass": 0},
    {"layer": 3, "pass": 0},
    {"layer": 2, "pass": 1},
    {"layer": 3, "pass": 1},
    {"layer": 2, "pass": 2},
    {"layer": 3, "pass": 2},
    {"layer": 4, "pass": 0},
    {"layer": 5, "pass": 0}
  ],
  "slots": [3, 3, 3, 3, 3, 3],
  "prefill_tokens": 96,
  "decode": {
    "forwards": 53,
    "tokens": 56,
    "routes": 1120,
    "hits": 629,
    "misses": 491,
    "dropped": 112,
    "loads": 368,
    "read_wait_us": 1538
  },
  "prefill": {
    "forwards": 1,
    "tokens": 96,
    "routes": 1920,
    "hits": 948,
    "misses": 972,
    "dropped": 164,
    "loads": 50,
    "read_wait_us": 76
  },
  "records": [
    {
      "forward": 54,
      "tokens": 1,
      "visit": 0,
      "layer": 0,
      "pass": 0,
      "rows": 1,
      "ids": [0, 4],
      "w": [0.505569, 0.49443102],
      "chosen_ids": [0, 4],
      "resident_ids": [1, 2, 3],
      "hit_ids": [],
      "loaded_ids": [0, 4],
      "prefetched_ids": [],
      "waited_ids": [0, 4],
      "skipped_ids": [],
      "predicted_ids": [],
      "wasted_ids": [],
      "routes": 2,
      "hits": 0,
      "misses": 2,
      "dropped": 0,
      "loads": 2,
      "read_wait_us": 28
    },
    {
      "forward": 54,
      "tokens": 1,
      "visit": 1,
      "layer": 1,
      "pass": 0,
      "rows": 1,
      "ids": [5, 2],
      "w": [0.5266318, 0.4733682],
      "chosen_ids": [2, 5],
      "resident_ids": [0, 1, 5],
      "hit_ids": [5],
      "loaded_ids": [2],
      "prefetched_ids": [2],
      "waited_ids": [],
      "skipped_ids": [],
      "predicted_ids": [2, 3, 4, 6, 7],
      "wasted_ids": [3, 4, 6, 7],
      "routes": 2,
      "hits": 1,
      "misses": 1,
      "dropped": 0,
      "loads": 1,
      "read_wait_us": 1
    },
    {
      "forward": 54,
      "tokens": 1,
      "visit": 2,
      "layer": 2,
      "pass": 0,
      "rows": 1,
      "ids": [0, 3],
      "w": [0.7056338, 0.29436615],
      "chosen_ids": [0, 3],
      "resident_ids": [0, 5, 6],
      "hit_ids": [0],
      "loaded_ids": [],
      "prefetched_ids": [],
      "waited_ids": [],
      "skipped_ids": [3],
      "predicted_ids": [1, 2, 3, 4, 7],
      "wasted_ids": [1, 2, 3, 4, 7],
      "routes": 2,
      "hits": 1,
      "misses": 1,
      "dropped": 1,
      "loads": 0,
      "read_wait_us": 0
    }
  ],
  "stats": {
    "at_forward": 54,
    "mode": "threshold",
    "tokens": 152,
    "forwards": 54,
    "routes": 3040,
    "hits": 1577,
    "misses": 1463,
    "hit_rate": 0.51875,
    "loads": 418,
    "dropped": 276,
    "dropped_mass": 108.03708495943711,
    "token_visits": 1520,
    "reads": 456,
    "bytes_read": 2722816,
    "read_wait_us": 1614,
    "slots": 18,
    "slot_bytes": 99840,
    "prefetch_reads": 387,
    "prefetch_served": 367,
    "prefetch_wasted": 0,
    "prefetch_cancelled": 0
  },
  "resident": [
    [0, 2, 4],
    [0, 2, 5],
    [0, 2, 3],
    [2, 3, 5],
    [0, 2, 5],
    [0, 1, 3]
  ],
  "resident_count": [3, 3, 3, 3, 3, 3]
}
```

## Checking it on real weights
`runs/expert_events_check.py --port <port>` sends one synthetic prompt and polls the feed during generation. It
checks the identities above and prints a per-token table of hits, waited, prefetched, skipped, wasted and read wait.
Run it against a scratch server (`runs/guarded_serve.sh <port> <budget_mb> threshold <log>`), and only after the RAM
gate passes: footprint plus 2.5 GB must fit in reclaimable memory. Use `runs/inkling-kld -dry-run -budget-mb <mb>` to
check. On 2026-11-22 it had not run on real weights yet: 5.94 GB was reclaimable, and a 0.5 GB budget needed 6.28 GB.
