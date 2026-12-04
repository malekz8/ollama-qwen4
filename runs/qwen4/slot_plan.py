#!/usr/bin/env python3
"""Qwen 4 expert slot plan from a layer-stats dump (stdlib only).

    python3 -I runs/qwen4/slot_plan.py runs/qwen4/layer-stats.jsonl -o runs/qwen4/plan.json
    OLLAMA_QWEN4_SLOT_PLAN=runs/qwen4/plan.json ...

The dump is what OLLAMA_QWEN4_LAYER_STATS=<path> writes: one JSON line per
request with each layer's decode reuse histogram (LRU stack positions of the
experts decode visits needed). A layer with s slots is expected to miss its
cold needs plus the needs at positions >= s. This shares the uniform split's
slots (same total, so the same bytes) to minimize the summed expected misses,
each layer within [0.5, 3] x its uniform share and [top-k, experts]: the same
dynamic program as OLLAMA_QWEN4_SLOT_PLAN=auto:<dump> (qwen4_exp/expert_plan.go
fitSlots), so the plan's slots are what the runner allocates.
"""

import argparse
import json
import math
import sys

MIN_FRAC, MAX_FRAC, TIE_BREAK = 0.5, 3.0, 1e-6


def read_dump(path):
    lines = []
    with open(path) as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            if d.get("kind") != "qwen4-layer-stats" or d.get("version") != 1:
                sys.exit(f"{path} line {i}: not a qwen4-layer-stats v1 line")
            lines.append(d)
    if not lines:
        sys.exit(f"{path}: no layer stats")
    return lines


def uniform_slots(n, experts, top_k, expert_bytes, budget):
    """allocateSlots with equal weights and equal expert sizes."""
    if n * experts * expert_bytes <= budget:
        return [experts] * n
    total = budget // expert_bytes
    if total < n * top_k:
        sys.exit(f"budget {budget / 1e6:.0f} MB is below {top_k} slots per layer")
    q, r = divmod(total, n)
    return [min(experts, q + (1 if l < r else 0)) for l in range(n)]


def curves(lines, n, experts):
    cold = [0.0] * n
    reuse = [[0.0] * experts for _ in range(n)]
    for d in lines:
        if d["experts"] != experts or len(d["layers"]) != n:
            sys.exit("dump lines disagree on layers / experts")
        for e in d["layers"]:
            cold[e["layer"]] += float(e["cold"])
            for i, v in enumerate(e["reuse"]):
                reuse[e["layer"]][i] += float(v)
    out = []
    for l in range(n):
        tail = [0.0] * (experts + 1)
        for d in range(experts - 1, -1, -1):
            tail[d] = tail[d + 1] + reuse[l][d]
        out.append((cold[l], tail))
    return out


def at(curve, s):
    cold, tail = curve
    return cold if s >= len(tail) else cold + tail[max(s, 0)]


def fit(cv, base, experts, top_k):
    n = len(cv)
    lo = [min(b, max(top_k, math.floor(b * MIN_FRAC))) for b in base]
    hi = [max(b, min(experts, math.ceil(b * MAX_FRAC))) for b in base]
    total = sum(base)
    inf = math.inf
    best = [inf] * (total + 1)
    best[0] = 0.0
    choice = []
    for l in range(n):
        nxt = [inf] * (total + 1)
        ch = [0] * (total + 1)
        cost = {s: at(cv[l], s) + TIE_BREAK * abs(s - base[l]) for s in range(lo[l], hi[l] + 1)}
        for j in range(total + 1):
            for s in range(lo[l], min(hi[l], j) + 1):
                prev = best[j - s]
                if prev < inf:
                    v = prev + cost[s]
                    if v < nxt[j]:
                        nxt[j], ch[j] = v, s
        best = nxt
        choice.append(ch)
    if best[total] == inf:
        return list(base)
    out = [0] * n
    j = total
    for l in range(n - 1, -1, -1):
        out[l] = choice[l][j]
        j -= out[l]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dump", help="OLLAMA_QWEN4_LAYER_STATS file (JSON lines)")
    ap.add_argument("-o", "--out", help="write the plan JSON here (OLLAMA_QWEN4_SLOT_PLAN=<path>)")
    ap.add_argument("--budget-mb", type=float, help="plan for this expert budget (default: the dump's)")
    ap.add_argument("--last", type=int, default=0, help="use only the last N requests (0: all)")
    a = ap.parse_args()

    lines = read_dump(a.dump)
    if a.last > 0:
        lines = lines[-a.last:]
    first = lines[0]
    experts, top_k, n = first["experts"], first["top_k"], len(first["layers"])
    sizes = {e["expert_bytes"] for d in lines for e in d["layers"]}
    if len(sizes) != 1:
        sys.exit("layers differ in expert size; use OLLAMA_QWEN4_SLOT_PLAN=auto:<dump> instead")
    expert_bytes = sizes.pop()
    budget = int(a.budget_mb * 1e6) if a.budget_mb else first["budget_bytes"]
    base = uniform_slots(n, experts, top_k, expert_bytes, budget)
    cv = curves(lines, n, experts)
    plan = fit(cv, base, experts, top_k)
    tokens = sum(d["tokens"] for d in lines) or 1

    def misses(slots):
        return sum(at(cv[l], s) for l, s in enumerate(slots)) / tokens

    measured = sum(e["misses"] for d in lines for e in d["layers"]) / tokens
    print(f"{len(lines)} requests, {tokens} tokens, {n} layers x {experts} experts, "
          f"budget {budget / 1e6:.0f} MB, {sum(base)} slots")
    print(f"measured misses/token {measured:.2f} (all visits, with prefetch)")
    print(f"expected decode misses/token (LRU model): uniform {misses(base):.2f} -> plan {misses(plan):.2f}")
    print("layer  uniform  plan  decode-miss/tok uniform -> plan")
    for l in range(n):
        if plan[l] != base[l]:
            print(f"{l:5d}  {base[l]:7d}  {plan[l]:4d}  {at(cv[l], base[l]) / tokens:8.3f} -> {at(cv[l], plan[l]) / tokens:.3f}")
    out = {
        "kind": "qwen4-slot-plan", "version": 1, "experts": experts, "top_k": top_k,
        "budget_mb": budget / 1e6, "total_slots": sum(plan), "source": a.dump, "requests": len(lines),
        "tokens": tokens, "expected_misses_per_token": {"uniform": misses(base), "plan": misses(plan)},
        "layers": [{"layer": l, "slots": s} for l, s in enumerate(plan)],
    }
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)
            f.write("\n")
        print(f"wrote {a.out}")
    else:
        json.dump(out, sys.stdout)
        print()


if __name__ == "__main__":
    main()
