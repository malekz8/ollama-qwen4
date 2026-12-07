#!/usr/bin/env python3
"""Synthetic Pi-style benchmark for runtime LoRAs (plain vs adapters, per reasoning effort).

Talks to an OpenAI-compatible endpoint (the studio's inkling_shim.py or the fork directly) with
{"adapter": NAME, "reasoning_effort": EFFORT}. Two kinds of tasks, all synthetic (no user data):

  code  6 small Python functions; the reply's code block runs against hidden tests in a sandbox
        (sandbox-exec: no network, writes only to its temp dir, 10 s)
  tool  one multi-step tool task with a fake workspace (list_files / read_file / write_file /
        finish): it must read two files and write their merged content; the loop counts tool calls,
        malformed calls and whether the result is right

Per run: passed, valid tool calls, tool errors, loops (a repeated 12-gram over 30% of the output, or
the same tool call 3 times), output tokens, decode tok/s. Results append to --out as JSON lines.

  python3 -I runs/pi_adapter_bench.py --url http://127.0.0.1:8111 --model inkling2-mini:oq4e \
      --configs plain,pi-low-linear,pi-low-ties --efforts low,medium --out runs/pi-bench.jsonl
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request

SYSTEM = ("You are a careful coding agent. When asked for code, answer with exactly one ```python code block "
          "containing the complete function and nothing that runs on import.")

CODE_TASKS = [
    ("rle", "Write `rle(s: str) -> str` that run-length encodes a string: 'aaabcc' -> 'a3b1c2'. Empty string -> ''.",
     ["assert rle('aaabcc') == 'a3b1c2'", "assert rle('') == ''", "assert rle('z') == 'z1'",
      "assert rle('aabbaa') == 'a2b2a2'"]),
    ("merge_intervals", "Write `merge(intervals: list[list[int]]) -> list[list[int]]` merging overlapping closed "
     "intervals, sorted by start. Touching intervals ([1,2],[2,3]) merge.",
     ["assert merge([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]", "assert merge([[1,4],[4,5]]) == [[1,5]]",
      "assert merge([]) == []", "assert merge([[5,7],[1,2]]) == [[1,2],[5,7]]"]),
    ("roman", "Write `to_roman(n: int) -> str` for 1 <= n <= 3999 using subtractive notation.",
     ["assert to_roman(1994) == 'MCMXCIV'", "assert to_roman(4) == 'IV'", "assert to_roman(3999) == 'MMMCMXCIX'",
      "assert to_roman(58) == 'LVIII'"]),
    ("lru", "Write a class `LRU` with `__init__(self, capacity: int)`, `get(self, key) -> int` (-1 if absent) and "
     "`put(self, key, value) -> None`, evicting the least recently used key when full. get counts as use.",
     ["c = LRU(2); c.put(1, 1); c.put(2, 2); assert c.get(1) == 1; c.put(3, 3); assert c.get(2) == -1",
      "c = LRU(1); c.put(1, 1); c.put(1, 5); assert c.get(1) == 5",
      "c = LRU(2); c.put(1, 1); c.put(2, 2); c.put(1, 9); c.put(3, 3); assert c.get(2) == -1 and c.get(1) == 9"]),
    ("balanced", "Write `balanced(s: str) -> bool`: True if every (), [] and {} in s is properly nested; other "
     "characters are ignored.",
     ["assert balanced('a(b[c]{d}e)f')", "assert not balanced('(]')", "assert balanced('')",
      "assert not balanced('(('", "assert not balanced('{[}]')"]),
    ("topo", "Write `topo(n: int, edges: list[tuple[int, int]]) -> list[int] | None` returning a topological order "
     "of nodes 0..n-1 (edge (a, b) means a before b), choosing the smallest available node first; None if there "
     "is a cycle.",
     ["assert topo(4, [(0, 1), (1, 2), (0, 3)]) == [0, 1, 2, 3]", "assert topo(2, [(0, 1), (1, 0)]) is None",
      "assert topo(3, []) == [0, 1, 2]", "assert topo(3, [(2, 0)]) == [1, 2, 0]"]),
]

TOOLS = [
    {"type": "function", "function": {"name": "list_files", "description": "List the workspace files.",
                                      "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "read_file", "description": "Read a workspace file.",
                                      "parameters": {"type": "object", "properties": {"path": {"type": "string"}},
                                                     "required": ["path"]}}},
    {"type": "function", "function": {"name": "write_file", "description": "Write a workspace file.",
                                      "parameters": {"type": "object", "properties": {"path": {"type": "string"},
                                                                                     "content": {"type": "string"}},
                                                     "required": ["path", "content"]}}},
    {"type": "function", "function": {"name": "finish", "description": "Say you are done.",
                                      "parameters": {"type": "object", "properties": {"summary": {"type": "string"}}}}},
]
TOOL_TASK = ("The workspace has two lists of names, one per line. Write `merged.txt` with every name from both "
             "files exactly once, sorted alphabetically, one per line. Then call finish.")
TOOL_FILES = {"team_a.txt": "maya\nomar\nlena\n", "team_b.txt": "zane\nlena\nadam\n", "README.md": "Two team lists."}
TOOL_WANT = "adam\nlena\nmaya\nomar\nzane"

SANDBOX = """(version 1)
(allow default)
(deny network*)
(deny file-write*)
(allow file-write* (subpath (param "TMP")) (literal "/dev/null"))
"""


def chat(url, model, messages, adapter, effort, tools=None, max_tokens=6144, timeout=900):
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0, "stream": False,
            "reasoning_effort": effort,
            "chat_template_kwargs": {"enable_thinking": effort != "none", "reasoning_effort": effort}}
    if adapter:
        body["adapter"] = adapter
    if tools:
        body["tools"] = tools
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.loads(r.read())
        fallback = r.headers.get("X-Adapter-Fallback")
    if fallback:
        raise RuntimeError(f"the server has no adapter {fallback!r}: refusing to record a plain run as adapted")
    return out, time.time() - t0


def looped(text):
    words = text.split()
    if len(words) < 60:
        return False
    grams = {}
    for i in range(len(words) - 11):
        g = " ".join(words[i:i + 12])
        grams[g] = grams.get(g, 0) + 1
    worst = max(grams.values())
    return worst * 12 > 0.3 * len(words) and worst >= 3


def run_tests(code, tests):
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "t.py")
        with open(src, "w") as f:
            f.write(code + "\n\n" + "\n".join(tests) + "\nprint('PASS')\n")
        prof = os.path.join(tmp, "sb.sb")
        with open(prof, "w") as f:
            f.write(SANDBOX)
        try:
            p = subprocess.run(["sandbox-exec", "-f", prof, "-D", f"TMP={os.path.realpath(tmp)}",
                                sys.executable, "-I", src], capture_output=True, text=True, timeout=10, cwd=tmp)
            return p.returncode == 0 and "PASS" in p.stdout
        except subprocess.TimeoutExpired:
            return False


def usage_row(out, dt):
    u = out.get("usage") or {}
    toks = int(u.get("completion_tokens") or 0)
    return toks, (toks / dt if dt > 0 else 0.0)


def code_task(a, adapter, effort, task):
    name, prompt, tests = task
    out, dt = chat(a.url, a.model, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                   adapter, effort)
    msg = (out.get("choices") or [{}])[0].get("message") or {}
    text = msg.get("content") or ""
    blocks = re.findall(r"```(?:python)?\n(.*?)```", text, re.S)
    passed = bool(blocks) and run_tests(blocks[-1], tests)
    toks, tps = usage_row(out, dt)
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    return {"task": name, "kind": "code", "passed": passed, "tool_calls": 0, "tool_errors": 0,
            "loop": looped(text) or looped(reasoning), "tokens": toks, "tok_s": round(tps, 2), "secs": round(dt, 1)}


def tool_task(a, adapter, effort):
    files = dict(TOOL_FILES)
    msgs = [{"role": "system", "content": "You are a coding agent. Use the tools to do the task."},
            {"role": "user", "content": TOOL_TASK}]
    calls = errors = toks = 0
    secs, seen, loop, done = 0.0, {}, False, False
    for _ in range(12):
        out, dt = chat(a.url, a.model, msgs, adapter, effort, tools=TOOLS)
        secs += dt
        toks += usage_row(out, dt)[0]
        msg = (out.get("choices") or [{}])[0].get("message") or {}
        tcs = msg.get("tool_calls") or []
        msgs.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": tcs or None})
        if not tcs:
            break
        for tc in tcs:
            calls += 1
            fn = (tc.get("function") or {})
            name = fn.get("name")
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except ValueError:
                args, name = {}, None
            key = json.dumps([name, args], sort_keys=True)
            seen[key] = seen.get(key, 0) + 1
            loop = loop or seen[key] >= 3
            if name == "list_files":
                res = "\n".join(sorted(files))
            elif name == "read_file" and args.get("path") in files:
                res = files[args["path"]]
            elif name == "write_file" and isinstance(args.get("path"), str) and isinstance(args.get("content"), str):
                files[args["path"]] = args["content"]
                res = "ok"
            elif name == "finish":
                done, res = True, "ok"
            else:
                errors += 1
                res = f"error: bad call {name} {args}"
            msgs.append({"role": "tool", "tool_call_id": tc.get("id") or "", "content": res})
        if done:
            break
    got = "\n".join(x.strip() for x in files.get("merged.txt", "").strip().splitlines())
    return {"task": "merge_files", "kind": "tool", "passed": done and got == TOOL_WANT, "tool_calls": calls,
            "tool_errors": errors, "loop": loop, "tokens": toks, "tok_s": round(toks / secs, 2) if secs else 0,
            "secs": round(secs, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--configs", required=True, help="comma list of adapter names; 'plain' = no adapter")
    ap.add_argument("--efforts", default="low,medium")
    ap.add_argument("--tasks", default="all", help="comma list of task names, or all")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    want = None if a.tasks == "all" else set(a.tasks.split(","))
    for effort in a.efforts.split(","):
        for cfg in a.configs.split(","):
            adapter = None if cfg == "plain" else cfg
            rows = []
            for t in CODE_TASKS:
                if want is None or t[0] in want:
                    rows.append(code_task(a, adapter, effort, t))
                    print(json.dumps({"effort": effort, "config": cfg, **rows[-1]}), flush=True)
            if want is None or "merge_files" in want:
                rows.append(tool_task(a, adapter, effort))
                print(json.dumps({"effort": effort, "config": cfg, **rows[-1]}), flush=True)
            with open(a.out, "a") as f:
                for r in rows:
                    f.write(json.dumps({"effort": effort, "config": cfg, "model": a.model, "time": time.time(), **r}) + "\n")
            n = len(rows)
            print(f"== {effort} {cfg}: passed {sum(r['passed'] for r in rows)}/{n}, tool errors "
                  f"{sum(r['tool_errors'] for r in rows)}, loops {sum(r['loop'] for r in rows)}, tokens "
                  f"{sum(r['tokens'] for r in rows)}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
