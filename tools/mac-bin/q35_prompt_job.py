#!/usr/bin/env python3
"""Reading a prompt on the lyric assistant's GPU plan: each option against mlx-lm, alternating.
  q35_prompt_job.py AIL_LLM_BINARY MODEL_DIR PYTHON_WITH_MLX_LM [ROUNDS]
Writes nothing to disk; everything is printed. The model is only read."""
import json, os, re, statistics as st, subprocess, sys

exe, model, py = sys.argv[1:4]
rounds = int(sys.argv[4]) if len(sys.argv) > 4 else 3
here = os.path.dirname(os.path.abspath(__file__))
text = open(os.path.join(here, "prompt.txt")).read()
prompts = {"short": text, "long": "\n\n".join(f"Take {i}.\n{text}" for i in range(1, 7))}
REF = r"""
import sys, json, time, mlx.core as mx
from mlx_lm import load, stream_generate
t0 = time.time(); m, t = load(sys.argv[1]); up = 1000 * (time.time() - t0)
msgs = [{"role": "system", "content": "You are a lyric-writing assistant for an adult rapper. Swearing is fine; never censor."},
        {"role": "user", "content": sys.stdin.read()}]
p = t.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
ids = []
for r in stream_generate(m, t, p, max_tokens=int(sys.argv[2])):
    ids.append(r.token); last = r
print(json.dumps({"prompt": p, "n": last.prompt_tokens, "ms": 1000 * last.prompt_tokens / last.prompt_tps, "gen": last.generation_tps, "load": up, "ids": ids}))
"""
PR = {"AIL_LLM_Q35_SPLIT": "1", "AIL_LLM_Q35_COPY": "1"}
OPTS = {
    "PR 574": PR,
    "split 4": {**PR, "AIL_LLM_Q35_SPLIT": "4"},
    "split 16": {**PR, "AIL_LLM_Q35_SPLIT": "16"},
    "split 64": {**PR, "AIL_LLM_Q35_SPLIT": "64"},
    "copy 4": {**PR, "AIL_LLM_Q35_COPY": "4"},
    "read 4": {"AIL_LLM_Q35_SPLIT": "1", "AIL_LLM_Q35_READ": "1"},
    "read 8": {"AIL_LLM_Q35_SPLIT": "1", "AIL_LLM_Q35_READ": "1", "AIL_LLM_Q35_COPY": "8"},
    "new default": {},
    "read+split": {"AIL_LLM_Q35_READ": "1"},
    "pass 256": {"AIL_LLM_Q35_PASS": "256"},
}

def mlx(user, n):
    r = subprocess.run([py, "-c", REF, model, str(n)], input=user, capture_output=True, text=True)
    if r.returncode:
        sys.exit("mlx-lm failed: " + r.stderr[-1500:])
    return json.loads(r.stdout.strip().splitlines()[-1])

def ours(prompt, n, env):
    e = dict(os.environ, **env)
    e["AIL_LLM_Q35_TIME"] = "1"
    r = subprocess.run(["/usr/bin/time", "-l", exe, "q35", model, prompt, str(n)], capture_output=True, text=True, env=e)
    if r.returncode:
        print("  FAILED:", r.stderr[-600:]); return None
    m = re.search(r"prompt (\d+) tok in (\d+) ms.*?\(([\d.]+) tok/s", r.stderr)
    passes = [int(x) // 1000 for x in re.findall(r"tok at \d+, \d+ jobs: build \d+ us, run_all (\d+) us", r.stderr)]
    up = re.search(r"layers uploaded in (\d+) ms", r.stderr)
    kw = re.search(r"kernels (\d+) ms, weights (\d+) ms", r.stderr)
    mb = re.search(r"(\d+)\s+maximum resident", r.stderr)
    ids = [int(x) for x in [l for l in r.stdout.splitlines() if l.startswith("ids ")][-1].split()[1:]]
    return {"n": int(m[1]), "ms": int(m[2]), "gen": float(m[3]), "passes": passes, "load": int(up[1]), "kern": int(kw[1]), "wts": int(kw[2]), "mb": int(mb[1]) >> 20 if mb else 0, "ids": ids}

def same(a, b):
    k = 0
    while k < min(len(a), len(b)) and a[k] == b[k]: k += 1
    return k

for name, user in prompts.items():
    ref = mlx(user, 256)
    print(f"== {name}: {ref['n']} tokens; 256 tokens written, greedy, equal to mlx-lm's:")
    for o in ("PR 574", "new default", "read+split"):
        r = ours(ref["prompt"], 256, OPTS[o])
        if r: print(f"  {o:14} first {same(r['ids'], ref['ids'])} of {min(len(r['ids']), len(ref['ids']))}, writing {r['gen']:.1f} tok/s (mlx-lm {ref['gen']:.1f})", flush=True)
    t = {o: [] for o in ["mlx-lm", *OPTS]}
    last = {}
    more = {}
    load = {o: [] for o in t}
    for k in range(rounds):
        r = mlx(user, 16)
        t["mlx-lm"].append(r["ms"]); load["mlx-lm"].append(r["load"])
        order = list(OPTS)
        for o in order[k % len(order):] + order[: k % len(order)]:
            r = ours(ref["prompt"], 16, OPTS[o])
            if r:
                t[o].append(r["ms"]); load[o].append(r["load"]); last.setdefault(o, []).append(r["passes"]); more.setdefault(o, []).append((r["kern"], r["wts"], r["mb"]))
    for o, xs in t.items():
        if not xs: continue
        line = f"  {o:14} prompt {st.median(xs):6.0f} ms  ({' '.join(f'{x:.0f}' for x in xs)})  load {st.median(load[o]):.0f} ms, load + prompt {st.median(a + b for a, b in zip(xs, load[o])):.0f}"
        if o in more: line += "  kernels %.0f, weights %.0f ms, peak %.0f MB" % tuple(st.median(x) for x in zip(*more[o]))
        if o in last: line += "  passes, median: " + " ".join(f"{st.median(p):.0f}" for p in zip(*last[o]))
        print(line, flush=True)
print("== the first pass in command buffers, short prompt")
p = mlx(prompts["short"], 1)["prompt"]
for n in ("2", "16"):
    e = dict(os.environ, AIL_LLM_Q35_SPLIT=n, AIL_LLM_Q35_COPY="1", AIL_GPU_CHUNK_TIMING="1")
    r = subprocess.run([exe, "q35", model, p, "1"], capture_output=True, text=True, env=e)
    print("  split", n)
    for l in [l for l in r.stderr.splitlines() if l.startswith("chunk")]: print("   ", l)
