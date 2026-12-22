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
OPTS = {"main": {}}

def mem(err):
    a = re.search(r"(\d+)\s+maximum resident", err); b = re.search(r"(\d+)\s+peak memory footprint", err)
    return (int(a[1]) >> 20 if a else 0, int(b[1]) >> 20 if b else 0)

def mlx(user, n):
    r = subprocess.run(["/usr/bin/time", "-l", py, "-c", REF, model, str(n)], input=user, capture_output=True, text=True)
    if r.returncode:
        sys.exit("mlx-lm failed: " + r.stderr[-1500:])
    d = json.loads(r.stdout.strip().splitlines()[-1])
    d["mb"], d["fp"] = mem(r.stderr); return d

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
    return {"n": int(m[1]), "ms": int(m[2]), "gen": float(m[3]), "passes": passes, "load": int(up[1]), "kern": int(kw[1]) if kw else 0, "wts": int(kw[2]) if kw else 0, "mb": mem(r.stderr)[0], "fp": mem(r.stderr)[1], "ids": ids}

def same(a, b):
    k = 0
    while k < min(len(a), len(b)) and a[k] == b[k]: k += 1
    return k

print("versions:", subprocess.run([py, "-c", "import importlib.metadata as m; print('mlx-lm', m.version('mlx-lm'), 'mlx', m.version('mlx'))"], capture_output=True, text=True).stdout.strip())
for name, user in prompts.items():
    ref = mlx(user, 256)
    print(f"== {name}: {ref['n']} tokens; 256 tokens written, greedy, equal to mlx-lm's:")
    for o in ("main",):
        r = ours(ref["prompt"], 256, OPTS[o])
        if r: print(f"  {o:14} first {same(r['ids'], ref['ids'])} of {min(len(r['ids']), len(ref['ids']))}, writing {r['gen']:.1f} tok/s (mlx-lm {ref['gen']:.1f})", flush=True)
    runs = {"mlx-lm": [], "ail-llm": []}
    for k in range(rounds):
        for o in ("mlx-lm", "ail-llm") if k % 2 == 0 else ("ail-llm", "mlx-lm"):
            r = mlx(user, 128) if o == "mlx-lm" else ours(ref["prompt"], 128, {})
            if r:
                runs[o].append(r)
                print(f"  round {k + 1} {o:8} prompt {r['ms']:.0f} ms, load {r['load']:.0f} ms, writing {r['gen']:.1f} tok/s over 128, peak resident {r['mb']} MB, footprint {r['fp']} MB", flush=True)
    for o, xs in runs.items():
        if xs: print(f"  MEDIAN {o:8} prompt {st.median(x['ms'] for x in xs):.0f} ms, load {st.median(x['load'] for x in xs):.0f} ms, load + prompt {st.median(x['ms'] + x['load'] for x in xs):.0f} ms, writing {st.median(x['gen'] for x in xs):.1f} tok/s, peak {max(x['mb'] for x in xs)} MB, footprint {max(x['fp'] for x in xs)} MB")
    if runs["ail-llm"]: print("  passes, median:", " ".join(f"{st.median(p):.0f}" for p in zip(*[x["passes"] for x in runs["ail-llm"]])))
