#!/usr/bin/env python3
"""Who is right where our first token differs from mlx-lm's on a prompt of about 3,075 tokens?
  q35_logits_job.py AIL_LLM_BINARY MODEL_DIR PYTHON_WITH_MLX_LM [CPU_ASKS]
The logits after the prompt from: ail-llm on the GPU (half precision, as shipped, and single), mlx-lm (as it ships, and
in single precision), and ail-llm's CPU path (the first CPU_ASKS asks, default 2). Logit files go to a temporary
directory under TMPDIR, about 5 MB each, and are overwritten in place; its path is printed."""
import json, math, os, re, subprocess, sys, tempfile

exe, model, py = sys.argv[1:4]
cpu_asks = int(sys.argv[4]) if len(sys.argv) > 4 else 2
here = os.path.dirname(os.path.abspath(__file__))
text = open(os.path.join(here, "prompt.txt")).read()
fixed = "You turn a singer's request into mix settings. Answer in one short line.\n" + "\n\n".join(f"Example {i}.\n{text}" for i in range(1, 19))
asks = ["Make the vocal a little warmer.", "More room on the snare, please.", "The bass is too loud in the second verse.", "Bring the ad-libs down in the hook.", "Give the lead vocal more air."]
tmp = tempfile.mkdtemp(prefix="q35-logits-"); print("logit files in", tmp)
MLX = r"""
import sys, json, mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache
m, t = load(sys.argv[1])
if sys.argv[2] == "f32": m.set_dtype(mx.float32)
for p, out in json.load(sys.stdin):
    ids = t.encode(p); c = make_prompt_cache(m); i = 0
    while i < len(ids) - 1:
        k = min(2048, len(ids) - 1 - i); m(mx.array(ids[i:i + k])[None], cache=c); mx.eval([x.state for x in c]); i += k
    l = m(mx.array(ids[-1:])[None], cache=c)[0, -1].astype(mx.float32)
    json.dump({"ids": ids, "l": l.tolist()}, open(out, "w")); del c; mx.clear_cache()
"""
def wrap(user): return f"<|im_start|>system\n{fixed}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
prompts = [wrap(a) for a in asks]

def ours(p, args, env):
    f = os.path.join(tmp, "ours.txt")
    r = subprocess.run([exe, model, p, "-n", "1", "--quiet", "--logits", f, *args], capture_output=True, text=True, env=dict(os.environ, **env))
    if r.returncode: print("FAILED", args, r.stderr[-500:]); return None
    m = re.search(r"^prompt ids ([\d ]+)$", r.stderr, re.M)
    return ([int(x) for x in m[1].split()] if m else None, [float(x) for x in open(f)])

rows = [{} for _ in asks]
for kind in ("half", "f32"):
    todo = [(p, os.path.join(tmp, f"mlx-{kind}-{i}.json")) for i, p in enumerate(prompts)]
    r = subprocess.run([py, "-c", MLX, model, kind], input=json.dumps(todo), capture_output=True, text=True)
    if r.returncode: print("mlx-lm", kind, "failed:", r.stderr[-800:]); continue
    for i, (_, f) in enumerate(todo):
        d = json.load(open(f)); rows[i][f"mlx-lm {kind}"] = d["l"]; rows[i].setdefault("ids", d["ids"])
GPU = ["--gpu-token", "q35", "--gpu-ctx", "4096"]
for i, p in enumerate(prompts):
    print(f"== ask {i + 1}: {len(rows[i].get('ids', []))} tokens", flush=True)
    for name, args, env in (("ours half", GPU, {}), ("ours f32", GPU, {"AIL_LLM_Q35_HALF": "0"}), ("ours CPU", [], {})):
        if name == "ours CPU" and i >= cpu_asks: continue
        g = ours(p, args, env)
        if not g: continue
        rows[i][name] = g[1]
        if g[0] and rows[i].get("ids") and g[0] != rows[i]["ids"]: print(f"  {name}: OTHER PROMPT TOKENS THAN mlx-lm's ({len(g[0])})")
    best = next((k for k in ("ours CPU", "mlx-lm f32", "ours f32") if k in rows[i]), None)
    for k, l in rows[i].items():
        if k == "ids": continue
        top = sorted(range(len(l)), key=lambda t: -l[t])[:3]; w = rows[i][best]; n = min(len(l), len(w))
        want = sorted(range(len(w)), key=lambda t: -w[t])[:50]
        far = max(abs(l[t] - w[t]) for t in want)
        rms = math.sqrt(sum((l[t] - w[t]) ** 2 for t in range(n)) / n)
        print(f"  {k:12} top {' '.join(f'{t}:{l[t]:.4f}' for t in top)}  gap {l[top[0]] - l[top[1]]:.4f}  against {best}: rms {rms:.4f}, largest over its top 50 {far:.4f}", flush=True)
