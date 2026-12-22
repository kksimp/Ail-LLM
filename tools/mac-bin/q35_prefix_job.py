#!/usr/bin/env python3
"""The lyric assistant started anew for every reply, with and without a saved prefix, and passes of 256 tokens.
  q35_prefix_job.py AIL_LLM_BINARY MODEL_DIR PYTHON_WITH_MLX_LM [ROUNDS]
Writes one file, prefix.q35 (about 0.3 GB), beside this script, for ~/mac-share/clean afterwards. The model is only read."""
import json, os, re, statistics as st, subprocess, sys, time

exe, model, py = sys.argv[1:4]
rounds = int(sys.argv[4]) if len(sys.argv) > 4 else 3
here = os.path.dirname(os.path.abspath(__file__))
text = open(os.path.join(here, "prompt.txt")).read()
pf = os.path.join(here, "prefix.q35")
fixed = "You turn a singer's request into mix settings. Answer in one short line.\n" + "\n\n".join(f"Example {i}.\n{text}" for i in range(1, 19))
asks = ["Make the vocal a little warmer.", "More room on the snare, please.", "The bass is too loud in the second verse.", "Bring the ad-libs down in the hook.", "Give the lead vocal more air."]
REF = r"""
import sys, json, time
t0 = time.time()
from mlx_lm import load, stream_generate
m, t = load(sys.argv[1]); up = 1000 * (time.time() - t0)
ids = []
for r in stream_generate(m, t, sys.stdin.read(), max_tokens=int(sys.argv[2])):
    ids.append(r.token); last = r
print(json.dumps({"n": last.prompt_tokens, "ms": 1000 * last.prompt_tokens / last.prompt_tps, "gen": last.generation_tps, "load": up, "ids": ids}))
"""

def wrap(user, system):
    return f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

def mlx(prompt, n):
    t = time.time()
    r = subprocess.run([py, "-c", REF, model, str(n)], input=prompt, capture_output=True, text=True)
    if r.returncode: sys.exit("mlx-lm failed: " + r.stderr[-1500:])
    return {**json.loads(r.stdout.strip().splitlines()[-1]), "wall": 1000 * (time.time() - t)}

def ours(prompt, n, env={}, file=None):
    a = ["/usr/bin/time", "-l", exe, model, prompt, "-n", str(n), "--gpu-token", "q35", "--gpu-ctx", "6144", "--quiet"]
    t = time.time()
    r = subprocess.run(a + (["--prefix-file", file] if file else []), capture_output=True, text=True, env=dict(os.environ, **env))
    wall = 1000 * (time.time() - t)
    if r.returncode: sys.exit("ail-llm failed: " + r.stderr[-900:])
    m = re.search(r"load (\d+) ms \| prompt (\d+) tok in (\d+) ms.*?generated \d+ tok in \d+ ms \(([\d.]+)", r.stderr)
    note = re.search(r"prefix file: .*", r.stderr)
    mb = re.search(r"(\d+)\s+maximum resident", r.stderr)
    ids = [int(x) for x in [l for l in r.stderr.splitlines() if l.startswith("ids ")][-1].split()[1:]]
    return {"load": int(m[1]), "n": int(m[2]), "ms": int(m[3]), "gen": float(m[4]), "wall": wall, "note": note[0] if note else "", "mb": int(mb[1]) >> 20 if mb else 0, "ids": ids}

def same(a, b):
    k = 0
    while k < min(len(a), len(b)) and a[k] == b[k]: k += 1
    return k

def line(name, r, ref=None):
    s = f"  {name:22} load {r['load']:5.0f}  prompt {r['ms']:6.0f} ms  whole run {r['wall']:6.0f} ms"
    if "mb" in r: s += f"  peak {r['mb']} MB"
    if ref is not None: s += f"  same as mlx-lm: first {same(r['ids'], ref['ids'])} of {min(len(r['ids']), len(ref['ids']))}"
    print(s + ("  " + r["note"] if r.get("note") else ""), flush=True)

print("== a mix edit: five asks after the same long start, 48 tokens written; the file is made by the first, cut by the second")
if os.path.exists(pf): sys.exit("prefix.q35 is there already: hand it to ~/mac-share/clean first")
for i, q in enumerate(asks):
    p = wrap(q, fixed)
    ref = mlx(p, 48)
    print(f"ask {i + 1}, {ref['n']} tokens"); line("mlx-lm", ref)
    full = ours(p, 48); line("ours, no file", full, ref)
    f = ours(p, 48, file=pf); line("ours, --prefix-file", f, ref)
    print(f"    file and no file: first {same(f['ids'], full['ids'])} of {len(full['ids'])} the same; file {os.path.getsize(pf) >> 20} MB", flush=True)
print("== passes of 256 tokens; 256 tokens written")
SETS = {"passes of 64": {}, "passes of 256": {"AIL_LLM_Q35_PASS": "256"}}
for name, p in (("1043 tokens", wrap("\n\n".join(f"Take {i}.\n{text}" for i in range(1, 7)), "You are a lyric-writing assistant.")), ("long start", wrap(asks[0], fixed))):
    ref = mlx(p, 256); print(f"{name}: {ref['n']} tokens"); line("mlx-lm", ref)
    got = {k: [ours(p, 256, e) for _ in range(rounds)] for k, e in SETS.items()}
    for k, rs in got.items():
        r = dict(rs[0], ms=st.median(x["ms"] for x in rs), load=st.median(x["load"] for x in rs), wall=st.median(x["wall"] for x in rs)); line(k, r, ref)
    print(f"    64 and 256: first {same(got['passes of 64'][0]['ids'], got['passes of 256'][0]['ids'])} of 256 the same", flush=True)
