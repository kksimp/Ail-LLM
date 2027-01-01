#!/usr/bin/env python3
# ail-llm's own whole-token GPU plans (--gpu-token hyb: recurrent and hybrid models; gem: Gemma 4) against the CPU's greedy tokens.
#
#   python3 tools/hybcheck.py build/ail-llm MODEL.gguf [MODEL.gguf...] [-n 16] [--long] [--form gem]
#
# For each model: a short prompt, one of more than a pass (about 300 tokens), and in `serve` four requests one after another:
# a prompt, the same with more after it (goes on from what the device holds), one that leaves it in the middle (goes back to a
# mark of the states or starts anew), and the first again. --long adds a prompt past the device cache's first 4,096 positions.
# Needs a GPU with SIMD groups of 32 lanes; on a box without one, Mesa's lavapipe with AIL_GPU_VK_SPLIT=1 and, for speed,
# AIL_LLM_HYB_TILES=0 (AIL_LLM_GEM_TILES=0). Where a token's two best logits are nearly tied the GPU may pick the other one: look before calling it wrong.
import json, os, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("AIL_LLM_AUTO", "0")
args = sys.argv[1:]
n = 16
if "-n" in args:
    i = args.index("-n"); n = int(args[i + 1]); del args[i:i + 2]
plan = "hyb"
if "--form" in args:
    i = args.index("--form"); plan = args[i + 1]; del args[i:i + 2]
long = "--long" in args
args = [x for x in args if x != "--long"]
exe, models = args[0], args[1:]
TEXT = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "trace-prompt.txt")).read()
SHORT = "Once upon a time there was a small boat that"


def once(model, text, form):
    p = subprocess.run([exe, model, text, "-n", str(n), "--no-lookup", "--gpu-token", form], capture_output=True, text=True, errors="replace")
    ids = re.search(r"^ids ([0-9 ]+)", p.stderr, re.M)
    if form != "off" and f"f32 token ({plan})" not in p.stderr:
        return "did not run on the GPU: " + " ".join(l for l in p.stderr.splitlines() if "gpu-token" in l)[:300]
    return ids.group(1).split() if ids else "no ids: " + p.stderr[-300:]


def serve(model, prompts, form):
    reqs = "".join(json.dumps({"id": i, "prompt": t, "max_tokens": n}) + "\n" for i, t in enumerate(prompts))
    p = subprocess.run([exe, "serve", model, "--gpu-token", form], input=reqs, capture_output=True, text=True, errors="replace")
    if form != "off" and f"--gpu-token {plan} on " not in p.stderr:
        return "did not run on the GPU: " + p.stderr[:300]
    out = [json.loads(l) for l in p.stdout.splitlines() if l.startswith("{")]
    return [(r.get("ids"), r.get("reused_tokens")) for r in out if "ids" in r] or p.stderr[-300:]


bad = 0
for model in models:
    a = TEXT[:500]
    talks = [a, a + TEXT[500:700], a[:330] + TEXT[900:1000], a]
    with ThreadPoolExecutor(2) as ex:
        jobs = [("short prompt", [ex.submit(once, model, SHORT, f) for f in ("off", plan)]),
                ("prompt past a pass", [ex.submit(once, model, TEXT[:1500], f) for f in ("off", plan)]),
                ("serve", [ex.submit(serve, model, talks, f) for f in ("off", plan)])]
        if long:
            jobs.append(("prompt past the first cache", [ex.submit(once, model, TEXT + TEXT, f) for f in ("off", plan)]))
        for name, (c, g) in jobs:
            c, g = c.result(), g.result()
            if name == "serve" and isinstance(c, list) and isinstance(g, list):
                same = [x[0] for x in c] == [x[0] for x in g] and len(c) == len(talks)
                note = "reused on the GPU: " + " ".join(str(x[1]) for x in g)
            else:
                same, note = c == g and isinstance(c, list), ""
            bad += not same
            print(f"{os.path.basename(model)}: {name}: {'same' if same else f'DIFFERENT{chr(10)}  CPU {c}{chr(10)}  GPU {g}'} {note}", flush=True)
sys.exit(1 if bad else 0)
