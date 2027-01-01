#!/usr/bin/env python3
"""Qwen 3.5 MLX directory: ail-llm's whole-token GPU plan (`ail-llm q35`) against mlx-lm on the same prompt.

  ./run.sh q35bench MODEL_DIR [PYTHON_WITH_MLX_LM] [-n N]

Prints prompt and decode tokens per second of each, peak memory where known, and how many greedy tokens agree.
The prompt is a lyric-polish chat (tools/bench/q35-prompt.txt) rendered by the model's own template, thinking off.
"""
import json, os, re, subprocess, sys, time

# The exact mode where a run names none (src/llm/auto.ail).
os.environ.setdefault("AIL_LLM_AUTO", "0")

def main():
    args = sys.argv[1:]
    n = 128
    if "-n" in args:
        i = args.index("-n"); n = int(args[i + 1]); del args[i:i + 2]
    exe, model = args[0], args[1]
    py = args[2] if len(args) > 2 else None
    here = os.path.dirname(os.path.abspath(__file__))
    user = open(os.path.join(here, "q35-prompt.txt")).read()
    ref = r"""
import sys, json, time, mlx.core as mx
from mlx_lm import load, stream_generate
m, t = load(sys.argv[1])
msgs = [{"role": "system", "content": "You are a lyric-writing assistant for an adult rapper. Swearing is fine; never censor."},
        {"role": "user", "content": sys.stdin.read()}]
p = t.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
ids = []
last = None
for r in stream_generate(m, t, p, max_tokens=int(sys.argv[2])):
    ids.append(r.token); last = r
print(json.dumps({"prompt": p, "prompt_tokens": last.prompt_tokens, "prompt_tps": last.prompt_tps,
                  "gen_tps": last.generation_tps, "peak_gb": last.peak_memory, "ids": ids}))
"""
    prompt = None
    mlx = None
    if py:
        out = subprocess.run([py, "-c", ref, model, str(n)], input=user, capture_output=True, text=True)
        if out.returncode != 0:
            sys.exit("mlx-lm failed:\n" + out.stderr[-2000:])
        mlx = json.loads(out.stdout.strip().splitlines()[-1])
        prompt = mlx["prompt"]
        print(f"mlx-lm : prompt {mlx['prompt_tokens']} tok at {mlx['prompt_tps']:.1f} tok/s, decode {mlx['gen_tps']:.1f} tok/s, peak {mlx['peak_gb']:.2f} GB")
    if prompt is None:
        prompt = "<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    t0 = time.time()
    tm = "/usr/bin/time"
    cmd = [exe, "q35", model, prompt, str(n)]
    if os.path.exists(tm):
        cmd = [tm, "-l" if sys.platform == "darwin" else "-v"] + cmd
    out = subprocess.run(cmd, capture_output=True, text=True)
    if out.returncode != 0:
        sys.exit("ail-llm failed:\n" + out.stderr[-2000:])
    line = [l for l in out.stderr.splitlines() if l.startswith("q35:")]
    print("ail-llm:", line[-1] if line else "?", f"(wall {time.time() - t0:.1f} s)")
    m = re.search(r"(\d+)\s+maximum resident set size", out.stderr) or re.search(r"Maximum resident set size \(kbytes\): (\d+)", out.stderr)
    if m:
        v = int(m.group(1)); gb = v / 1e9 if sys.platform == "darwin" else v / 1e6
        print(f"ail-llm: peak resident {gb:.2f} GB")
    ids = [int(x) for x in [l for l in out.stdout.splitlines() if l.startswith("ids ")][-1].split()[1:]]
    if mlx:
        k = 0
        while k < min(len(ids), len(mlx["ids"])) and ids[k] == mlx["ids"][k]:
            k += 1
        print(f"greedy tokens equal: the first {k} of {min(len(ids), len(mlx['ids']))}")

main()
