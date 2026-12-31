#!/usr/bin/env python3
# How far an opt-in mode moves the output from the default: greedy tokens and the logits
# after the prompt, over a few prompts (code and English, one long).
#
#   tools/modecheck.py MODEL_DIR [N_TOKENS] -- FLAGS...     e.g.  -- --act 8
#
# For each prompt: tokens generated, how many of the first tokens agree, the largest logit
# difference after the prompt, the top-1 margin of the default, whether top-1 agrees, and
# the KL divergence of the mode's next-token distribution from the default's. Then the
# speeds both runs printed. Uses build/ail-llm (./run.sh build).
import math, os, subprocess, sys, tempfile

# The exact mode where a run names none (src/llm/auto.ail).
os.environ.setdefault("AIL_LLM_AUTO", "0")

HERE = os.path.dirname(os.path.abspath(__file__))
EXE = os.path.join(HERE, "..", "build", "ail-llm")
PROMPTS = [
    "Write a function that reverses a linked list in Python, with comments explaining each step.",
    "Explain the difference between a mutex and a semaphore in two short paragraphs.",
    "Write a SQL query that returns the top 5 customers by total order value in 2023.",
    "What causes the seasons on Earth? Answer for a ten year old.",
    "Write a Rust function that parses a comma-separated line into a Vec<f64>, returning an error for bad fields.",
    "Summarize the plot of Romeo and Juliet in three sentences.",
    "Fix the bug: def mean(xs): return sum(xs) / len(xs) - 1",
    "Write a bash one-liner that counts the lines of every .py file under the current directory.",
    "Give three tips for writing clear commit messages.",
    "Write a JavaScript debounce function and show how to use it.",
    "Translate to French: The library closes at nine, but the reading room stays open all night.",
]


def run(model, prompt, n, flags, logits):
    p = subprocess.run([EXE, model, prompt, "--chat", "-n", str(n), "--logits", logits] + flags,
                       capture_output=True, text=True)
    if p.returncode != 0:
        sys.exit("modecheck: ail-llm failed:\n" + p.stderr)
    err = p.stderr.splitlines()
    ids = [l for l in err if l.startswith("ids ")][-1].split()[1:]
    stat = [l for l in err if "tok/s" in l][-1]
    pre = float(stat.split("ms (")[1].split(" tok/s")[0])
    dec = float(stat.split("ms (")[2].split(" tok/s")[0])
    return ids, [float(x) for x in open(logits).read().split()], pre, dec


def softmax(x):
    m = max(x)
    e = [math.exp(v - m) for v in x]
    s = sum(e)
    return [v / s for v in e]


def main():
    if "--" not in sys.argv or len(sys.argv) < 4:
        sys.exit("usage: tools/modecheck.py MODEL_DIR [N_TOKENS] -- FLAGS...")
    cut = sys.argv.index("--")
    model = sys.argv[1]
    n = int(sys.argv[2]) if cut > 2 else 96
    flags = sys.argv[cut + 1:]
    long_src = open(os.path.join(HERE, "..", "src", "llm", "sample.ail")).read()[:2400]
    prompts = PROMPTS + ["Explain what this code does and suggest improvements:\n\n" + long_src]
    work = tempfile.mkdtemp()
    same = tot = agree = 0
    speeds = []
    for i, prompt in enumerate(prompts):
        a, la, pa, da = run(model, prompt, n, [], os.path.join(work, "a"))
        b, lb, pb, db = run(model, prompt, n, flags, os.path.join(work, "b"))
        k = 0
        while k < min(len(a), len(b)) and a[k] == b[k]:
            k += 1
        top = sorted(la, reverse=True)
        pa_, pb_ = softmax(la), softmax(lb)
        kl = sum(p * math.log((p + 1e-30) / (q + 1e-30)) for p, q in zip(pa_, pb_))
        diff = max(abs(x - y) for x, y in zip(la, lb))
        top1 = la.index(max(la)) == lb.index(max(lb))
        same += a == b
        tot += len(a)
        agree += k
        speeds.append((pa, pb, da, db))
        print("prompt %2d: %3d tokens, first %3d agree%s | logits max diff %.3f, margin %.2f, top-1 %s, KL %.5f"
              % (i + 1, len(a), k, " (identical)" if a == b else "", diff, top[0] - top[1],
                 "same" if top1 else "DIFFERENT", kl))
    print("%d of %d outputs identical; %d of %d tokens before the first difference" % (same, len(prompts), agree, tot))
    pa, pb, da, db = speeds[-1]
    print("long prompt: prefill %.2f -> %.2f tok/s, decode %.2f -> %.2f tok/s" % (pa, pb, da, db))
    print("decode, mean over prompts: %.2f -> %.2f tok/s"
          % (sum(s[2] for s in speeds) / len(speeds), sum(s[3] for s in speeds) / len(speeds)))


main()
