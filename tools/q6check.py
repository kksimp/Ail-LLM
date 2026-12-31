#!/usr/bin/env python3
# The fast Q6_K mode (--q6 fast: one token's Q6_K products on AIL's rows_q6_k_fast) against
# --act 8 on a GGUF file, the acceptance test of AIL's ADR 1463.
#
#   ./run.sh q6check MODEL.gguf [-n N]
#
# 1. The mode is on: the run prints the line of llm.set_q6_fast with its count of Q6_K matrices.
# 2. Quality: the check prompts (tools/check-prompts.txt) and the modecheck prompts (--chat),
#    each decoded greedily with --act 8 and with --act 8 --q6 fast: whether the tokens are
#    identical, the first differing position, the largest logit difference after the prompt
#    and whether top-1 agrees; then a summary line and both modes' median prompt and decode
#    speeds. Differences here are the mode's own numbers, reported and not a failure.
# 3. Drafts never change output: in the fast mode, the default (lookup on) against
#    --no-lookup, and a half-wrong --draft, give the same tokens.
# Exits 1 when 1 or 3 fails.
import os, statistics, subprocess, sys, tempfile

# The exact mode where a run names none (src/llm/auto.ail).
os.environ.setdefault("AIL_LLM_AUTO", "0")

HERE = os.path.dirname(os.path.abspath(__file__))
EXE = os.path.join(HERE, "..", "build", "ail-llm")
FAST = ["--act", "8", "--q6", "fast"]
BASE = ["--act", "8"]


def run(args, logits=None):
    """Runs ail-llm; returns (stderr lines, logits or None)."""
    extra = ["--logits", logits] if logits else []
    p = subprocess.run([EXE] + args + extra, capture_output=True, text=True)
    if p.returncode != 0:
        sys.exit("q6check: ail-llm failed:\n" + p.stderr)
    lg = [float(x) for x in open(logits).read().split()] if logits else None
    return p.stderr.splitlines(), lg


def ids_of(lines):
    return [l for l in lines if l.startswith("ids ")][-1].split()[1:]


def speeds(lines):
    """Prompt and decode tok/s of the summary line."""
    stat = [l for l in lines if "tok/s" in l and l.startswith("load ")][-1]
    parts = stat.split("ms (")
    return float(parts[1].split(" tok/s")[0]), float(parts[2].split(" tok/s")[0])


def first_diff(a, b):
    k = 0
    while k < min(len(a), len(b)) and a[k] == b[k]:
        k += 1
    return k


def quality(model, n, prompts, chat, work):
    flags = ["--chat"] if chat else []
    same = tot = agree = 0
    sp = {"act8": [], "fast": []}
    for i, prompt in enumerate(prompts):
        args = [model, prompt, "-n", str(n), "--quiet"] + flags
        la, ga = run(args + BASE, os.path.join(work, "a"))
        lb, gb = run(args + FAST, os.path.join(work, "b"))
        a, b = ids_of(la), ids_of(lb)
        sp["act8"].append(speeds(la))
        sp["fast"].append(speeds(lb))
        k = first_diff(a, b)
        diff = max(abs(x - y) for x, y in zip(ga, gb))
        top1 = ga.index(max(ga)) == gb.index(max(gb))
        same += a == b
        tot += len(a)
        agree += k
        where = "identical" if a == b else "first difference at token %d" % k
        print("prompt %2d: %3d tokens, %s | logits after the prompt: max diff %.2e, top-1 %s"
              % (i + 1, len(a), where, diff, "same" if top1 else "DIFFERENT"))
    print("%d of %d outputs identical; %d of %d tokens before the first difference"
          % (same, len(prompts), agree, tot))
    for mode in ("act8", "fast"):
        pre = statistics.median(s[0] for s in sp[mode])
        dec = statistics.median(s[1] for s in sp[mode])
        print("  %-5s median prompt %.2f tok/s, decode %.2f tok/s" % (mode, pre, dec))


def main():
    args = sys.argv[1:]
    if not args or args[0].startswith("-"):
        sys.exit("usage: ./run.sh q6check MODEL.gguf [-n N]")
    model = args[0]
    n = int(args[args.index("-n") + 1]) if "-n" in args else 64
    work = tempfile.mkdtemp()
    ok = True
    checks = [l for l in open(os.path.join(HERE, "check-prompts.txt")).read().splitlines() if l.strip()]
    # 1. The mode is on.
    lines, _ = run([model, checks[0], "-n", "4", "--quiet"] + FAST)
    on = [l for l in lines if l.startswith("--q6 fast:")]
    print("mode: " + (on[0] if on else "no --q6 fast line"))
    if not on or "ignored" in on[0]:
        print("q6check: the mode is not on (a GGUF file with Q6_K matrices is needed)")
        sys.exit(1)
    # 2. Quality.
    print("--act 8 --q6 fast against --act 8, the check prompts:")
    quality(model, n, checks, False, work)
    g = {"__file__": os.path.join(HERE, "modecheck.py")}
    exec(open(os.path.join(HERE, "modecheck.py")).read().replace("\nmain()\n", "\n"), g)
    print("--act 8 --q6 fast against --act 8, the modecheck prompts (--chat):")
    quality(model, n, g["PROMPTS"], True, work)
    # 3. Drafts never change output in the mode.
    for prompt in checks:
        args = [model, prompt, "-n", str(n), "--quiet"] + FAST
        plain = ids_of(run(args + ["--no-lookup"])[0])
        look = ids_of(run(args)[0])
        half = plain[: len(plain) // 2] + ["0"] * (len(plain) - len(plain) // 2)
        drafted = ids_of(run(args + ["--no-lookup", "--draft", " ".join(half)])[0]) if plain else plain
        if look != plain or drafted != plain:
            ok = False
            print("drafts: DIFFERENT for %r (lookup %s, half-wrong draft %s)"
                  % (prompt, look == plain, drafted == plain))
    print("drafts in the mode: " + ("same tokens" if ok else "FAILED"))
    sys.exit(0 if ok else 1)


main()
