#!/usr/bin/env python3
"""Draft benchmark: plain decoding (--no-lookup) against the default (drafts on).

    python3 tools/draftbench/draftbench.py BIN MODEL_DIR [-n N] [--reps R]
        [--only SUBSTR] [--] [extra ail-llm flags, e.g. --act 8]

Every prompt in prompts/ runs both ways, one after the other (never two at
once), R times each, alternating; the best time of each side counts. A prompt
file named *.chat.txt goes through the chat template (--chat); *.raw.txt is a
raw code prefix to continue. The token ids of both sides must be identical, or
the run fails. Besides the timings (which depend on load), the table gives two
counts that do not: model passes, and their cost in single steps under the
measured cost of a pass of k tokens (COST below; --cost changes it), whose
ratio is the speed-up the policy would give on a quiet machine.
"""
import math
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# A pass of k tokens (the chosen one and k-1 drafted) in single steps, exact
# mode, 4 cloud cores (spec.ail). A block (k > 5) is priced by a line through
# the measured 33 tokens = 15 steps and 65 = 25.
COST = [0.0, 1.0, 1.7, 2.2, 2.6, 2.8]
COST8 = [0.0, 1.0, 1.4, 1.7, 2.0, 2.3, 2.6, 2.9, 3.3]


def cost_of(k, table):
    if k < len(table):
        return table[k]
    return 5.0 + 0.31 * k


def run(binary, model, prompt, chat, n, flags):
    cmd = [binary, model, prompt, "-n", str(n), "--quiet"] + (["--chat"] if chat else []) + flags
    # A shared box serialises model runs through `llmrun` (a flock) when it has one.
    if shutil.which("llmrun"):
        cmd = ["llmrun"] + cmd
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        sys.exit(f"failed ({p.returncode}): {' '.join(cmd[:2])} ...\n{p.stderr}")
    err = p.stderr
    m = re.search(r"generated (\d+) tok in (\d+) ms", err)
    ids = re.search(r"^ids ?(.*)$", err, re.M)
    d = re.search(r"drafts: (\d+) of (\d+)", err)
    sz = re.search(r"^pass sizes: ?(.*)$", err, re.M)
    sizes = {}
    if sz:
        for part in sz.group(1).split():
            k, v = part.split(":")
            sizes[int(k)] = int(v)
    return {
        "tok": int(m.group(1)),
        "ms": max(int(m.group(2)), 1),
        "ids": ids.group(1).split() if ids else None,
        "acc": int(d.group(1)) if d else 0,
        "drafted": int(d.group(2)) if d else 0,
        "sizes": sizes,
    }


def main():
    args = sys.argv[1:]
    extra = []
    if "--" in args:
        i = args.index("--")
        args, extra = args[:i], args[i + 1 :]
    pos, n, reps, only, cost_s = [], 120, 2, None, None
    i = 0
    while i < len(args):
        a = args[i]
        if a == "-n":
            n = int(args[i + 1]); i += 2
        elif a == "--reps":
            reps = int(args[i + 1]); i += 2
        elif a == "--only":
            only = args[i + 1]; i += 2
        elif a == "--cost":
            cost_s = args[i + 1]; i += 2
        elif a.startswith("--"):
            # Unknown flags go to ail-llm.
            extra.append(a)
            if i + 1 < len(args) and not args[i + 1].startswith("-"):
                extra.append(args[i + 1]); i += 1
            i += 1
        else:
            pos.append(a); i += 1
    if len(pos) != 2:
        sys.exit(__doc__)
    binary, model = pos
    act8 = "--act" in extra and extra[extra.index("--act") + 1] == "8"
    table = COST8 if act8 else COST
    if cost_s:
        table = [0.0] + [float(x) for x in cost_s.split(",")]
    pdir = os.path.join(HERE, "prompts")
    files = sorted(f for f in os.listdir(pdir) if f.endswith(".txt"))
    if only:
        files = [f for f in files if only in f]
    print(f"n={n} reps={reps} flags={' '.join(extra) or '-'} cost={','.join(str(c) for c in table[1:])}")
    hdr = f"{'prompt':<22}{'tok':>5}{'plain/s':>9}{'dflt/s':>9}{'ratio':>7}{'drafted':>8}{'chosen':>7}{'passes':>8}{'est':>7}"
    print(hdr)
    ratios, ests, bad = [], [], []
    tot = {"tok": 0, "drafted": 0, "acc": 0, "passes": 0}
    for f in files:
        text = open(os.path.join(pdir, f)).read()
        chat = f.endswith(".chat.txt")
        if chat:
            text = text.strip()
        best_a, best_b = None, None
        for _ in range(reps):
            a = run(binary, model, text, chat, n, ["--no-lookup"] + extra)
            b = run(binary, model, text, chat, n, extra)
            if a["ids"] != b["ids"]:
                bad.append(f)
            best_a = a if best_a is None or a["ms"] < best_a["ms"] else best_a
            best_b = b if best_b is None or b["ms"] < best_b["ms"] else best_b
        ta = best_a["tok"] * 1000.0 / best_a["ms"]
        tb = best_b["tok"] * 1000.0 / best_b["ms"]
        r = tb / ta
        ratios.append(r)
        sizes = best_b["sizes"]
        passes = sum(sizes.values())
        cost = sum(cost_of(k, table) * v for k, v in sizes.items())
        plain = sum(best_a["sizes"].values())
        est = plain / cost if cost > 0 else 1.0
        ests.append(est)
        tot["tok"] += best_b["tok"]; tot["drafted"] += best_b["drafted"]
        tot["acc"] += best_b["acc"]; tot["passes"] += passes
        name = f[:-4]
        flag = "  IDS DIFFER" if f in bad else ""
        print(f"{name:<22}{best_b['tok']:>5}{ta:>9.2f}{tb:>9.2f}{r:>7.2f}{best_b['drafted']:>8}{best_b['acc']:>7}{passes:>8}{est:>7.2f}{flag}")
    g = math.exp(sum(math.log(x) for x in ratios) / len(ratios))
    ge = math.exp(sum(math.log(x) for x in ests) / len(ests))
    print(f"{'geomean':<22}{tot['tok']:>5}{'':>9}{'':>9}{g:>7.2f}{tot['drafted']:>8}{tot['acc']:>7}{tot['passes']:>8}{ge:>7.2f}")
    print("est: plain passes / cost of the default's passes in steps (load-independent)")
    if bad:
        sys.exit(f"ids differ: {' '.join(bad)}")
    print("ids: identical on every prompt")


if __name__ == "__main__":
    main()
