#!/usr/bin/env python3
"""Draft benchmark: plain decoding (--no-lookup) against the default (drafts on).

    python3 tools/draftbench/draftbench.py BIN MODEL_DIR [-n N] [--reps R]
        [--only SUBSTR] [--base OLD_BIN] [--tree] [--save DIR] [--cost 1,1.7,...]
        [--] [extra ail-llm flags, e.g. --act 8]

--base adds the default of another build (before a policy change) as more
columns, from the same session. --save keeps the plain runs' stderr for
tools/draftbench/sim.py, which replays policies on them with no model.
--tree adds the same build with AIL_LLM_GPU_TREE=1 (GPU float forms: a second
lookup candidate checked beside the draft as a tree) as more columns.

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
import subprocess
import sys

# The exact mode where a run names none (src/llm/auto.ail).
os.environ.setdefault("AIL_LLM_AUTO", "0")

HERE = os.path.dirname(os.path.abspath(__file__))
# A pass of k tokens (the chosen one and k-1 drafted) in single steps, exact
# mode, 4 cloud cores (spec.ail). A block (k > 5) is priced by a line through
# the measured 33 tokens = 15 steps and 65 = 25.
COST = [0.0, 1.0, 1.6, 2.2, 2.6, 3.0]
COST8 = [0.0, 1.0, 1.9, 2.45, 2.7, 3.1, 3.3, 3.8, 4.5]


def cost_of(k, table):
    if k < len(table):
        return table[k]
    return 5.0 + 0.31 * k


def run(binary, model, prompt, chat, n, flags, env=None):
    cmd = [binary, model, prompt, "-n", str(n), "--quiet"] + (["--chat"] if chat else []) + flags
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if p.returncode != 0:
        sys.exit(f"failed ({p.returncode}): {' '.join(cmd[:2])} ...\n{p.stderr}")
    err = p.stderr
    m = re.search(r"generated (\d+) tok in (\d+) ms", err)
    ids = re.search(r"^ids ?(.*)$", err, re.M)
    d = re.search(r"drafts: (\d+) of (\d+)", err)
    sz = re.search(r"^pass sizes: ?(.*)$", err, re.M)
    pc = re.search(r"^pass costs: ?(.*)$", err, re.M)
    tr = re.search(r"^draft tree: (.*)$", err, re.M)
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
        "err": err,
        "costs": pc.group(1) if pc else "",
        "tree": tr.group(1) if tr else "",
    }


def side(runs, plain_passes, table):
    """Best run of one side, its tok/s, passes and estimated speed-up."""
    best = min(runs, key=lambda r: r["ms"])
    sizes = best["sizes"]
    cost = sum(cost_of(k, table) * v for k, v in sizes.items())
    return best, best["tok"] * 1000.0 / best["ms"], sum(sizes.values()), (plain_passes / cost if cost else 1.0)


def geo(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def main():
    args = sys.argv[1:]
    extra = []
    if "--" in args:
        i = args.index("--")
        args, extra = args[:i], args[i + 1 :]
    pos, n, reps, only, cost_s, base, save, tree = [], 120, 2, None, None, None, None, False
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
        elif a == "--base":
            base = args[i + 1]; i += 2
        elif a == "--tree":
            tree = True; i += 1
        elif a == "--save":
            save = args[i + 1]; i += 2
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
    if save:
        os.makedirs(save, exist_ok=True)
    print(f"n={n} reps={reps} flags={' '.join(extra) or '-'} cost={','.join(str(c) for c in table[1:])}")
    cols = [("default", binary, None)] + ([("base", base, None)] if base else [])
    if tree:
        cols.append(("tree", binary, dict(os.environ, AIL_LLM_GPU_TREE="1")))
    hdr = f"{'prompt':<22}{'tok':>5}{'plain/s':>9}"
    for name, _, _ in cols:
        hdr += f"{name[:4] + '/s':>8}{'ratio':>7}{'drafted':>8}{'chosen':>7}{'passes':>7}{'est':>6}"
    print(hdr, flush=True)
    bad = []
    acc = {name: {"r": [], "e": [], "d": 0, "c": 0, "p": 0} for name, _, _ in cols}
    tok = 0
    timed = []
    for f in files:
        text = open(os.path.join(pdir, f)).read()
        chat = f.endswith(".chat.txt")
        if chat:
            text = text.strip()
        plain_runs, runs = [], {name: [] for name, _, _ in cols}
        for _ in range(reps):
            a = run(binary, model, text, chat, n, ["--no-lookup"] + extra)
            plain_runs.append(a)
            for name, b, env in cols:
                r = run(b, model, text, chat, n, extra, env)
                runs[name].append(r)
                if r["ids"] != a["ids"] and f not in bad:
                    bad.append(f)
        pa = min(plain_runs, key=lambda r: r["ms"])
        if save:
            with open(os.path.join(save, f[:-4] + ".err"), "w") as out:
                out.write(pa["err"])
        ta = pa["tok"] * 1000.0 / pa["ms"]
        plain_passes = sum(pa["sizes"].values())
        tok += pa["tok"]
        row = f"{f[:-4]:<22}{pa['tok']:>5}{ta:>9.2f}"
        for name, _, _ in cols:
            best, tb, passes, est = side(runs[name], plain_passes, table)
            s = acc[name]
            s["r"].append(tb / ta); s["e"].append(est)
            s["d"] += best["drafted"]; s["c"] += best["acc"]; s["p"] += passes
            row += f"{tb:>8.2f}{tb / ta:>7.2f}{best['drafted']:>8}{best['acc']:>7}{passes:>7}{est:>6.2f}"
        print(row + ("  IDS DIFFER" if f in bad else ""), flush=True)
        timed.append(f"{f[:-4]}: {runs['default'][-1]['costs'] or '-'}")
        if tree:
            timed.append(f"  tree: {runs['tree'][-1]['costs'] or '-'}; {runs['tree'][-1]['tree'] or '-'}")
    row = f"{'geomean':<22}{tok:>5}{'':>9}"
    for name, _, _ in cols:
        s = acc[name]
        row += f"{'':>8}{geo(s['r']):>7.2f}{s['d']:>8}{s['c']:>7}{s['p']:>7}{geo(s['e']):>6.2f}"
    print(row)
    print("pass costs timed by the default (k:cost in 1/100ths of a 1-token pass):")
    for line in timed:
        print("  " + line)
    print("ratio: tok/s over plain (best of reps; depends on load). est: plain passes over the")
    print("cost in steps of the side's passes (pass sizes and the cost table; does not)")
    if bad:
        sys.exit(f"ids differ: {' '.join(bad)}")
    print("ids: identical to --no-lookup on every prompt")


if __name__ == "__main__":
    main()
