#!/usr/bin/env python3
"""Replays drafting with `ail-llm replay` on saved plain runs, with no model.

    python3 tools/draftbench/replay.py BIN MODEL_DIR DIR [--base OLD_BIN] [-- flags]

DIR holds the stderr of `ail-llm ... --no-lookup` runs (`draftbench.py --save
DIR`), one `NAME.err` a prompt of prompts/ (`NAME.chat.txt` or `NAME.raw.txt`).
Each is replayed by BIN (and OLD_BIN, a build before a change): drafted and
chosen tokens, passes, and the passes' cost in steps under the cost table, so
policies and draft sources can be tuned before any model run. Flags after
`--` go to both (`--act 8`, `--draft-schema FILE`).
"""
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def replay(binary, model, prompt, chat, ids, flags):
    cmd = [binary, "replay", model, prompt, "--out", " ".join(ids)] + (["--chat"] if chat else []) + flags
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        sys.exit(f"failed: {p.stderr}")
    m = re.search(r"passes (\d+) \| drafted (\d+) chosen (\d+).*est\. steps ([\d.]+)", p.stdout)
    c = re.search(r"^by class: ?(.*)$", p.stdout, re.M)
    return int(m.group(1)), int(m.group(2)), int(m.group(3)), float(m.group(4)), (c.group(1) if c else "")


def main():
    args = sys.argv[1:]
    flags = []
    if "--" in args:
        i = args.index("--")
        args, flags = args[:i], args[i + 1 :]
    base = None
    if "--base" in args:
        i = args.index("--base")
        base = args[i + 1]
        del args[i : i + 2]
    if len(args) != 3:
        sys.exit(__doc__)
    binary, model, d = args
    pdir = os.path.join(HERE, "prompts")
    names = {f.rsplit(".", 2)[0]: f for f in os.listdir(pdir) if f.endswith(".txt")}
    hdr = f"{'prompt':<22}{'tok':>5}"
    sides = ([("base", base)] if base else []) + [("new", binary)]
    for name, _ in sides:
        hdr += f"{name + ' passes':>13}{'drafted':>8}{'chosen':>7}{'steps':>7}{'x':>6}"
    print(hdr)
    tot = {name: [0, 0, 0, 0.0] for name, _ in sides}
    toks = 0
    classes = []
    for e in sorted(os.listdir(d)):
        if not e.endswith(".err"):
            continue
        key = e[:-4].rsplit(".", 1)[0]
        if key not in names:
            continue
        f = names[key]
        chat = f.endswith(".chat.txt")
        text = open(os.path.join(pdir, f)).read()
        if chat:
            text = text.strip()
        err = open(os.path.join(d, e)).read()
        m = re.search(r"^ids ?(.*)$", err, re.M)
        if not m:
            continue
        ids = m.group(1).split()
        if len(ids) < 2:
            continue
        fed = len(ids) - 1
        toks += fed
        row = f"{key:<22}{fed:>5}"
        for name, b in sides:
            passes, dr, ch, steps, cls = replay(b, model, text, chat, ids, flags)
            t = tot[name]
            t[0] += passes; t[1] += dr; t[2] += ch; t[3] += steps
            row += f"{passes:>13}{dr:>8}{ch:>7}{steps:>7.1f}{fed / steps:>6.2f}"
            if name == "new":
                classes.append(f"  {key}: {cls or '-'}")
        print(row, flush=True)
    row = f"{'total':<22}{toks:>5}"
    for name, _ in sides:
        t = tot[name]
        row += f"{t[0]:>13}{t[1]:>8}{t[2]:>7}{t[3]:>7.1f}{toks / t[3]:>6.2f}"
    print(row)
    print("chosen/drafted by class (new):")
    print("\n".join(classes))


if __name__ == "__main__":
    main()
