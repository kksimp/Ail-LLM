"""Runs each prompt of prompts.txt in each arm and prints a table (tools/guide/run.sh)."""
import os
import re
import subprocess
import sys

# The exact mode where a run names none (src/llm/auto.ail).
os.environ.setdefault("AIL_LLM_AUTO", "0")

ARMS = [
    ("plain", []),
    ("plain-nolookup", ["--no-lookup"]),
    ("guided", ["--check-guided"]),
    ("guided-noforce", ["--check-guided", "--guide-no-force"]),
    ("guided-norows", ["--check-guided", "--guide-no-rows"]),
]


def code_of(text):
    """The first fenced code block of an answer, else the whole answer."""
    m = re.search(r"^[ \t]*```[^\n]*\n(.*?)(^[ \t]*```|\Z)", text, re.S | re.M)
    return m.group(1) if m else text


def main():
    exe, model, n, out, ail = sys.argv[1:6]
    arms = os.environ.get("GUIDE_ARMS")
    arms = [a for a in ARMS if not arms or a[0] in arms.split(",")]
    here = os.path.dirname(os.path.abspath(__file__))
    prompts = [p for p in open(os.path.join(here, "prompts.txt")).read().splitlines() if p.strip()]
    system = open(os.path.join(here, "system.txt")).read().strip()
    os.makedirs(out, exist_ok=True)
    rows = {}
    for k, prompt in enumerate(prompts):
        for name, flags in arms:
            r = subprocess.run(
                [exe, model, prompt, "--chat", "--system", system, "-n", n] + flags,
                capture_output=True, text=True)
            if r.returncode != 0:
                sys.exit(f"{name} {k}: {r.stderr}")
            code = code_of(r.stdout)
            path = os.path.join(out, f"p{k:02}.{name}.ail")
            with open(path, "w") as f:
                f.write(code)
            c = subprocess.run([ail, "check", path], capture_output=True, text=True)
            first = (c.stdout + c.stderr).strip().splitlines()
            m = re.search(r"generated (\d+) tok in (\d+) ms", r.stderr)
            g = re.search(r"in (\d+) ms \((\d+) us a token\)", r.stderr)
            rows[(k, name)] = dict(
                ok=c.returncode == 0,
                tok=int(m.group(1)), ms=int(m.group(2)),
                guide_ms=int(g.group(1)) if g else 0,
                err=first[0] if first and c.returncode != 0 else "")
            with open(os.path.join(out, f"p{k:02}.{name}.txt"), "w") as f:
                f.write(r.stdout + "\n----\n" + r.stderr + "\n----\n" + "\n".join(first))
            x = rows[(k, name)]
            print(f"p{k:02} {name:15} check {'ok ' if x['ok'] else 'ERR'} {x['tok']:4} tok {x['ms']:6} ms guide {x['guide_ms']:4} ms {x['err'][:90]}", flush=True)
    print()
    print(f"{'arm':15} {'check ok':>8} {'tokens':>7} {'ms':>8} {'tok/s':>6} {'guide ms':>9} {'guide %':>7}")
    for name, _ in arms:
        xs = [rows[(k, name)] for k in range(len(prompts))]
        tok = sum(x["tok"] for x in xs)
        ms = sum(x["ms"] for x in xs)
        gms = sum(x["guide_ms"] for x in xs)
        print(f"{name:15} {sum(x['ok'] for x in xs):>4}/{len(xs):<3} {tok:>7} {ms:>8} {tok * 1000 / max(ms, 1):>6.2f} {gms:>9} {100 * gms / max(ms, 1):>6.1f}%")


main()
