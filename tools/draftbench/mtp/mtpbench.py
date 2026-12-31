#!/usr/bin/env python3
"""Decode speed with the model's own multi-token prediction block as the
drafter (`--helper mtp`) against plain decoding, and llama.cpp's
`--spec-type draft-mtp` against its plain decoding, on the prompts beside
this file (ChatML written out with an empty think block, so both programs
read the same ids).

    python3 tools/draftbench/mtp/mtpbench.py MODEL.gguf [-n N] [--reps R]
        [--llama DIR] [--mtp-file mtp-MODEL.gguf] [--variants "plain;mtp;mtp --helper-head 32768"]
        [-- AIL_ARGS...]

Every ail-llm column runs with `--no-lookup` (drafts from repeats off, so the
helper's own gain shows) plus AIL_ARGS (e.g. `--act 8`); `plain` adds nothing,
`mtp` adds `--helper mtp --helper-force` (`--helper FILE` with --mtp-file), `mtp!` the
same with the self-check held off (AIL_LLM_HELPER_ALWAYS=1). Each line is one prompt: decode tok/s
(best of R) and the drafted/chosen counts. Output must match plain's: a
mismatch is printed and fails the run.
"""
import argparse, glob, os, re, subprocess, sys

# The exact mode where a run names none (src/llm/auto.ail).
os.environ.setdefault("AIL_LLM_AUTO", "0")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))


def chatml(text):
    return f"<|im_start|>user\n{text.strip()}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def run(cmd, env=None):
    e = dict(os.environ)
    if env:
        e.update(env)
    p = subprocess.run(cmd, capture_output=True, text=True, env=e)
    return p.stdout, p.stderr


def ail(model, prompt, n, extra, env=None):
    out, err = run([os.path.join(ROOT, "build/ail-llm"), model, prompt, "-n", str(n), "--no-lookup"] + extra, env)
    m = re.search(r"generated (\d+) tok in (\d+) ms \(([\d.]+) tok/s\)", err)
    if not m:
        sys.exit("ail-llm failed:\n" + err[-2000:])
    d = re.search(r"drafts: (\d+) of (\d+) drafted tokens chosen", err)
    ids = re.search(r"^ids (.*)$", err, re.M)
    return float(m.group(3)), (d.group(1) + "/" + d.group(2)) if d else "-", ids.group(1) if ids else out


def llama(bindir, model, pfile, n, spec, side=""):
    if spec == "none":
        out, err = run([os.path.join(bindir, "llama-completion"), "-m", model, "-f", pfile, "-n", str(n),
                        "--temp", "0", "-no-cnv", "--no-display-prompt", "--ignore-eos", "--no-warmup"])
        m = re.search(r"eval time =\s+[\d.]+ ms /\s+\d+ runs.*?([\d.]+) tokens per second", err)
        return float(m.group(1)) if m else 0.0, "-"
    out, err = run([os.path.join(bindir, "llama-speculative-simple"), "-m", model, "-f", pfile, "-n", str(n),
                    "--temp", "0", "--spec-type", spec] + (["-md", side] if side else []))
    m = re.search(r"decoded\s+\d+ tokens in\s+[\d.]+ seconds, speed:\s+([\d.]+) t/s", err)
    a = re.search(r"n_drafted = (\d+).*?n_accept\s+= (\d+)", err, re.S)
    return float(m.group(1)) if m else 0.0, (a.group(2) + "/" + a.group(1)) if a else "-"


def main():
    argv = sys.argv[1:]
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("-n", type=int, default=128)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--llama", default="")
    ap.add_argument("--variants", default="plain;mtp")
    ap.add_argument("--prompts", default="")
    ap.add_argument("--mtp-file", default="", help="a sidecar file of the blocks (llama.cpp's mtp-*.gguf)")
    a = ap.parse_args(argv)
    variants = [v.strip() for v in a.variants.split(";") if v.strip()]
    files = sorted(glob.glob(os.path.join(HERE, "p*.txt")))
    if a.prompts:
        files = [f for f in files if any(k in f for k in a.prompts.split(","))]
    cols = variants + (["llama", "llama mtp"] if a.llama else [])
    print("prompt | " + " | ".join(cols))
    sums = [0.0] * len(cols)
    bad = False
    for f in files:
        text = chatml(open(f).read())
        pfile = "/tmp/mtpbench-prompt.txt"
        open(pfile, "w").write(text)
        cells = []
        ref = None
        for ci, v in enumerate(variants):
            args = list(extra)
            env = None
            if v.startswith("mtp"):
                # `mtp!`: the self-check held off (AIL_LLM_HELPER_ALWAYS=1), every proposal drafted.
                if v.startswith("mtp!"):
                    env = {"AIL_LLM_HELPER_ALWAYS": "1"}
                args += ["--helper", a.mtp_file or "mtp", "--helper-force"] + v[4 if env else 3:].split()
            elif v != "plain":
                args += v.split()
            best, dr, ids = 0.0, "-", ""
            for _ in range(a.reps):
                t, dr, ids = ail(a.model, text, a.n, args, env)
                best = max(best, t)
            if ref is None:
                ref = ids
            elif ids != ref:
                bad = True
                print(f"MISMATCH {os.path.basename(f)} {v}", file=sys.stderr)
            sums[ci] += best
            cells.append(f"{best:.1f}" + ("" if dr == "-" else f" ({dr})"))
        if a.llama:
            for k, spec in enumerate(["none", "draft-mtp"]):
                best, dr = 0.0, "-"
                for _ in range(a.reps):
                    t, dr = llama(a.llama, a.model, pfile, a.n, spec, a.mtp_file)
                    best = max(best, t)
                sums[len(variants) + k] += best
                cells.append(f"{best:.1f}" + ("" if dr == "-" else f" ({dr})"))
        print(os.path.basename(f)[:-4] + " | " + " | ".join(cells), flush=True)
    print("mean | " + " | ".join(f"{s / len(files):.1f}" for s in sums))
    sys.exit(1 if bad else 0)


main()
