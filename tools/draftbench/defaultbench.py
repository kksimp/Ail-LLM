#!/usr/bin/env python3
"""Default-mode decode: ail-llm as it runs out of the box (drafts on) against
--no-lookup, llama.cpp's plain decode (llama-completion) and its lookup
example (llama-lookup), on fixed texts of three kinds (code, chat, summary).

    python3 tools/draftbench/defaultbench.py BIN MODEL.gguf [-n N] [--reps R]
        [--threads T] [--llama DIR] [--only SUBSTR] [--] [extra ail-llm flags, e.g. --act 8]

The prompts are tools/draftbench/default/*.txt, raw text with the chat
template written out (so both programs read the same ids). Greedy. Every
side runs R times, interleaved, one run at a time; the best decode tok/s of
each counts. ail-llm's two sides must give the same ids (drafts never change
the output), or the run fails. llama.cpp's sides are not compared with ours
token for token (different arithmetic); their counts of generated tokens are
shown. --llama is llama.cpp's build/bin (default: $LLAMA_BIN or on PATH);
llama.cpp runs with --no-repack, as the parity tables (cloud x86 fair
comparison), unless LLAMA_REPACK=1, and on the CPU (-ngl 0) unless LLAMA_NGL is set.
"""
import os
import re
import shutil
import subprocess
import sys

# The exact mode where a run names none (src/llm/auto.ail).
os.environ.setdefault("AIL_LLM_AUTO", "0")

HERE = os.path.dirname(os.path.abspath(__file__))


def ail(binary, model, path, n, threads, flags, lookup):
    # ail-llm's `--threads` is the helper's; the pool size is AIL_THREADS.
    cmd = [binary, model, "--prompt-file", path, "-n", str(n), "--quiet"] + flags
    if not lookup:
        cmd.append("--no-lookup")
    env = dict(os.environ, AIL_THREADS=str(threads))
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if p.returncode != 0:
        sys.exit(f"failed ({p.returncode}): {' '.join(cmd)}\n{p.stderr[-2000:]}")
    m = re.search(r"generated (\d+) tok in (\d+) ms", p.stderr)
    ids = re.search(r"^ids ?(.*)$", p.stderr, re.M)
    d = re.search(r"^drafts: (\d+) of (\d+)", p.stderr, re.M)
    toks, ms = int(m.group(1)), int(m.group(2))
    return {
        "tps": toks * 1000.0 / max(ms, 1),
        "n": toks,
        "ids": ids.group(1).strip() if ids else "",
        "acc": (int(d.group(1)), int(d.group(2))) if d else (0, 0),
    }


def llama_exe(bindir, exe):
    p = os.path.join(bindir, exe)
    return p + ".exe" if os.path.exists(p + ".exe") else p


def llama(bindir, exe, model, path, n, threads):
    cmd = [llama_exe(bindir, exe), "-m", model, "-f", path, "-n", str(n), "-t", str(threads), "--temp", "0", "--seed", "1",
           "-ngl", os.environ.get("LLAMA_NGL", "0")]
    if os.environ.get("LLAMA_REPACK") != "1":
        cmd.append("--no-repack")
    p = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    err = p.stderr + p.stdout
    if p.returncode != 0:
        sys.exit(f"failed ({p.returncode}): {' '.join(cmd)}\n{err[-2000:]}")
    if exe == "llama-lookup":
        m = re.search(r"decoded\s+(\d+) tokens in\s+([\d.]+) seconds", err)
        a = re.search(r"n_drafted\s*=\s*(\d+)", err)
        b = re.search(r"n_accept\s*=\s*(\d+)", err)
        return {"tps": int(m.group(1)) / float(m.group(2)), "n": int(m.group(1)),
                "acc": (int(b.group(1)), int(a.group(1)))}
    m = re.search(r"eval time =\s*([\d.]+) ms /\s*(\d+) runs", err)
    ms, runs = float(m.group(1)), int(m.group(2))
    return {"tps": runs * 1000.0 / ms, "n": runs + 1, "acc": (0, 0)}


def main():
    args = sys.argv[1:]
    extra = []
    if "--" in args:
        i = args.index("--")
        args, extra = args[:i], args[i + 1:]
    opts = {"-n": "128", "--reps": "3", "--threads": "4", "--llama": os.environ.get("LLAMA_BIN", ""), "--only": ""}
    pos = []
    i = 0
    while i < len(args):
        if args[i] in opts:
            opts[args[i]] = args[i + 1]
            i += 2
        else:
            pos.append(args[i])
            i += 1
    if len(pos) != 2:
        sys.exit(__doc__)
    binary, model = pos
    n, reps, threads = int(opts["-n"]), int(opts["--reps"]), int(opts["--threads"])
    bindir = opts["--llama"] or os.path.dirname(shutil.which("llama-completion") or "")
    have_llama = bindir and all(os.path.exists(llama_exe(bindir, e)) for e in ("llama-completion", "llama-lookup"))
    pdir = os.path.join(HERE, "default")
    files = sorted(f for f in os.listdir(pdir) if f.endswith(".txt") and opts["--only"] in f)
    sides = ["ail", "ail-plain"] + (["llama", "llama-lookup"] if have_llama else [])
    rows = []
    for f in files:
        path = os.path.join(pdir, f)
        best = {}
        for _r in range(reps):
            for s in sides:
                if s == "ail":
                    r = ail(binary, model, path, n, threads, extra, True)
                elif s == "ail-plain":
                    r = ail(binary, model, path, n, threads, extra, False)
                elif s == "llama":
                    r = llama(bindir, "llama-completion", model, path, n, threads)
                else:
                    r = llama(bindir, "llama-lookup", model, path, n, threads)
                if s not in best or r["tps"] > best[s]["tps"]:
                    best[s] = r
        if best["ail"]["ids"] != best["ail-plain"]["ids"]:
            sys.exit(f"{f}: drafts changed the output")
        rows.append((f[:-4], best))
        print(f"{f[:-4]}: " + ", ".join(f"{s} {best[s]['tps']:.1f}" for s in sides), file=sys.stderr, flush=True)
    head = "| text | ail-llm default | drafted (chosen/fed) | ail-llm --no-lookup |"
    if have_llama:
        head += " llama.cpp | llama-lookup | lookup (accepted/drafted) | default vs llama.cpp | default vs lookup |"
    print(head)
    print("|" + "---|" * (head.count("|") - 1))
    for name, b in rows:
        a = b["ail"]
        line = f"| {name} | {a['tps']:.1f} | {a['acc'][0]}/{a['acc'][1]} | {b['ail-plain']['tps']:.1f} |"
        if have_llama:
            l, lk = b["llama"], b["llama-lookup"]
            line += f" {l['tps']:.1f} | {lk['tps']:.1f} | {lk['acc'][0]}/{lk['acc'][1]} | {a['tps'] / l['tps']:.2f}x | {a['tps'] / lk['tps']:.2f}x |"
        print(line)


if __name__ == "__main__":
    main()
