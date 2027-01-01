#!/usr/bin/env python3
"""Drafts from the text so far, task by task: ail-llm's default against its own
--no-lookup and against llama-server's settings of the same idea.

    python3 tools/draftbench/taskbench.py BIN MODEL.gguf --template chatml|olmoe
        [--base OLD_BIN] [-n N] [--reps R] [--threads T] [--only SUBSTR]
        [--server LLAMA_SERVER [--specs simple,mod16,..]] [-- extra ail-llm flags, e.g. --act 8]

The tasks are tools/draftbench/tasks/*.txt: two edits of a given function, two
summaries with quotes, two conversions to JSON, and two pieces of prose where
nothing repeats (the control). Greedy; every side sees the same text, one run at
a time, interleaved; the median decode tok/s of R runs is shown with the chosen
and drafted tokens. ail-llm's sides must give the same ids. llama.cpp's text may
differ from ours (other arithmetic), and then so do its repeats: compare a row
only after a look at both. llama-server runs with --no-repack on the CPU.
"""
import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
import urllib.request

# The exact mode where a run names none (src/llm/auto.ail).
os.environ.setdefault("AIL_LLM_AUTO", "0")

HERE = os.path.dirname(os.path.abspath(__file__))
PORT = 8099
TEMPLATES = {
    "chatml": "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n",
    "olmoe": "<|endoftext|><|user|>\n%s\n<|assistant|>\n",
}
SPECS = {
    "plain": "",
    # llama.cpp's own settings.
    "simple": "--spec-type ngram-simple --spec-draft-n-max 64",
    "map-k": "--spec-type ngram-map-k --spec-draft-n-max 64",
    "map-k4v": "--spec-type ngram-map-k4v --spec-ngram-map-k4v-size-n 8 --spec-ngram-map-k4v-size-m 8"
    " --spec-ngram-map-k4v-min-hits 2 --spec-draft-n-max 64",
    "mod": "--spec-default",
    "cache": "--spec-type ngram-cache --spec-draft-n-max 16",
    # Shorter matches, which do better on short texts.
    "simple4": "--spec-type ngram-simple --spec-ngram-simple-size-n 4 --spec-ngram-simple-size-m 16 --spec-draft-n-max 64",
    "simple6": "--spec-type ngram-simple --spec-ngram-simple-size-n 6 --spec-ngram-simple-size-m 32 --spec-draft-n-max 64",
    "mod8": "--spec-type ngram-mod --spec-ngram-mod-n-match 8 --spec-ngram-mod-n-min 4 --spec-ngram-mod-n-max 64",
    "mod16": "--spec-type ngram-mod --spec-ngram-mod-n-match 16 --spec-ngram-mod-n-min 8 --spec-ngram-mod-n-max 64",
}


def ail(binary, a, path, flags):
    cmd = [binary, a.model, "--prompt-file", path, "-n", str(a.n)] + flags
    p = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, AIL_THREADS=str(a.threads)))
    m = re.search(r"generated (\d+) tok in (\d+) ms", p.stderr)
    if p.returncode != 0 or not m:
        sys.exit(f"failed ({p.returncode}): {' '.join(cmd)}\n{p.stderr[-2000:]}")
    d = re.search(r"^drafts: (\d+) of (\d+)", p.stderr, re.M)
    ids = re.search(r"^ids ?(.*)$", p.stderr, re.M)
    return int(m[1]) * 1000.0 / max(int(m[2]), 1), (d[1], d[2]) if d else ("0", "0"), ids[1] if ids else ""


def ask(text, n):
    body = {"prompt": text, "n_predict": n, "temperature": 0, "cache_prompt": False, "seed": 1}
    q = urllib.request.Request(f"http://127.0.0.1:{PORT}/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(q))["timings"]


def server(a, spec, texts, note):
    cmd = [a.server, "-m", a.model, "-t", str(a.threads), "-np", "1", "-c", "4096", "--port", str(PORT), "--no-repack", "-ngl", "0"]
    p = subprocess.Popen(cmd + SPECS[spec].split(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(600):
            if p.poll() is not None:
                sys.exit(f"llama-server stopped: {' '.join(cmd)} {SPECS[spec]}")
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health")
                break
            except OSError:
                time.sleep(0.2)
        ask("Hello there", 4)
        for name, text in texts:
            t = ask(text, a.n)
            note(name, "llama " + spec, t["predicted_per_second"], (str(t.get("draft_n_accepted", 0)), str(t.get("draft_n", 0))))
    finally:
        p.terminate()
        p.wait()


def main():
    argv, flags = sys.argv[1:], []
    if "--" in argv:
        i = argv.index("--")
        argv, flags = argv[:i], argv[i + 1 :]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bin")
    ap.add_argument("model")
    ap.add_argument("--template", choices=TEMPLATES, required=True)
    ap.add_argument("--base")
    ap.add_argument("-n", type=int, default=256)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--only", default="")
    ap.add_argument("--server")
    ap.add_argument("--specs", default="plain,simple,simple4,simple6,mod,mod16")
    a = ap.parse_args(argv)
    tasks = os.path.join(HERE, "tasks")
    texts = []
    for f in sorted(os.listdir(tasks)):
        if a.only in f:
            with open(os.path.join(tasks, f)) as h:
                texts.append((f[:-4], TEMPLATES[a.template] % h.read().rstrip("\n")))
    got = {}

    def note(name, side, tps, acc):
        got.setdefault(side, {}).setdefault(name, []).append((tps, acc))
        print(f"{name} {side}: {tps:.1f} tok/s, {'/'.join(acc)}", file=sys.stderr, flush=True)

    sides = [("default", a.bin, flags), ("--no-lookup", a.bin, flags + ["--no-lookup"])]
    if a.base:
        sides.insert(1, ("old default", a.base, flags))
    tmp = f"/tmp/taskbench-{os.getpid()}.txt"
    try:
        for r in range(a.reps):
            for name, text in texts:
                with open(tmp, "w") as h:
                    h.write(text)
                ids = set()
                for side, binary, fl in sides if r % 2 == 0 else sides[::-1]:
                    tps, acc, i = ail(binary, a, tmp, fl)
                    ids.add(i)
                    note(name, side, tps, acc)
                if len(ids) != 1:
                    sys.exit(f"{name}: the sides' ids differ")
            if a.server:
                for spec in a.specs.split(","):
                    server(a, spec, texts, note)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    print("| side | " + " | ".join(n for n, _ in texts) + " | mean |")
    print("|" + "---|" * (len(texts) + 2))
    for side, by in got.items():
        med = [statistics.median(t for t, _ in by[n]) for n, _ in texts]
        cells = [f"{m:.1f} ({'/'.join(by[n][-1][1])})" for m, (n, _) in zip(med, texts)]
        print(f"| {side} | " + " | ".join(cells) + f" | {statistics.mean(med):.1f} |")


if __name__ == "__main__":
    main()
