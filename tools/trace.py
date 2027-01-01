#!/usr/bin/env python3
"""Keystroke trace for `ail-llm serve`: the prefix-reuse engine against fresh runs.

Takes the first CHARS characters of FILE (AIL source; default
tools/trace-prompt.txt, a frozen copy so that source edits do not change the
trace's prompts) as the prompt, then 20 requests
that each add 1 to 5 characters of the file's continuation at the end, then 5
that change one character in the middle, then 3 undos of those edits. Every
request goes to one resident
`ail-llm serve` process and to a fresh `ail-llm MODEL_DIR PROMPT` process; the
greedy tokens must be identical. Prints time to the first token for both, the
prompt tokens the engine reused and the engine's resident memory after each
request.

usage: tools/trace.py BIN MODEL_DIR [FILE] [--chars N] [-n N] [--no-fresh] [--serve-arg ARG]...

--serve-arg passes ARG to `serve` only (for example `--serve-arg --gpu-layers --serve-arg exact`),
so the engine's option is checked against fresh CPU runs.
"""
import json
import os
import random
import re
import subprocess
import sys
import time

# The exact mode where a run names none (src/llm/auto.ail).
os.environ.setdefault("AIL_LLM_AUTO", "0")


def requests(text, chars):
    rng = random.Random(7)
    prompt = text[:chars]
    rest = text[chars:]
    out = [("start", prompt)]
    at = 0
    for _ in range(20):
        k = rng.randint(1, 5)
        prompt += rest[at:at + k]
        at += k
        out.append(("type +{}".format(k), prompt))
    for i in range(5):
        pos = len(prompt) // 2 + 37 * i
        while not prompt[pos].isalnum():
            pos += 1
        c = prompt[pos]
        new = "x" if c != "x" else "y"
        prompt = prompt[:pos] + new + prompt[pos + 1:]
        out.append(("edit @{}".format(pos), prompt))
    edits = [p for kind, p in out if kind.startswith("edit")]
    for i in range(3):
        out.append(("undo", edits[-2 - i]))
    return out


def fresh(binary, model, prompt, n):
    t0 = time.monotonic()
    r = subprocess.run([binary, model, prompt, "-n", str(n), "--quiet"],
                       capture_output=True, text=True, check=True)
    wall = int((time.monotonic() - t0) * 1000)
    first = int(re.search(r"first token at (\d+) ms", r.stderr).group(1))
    ids = re.search(r"^ids ?(.*)$", r.stderr, re.M).group(1).split()
    return first, wall, [int(x) for x in ids]


def rss_mb(pid):
    if os.name == "nt":
        # The working set of the process, through the Windows API (no /proc there).
        try:
            import ctypes
            from ctypes import wintypes

            class PMC(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                    (n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                                                   "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                                                   "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]

            k32 = ctypes.windll.kernel32
            k32.OpenProcess.restype = wintypes.HANDLE
            h = k32.OpenProcess(0x1000 | 0x0010, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ
            if h:
                c = PMC()
                c.cb = ctypes.sizeof(PMC)
                ok = ctypes.windll.psapi.GetProcessMemoryInfo(wintypes.HANDLE(h), ctypes.byref(c), c.cb)
                k32.CloseHandle(wintypes.HANDLE(h))
                if ok:
                    return c.WorkingSetSize // (1024 * 1024)
        except (OSError, AttributeError):
            pass
        return "-"
    try:
        with open("/proc/{}/status".format(pid)) as f:
            for ln in f:
                if ln.startswith("VmRSS:"):
                    return int(ln.split()[1]) // 1024
    except OSError:
        pass
    return "-"


def main():
    args = sys.argv[1:]
    n, chars, do_fresh = 8, 1000, True
    pos = []
    extra = []
    i = 0
    while i < len(args):
        if args[i] == "-n":
            n = int(args[i + 1]); i += 2
        elif args[i] == "--chars":
            chars = int(args[i + 1]); i += 2
        elif args[i] == "--serve-arg":
            extra.append(args[i + 1]); i += 2
        elif args[i] == "--no-fresh":
            do_fresh = False; i += 1
        else:
            pos.append(args[i]); i += 1
    if len(pos) < 2:
        sys.exit(__doc__)
    binary, model = pos[0], pos[1]
    path = pos[2] if len(pos) > 2 else "tools/trace-prompt.txt"
    reqs = requests(open(path, encoding="utf-8").read(), chars)

    srv = subprocess.Popen([binary, "serve", model] + extra, stdin=subprocess.PIPE,
                           stdout=subprocess.PIPE, text=True)
    rows = []
    for k, (kind, prompt) in enumerate(reqs):
        t0 = time.monotonic()
        srv.stdin.write(json.dumps({"id": k, "prompt": prompt, "max_tokens": n}) + "\n")
        srv.stdin.flush()
        first_seen = None
        while True:
            line = json.loads(srv.stdout.readline())
            if first_seen is None:
                first_seen = int((time.monotonic() - t0) * 1000)
            if "error" in line:
                sys.exit("request {}: {}".format(k, line["error"]))
            if line.get("done"):
                break
        rows.append((kind, prompt, line, rss_mb(srv.pid)))
    srv.stdin.close()
    srv.wait()

    print("{:>3} {:<10} {:>6} {:>6} {:>9} {:>9} {:>9} {:>6}  {}".format(
        "req", "change", "prompt", "reused", "eng_first", "fresh_1st", "fresh_wall", "rss_mb", "same"))
    fails = 0
    tot_e = tot_f = 0
    sums = {}
    for k, (kind, prompt, done, rss) in enumerate(rows):
        f_first = f_wall = "-"
        same = "-"
        if do_fresh:
            f_first, f_wall, f_ids = fresh(binary, model, prompt, n)
            same = "yes" if f_ids == done["ids"] else "NO"
            if f_ids != done["ids"]:
                fails += 1
                print("  engine {}\n  fresh  {}".format(done["ids"], f_ids))
            if k > 0 and kind != "undo":
                tot_f += f_first
        if k > 0 and kind != "undo":
            tot_e += done["ms_first"]
        if k > 0:
            e, n_ = sums.get(kind.split()[0], (0, 0))
            sums[kind.split()[0]] = (e + done["ms_first"], n_ + 1)
        print("{:>3} {:<10} {:>6} {:>6} {:>9} {:>9} {:>9} {:>6}  {}".format(
            k, kind, done["prompt_tokens"], done["reused_tokens"], done["ms_first"],
            f_first, f_wall, rss, same), flush=True)
    m = len([r for r in rows[1:] if r[0] != "undo"])
    print("mean first token over requests 1..{}: engine {} ms{}".format(
        m, tot_e // m, ", fresh {} ms".format(tot_f // m) if do_fresh else ""))
    print("engine mean first token by change: " + ", ".join(
        "{} {} ms".format(k, e // n_) for k, (e, n_) in sums.items()))
    if do_fresh:
        print("all match" if fails == 0 else "{} differ".format(fails))
        sys.exit(1 if fails else 0)


main()
