#!/usr/bin/env python3
"""Concurrent requests to `ail-llm serve --http` (shared passes, src/llm/engine.ail).

For each K, the first K prompts go to one server one at a time (solo), then all
K at once (shared, from K client threads released together), and the tool
prints the total tokens a second (tokens over the client's wall time), each
request's latency, the engine's passes (alone and shared, from `usage`), and
whether every shared answer has the ids of its solo answer.

usage: tools/share.py BIN MODEL_DIR [-k "1 2 3 5"] [-n N] [--chat] [--ids] [--act 8]
                      [--prompts FILE] [--file FILE]... [--ahead N] [--sample] [--no-lookup]
  --prompts: one prompt a line (default: built-in coding prompts); with --ids
             each line is token ids.
  --file:    one whole file is one prompt (repeatable; replaces the others).
  --no-lookup: no drafts from repeats (to time what they add).
  Columns: total tokens a second over the client's wall time (t/s) and over the time
  outside prompt feeding (dec); the engine's passes (solo; shared run: alone + shared),
  tokens fed in shared passes, drafted tokens chosen/fed, latency per request.
  --chat:    wrap each prompt in ChatML turns (the model's chat template shape).
  --sample:  every other request samples (seeded), to check sampled streams too.
"""
import http.client
import json
import os
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ahead import free_port  # noqa: E402

# The exact mode where a run names none (src/llm/auto.ail).
os.environ.setdefault("AIL_LLM_AUTO", "0")

PROMPTS = [
    "Write a Python function that checks whether a string is a palindrome.",
    "Write a Rust function that returns the n-th Fibonacci number.",
    "Explain what a hash map is in two sentences.",
    "Write a C function that reverses a linked list.",
    "Write a Go function that sums a slice of ints.",
    "Write a JavaScript function that debounces another function.",
    "Write a Python class for a stack with push, pop and peek.",
    "Write a SQL query that finds the ten largest orders.",
    "Write a bash script that counts the lines of every .py file.",
    "Write a Python function that merges two sorted lists.",
    "Write a Java method that checks whether a number is prime.",
    "Write a Haskell function that flattens a list of lists.",
    "Write a Python generator that yields prime numbers.",
    "Explain what a mutex is in two sentences.",
    "Write a TypeScript type for a binary tree.",
    "Write a Python function that parses a CSV line with quotes.",
]


def chat(p):
    return ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            "<|im_start|>user\n" + p + "<|im_end|>\n<|im_start|>assistant\n")


def post(port, req, timeout=1200):
    t0 = time.monotonic()
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    c.request("POST", "/v1/completions", json.dumps(req),
              {"content-type": "application/json", "connection": "close"})
    r = c.getresponse()
    body = r.read()
    c.close()
    if r.status != 200:
        raise RuntimeError("HTTP {}: {}".format(r.status, body[:200]))
    return json.loads(body), time.monotonic() - t0


def start(binary, model, extra):
    port = free_port()
    srv = subprocess.Popen([binary, "serve", model, "--http", "127.0.0.1:%d" % port] + extra,
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    line = srv.stderr.readline()
    while line and "listening" not in line:
        line = srv.stderr.readline()
    if "listening" not in line:
        srv.kill()
        raise RuntimeError("server did not start")
    # Drain standard error so the server never blocks on it.
    threading.Thread(target=srv.stderr.read, daemon=True).start()
    return srv, port


def passes(u):
    return u["engine_alone"], u["engine_shared"], u["engine_shared_tokens"]


def run_k(port, reqs):
    """All `reqs` at once; returns the answers, their latencies and the wall time."""
    out = [None] * len(reqs)
    lat = [0.0] * len(reqs)
    errs = []
    go = threading.Barrier(len(reqs) + 1)

    def one(i):
        go.wait()
        try:
            out[i], lat[i] = post(port, reqs[i])
        except Exception as err:  # noqa: BLE001
            errs.append(str(err))
    ts = [threading.Thread(target=one, args=(i,)) for i in range(len(reqs))]
    for t in ts:
        t.start()
    go.wait()
    t0 = time.monotonic()
    for t in ts:
        t.join()
    wall = time.monotonic() - t0
    if errs:
        raise RuntimeError(errs[0])
    return out, lat, wall


def make_reqs(prompts, n, sample, lookup=True):
    reqs = []
    for i, p in enumerate(prompts):
        r = {"prompt": p, "max_tokens": n}
        if not lookup:
            r["lookup"] = False
        if sample and i % 2 == 1:
            r.update({"temperature": 0.8, "seed": 100 + i})
        reqs.append(r)
    return reqs


def compare(binary, model, ks, reqs, extra, show=True, rows=None):
    """Solo, then shared, for each K in `ks`; returns how many answers differ.

    Each K's shared run gets a new server, so that no answer comes from the
    greedy memo of an earlier identical request."""
    srv, port = start(binary, model, extra)
    fails = 0
    rows = [] if rows is None else rows
    try:
        reqs = reqs[:max(ks)]
        # Solo: every request alone, one after the other (the first warms up).
        solo = []
        last = None
        for r in reqs:
            got, ms = post(port, r)
            u = got["usage"]
            a, s, st = passes(u)
            pa = a - (last[0] if last else 0)
            ps = s - (last[1] if last else 0)
            solo.append((got["choices"][0]["ids"], ms, len(got["choices"][0]["ids"]), pa + ps,
                         u["ms_first"] / 1000.0))
            last = (a, s)
        srv.kill()
        srv.wait()
        for k in ks:
            srv, port = start(binary, model, extra)
            out, lat, wall = run_k(port, reqs[:k])
            srv.kill()
            srv.wait()
            u = max((o["usage"] for o in out), key=lambda u: u["engine_alone"] + u["engine_shared"])
            da, ds, st = passes(u)
            toks = sum(len(o["choices"][0]["ids"]) for o in out)
            same = sum(1 for i, o in enumerate(out) if o["choices"][0]["ids"] == solo[i][0])
            fails += k - same
            solo_s = sum(solo[i][1] for i in range(k))
            # Decoding only: prompts are fed one after the other in both runs, so
            # their time (`ms_first`) comes off the wall time.
            solo_d = toks / max(1e-9, solo_s - sum(solo[i][4] for i in range(k)))
            share_d = toks / max(1e-9, wall - sum(o["usage"]["ms_first"] for o in out) / 1000.0)
            solo_p = sum(solo[i][3] for i in range(k))
            drafted = sum(o["usage"]["drafted_tokens"] for o in out)
            chosen = sum(o["usage"]["accepted_tokens"] for o in out)
            rows.append((k, toks, toks / solo_s, toks / wall, solo_p, da, ds, st, drafted, chosen, solo_d, share_d,
                         sum(solo[i][1] for i in range(k)) / k, sum(lat) / k, max(lat), same))
    finally:
        srv.kill()
        srv.wait()
    if show:
        print("{:>3} {:>6} {:>9} {:>9} {:>9} {:>9} {:>6} {:>11} {:>7} {:>9} {:>9} {:>9} {:>9}  {}".format(
            "K", "tokens", "solo t/s", "share t/s", "solo dec", "share dec", "solo p", "share a+s p",
            "fed", "drafts", "solo lat", "mean lat", "max lat", "same ids"))
        for k, toks, sr, tr, sp, da, ds, st, dr, ch, sd, td, sl, ml, xl, same in rows:
            print("{:>3} {:>6} {:>9.2f} {:>9.2f} {:>9.2f} {:>9.2f} {:>6} {:>11} {:>7} {:>9} {:>8.1f}s {:>8.1f}s {:>8.1f}s  {} of {}".format(
                k, toks, sr, tr, sd, td, sp, "%d+%d" % (da, ds), st, "%d/%d" % (ch, dr), sl, ml, xl, same, k),
                flush=True)
    return fails


def main():
    args = sys.argv[1:]
    ks, n, use_chat, as_ids, extra, pfile, sample = [1, 2, 3, 5], 60, False, False, [], None, False
    ahead = "0"
    files = []
    lookup = True
    pos = []
    i = 0
    while i < len(args):
        a = args[i]
        if a == "-k":
            ks = [int(x) for x in args[i + 1].split()]; i += 2
        elif a == "-n":
            n = int(args[i + 1]); i += 2
        elif a == "--chat":
            use_chat = True; i += 1
        elif a == "--ids":
            as_ids = True; i += 1
        elif a == "--file":
            files.append(args[i + 1]); i += 2
        elif a == "--no-lookup":
            lookup = False; i += 1
        elif a == "--sample":
            sample = True; i += 1
        elif a == "--act":
            extra += ["--act", args[i + 1]]; i += 2
        elif a == "--ahead":
            ahead = args[i + 1]; i += 2
        elif a == "--prompts":
            pfile = args[i + 1]; i += 2
        else:
            pos.append(a); i += 1
    if len(pos) != 2:
        sys.exit(__doc__)
    prompts = PROMPTS
    if pfile:
        prompts = [l.rstrip("\n") for l in open(pfile) if l.strip()]
    if files:
        prompts = [open(f).read() for f in files]
    if as_ids:
        prompts = [[int(t) for t in p.split()] for p in prompts]
    elif use_chat:
        prompts = [chat(p) for p in prompts]
    if max(ks) > len(prompts):
        sys.exit("share: more clients than prompts")
    fails = compare(pos[0], pos[1], ks, make_reqs(prompts, n, sample, lookup), extra + ["--ahead", ahead])
    print("all match" if fails == 0 else "{} differ".format(fails))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
