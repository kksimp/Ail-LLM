#!/usr/bin/env python3
"""mac-loops.py OLD NEW ROUNDS MODEL...: token times of two programs in turn (A B, B A, ...).
One line a model and mode: same tokens or not, median and best ms a token, prompt ms, peak footprint MB."""
import hashlib, os, re, statistics as st, subprocess, sys

old, new, rounds, models = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4:]
P = "Write a short story about a lighthouse keeper and the sea."
R = "one two three four five six seven one two three four five six seven one two three four"
MODES = [("8-bit", ["--act", "8", "--no-lookup"], P), ("exact", ["--no-lookup"], P), ("drafts", ["--act", "8"], R)]


def run(b, m, ex, p):
    x = subprocess.run(["/usr/bin/time", "-l", b, m, p, "-n", "96"] + ex, capture_output=True)
    e = x.stderr.decode(errors="replace")
    g = re.search(r"generated (\d+) tok in (\d+) ms", e)
    if x.returncode or not g or int(g[1]) == 0:
        sys.exit("FAILED %s %s: rc %d\n%s" % (m, ex, x.returncode, e[-1500:]))
    ids = "".join(re.findall(r"^ids.*", e, re.M))
    f = re.search(r"(\d+)\s+peak memory footprint", e)
    return (hashlib.md5(x.stdout + ids.encode()).hexdigest()[:8], int(g[2]) / int(g[1]),
            int(re.search(r"prompt \d+ tok in (\d+)", e)[1]), int(f[1]) / 1e6 if f else 0, int(g[1]))


print("load before", os.getloadavg(), flush=True)
bad = 0
for m in models:
    for name, ex, p in MODES:
        got = {old: [], new: []}
        for r in range(rounds + 1):
            for b in (old, new) if r % 2 else (new, old):
                q = run(b, m, ex, p)
                if r:
                    got[b].append(q)
        ids = {q[0] for b in got for q in got[b]}
        bad += len(ids) != 1
        o, n = ([q[1] for q in got[b]] for b in (old, new))
        s = lambda b, i: st.median(q[i] for q in got[b])
        print("%-34s %-6s %s %d tok | ms/token old %.2f (best %.2f) new %.2f (best %.2f) ratio %.3f (best %.3f) | prompt %d %d ms | MB %d %d | load %.1f" % (
            os.path.basename(m.rstrip("/"))[:34], name, "same" if len(ids) == 1 else "DIFFERENT", got[new][0][4], st.median(o), min(o),
            st.median(n), min(n), st.median(n) / st.median(o), min(n) / min(o), s(old, 2), s(new, 2), s(old, 3), s(new, 3), os.getloadavg()[0]), flush=True)
print("DONE", "all the same tokens" if not bad else "%d rows with DIFFERENT tokens" % bad)
