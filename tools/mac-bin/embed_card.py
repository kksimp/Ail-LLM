#!/usr/bin/env python3
"""embed on the graphics chip against the processor: embed_card.py PROGRAM MODEL.gguf [MODEL2.gguf ...] [--rounds N]"""
import math, subprocess, sys, time
a = sys.argv[1:]
rounds = 3
if "--rounds" in a:
    i = a.index("--rounds"); rounds = int(a[i + 1]); del a[i:i + 2]
prog, models = a[0], a[1:]
S = ["The {} ferry leaves the harbour at {} and comes back before the rain.",
     "How do I grow {} tomatoes in {} pots on a balcony?",
     "A {} bridge over {} arches was built after the flood of that year.",
     "Write down {} reasons why the {} trains were late today."]
W = ["first", "seven", "small", "red", "twelve", "old", "nine", "quiet"]
texts = [S[i % 4].format(W[i % 8], W[(i // 8 + 3) % 8]) + (" It was a long day for everyone in the town." * (i % 3)) for i in range(64)]
def run(m, ts, extra):
    t = time.monotonic()
    p = subprocess.run([prog, "embed", m, "\n".join(ts), "--raw"] + extra, capture_output=True, text=True, timeout=600)
    dt = time.monotonic() - t
    v = []
    for l in p.stdout.splitlines():
        try: x = [float(w) for w in l.split(":")[-1].split()]
        except ValueError: continue
        if len(x) > 50: v.append(x)
    return dt, p.returncode, v, [l for l in p.stderr.splitlines() if "gpu" in l.lower()]
bad = 0
for m in models:
    print("==", m.split("/")[-1], flush=True)
    res = {}
    for name, n, extra in [("cpu exact", 64, ["--exact"]), ("gpu", 64, ["--gpu"])]:
        dt, rc, v, notes = run(m, texts[:n], extra); res[name] = v
        print(f"first run, {name}: exit {rc}, {len(v)} vectors, {dt*1000:.0f} ms", *notes, sep="\n  ", flush=True)
        if rc or len(v) != n or (extra == ["--gpu"] and not any("cosine" in x and "on the CPU" not in x for x in notes)): bad = 1
    c = [sum(x * y for x, y in zip(p, q)) / math.sqrt(sum(x * x for x in p) * sum(y * y for y in q)) for p, q in zip(res["cpu exact"], res["gpu"])]
    if c:
        print(f"lowest cosine of the vectors, gpu against cpu exact: {min(c):.7f}", flush=True)
        if min(c) < 0.999: bad = 1
    for n in (1, 64):
        t = {"cpu": [], "cpu exact": [], "gpu": []}
        for _ in range(rounds):
            for k, e in (("cpu", []), ("cpu exact", ["--exact"]), ("gpu", ["--gpu"])):
                t[k].append(run(m, texts[:n], e)[0] * 1000)
        print(f"{n} texts, whole command, best / median ms:", ", ".join(f"{k} {min(x):.0f} / {sorted(x)[len(x)//2]:.0f}" for k, x in t.items()), flush=True)
print("FAILED" if bad else "ALL GOOD"); sys.exit(bad)
