"""Scores ail-llm's expert guesses (AIL_LLM_PF_PROBE=1 stderr, src/llm/moepf.ail):
the share of each MoE layer's picked experts inside the guess made from the same layer's
input, one and two layers ahead, and inside the previous token's picks.
Usage: python3 tools/pf_score.py STDERR_FILE
"""
import sys, re, collections
# Parses PFS/PFP/PFT lines from ail-llm stderr; prints recall per guess kind.
k = None
cur = None; guesses = {}; true = {}; steps = []
for line in open(sys.argv[1], errors="replace"):
    if line.startswith("PFS"):
        if true: steps.append((guesses, true))
        guesses, true, cur = {}, {}, None
    elif line.startswith("PFP"):
        a = line.split(None, 3); li, t = int(a[1]), int(a[2])
        r = [int(x) for x in re.findall(r"\d+", a[3])]
        guesses[(li, t)] = r; cur = li
    elif line.startswith("PFT"):
        ids = [int(x) for x in re.findall(r"\d+", line[3:])]
        if cur is not None: true[cur] = ids
        k = len(ids)
if true: steps.append((guesses, true))
lead = {0: "out (T's input)", 1: "1 layer ahead", 2: "2 layers ahead"}
acc = collections.defaultdict(lambda: [0.0, 0.0, 0])
per = collections.defaultdict(lambda: collections.defaultdict(lambda: [0.0, 0]))
for i, (g, tr) in enumerate(steps):
    for (li, t), r in g.items():
        if t not in tr: continue
        T = set(tr[t]); a = acc[t - li]
        a[0] += len(T & set(r[:k])) / k; a[1] += len(T & set(r[:2 * k])) / k; a[2] += 1
        per[t - li][t][0] += len(T & set(r[:2 * k])) / k; per[t - li][t][1] += 1
    if i > 0:
        pg, ptr = steps[i - 1]
        pp = steps[i - 2][1] if i > 1 else {}
        for t, ids in tr.items():
            if t in ptr:
                T = set(ids); a = acc["prev"]
                a[0] += len(T & set(ptr[t])) / k
                a[1] += len(T & (set(ptr[t]) | set(pp.get(t, [])))) / k; a[2] += 1
print(f"tokens {len(steps)} k {k}")
for key in ["prev", 0, 1, 2]:
    if key in acc:
        a = acc[key]; name = "previous token" if key == "prev" else lead[key]
        line = f"{name:16} @k {a[0]/a[2]:.3f}  @2k {a[1]/a[2]:.3f}"
        if key != "prev":
            p = per[key]; line += "   per layer @2k: " + " ".join(f"{p[t][0]/p[t][1]:.2f}" for t in sorted(p))
        print(line)
