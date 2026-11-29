"""Usage: ail-llm selfdraft MODEL_DIR -n 120 PROMPT... > out.txt; python3 tools/selfdraft_model.py out.txt

Expected decode speed of self-drafting schedules from the `selfdraft` hit vectors.

Costs in units of one exact single-token step. Pass costs measured on the cloud box:
a pass of 2 tokens 1.7 steps, of 5 tokens 2.8 (linear between); head 13% of a step,
5 heads in one pass 2.4 heads. Simulation walks each prompt's exact output: a round
starts with the last chosen token, drafts up to k tokens; accepted = hits in a row
(teacher-forced, re-synchronised after each round); the round emits accepted + 1.
"""
import re, sys

text = open(sys.argv[1]).read()
prompts = []
cur = None
for line in text.splitlines():
    if line.startswith("prompt:"):
        cur = {}
        prompts.append(cur)
    m = re.match(r"  (\S+): (\d+) of (\d+) \| ([01]+)$", line)
    if m and cur is not None:
        cur[m.group(1)] = [int(c) for c in m.group(4)]

def p(n):  # exact pass of n tokens
    return {1: 1.0, 2: 1.7, 3: 2.0667, 4: 2.4333, 5: 2.8}[n]

def ph(n):  # heads of n tokens in one pass, in heads
    return 1 + 0.35 * (n - 1)

H, B = 0.13, 0.87

def simulate(hits, k, draft_cost, verify_cost, cover=None):
    """tokens per step-time; cover: per-position whether a draft exists (else plain step)."""
    n = len(hits)
    i, toks, time = 0, 0, 0.0
    while i < n:
        if cover is not None and not cover[i]:
            toks += 1; time += 1.0; i += 1
            continue
        a = 0
        while a < k and i + a < n and hits[i + a]:
            a += 1
        toks += a + 1
        time += draft_cost(k) + verify_cost(k)
        i += a + 1
    return toks / time

def pooled(name, k, dc, vc, cov=None):
    t = tm = 0.0
    for pr in prompts:
        h = pr[name]
        r = simulate(h, k, dc, vc, pr[cov] if cov else None)
        t += len(h)
        tm += len(h) / r
    return t / tm

print("agreement (hits / positions), all prompts:")
for name in prompts[0]:
    s = sum(sum(pr[name]) for pr in prompts)
    n = sum(len(pr[name]) for pr in prompts)
    print(f"  {name:12s} {s:4d} / {n} = {s / n:.3f}")
for c, h in [("bigram-has", "bigram"), ("trigram-has", "trigram"), ("lookup-has", "lookup")]:
    s = sum(sum(pr[h]) for pr in prompts)
    n = sum(sum(pr[c]) for pr in prompts)
    print(f"  {h} when it has a prediction: {s} / {n} = {s / max(n, 1):.3f}")
# n-gram where lookup has nothing
for h, c in [("bigram", "bigram-has"), ("trigram", "trigram-has")]:
    s = n = 0
    for pr in prompts:
        for j in range(len(pr[h])):
            if not pr["lookup-has"][j] and pr[c][j]:
                n += 1; s += pr[h][j]
    print(f"  {h} where lookup has no draft but {h} has: {s} / {n} = {s / max(n, 1):.3f}")

print("\n1. act8 drafts: k act8 steps (r each) then one exact pass of k+1 tokens")
for mach, r in [("x86 r=0.70", 0.70), ("Mac r=0.60 (43/72 ms)", 43 / 72)]:
    row = []
    for k in range(1, 5):
        row.append(pooled("act8", k, lambda k, r=r: k * r, lambda k: p(k + 1)))
    ceil = [(k + 1) / (k * r + p(k + 1)) for k in range(1, 5)]
    print(f"  {mach}: speed vs exact k=1..4: " + " ".join(f"{x:.3f}" for x in row)
          + " | at 100% agreement: " + " ".join(f"{x:.3f}" for x in ceil))

print("\n2. early-exit drafts after layer L (k drafts of L layers + head, then verify)")
for head, hd in [("full head", H), ("low-id head", H * 4096 / 151936 + 0.005)]:
    for L in [8, 12, 16, 20, 24]:
        for reuse in [False, True]:
            name = f"exit{L}" + ("/low" if head != "full head" else "")
            dc = lambda k, L=L, hd=hd: k * (L / 28 * B + hd)
            if reuse:
                # Layers below L of every drafted token are the exact bits (same bits
                # alone or in a pass): the verify pass runs layers < L for the last
                # draft only and layers >= L for all k+1 tokens.
                vc = lambda k, L=L: L / 28 * B + (28 - L) / 28 * B * p(k + 1) + H * ph(k + 1)
            else:
                vc = lambda k: p(k + 1)
            row = [pooled(name, k, dc, vc) for k in range(1, 5)]
            print(f"  {head:11s} L={L:2d} {'reuse' if reuse else 'plain'}: k=1..4 " + " ".join(f"{x:.3f}" for x in row))

print("\n3. n-gram 1-token drafts (pass of 2 = 1.7 steps; table lookup free)")
for name, cov in [("bigram", None), ("trigram", None), ("bigram", "bigram-has"), ("trigram", "trigram-has"),
                  ("bigram-out", None), ("trigram-out", None)]:
    v = pooled(name, 1, lambda k: 0.0, lambda k: p(2), cov)
    print(f"  {name:11s} {'only when it has one' if cov else 'always'}: speed vs exact {v:.3f}")
