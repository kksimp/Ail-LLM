#!/usr/bin/env python3
"""Replays drafting policies on recorded greedy runs, with no model.

    python3 tools/draftbench/sim.py DIR [--cost 1,1.6,2.2,2.6,3.0]

DIR holds the stderr of `ail-llm ... --no-lookup` runs, one file a prompt
(`*.err`, with the `prompt ids` and `ids` lines). Drafting never changes the
tokens, so whether a drafted token is chosen is fixed by the recorded output,
and a policy's passes and their cost in steps follow exactly. `current` mirrors
src/llm/spec.ail before the expected-gain policy; `gain` is that policy over
the plain recent-match lookup (spec.ail's index, follow and resync are not
modelled; `ail-llm replay` replays those).
"""
import math
import os
import re
import sys

COST = [0.0, 1.0, 1.6, 2.2, 2.6, 3.0]


def lookup(h, k, mmin, mmax):
    """lookup_draft: tokens after the longest recent match; and its length."""
    n_h = len(h)
    best, best_n = -1, 0
    e = n_h - 2
    while e >= mmin - 1 and best_n < mmax:
        if h[e] == h[n_h - 1]:
            n = 1
            while n < mmax and e - n >= 0 and h[e - n] == h[n_h - 1 - n]:
                n += 1
            if n > best_n:
                best_n, best = n, e
        e -= 1
    if best_n < mmin:
        return [], 0
    return h[best + 1 : min(best + 1 + k, n_h)], best_n


class Current:
    """spec.ail before this lane: up to 4 drafted tokens; a pass whose draft
    is mostly refused pauses lookups for 16 tokens."""

    def __init__(self, prompt, mmin=3, mmax=12, pause=16, kmax=4):
        self.h = list(prompt)
        self.toks, self.at, self.pause = [], 0, 0
        self.mmin, self.mmax, self.pause_n, self.kmax = mmin, mmax, pause, kmax

    def next(self, nxt, left):
        self.h.append(nxt)
        if self.at < len(self.toks) and self.toks[self.at] == nxt:
            self.at += 1
            return None
        if self.toks and self.at < len(self.toks) and self.at * 4 < len(self.toks):
            self.pause = self.pause_n
        self.toks, self.at = [], 0
        if self.pause > 0:
            self.pause -= 1
        k = min(left - 1, self.kmax)
        d = []
        if k > 0 and self.pause == 0:
            d, _ = lookup(self.h, k, self.mmin, self.mmax)
        self.toks = d
        return 1 + len(d)


class Gain:
    """The expected-gain policy of spec.ail (`Spec.chance`, `Spec.draft_len`),
    in the same integer steps. The record is kept from every lookup's guess,
    drafted or not: whether its tokens are then chosen is known for free."""

    def __init__(self, prompt, cost10=(0, 10, 17, 22, 26, 28), kmax=4, mmin=2, mmax=16,
                 gain_min=100, priors=((16, 95), (12, 80), (3, 65), (0, 60)),
                 weight=256, keep=(15, 16), split=0, budget=(2, 100), long_n=16, worst=True, count_long=False):
        self.h = list(prompt)
        self.toks, self.at = [], 0
        self.guess, self.g_at, self.g_miss = [], 0, False
        self.cost10, self.kmax, self.mmin, self.mmax = cost10, kmax, mmin, mmax
        self.gain_min, self.priors, self.weight, self.keep = gain_min, priors, weight, keep
        self.split = split
        # Loss budget for drafts from short matches: net steps gained, in
        # 1/100ths, and the pass in flight (cost, from a short match).
        self.budget, self.long_n = budget, long_n
        self.net, self.flight = 0, None
        self.worst = worst
        self.count_long = count_long
        self.n_out = 0
        self.rec = [[0, 0], [0, 0]]
        self.g_cls = 0

    def chance(self, n):
        prior = next(p for m, p in self.priors if n >= m)
        hit, off = self.rec[1 if self.split and n >= self.split else 0]
        return (prior * self.weight + hit * 100) // (self.weight + off)

    def draft_len(self, n, avail):
        p = self.chance(n) / 100.0
        best, best_r, e, pk = 0, self.gain_min / 100.0, 1.0, 1.0
        for d in range(1, avail + 1):
            pk *= p
            e += pk
            r = e * 10.0 / self.cost10[1 + d]
            if r > best_r:
                best, best_r = d, r
        return best

    def next(self, nxt, left):
        self.h.append(nxt)
        self.n_out += 1
        if self.g_at < len(self.guess) and not self.g_miss:
            if self.guess[self.g_at] == nxt:
                self.g_at += 1
            else:
                self.g_miss = True
        if self.at < len(self.toks) and self.toks[self.at] == nxt:
            self.at += 1
            return None
        if self.guess:
            tested = self.g_at + (1 if self.g_miss else 0)
            a, b = self.keep
            r = self.rec[self.g_cls]
            r[0] = r[0] * a // b + 16 * self.g_at
            r[1] = r[1] * a // b + 16 * tested
        if self.flight is not None:
            self.net += 100 * (1 + self.at) - self.flight
            self.flight = None
        self.toks, self.at = [], 0
        self.guess, self.g_at, self.g_miss = [], 0, False
        k = min(left - 1, self.kmax)
        d = []
        if k > 0:
            cand, n = lookup(self.h, k, self.mmin, self.mmax)
            if cand:
                self.guess = cand
                self.g_cls = 1 if self.split and n >= self.split else 0
                dl = self.draft_len(n, len(cand))
                if self.budget is not None and n < self.long_n:
                    allow = self.budget[0] * self.n_out + self.budget[1]
                    if self.worst:
                        while dl > 0 and self.net - (self.cost10[1 + dl] * 10 - 100) < -allow:
                            dl -= 1
                    elif self.net < -allow:
                        dl = 0
                    if dl > 0:
                        self.flight = self.cost10[1 + dl] * 10
                elif self.count_long and dl > 0:
                    self.flight = self.cost10[1 + dl] * 10
                d = cand[:dl]
        self.toks = d
        return 1 + len(d)


def load(path):
    t = open(path).read()
    pr = re.search(r"^prompt ids ?(.*)$", t, re.M)
    ids = re.search(r"^ids ?(.*)$", t, re.M)
    if not pr or not ids:
        return None
    pr, ids = pr.group(1).split(), ids.group(1).split()
    return [int(x) for x in pr], [int(x) for x in ids]


def replay(policy, out, max_tokens, cost):
    passes, steps, drafted, chosen = 0, 0.0, 0, 0
    for i, nxt in enumerate(out):
        n_out = i + 1
        if n_out >= max_tokens:
            break
        k = policy.next(nxt, max_tokens - n_out)
        if k is not None:
            passes += 1
            steps += cost[k] if k < len(cost) else 5.0 + 0.31 * k
            drafted += k - 1
        else:
            chosen += 1
    return passes, steps, drafted, chosen


def main():
    args = sys.argv[1:]
    cost = COST
    max_tokens = 120
    if "--cost" in args:
        i = args.index("--cost")
        cost = [0.0] + [float(x) for x in args[i + 1].split(",")]
        del args[i : i + 2]
    if "-n" in args:
        i = args.index("-n")
        max_tokens = int(args[i + 1])
        del args[i : i + 2]
    d = args[0]
    files = sorted(f for f in os.listdir(d) if f.endswith(".err"))
    pols = {
        "current": lambda p: Current(p),
        "gain": lambda p: Gain(p),
    }
    print(f"{'prompt':<22}" + "".join(f"{name:>22}" for name in pols))
    logs = {name: [] for name in pols}
    for f in files:
        run = load(os.path.join(d, f))
        if run is None:
            continue
        prompt, out = run
        plain = max(0, min(len(out), max_tokens - 1))
        row = f"{f[:-4]:<22}"
        for name, mk in pols.items():
            passes, steps, drafted, chosen = replay(mk(prompt), out, max_tokens, cost)
            est = plain / steps if steps else 1.0
            logs[name].append(math.log(est))
            row += f"{est:>8.3f} {chosen:>4}/{drafted:<4} p{passes:<3}"
        print(row)
    print(f"{'geomean':<22}" + "".join(f"{math.exp(sum(v) / len(v)):>8.3f}{'':>14}" for v in logs.values()))


if __name__ == "__main__":
    main()
