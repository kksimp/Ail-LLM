#!/usr/bin/env python3
"""Replays recorded greedy runs against draft predictors and pass schedules.

A pass over the weights feeds the token the model just chose (certain) and up
to K-1 drafted tokens; the model's own choice after each fed token is exact,
so the drafts that match are kept and the output never changes. What a draft
policy changes is only the number of passes and their width. This tool takes
the ids of real greedy runs (tools/replay/record.sh) and counts, for each
policy, the passes and their cost in single steps from a measured cost table
(cost[k-1] = a pass of k tokens, in steps). No model runs here, so the result
does not depend on the machine's load.

    tools/replay/replay.py RUNS.jsonl [--cost exact|act8|act8-16|wall|1,1.7,...]
                           [--stats] [--per-run] [--hypo]

Policies:
  none          one token a pass
  shipped       spec.ail today: longest repeat of 3 to 12 tokens, most recent,
                copy K-1 tokens, pause 16 tokens after a pass that kept under
                a quarter
  chain mN      the same repeat lookup with the shortest match N, no pause
  gated chain   the repeat chain cut to the length with the best expected
                tokens - rate * cost, from acceptance by match length measured
                on the other runs
  gated tree    several candidates for a position, each with its own chain:
                nodes added best first by the chance their path is the true
                one, cut the same way
  shipped capN  the exact mode's rule with at most N drafts a pass (cost tables
                of 7 or more)
  m5 cap11 pause  spec.ail's rule for `--act 8`: shortest match 5, 11 drafts
  ramp from N   chain m3 drafting N tokens, twice as many after each pass kept
                whole, N again after a miss (cost tables of 7 or more only)
  resync M wN   chain m3, and for N passes after a draft was cut short with no
                new repeat: drafts from the old source under the edit
                hypotheses M (sub, ins, del), as branches of one pass
  + session     the same, with the other runs' text as extra history (a
                project's files, earlier answers)
  oracle k      the repeat chain, cut to exactly the tokens that will be kept
                (the best any schedule can do with this predictor)
  oracle        every draft right (the bound for K tokens a pass)
"""
import argparse
import json
import sys

COSTS = {
    # Measured, 4 cloud x86-64 cores, exact mode (three lanes a token).
    "exact": [1.0, 1.7, 2.2, 2.6, 2.8],
    # `--act 8`, a lane a token, in steps of that mode: `ail-llm blocks --act 8`
    # timed once on the same box (hidden states plus heads; heads of 4, 6, 7
    # between the timed ones, of 9 to 16 at 10 ms a token more; a width never
    # dearer than the next). One noisy reading: time it again before use.
    "act8": [1.0, 2.29, 3.01, 3.34, 3.74, 4.48, 4.56, 5.28],
    "act8-16": [1.0, 2.29, 3.01, 3.34, 3.74, 4.48, 4.56, 5.28, 5.35, 5.43, 5.51, 5.9, 6.31, 6.66, 7.34, 7.42],
    # A C kernel at the memory wall (docs/RESEARCH.md section 0): 1, 2, 3, 4
    # and 8 tokens measured, 5 to 7 on the line between.
    "wall": [1.0, 1.16, 1.28, 1.54, 1.77, 2.0, 2.23, 2.46],
}
MATCH_MAX = 12
SEP = -1


def candidates(h, min_n=1, max_n=MATCH_MAX, floor=0):
    """Tokens that followed earlier occurrences of the end of `h`: a list of
    (token, match length, index of the continuation), longest match first,
    then most recent. Only continuations at index >= `floor` count."""
    n_h = len(h)
    last = h[-1]
    best = {}
    for e in range(n_h - 2, -1, -1):
        if h[e] != last:
            continue
        n = 1
        while n < max_n and e - n >= 0 and h[e - n] == h[n_h - 1 - n] and h[e - n] != SEP:
            n += 1
        if n < min_n or e + 1 < floor:
            continue
        t = h[e + 1]
        if t == SEP:
            continue
        if t not in best or n > best[t][0]:
            best[t] = (n, e + 1)
    out = [(t, n, at) for t, (n, at) in best.items()]
    out.sort(key=lambda c: (-c[1], -c[2]))
    return out


def lookup_chain(h, k, min_n):
    """spec.ail's `lookup_draft`: the k tokens after the most recent longest
    repeat of at least `min_n` tokens. Returns (tokens, match length)."""
    c = candidates(h, min_n)
    if not c or k <= 0:
        return [], 0
    _, n, at = c[0]
    return [t for t in h[at : at + k] if t != SEP], n


class Sim:
    def __init__(self, cost):
        self.cost = cost
        self.kmax = len(cost)
        self.steps = 0.0
        self.passes = 0
        self.drafted = 0
        self.kept = 0
        self.tokens = 0
        self.width = [0] * (self.kmax + 1)

    def add(self, o):
        for f in ("steps", "passes", "drafted", "kept", "tokens"):
            setattr(self, f, getattr(self, f) + getattr(o, f))
        for i, w in enumerate(o.width):
            self.width[i] += w

    def rate(self):
        return self.tokens / self.steps if self.steps else 0.0


def simulate(run, cost, policy):
    """`policy(h, room)` returns the drafted nodes as a list of (parent index
    or -1 for the certain token, token). The run's first token comes from the
    prompt's logits; every later one needs a pass."""
    prompt, out = run["prompt"], run["out"]
    s = Sim(cost)
    s.tokens = len(out) - 1
    i = 0  # out[i] is chosen and not fed
    while i < len(out) - 1:
        h = policy.history(run, i)
        nodes = policy.draft(h, min(s.kmax - 1, len(out) - 2 - i))
        # Follow the true continuation down the tree.
        kept = 0
        cur = -1
        while i + 1 + kept < len(out):
            want = out[i + 1 + kept]
            nxt = next((j for j, (p, t) in enumerate(nodes) if p == cur and t == want), None)
            if nxt is None:
                break
            kept += 1
            cur = nxt
        policy.result(len(nodes), kept)
        s.steps += cost[len(nodes)]
        s.width[len(nodes) + 1] += 1
        s.passes += 1
        s.drafted += len(nodes)
        s.kept += kept
        i += 1 + kept
    return s


class Policy:
    session = None

    def history(self, run, i):
        h = run["prompt"] + run["out"][: i + 1]
        if self.session is not None:
            return self.session[run["name"]] + [SEP] + h
        return h

    def result(self, drafted, kept):
        pass


class NoDraft(Policy):
    def draft(self, h, room):
        return []


class Chain(Policy):
    def __init__(self, min_n, pause=False, cap=1000):
        self.min_n = min_n
        self.cap = cap
        self.pause_rule = pause
        self.pause = 0

    def draft(self, h, room):
        if self.pause_rule and self.pause > 0:
            self.pause -= 1
            return []
        toks, _ = lookup_chain(h, min(room, self.cap), self.min_n)
        return [(j - 1, t) for j, t in enumerate(toks)]

    def result(self, drafted, kept):
        # spec.ail: a pass that kept under a quarter sets the pause to 16, and
        # `Spec.next` counts it down once before every later pass, the next
        # one included: 15 passes without a lookup.
        if self.pause_rule and drafted > 0 and kept * 4 < drafted:
            self.pause = 15


class Ramp(Policy):
    """Chain m3 that drafts `first` tokens, doubles after a pass kept whole
    (up to the pass's room) and goes back to `first` after a miss."""

    def __init__(self, first, min_n=3):
        self.first = first
        self.size = first
        self.min_n = min_n

    def draft(self, h, room):
        toks, _ = lookup_chain(h, min(room, self.size), self.min_n)
        return [(j - 1, t) for j, t in enumerate(toks)]

    def result(self, drafted, kept):
        if drafted > 0:
            self.size = self.size * 2 if kept == drafted else self.first


class Resync(Policy):
    """The repeat chain, and after a draft is cut short at source index s (the
    model wrote something else there), while no repeat of 3 is found again,
    for `window` passes: draft from the source as if the model had replaced
    one token (`sub`: from s+1), inserted tokens (`ins`: from s) or dropped
    one (`del`: from s+2). Several modes share the pass as branches."""

    def __init__(self, modes, window, min_n=3):
        self.modes = modes
        self.window = window
        self.min_n = min_n
        self.src = -1
        self.age = 0
        self.at = -1
        self.tried = 0
        self.tried_kept = 0
        self.fallback = False

    def draft(self, h, room):
        self.fallback = False
        c = candidates(h, self.min_n)
        if c and room > 0:
            self.at = c[0][2]
            toks = [t for t in h[self.at : self.at + room] if t != SEP]
            return [(j - 1, t) for j, t in enumerate(toks)]
        self.at = -1
        if self.src < 0 or self.age >= self.window or room <= 0:
            return []
        self.fallback = True
        nodes = []
        share = room // len(self.modes)
        for mode in self.modes:
            a = self.src + {"sub": 1, "ins": 0, "del": 2}[mode]
            parent = -1
            for t in h[a : a + share]:
                if t == SEP:
                    break
                nodes.append((parent, t))
                parent = len(nodes) - 1
        return nodes

    def result(self, drafted, kept):
        if self.fallback:
            self.age += 1
            self.tried += 1
            self.tried_kept += kept
            if kept > 0:
                # Back on the source: the next lookup finds it or we go on.
                self.src = -1
        elif drafted > 0:
            if kept < drafted:
                self.src = self.at + kept
                self.age = 0
            else:
                self.src = -1
        else:
            self.age += 1


class Hypo(Policy):
    """Chain m3 where a repeat is found; elsewhere an imagined drafter whose
    every token is the model's with chance `q` (given the ones before were).
    Its draft length is the one with the best expected tokens a step for
    `q`; a drafted token costs `price` steps to produce."""

    def __init__(self, q, cost, price, seed):
        import random

        self.q = q
        self.rng = random.Random(seed)
        self.future = None
        self.extra = 0.0
        self.price = price
        best = (1.0, 0)
        for d in range(1, len(cost)):
            e = sum(q**j for j in range(d + 1)) / (cost[d] + price * d)
            if e > best[0]:
                best = (e, d)
        self.depth = best[1]

    def history(self, run, i):
        self.future = run["out"][i + 1 :]
        return Policy.history(self, run, i)

    def draft(self, h, room):
        toks, _ = lookup_chain(h, room, 3)
        if toks:
            return [(j - 1, t) for j, t in enumerate(toks)]
        nodes = []
        ok = True
        for j in range(min(self.depth, room, len(self.future))):
            ok = ok and self.rng.random() < self.q
            nodes.append((j - 1, self.future[j] if ok else SEP))
        self.extra += self.price * len(nodes)
        return nodes


class OracleK(Policy):
    """The repeat chain cut to what will be kept: needs the future."""

    def __init__(self, min_n=1):
        self.min_n = min_n
        self.future = None

    def history(self, run, i):
        self.future = run["out"][i + 1 :]
        return Policy.history(self, run, i)

    def draft(self, h, room):
        toks, _ = lookup_chain(h, room, self.min_n)
        k = 0
        while k < len(toks) and k < len(self.future) and toks[k] == self.future[k]:
            k += 1
        return [(j - 1, t) for j, t in enumerate(toks[:k])]


class Oracle(Policy):
    def history(self, run, i):
        return run["out"][i + 1 :]

    def draft(self, h, room):
        return [(j - 1, t) for j, t in enumerate(h[:room])]


def bucket(n):
    return n if n <= 6 else (8 if n <= 9 else 12)


class Calib:
    """How often the rank-r candidate with match length n is the model's
    token, counted where the history is the true one."""

    def __init__(self):
        self.hit = {}
        self.all = {}

    def learn(self, run, session=None):
        prompt, out = run["prompt"], run["out"]
        pre = (session + [SEP]) if session is not None else []
        for i in range(len(out) - 1):
            h = pre + prompt + out[: i + 1]
            for r, (t, n, _) in enumerate(candidates(h)[:3]):
                key = (bucket(n), r)
                self.all[key] = self.all.get(key, 0) + 1
                if t == out[i + 1]:
                    self.hit[key] = self.hit.get(key, 0) + 1

    def p(self, n, r):
        key = (bucket(n), min(r, 2))
        a = self.all.get(key, 0)
        # One imagined miss keeps a thin cell from claiming certainty.
        return self.hit.get(key, 0) / (a + 1.0)

    def table(self):
        rows = []
        for key in sorted(self.all):
            rows.append((key[0], key[1], self.hit.get(key, 0), self.all[key]))
        return rows


class Gated(Policy):
    """Best-first nodes by path probability, cut where expected tokens minus
    `lam` times cost is greatest. `branch` candidates a node at most."""

    def __init__(self, calib, cost, lam, branch):
        self.calib = calib
        self.cost = cost
        self.lam = lam
        self.branch = branch

    def draft(self, h, room):
        if room <= 0:
            return []
        nodes = []  # (parent, token)
        probs = []
        # frontier entries: (path probability, parent index, token, history)
        frontier = []

        def expand(parent, hist, p_path):
            for r, (t, n, _) in enumerate(candidates(hist)[: self.branch]):
                frontier.append((p_path * self.calib.p(n, r), parent, t, hist))

        expand(-1, h, 1.0)
        while frontier and len(nodes) < room:
            frontier.sort(key=lambda f: f[0])
            p, parent, t, hist = frontier.pop()
            if p <= 0.0:
                break
            nodes.append((parent, t))
            probs.append(p)
            expand(len(nodes) - 1, hist + [t], p)
        best_k, best_v, acc = 0, 1.0 - self.lam * self.cost[0], 1.0
        for k in range(1, len(nodes) + 1):
            acc += probs[k - 1]
            v = acc - self.lam * self.cost[k]
            if v > best_v:
                best_k, best_v = k, v
        # A prefix of best-first order is closed under parents.
        return nodes[:best_k]


def run_policy(runs, cost, make):
    total = Sim(cost)
    per = {}
    for r in runs:
        s = simulate(r, cost, make(r))
        per[r["name"]] = s
        total.add(s)
    return total, per


def gated(runs, cost, branch, sessions):
    """Leave-one-out calibration; the rate `lam` by fixed point over all runs."""
    cal = {}
    for r in runs:
        c = Calib()
        for o in runs:
            if o["name"] == r["name"]:
                continue
            sess = None
            if sessions is not None:
                sess = [t for x in runs if x["name"] not in (o["name"], r["name"]) for t in x["prompt"] + x["out"] + [SEP]]
            c.learn(o, sess)
        cal[r["name"]] = c
    lam = 1.0
    res = None
    for _ in range(6):

        def make(r, lam=lam):
            p = Gated(cal[r["name"]], cost, lam, branch)
            p.session = sessions
            return p

        res = run_policy(runs, cost, make)
        new = res[0].rate()
        if abs(new - lam) < 0.002:
            break
        lam = new
    return res, cal


def kind(name):
    return name.split("-")[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("--cost", default="exact")
    ap.add_argument("--stats", action="store_true", help="print the acceptance table by match length and rank")
    ap.add_argument("--per-run", action="store_true")
    ap.add_argument("--hypo", action="store_true", help="sweep an imagined drafter's accuracy and price")
    a = ap.parse_args()
    cost = COSTS[a.cost] if a.cost in COSTS else [float(x) for x in a.cost.split(",")]
    runs = [json.loads(line) for line in open(a.runs) if line.strip()]
    runs = [r for r in runs if len(r.get("out", [])) > 2]
    sessions = {
        r["name"]: [t for o in runs if o["name"] != r["name"] for t in o["prompt"] + o["out"] + [SEP]]
        for r in runs
    }

    def with_session(p):
        p.session = sessions
        return p

    rows = [
        ("none", run_policy(runs, cost, lambda r: NoDraft())),
        ("shipped (m3, pause)", run_policy(runs, cost, lambda r: Chain(3, pause=True))),
    ]
    for m in (1, 2, 3, 4, 6, 8):
        rows.append((f"chain m{m}", run_policy(runs, cost, lambda r, m=m: Chain(m))))
    if len(cost) > 6:
        for cap in (4, 7, 11):
            if cap < len(cost) - 1:
                rows.append((f"shipped cap{cap}", run_policy(runs, cost, lambda r, cap=cap: Chain(3, pause=True, cap=cap))))
        if len(cost) > 11:
            rows.append(("m5 cap11 pause", run_policy(runs, cost, lambda r: Chain(5, pause=True, cap=11))))
        for first in (2, 4):
            rows.append((f"ramp from {first}", run_policy(runs, cost, lambda r, first=first: Ramp(first))))
    for modes, w in ((("sub",), 1), (("sub",), 3), (("ins",), 3), (("sub", "ins"), 1), (("sub", "ins"), 3), (("sub", "ins"), 6)):
        rows.append((f"resync {'+'.join(modes)} w{w}", run_policy(runs, cost, lambda r, modes=modes, w=w: Resync(modes, w))))
    g1, cal = gated(runs, cost, 1, None)
    rows.append(("gated chain", g1))
    rows.append(("gated tree b2", gated(runs, cost, 2, None)[0]))
    rows.append(("gated tree b3", gated(runs, cost, 3, None)[0]))
    rows.append(("chain m3 + session", run_policy(runs, cost, lambda r: with_session(Chain(3)))))
    rows.append(("gated chain + session", gated(runs, cost, 1, sessions)[0]))
    rows.append(("gated tree b3 + session", gated(runs, cost, 3, sessions)[0]))
    rows.append(("oracle k (m1)", run_policy(runs, cost, lambda r: OracleK(1))))
    rows.append(("oracle k (m1) + session", run_policy(runs, cost, lambda r: with_session(OracleK(1)))))
    rows.append(("oracle", run_policy(runs, cost, lambda r: Oracle())))

    kinds = sorted({kind(r["name"]) for r in runs})
    print(f"cost table ({a.cost}): {cost}")
    print(f"{len(runs)} runs, {sum(len(r['out']) for r in runs)} generated tokens")
    head = f"{'policy':26} {'speedup':>7} {'passes':>6} {'drafted':>7} {'kept':>5} {'kept%':>5}  " + " ".join(f"{k:>9}" for k in kinds)
    print(head)
    for name, (tot, per) in rows:
        by = []
        for k in kinds:
            s = Sim(cost)
            for r in runs:
                if kind(r["name"]) == k:
                    s.add(per[r["name"]])
            by.append(f"{s.rate():9.3f}")
        pct = f"{100 * tot.kept / tot.drafted:5.0f}" if tot.drafted else "    -"
        print(f"{name:26} {tot.rate():7.3f} {tot.passes:6d} {tot.drafted:7d} {tot.kept:5d} {pct}  " + " ".join(by))
        if a.per_run:
            for r in runs:
                s = per[r["name"]]
                print(f"    {r['name']:24} {s.rate():6.3f}  passes {s.passes:4d}  kept {s.kept}/{s.drafted}  widths {s.width[1:]}")
    if a.hypo:
        print("\nan imagined drafter where no repeat is found: speedup by its accuracy a token (q) and its price in steps a drafted token")
        print(f"{'q':>5} " + " ".join(f"{'price ' + str(pr):>11}" for pr in (0.0, 0.1, 0.2, 0.3)) + "   draft length at price 0")
        for q in (0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0):
            cells = []
            depth = 0
            for pr in (0.0, 0.1, 0.2, 0.3):
                tot = Sim(cost)
                extra = 0.0
                for r in runs:
                    pol = Hypo(q, cost, pr, r["name"])
                    tot.add(simulate(r, cost, pol))
                    extra += pol.extra
                    if pr == 0.0:
                        depth = pol.depth
                cells.append(f"{tot.tokens / (tot.steps + extra):11.3f}")
            print(f"{q:5.2f} " + " ".join(cells) + f"   {depth}")
    if a.stats:
        c = Calib()
        for r in runs:
            c.learn(r)
        print("\nacceptance where the history is true: match length (7-9 as 8, 10+ as 12), rank, right, cases")
        for n, r, hit, al in c.table():
            print(f"  n={n:2d} rank {r}: {hit:5d} of {al:5d} = {100 * hit / al:5.1f}%")
        # How far the best candidate's chain runs: tokens kept by depth.
        cover = sum(1 for r in runs for i in range(len(r["out"]) - 1) if candidates(r["prompt"] + r["out"][: i + 1]))
        n_tok = sum(len(r["out"]) - 1 for r in runs)
        print(f"positions with any candidate: {cover} of {n_tok}")


if __name__ == "__main__":
    sys.exit(main())
