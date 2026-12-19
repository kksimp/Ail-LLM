"""How well can a MoE layer's experts be guessed one layer early? (Betelgeuse lane prefetch)

Runs the NumPy reference (gguf_ref.py) over token ids, teacher-forced, and at every MoE
layer T compares the experts T really picks with guesses made before T runs:

  prev    the experts T picked for the previous token (top-2k: the last two tokens')
  mid     T's router on T's FFN norm of layer T-1's residual before its FFN
          (known when layer T-1's experts start: a whole FFN and an attention of lead)
  midraw  T's router on layer T-1's normed FFN input as it is (no renorm)
  out     T's router on T's FFN norm of T's input residual (after T-1, before T's attention)
  out2    the same on layer T-1's input residual (two blocks of lead)

Recall@k = share of the k real experts inside the guess's top k; @2k inside its top 2k.
Usage: python3 prefetch_recall.py MODEL.gguf IDS_FILE [IDS_FILE...]  (ids space-separated)
"""
import sys

import numpy as np

import gguf_ref

PRED = ["prev", "mid", "midraw", "out", "out2"]


def ranking(M, v):
    """Experts in the order the router would pick them for input v (gguf_ref.moe_fwd)."""
    lg = M["router"] @ v
    if M["router_b"] is not None:
        lg = lg + M["router_b"]
    if M["gating"] == 1:
        e = np.exp(lg - lg.max())
        probs = e / e.sum()
    elif M["gating"] == 2:
        probs = 1.0 / (1.0 + np.exp(-lg))
    else:
        probs = lg
    base = lg if M["sel_logits"] else probs
    sel = base + M["sel_b"] if M["sel_b"] is not None else base
    if M["groups"] > 1:
        per = len(sel) // M["groups"]
        gs = [sum(sorted(sel[k * per:(k + 1) * per])[-2:]) for k in range(M["groups"])]
        keep = sorted(range(M["groups"]), key=lambda k: (-gs[k], k))[:M["groups_used"]]
        sel = np.array([sel[e] if e // per in keep else -np.inf for e in range(len(sel))])
    return sorted(range(len(sel)), key=lambda e: (-sel[e], e))


def main():
    path = sys.argv[1]
    m = gguf_ref.GModel(path)
    layers = m.layers
    nl = len(layers)
    ln1 = {id(L["ln1"]): i for i, L in enumerate(layers) if L["ln1"] is not None}
    ln2 = {id(L["ln2"]): i for i, L in enumerate(layers) if L["ln2"] is not None}
    moe_of = {id(L["moe"]): i for i, L in enumerate(layers) if L["moe"] is not None}
    k = next(L["moe"]["used"] for L in layers if L["moe"] is not None)
    rec = {}
    orig_norm, orig_moe = m.norm, m.moe_fwd

    def norm(x, w, b=None):
        if id(w) in ln1:
            rec.setdefault("x_in", {})[ln1[id(w)]] = x.copy()
        if id(w) in ln2:
            rec.setdefault("x_mid", {})[ln2[id(w)]] = x.copy()
        return orig_norm(x, w, b)

    def moe_fwd(M, h, x0):
        i = moe_of[id(M)]
        v = x0 if M["router_raw"] else h
        rec.setdefault("h", {})[i] = h.copy()
        rec.setdefault("ids", {})[i] = ranking(M, v)[:k]
        return orig_moe(M, h, x0)

    m.norm, m.moe_fwd = norm, moe_fwd

    def ffn_in(T, x):
        L = layers[T]
        return orig_norm(x, L["ln2"], L["ln2b"])

    # hits[pred][T] = [sum@k, sum@2k, count]
    hits = {p: {} for p in PRED}
    for f in sys.argv[2:]:
        ids = [int(t) for t in open(f).read().split()]
        m2 = gguf_ref.GModel(path) if f != sys.argv[2] else None
        if m2 is not None:
            # A fresh cache for each text; keep the hooks.
            m.__dict__.update({kk: vv for kk, vv in m2.__dict__.items() if kk not in ("norm", "moe_fwd")})
            layers = m.layers
            ln1.clear(); ln1.update({id(L["ln1"]): i for i, L in enumerate(layers) if L["ln1"] is not None})
            ln2.clear(); ln2.update({id(L["ln2"]): i for i, L in enumerate(layers) if L["ln2"] is not None})
            moe_of.clear(); moe_of.update({id(L["moe"]): i for i, L in enumerate(layers) if L["moe"] is not None})
            del m2
        hist = []
        for pos, tok in enumerate(ids):
            rec.clear()
            m.step(tok, pos)
            for T in range(1, nl):
                M = layers[T]["moe"]
                if M is None or M["router_raw"] or layers[T]["ln2"] is None:
                    continue
                true = set(rec["ids"][T])
                g = {}
                if hist and T in hist[-1]:
                    a = hist[-1][T]
                    b = hist[-2][T] if len(hist) > 1 else []
                    g["prev"] = (a, list(dict.fromkeys(a + b)))
                if (T - 1) in rec.get("x_mid", {}):
                    r = ranking(M, ffn_in(T, rec["x_mid"][T - 1]))
                    g["mid"] = (r[:k], r[:2 * k])
                if (T - 1) in rec.get("h", {}):
                    r = ranking(M, rec["h"][T - 1])
                    g["midraw"] = (r[:k], r[:2 * k])
                if T in rec.get("x_in", {}):
                    r = ranking(M, ffn_in(T, rec["x_in"][T]))
                    g["out"] = (r[:k], r[:2 * k])
                if (T - 1) in rec.get("x_in", {}):
                    r = ranking(M, ffn_in(T, rec["x_in"][T - 1]))
                    g["out2"] = (r[:k], r[:2 * k])
                for p, (gk, g2) in g.items():
                    s = hits[p].setdefault(T, [0.0, 0.0, 0])
                    s[0] += len(true & set(gk)) / k
                    s[1] += len(true & set(g2)) / k
                    s[2] += 1
            hist.append({T: list(v) for T, v in rec["ids"].items()})
            if pos % 50 == 0:
                print(f"# {f} pos {pos}", file=sys.stderr, flush=True)
    print(f"model {path.split('/')[-1]} layers {nl} experts {len(layers[-1]['moe']['router']) if layers[-1]['moe'] else '?'} k {k}")
    print("pred    " + " ".join(f"{'@k':>6} {'@2k':>6}" for _ in [0]) + "   per layer @k (first..last)")
    for p in PRED:
        tot = [0.0, 0.0, 0]
        per = []
        for T in sorted(hits[p]):
            s = hits[p][T]
            tot = [tot[0] + s[0], tot[1] + s[1], tot[2] + s[2]]
            per.append(f"{s[0] / s[2]:.2f}")
        if tot[2]:
            print(f"{p:7} {tot[0] / tot[2]:6.3f} {tot[1] / tot[2]:6.3f}   {' '.join(per)}")


if __name__ == "__main__":
    main()
