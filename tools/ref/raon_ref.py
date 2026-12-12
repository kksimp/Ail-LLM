"""Raon-1 mini (raon1) in float64, as llama.cpp's graph computes it (src/models/raon1-mini.cpp).
The reference for src/llm/raon.ail.

Kimi K3's layers (kimik3_ref.py: delta attention where `head_count_kv` is 0, else latent attention
with no rotation and an output gate; SiTU MLPs and experts) with these differences:
- Raon delta attention (RDA): the values after their convolution are times
  `exp(softplus(-b) - softplus(-(b + d)))`, b = `ssm_beta` and d = `ssm_rda` of the normed input
  (one a head); the queries and keys are L2-normed with `max(|x|, 1e-6)`.
- The latent norms use `attention.latent_norm_rms_epsilon`.
- The experts run at full width; the shared expert is SiTU too; weights over `sum + 1e-20`.
- `hyper_connection.count` streams: each sublayer reads `sum pre_i x_i` and writes stream d as
  `post_d * out + sum_s C[s][d] x_s`, from `m = hc_*_fn . flat / sqrt(mean(flat^2) + eps)`:
  pre = sigmoid(m_pre * a0 + b), post = magnitude * sigmoid(m_post * a1 + b),
  E = H Z H^T (Z the (hc-1)^2 coordinates `m_z * a2 + b` by columns, H the Helmert basis),
  rho = 1 + max(0, max(-E / B)), B = I/2 + 1/(2 hc), C = I + sigmoid(a3) (B + E / rho - I).
  The output norm reads the streams' mean."""
import numpy as np

from gguf_ref import dequant, read_gguf
from kimik3_ref import KimiK3Model


class RaonModel(KimiK3Model):
    def __init__(self, path):
        super().__init__(path)
        data, meta, t = read_gguf(path)
        arch = meta["general.architecture"]
        g = lambda k, d=None: meta.get(f"{arch}.{k}", d)
        vec = lambda name: dequant(data, t[name]).astype(np.float64).reshape(-1)
        from gguf_ref import GModel
        get = lambda name: GModel.cached(path, data, t[name]).astype(np.float64)
        self.hc = g("hyper_connection.count")
        self.heps = float(g("hyper_connection.epsilon"))
        self.mag = float(g("hyper_connection.magnitude"))
        self.leps = float(g("attention.latent_norm_rms_epsilon", self.eps))
        hc, nm = self.hc, self.hc - 1
        self.H = np.array([[(1.0 if i <= j else (-(j + 1.0) if i == j + 1 else 0.0)) / np.sqrt((j + 1) * (j + 2))
                            for j in range(nm)] for i in range(hc)])
        self.B = 0.5 * np.eye(hc) + 0.5 / hc
        for i, L in enumerate(self.L):
            p = f"blk.{i}"
            L["maps"] = [(get(f"{p}.hc_{s}_fn.weight"), vec(f"{p}.hc_{s}_base.weight"),
                          vec(f"{p}.hc_{s}_scale.weight")) for s in ("attn", "ffn")]
            if L["kda"]:
                L["rda"] = get(f"{p}.ssm_rda.weight")

    def hc_pre(self, xs, maps):
        fn, base, sc = maps
        hc, nm = self.hc, self.hc - 1
        flat = np.concatenate(xs)
        m = (fn @ flat) / np.sqrt(np.mean(flat * flat) + self.heps)
        sig = lambda v: 1.0 / (1.0 + np.exp(-v))
        pre = sig(m[:hc] * sc[0] + base[:hc])
        post = self.mag * sig(m[hc:2 * hc] * sc[1] + base[hc:2 * hc])
        z = (m[2 * hc:] * sc[2] + base[2 * hc:]).reshape(nm, nm).T  # Z[r][c] = flat[r + c * nm]
        E = self.H @ z @ self.H.T
        rho = 1.0 + max(0.0, np.max(-E / self.B))
        C = np.eye(hc) + sig(sc[3]) * (self.B + E / rho - np.eye(hc))
        cur = sum(pre[h] * xs[h] for h in range(hc))
        return cur, post, C

    def hc_post(self, y, xs, post, C):
        # ggml's comb[dst + src * hc] is E's [src][dst].
        return [post[d] * y + sum(C[s, d] * xs[s] for s in range(self.hc)) for d in range(self.hc)]

    def rms_eps(self, x, w, eps):
        return x / np.sqrt(np.mean(x * x) + eps) * w

    def kda(self, L, h):
        nh, hk = self.nh, self.hk
        cs = []
        for j, W in enumerate((L["q"], L["k"], L["v"])):
            L["hist"][j].append(W @ h)
            w = L["conv"][j]
            dc = w.shape[1]
            c = np.zeros(nh * hk)
            for k in range(dc):
                idx = len(L["hist"][j]) - dc + k
                if idx >= 0:
                    c = c + L["hist"][j][idx] * w[:, k]
            cs.append(c / (1.0 + np.exp(-c)))
        x = L["fb"] @ (L["fa"] @ h) + L["dt"]
        if self.lb != 0.0:
            gate = self.lb / (1.0 + np.exp(x.reshape(nh, hk) * L["a"][:, None]))
        else:
            gate = -np.logaddexp(0.0, x.reshape(nh, hk) * -L["a"][:, None])
        b = L["beta"] @ h
        d = L["rda"] @ h
        sp = lambda v: np.logaddexp(0.0, v)
        vs = np.exp(sp(-b) - sp(-(b + d)))
        beta = 1.0 / (1.0 + np.exp(-b))
        z = L["g"] @ h
        l2 = lambda v: v / max(np.sqrt(np.sum(v * v)), 1e-6)
        out = np.empty((nh, hk))
        for hh in range(nh):
            q = l2(cs[0][hh * hk:(hh + 1) * hk])
            k = l2(cs[1][hh * hk:(hh + 1) * hk])
            v = cs[2][hh * hk:(hh + 1) * hk] * vs[hh]
            S = L["S"][hh] * np.exp(gate[hh])
            S = S + np.outer((v - S @ k) * beta[hh], k)
            L["S"][hh] = S
            o = S @ q / np.sqrt(hk)
            zz = z[hh * hk:(hh + 1) * hk]
            out[hh] = self.rms(o, L["norm"]) / (1.0 + np.exp(-zz))
        return L["o"] @ out.reshape(-1)

    def mla(self, L, h):
        nh, rank, rope = self.nh, self.rank, self.rope
        qr = self.rms_eps(L["qa"] @ h, L["qan"], self.leps)
        q = (L["qb"] @ qr).reshape(nh, -1)
        nope = q.shape[1] - rope
        kva = L["kva"] @ h
        c = self.rms_eps(kva[:rank], L["kvn"], self.leps)
        L["keys"].append((c, kva[rank:rank + rope]))
        keys = L["keys"]
        out = []
        for hh in range(nh):
            qa = L["kb"][hh] @ q[hh, :nope]
            sc = np.array([(qa @ cc + q[hh, nope:] @ pe) * self.kq for cc, pe in keys])
            e = np.exp(sc - sc.max())
            pr = e / e.sum()
            lat = sum(pr[j] * keys[j][0] for j in range(len(pr)))
            out.append(L["vb"][hh] @ lat)
        att = np.concatenate(out)
        att = att / (1.0 + np.exp(-(L["gate"] @ h)))
        return L["o"] @ att

    def moe(self, L, h):
        lg = L["router"] @ h
        probs = 1.0 / (1.0 + np.exp(-lg)) if self.gating == 2 else np.exp(lg - lg.max()) / np.exp(lg - lg.max()).sum()
        sel = probs + L["probs_b"] if L["probs_b"] is not None else probs
        ids = sorted(range(len(sel)), key=lambda e: (-sel[e], e))[:self.used]
        w = np.array([probs[e] for e in ids])
        if self.norm_w:
            w = w / (w.sum() + 1e-20)
        if self.scale and self.scale != 1.0:
            w = w * self.scale
        y = np.zeros(len(h))
        for j, e in enumerate(ids):
            wg, wu, wd = (self.expert(info, e) for info in L["exps"])
            y += w[j] * (wd @ self.situ(wg @ h, wu @ h))
        if L["sh"][0] is not None:
            y = y + L["sh"][2] @ self.situ(L["sh"][0] @ h, L["sh"][1] @ h)
        return y

    def step(self, tok, pos):
        from gguf_ref import dequant_rows
        x = dequant_rows(self.data, self.embed_t, tok, tok + 1).astype(np.float64).reshape(-1)
        xs = [x.copy() for _ in range(self.hc)]
        for L in self.L:
            cur, post, C = self.hc_pre(xs, L["maps"][0])
            h = self.rms(cur, L["an"])
            a = self.kda(L, h) if L["kda"] else self.mla(L, h)
            xs = self.hc_post(a, xs, post, C)
            cur, post, C = self.hc_pre(xs, L["maps"][1])
            h2 = self.rms(cur, L["fn"])
            if L["dense"] is not None:
                gt, u, dn = L["dense"]
                f = dn @ self.situ(gt @ h2, u @ h2)
            else:
                f = self.moe(L, h2)
            xs = self.hc_post(f, xs, post, C)
        return self.head @ self.rms(sum(xs) / self.hc, self.out_norm)
