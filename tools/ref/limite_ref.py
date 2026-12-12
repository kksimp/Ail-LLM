"""Limite's decoders in float64, as llama.cpp's limite graph computes them (src/models/limite.cpp):
RMSNorms without weights, value embeddings with a gate a key and value head, q and k normed and
rotated on the window layers only, exclusive self attention (XSA), a sigmoid output gate a head,
learned residual scales, the dense cross-layer connections (MUDD) and the sigmoid cap of the
logits. The reference for src/llm/limite.ail."""
from math import erf

import numpy as np

from gguf_ref import GModel, dequant, dequant_rows, read_gguf


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class LimModel(GModel):
    def __init__(self, path):
        super().__init__(path)
        data, meta, t = read_gguf(path)
        self.data, self.t = data, t
        g = lambda k, d=None: meta.get(f"limite.{k}", d)
        f64 = lambda name: dequant(data, t[name]).astype(np.float64)
        opt = lambda name: f64(name) if name in t else None
        nt = g("mudd.tap_count", 0)
        idx = g("mudd.tap_indices", [])
        self.xsa_eps = g("attention.xsa_epsilon", 0.0)
        self.cap = g("final_logit_sigmoid_capping")
        self.g = []
        for i in range(self.n_layers):
            p = f"blk.{i}"
            taps = list(idx[i * nt:(i + 1) * nt]) if nt and len(idx) >= (i + 1) * nt and idx[i * nt] >= 0 else []
            G = {"ve_gate": opt(f"{p}.attn_ve_gate.weight"), "gate": opt(f"{p}.attn_gate.weight"),
                 "xsa": opt(f"{p}.attn_xsa_alpha.weight"),
                 "ares": f64(f"{p}.attn_resid_scale.weight")[0], "fres": f64(f"{p}.ffn_resid_scale.weight")[0],
                 "taps": taps}
            if taps:
                G.update({"down": f64(f"{p}.mudd_down.weight"), "up": f64(f"{p}.mudd_up.weight"),
                          "b": f64(f"{p}.mudd_up.bias")})
            self.g.append(G)

    def plain(self, x):
        return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + self.eps)

    def step(self, tok, pos):
        hd, nh, nkv = self.hd, self.n_heads, self.n_kv
        ve = dequant_rows(self.data, self.t["value_embd.weight"], tok, tok + 1)[0].astype(np.float64).reshape(nkv, hd)
        x = self.plain(dequant_rows(self.data, self.t["token_embd.weight"], tok, tok + 1)[0].astype(np.float64))
        hist = []
        for i, L in enumerate(self.layers):
            G = self.g[i]
            hist.append(x)
            cur, resid = x, x
            if G["taps"]:
                w = G["down"] @ self.plain(x)
                w = np.array([0.5 * v * (1.0 + erf(v / np.sqrt(2.0))) for v in w])
                w = G["up"] @ w + G["b"]
                n = len(G["taps"])
                cur = sum(w[j] * hist[t] for j, t in enumerate(G["taps"]))
                resid = sum(w[n + j] * hist[t] for j, t in enumerate(G["taps"]))
            a = self.plain(cur)
            q = (L["q_proj"] @ a).reshape(nh, hd)
            k = (L["k_proj"] @ a).reshape(nkv, hd)
            v = (L["v_proj"] @ a).reshape(nkv, hd)
            if G["ve_gate"] is not None:
                v = v + ve * sigmoid(G["ve_gate"] @ a)[:, None]
            q, k = self.plain(q), self.plain(k)
            if self.rope_on[i]:
                q, k = self.rope_at(q, pos, self.inv, 1.0), self.rope_at(k, pos, self.inv, 1.0)
            self.k[i].append(k)
            self.v[i].append(v)
            K, V = np.stack(self.k[i]), np.stack(self.v[i])
            start = max(0, pos + 1 - self.swa[i]) if self.swa[i] else 0
            rep = nh // nkv
            out = np.empty((nh, hd))
            for h in range(nh):
                sc = (K[start:, h // rep, :] @ q[h]) * self.scale
                sc = np.exp(sc - sc.max())
                out[h] = (sc / sc.sum()) @ V[start:, h // rep, :]
            if G["xsa"] is not None:
                for h in range(nh):
                    vn = v[h // rep] / max(np.sqrt(np.sum(v[h // rep] ** 2)), self.xsa_eps)
                    out[h] = out[h] - vn * (out[h] @ vn) * G["xsa"][h]
            if G["gate"] is not None:
                out = out * sigmoid(G["gate"] @ a)[:, None]
            ao = resid * G["ares"] + L["o_proj"] @ out.reshape(-1)
            h2 = self.plain(ao)
            gt = L["gate_proj"] @ h2
            x = ao * G["fres"] + L["down_proj"] @ (gt * sigmoid(gt) * (L["up_proj"] @ h2))
        x = self.plain(x)
        y = np.concatenate([self.head[r:r + 16384].astype(np.float64) @ x for r in range(0, len(self.head), 16384)])
        if self.cap and self.cap[0] and self.cap[2]:
            y = self.cap[0] * sigmoid((y + self.cap[1]) / self.cap[2])
        return y
