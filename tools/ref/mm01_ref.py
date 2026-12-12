"""MiniMax-Text-01 (minimax-01) in float64, as llama.cpp's graph computes it
(src/models/minimax-01.cpp). The reference for src/llm/mm01.ail.

h = rms(x) attn_norm; x' = attention(h) + h * residual_scale; h2 = rms(x') ffn_norm;
out = experts(h2) + h2 * residual_scale. Experts: softmax router, the used experts' weights
divided by their sum, SwiGLU. Lightning layers (attention.recurrent_layers, else all but every
full_attention_interval-th): silu(attn_qkv h) gives each head's q, k, v (3 * head a row); the
head's state S (key feature x value feature) becomes S exp(-slope_h scale_l) + k v^T, the output
q S; heads RMS-normed together by attn_norm_2, times sigmoid(attn_gate h), attn_output.
slope_h = start^(h + 1), start = 2^-(2^-(log2 heads - 3)); scale_l = 1 - l / (layers - 1) + 1e-5.
Other layers: softmax attention, NEOX rotation of the first rope.dimension_count features."""
import numpy as np

from gguf_ref import dequant, dequant_rows, read_gguf, stop_ids


class Mm01Model:
    def __init__(self, path):
        from gguf_ref import GModel
        data, meta, t = read_gguf(path)
        self.data, self.t = data, t
        g = lambda k, d=None: meta.get(f"minimax-01.{k}", d)
        self.n_layers = g("block_count")
        self.dim, self.nh = g("embedding_length"), g("attention.head_count")
        self.nkv = g("attention.head_count_kv", self.nh)
        self.hd = g("attention.key_length", self.dim // self.nh)
        self.eps = g("attention.layer_norm_rms_epsilon")
        self.alpha = g("residual_scale", 1.0)
        self.used = g("expert_used_count")
        nr = g("rope.dimension_count", self.hd)
        self.inv = 1.0 / (g("rope.freq_base", 10000.0) ** (np.arange(nr // 2, dtype=np.float64) * 2.0 / nr))
        iv = g("full_attention_interval", 8)
        recr = g("attention.recurrent_layers", [int((i + 1) % iv != 0) for i in range(self.n_layers)])
        start = 2.0 ** (-(2.0 ** (-(np.log2(self.nh) - 3))))
        slopes = start ** np.arange(1, self.nh + 1, dtype=np.float64)
        get = lambda name: GModel.cached(path, data, t[name]).astype(np.float64)
        vec = lambda name: dequant(data, t[name]).astype(np.float64).reshape(-1)
        self.L = []
        for i in range(self.n_layers):
            p = f"blk.{i}"
            L = {"an": vec(f"{p}.attn_norm.weight"), "fn": vec(f"{p}.ffn_norm.weight"),
                 "o": get(f"{p}.attn_output.weight"), "router": get(f"{p}.ffn_gate_inp.weight"),
                 "exps": [t[f"{p}.ffn_{n}_exps.weight"] for n in ("gate", "up", "down")],
                 "recr": bool(recr[i])}
            if L["recr"]:
                L["qkv"], L["gate"] = get(f"{p}.attn_qkv.weight"), get(f"{p}.attn_gate.weight")
                L["n2"] = vec(f"{p}.attn_norm_2.weight")
                L["dec"] = np.exp(-slopes * (1.0 - i / max(self.n_layers - 1, 1) + 1e-5))
                L["S"] = np.zeros((self.nh, self.hd, self.hd))
            else:
                L["q"], L["k"], L["v"] = (get(f"{p}.attn_{n}.weight") for n in "qkv")
                L["K"], L["V"] = [], []
            self.L.append(L)
        self.embed_t = t["token_embd.weight"]
        self.out_norm = vec("output_norm.weight")
        self.head = get("output.weight" if "output.weight" in t else "token_embd.weight")
        self.cfg = {"eos_token_id": stop_ids(meta)}

    def rms(self, x, w):
        return x / np.sqrt(np.mean(x * x) + self.eps) * w

    def rope(self, x, pos):
        half = len(self.inv)
        c, s = np.cos(pos * self.inv), np.sin(pos * self.inv)
        a, b = x[:, :half].copy(), x[:, half:2 * half].copy()
        out = x.copy()
        out[:, :half] = a * c - b * s
        out[:, half:2 * half] = b * c + a * s
        return out

    def expert(self, info, e):
        cache = self.__dict__.setdefault("ecache", {})
        key = (info[2], e)
        if key not in cache:
            n = info[1][1]
            cache[key] = dequant_rows(self.data, info, e * n, (e + 1) * n).astype(np.float64)
        return cache[key]

    def moe(self, L, h):
        lg = L["router"] @ h
        pr = np.exp(lg - lg.max())
        pr = pr / pr.sum()
        ids = sorted(range(len(pr)), key=lambda e: (-pr[e], e))[:self.used]
        w = np.array([pr[e] for e in ids])
        w = w / w.sum()
        out = np.zeros(len(h))
        for j, e in enumerate(ids):
            wg, wu, wd = (self.expert(info, e) for info in L["exps"])
            gt = wg @ h
            out += w[j] * (wd @ (gt / (1.0 + np.exp(-gt)) * (wu @ h)))
        return out

    def lightning(self, L, h):
        nh, hd = self.nh, self.hd
        qkv = L["qkv"] @ h
        qkv = (qkv / (1.0 + np.exp(-qkv))).reshape(nh, 3, hd)
        o = np.empty((nh, hd))
        for hh in range(nh):
            q, k, v = qkv[hh]
            L["S"][hh] = L["S"][hh] * L["dec"][hh] + np.outer(k, v)
            o[hh] = q @ L["S"][hh]
        o = self.rms(o.reshape(-1), L["n2"]) / (1.0 + np.exp(-(L["gate"] @ h)))
        return L["o"] @ o

    def softmax_att(self, L, h, pos):
        nh, nkv, hd = self.nh, self.nkv, self.hd
        q = self.rope((L["q"] @ h).reshape(nh, hd), pos)
        L["K"].append(self.rope((L["k"] @ h).reshape(nkv, hd), pos))
        L["V"].append((L["v"] @ h).reshape(nkv, hd))
        K, V = np.stack(L["K"]), np.stack(L["V"])
        rep = nh // nkv
        out = np.empty((nh, hd))
        for hh in range(nh):
            sc = (K[:, hh // rep, :] @ q[hh]) / np.sqrt(hd)
            sc = np.exp(sc - sc.max())
            out[hh] = (sc / sc.sum()) @ V[:, hh // rep, :]
        return L["o"] @ out.reshape(-1)

    def step(self, tok, pos):
        x = dequant_rows(self.data, self.embed_t, tok, tok + 1).astype(np.float64).reshape(-1)
        for L in self.L:
            h = self.rms(x, L["an"])
            a = self.lightning(L, h) if L["recr"] else self.softmax_att(L, h, pos)
            x2 = a + h * self.alpha
            h2 = self.rms(x2, L["fn"])
            x = self.moe(L, h2) + h2 * self.alpha
        return self.head @ self.rms(x, self.out_norm)
