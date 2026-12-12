"""ZAYA1 in float64, as llama.cpp's zaya1 graph computes it (src/models/zaya1.cpp): convolved
attention (CCA: the raw queries and keys through a depthwise convolution of two taps over time,
then a grouped one of two taps a head, plus a residual mean of the raw heads; L2-normed to
sqrt(head_dim), the keys times a temperature a key head, then NEOX rope), two value heads (the
token's and the previous token's), learned residual scales, and one routed expert a token chosen
by a small MLP router (whose input carries over from layer to layer) with a skip class. The
reference for src/llm/zaya.ail. The experts are dequantized a row block at a time (only the one
a token picks)."""
import numpy as np

from gguf_ref import dequant, dequant_rows, read_gguf


def gelu_erf(x):
    from math import erf
    return 0.5 * x * (1.0 + np.vectorize(erf)(x / np.sqrt(2.0)))


class ZayaModel:
    def __init__(self, path):
        from gguf_ref import GModel
        data, meta, t = read_gguf(path)
        self.data, self.t = data, t
        g = lambda k, d=None: meta.get(f"zaya1.{k}", d)
        self.nl, self.dim = g("block_count"), g("embedding_length")
        self.nh, self.nkv = g("attention.head_count"), g("attention.head_count_kv")
        self.hd = g("attention.key_length", self.dim // self.nh)
        self.eps = g("attention.layer_norm_rms_epsilon")
        self.ne = g("expert_count")
        self.ffe = g("expert_feed_forward_length")
        nr = g("rope.dimension_count", self.hd)
        self.inv = 1.0 / (g("rope.freq_base", 10000.0) ** (np.arange(nr // 2, dtype=np.float64) * 2.0 / nr))
        get = lambda name: GModel.cached(path, data, t[name])
        vec = lambda name: dequant(data, t[name]).astype(np.float64) if name in t else None
        self.in_s, self.in_b = vec("res_scale_in.weight"), vec("res_scale_in.bias")
        self.L = []
        for i in range(self.nl):
            p = f"blk.{i}"
            L = {k: get(f"{p}.{n}.weight") for k, n in (
                ("q", "attn_q"), ("k", "attn_k"), ("v", "attn_v"), ("o", "attn_output"),
                ("r_in", "ffn_gate_inp"), ("fc1", "ffn_router_fc1"), ("fc2", "ffn_router_fc2"),
                ("r_out", "ffn_router_out"))}
            for k, n in (("an", "attn_norm.weight"), ("fn", "ffn_norm.weight"), ("cw", "ssm_conv1d.weight"),
                         ("cb", "ssm_conv1d.bias"), ("gb", "cca_conv_grp.bias"), ("temp", "cca_temp.weight"),
                         ("a_hs", "attn_res_scale_hs.weight"), ("a_rs", "attn_resid_scale.weight"),
                         ("a_rb", "attn_resid_scale.bias"), ("f_hs", "ffn_res_scale_hs.weight"),
                         ("f_rs", "ffn_resid_scale.weight"), ("f_rb", "ffn_resid_scale.bias"),
                         ("r_b", "ffn_gate_inp.bias"), ("eda", "ffn_router_eda.weight"),
                         ("rn", "ffn_router_norm.weight"), ("b1", "ffn_router_fc1.bias"),
                         ("b2", "ffn_router_fc2.bias"), ("pb", "exp_probs_b.bias")):
                L[k] = vec(f"{p}.{n}")
            L["grp"] = dequant(data, t[f"{p}.cca_conv_grp.weight"]).astype(np.float64)  # [tap, group, out, in]
            L["cw"] = L["cw"].reshape(-1, 2)  # [channel, tap]
            L["gu"], L["down"] = t[f"{p}.ffn_gate_up_exps.weight"], t[f"{p}.ffn_down_exps.weight"]
            self.L.append(L)
        self.norm = vec("output_norm.weight")
        self.head = get("output.weight") if "output.weight" in t else get("token_embd.weight")
        self.K = [[] for _ in range(self.nl)]
        self.V = [[] for _ in range(self.nl)]
        self.raw = [[] for _ in range(self.nl)]
        self.vdel = [[] for _ in range(self.nl)]
        self.cfg = {"eos_token_id": [meta.get("tokenizer.ggml.eos_token_id")]}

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

    def unit(self, x):
        n = np.sqrt((x * x).sum(axis=-1, keepdims=True))
        return x / np.maximum(n, 1e-6) * np.sqrt(self.hd)

    def attn(self, li, L, h, pos):
        hd, nh, nkv = self.hd, self.nh, self.nkv
        rep, nq = nh // nkv, nh * hd
        q, k, v = L["q"] @ h, L["k"] @ h, L["v"] @ h
        raw = np.concatenate([q, k])
        z = np.zeros_like(raw)
        s0 = self.raw[li][pos - 2] if pos >= 2 else z
        s1 = self.raw[li][pos - 1] if pos >= 1 else z
        self.raw[li].append(raw)
        cw, cb = L["cw"], L["cb"]
        y_prev = cw[:, 0] * s0 + cw[:, 1] * s1 + cb
        y_cur = cw[:, 0] * s1 + cw[:, 1] * raw + cb
        G = L["grp"]
        ng = G.shape[1]
        conv = np.concatenate([G[0, j] @ y_prev[j * hd:(j + 1) * hd] + G[1, j] @ y_cur[j * hd:(j + 1) * hd]
                               for j in range(ng)]) + L["gb"]
        qh, kh = q.reshape(nh, hd), k.reshape(nkv, hd)
        q_res = np.stack([0.5 * (qh[j] + kh[j // rep]) for j in range(nh)])
        k_res = np.stack([q_res[g * rep:(g + 1) * rep].mean(axis=0) for g in range(nkv)])
        Q = self.unit(conv[:nq].reshape(nh, hd) + q_res)
        K = self.unit(conv[nq:].reshape(nkv, hd) + k_res) * L["temp"][:, None]
        Q, K = self.rope(Q, pos), self.rope(K, pos)
        prev = self.vdel[li][pos - 1] if pos >= 1 else np.zeros(hd)
        self.vdel[li].append(v[hd:2 * hd])
        self.K[li].append(K)
        self.V[li].append(np.stack([v[:hd], prev]))
        Ks, Vs = np.stack(self.K[li]), np.stack(self.V[li])
        out = np.empty((nh, hd))
        for j in range(nh):
            sc = (Ks[:, j // rep, :] @ Q[j]) / np.sqrt(hd)
            sc = np.exp(sc - sc.max())
            out[j] = (sc / sc.sum()) @ Vs[:, j // rep, :]
        return L["o"] @ out.reshape(-1)

    def moe(self, L, h, state):
        r = L["r_in"] @ h + L["r_b"]
        if state is not None and L["eda"] is not None:
            r = r + state * L["eda"]
        state = r
        a = gelu_erf(L["fc1"] @ self.rms(r, L["rn"]) + L["b1"])
        a = gelu_erf(L["fc2"] @ a + L["b2"])
        lg = L["r_out"] @ a
        pr = np.exp(lg - lg.max())
        pr = pr / pr.sum()
        sc = pr + L["pb"]
        e = int(np.argmax(sc[:self.ne]))
        if sc[self.ne] > sc[e]:
            return np.zeros(self.dim), state
        f = self.ffe
        gu = dequant_rows(self.data, L["gu"], e * 2 * f, (e + 1) * 2 * f).astype(np.float64) @ h
        gt, up = gu[:f], gu[f:]
        dn = dequant_rows(self.data, L["down"], e * self.dim, (e + 1) * self.dim).astype(np.float64)
        return pr[e] * (dn @ (gt / (1.0 + np.exp(-gt)) * up)), state

    def step(self, tok, pos):
        e = dequant_rows(self.data, self.t["token_embd.weight"], tok, tok + 1)[0].astype(np.float64)
        x = (e + self.in_b) * self.in_s
        state = None
        for li, L in enumerate(self.L):
            o = self.attn(li, L, self.rms(x, L["an"]), pos)
            res = o * L["a_hs"] + x * L["a_rs"] + L["a_rb"]
            y, state = self.moe(L, self.rms(res, L["fn"]), state)
            x = y * L["f_hs"] + res * L["f_rs"] + L["f_rb"]
        x = self.rms(x, self.norm)
        return np.concatenate([self.head[r:r + 16384].astype(np.float64) @ x for r in range(0, len(self.head), 16384)])
