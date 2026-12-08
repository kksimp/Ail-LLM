"""RWKV 6 and 7 in float64 as llama.cpp's graphs run them (src/models/rwkv6-base.cpp,
rwkv7-base.cpp and ggml's rwkv_wkv6 / rwkv_wkv7): a recurrent state per layer (the
previous token's normed inputs of the time mix and the channel mix, and each head's
wkv matrix) in place of a KV cache. gguf_ref.py runs it for these architectures."""
import numpy as np

from gguf_ref import dequant, dequant_rows, read_gguf

ARCHS = ("rwkv6", "rwkv7", "arwkv7", "rwkv6qwen2")


class RwkvModel:
    def __init__(self, path):
        data, meta, t = read_gguf(path)
        arch = self.arch = meta["general.architecture"]
        g = lambda k, d=None: meta.get(f"{arch}.{k}", d)
        self.cfg = {"eos_token_id": [meta.get(k, -1) for k in ["tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id"]]}
        self.n_layers = g("block_count")
        self.dim = g("embedding_length")
        self.hs = g("wkv.head_size")
        self.nh = self.dim // self.hs
        # ARWKV 7: RMSNorm, the SwiGLU MLP in place of the channel mix.
        # RWKV6Qwen2 too, with no time_mix_first: llama.cpp's `is_qrwkv` time mix.
        self.mlp = arch in ("arwkv7", "rwkv6qwen2")
        self.nkv = g("attention.head_count_kv", 0) or self.dim // self.hs
        self.v7 = arch in ("rwkv7", "arwkv7")
        self.eps = g("attention.layer_norm_rms_epsilon", 1e-6) if self.mlp else g("attention.layer_norm_epsilon", 1e-5)
        self.rescale = g("rescale_every_n_layers", 0)
        # Large matrices are dequantized at each product (`mm`), so a 1.6B model's
        # reference needs no copy of its weights in memory or on disk; small
        # tensors once, vectors in float64.
        self.data = data

        def get(name):
            kind, shape, off = t[name]
            if len(shape) == 2 and shape[0] * shape[1] > (1 << 20):
                return t[name]
            a = dequant(data, t[name])
            return a if a.ndim >= 2 else a.astype(np.float64)
        self.embed = t["token_embd.weight"]
        self.head = get("output.weight")
        opt = lambda name: get(name) if name in t else None
        self.tok_norm = (opt("token_embd_norm.weight"), opt("token_embd_norm.bias"))
        self.out_norm = (get("output_norm.weight"), opt("output_norm.bias"))
        self.layers = []
        for i in range(self.n_layers):
            p = f"blk.{i}."
            L = {n[len(p):-len(".weight")] if n.endswith(".weight") else n[len(p):]: n for n in t if n.startswith(p)}
            self.layers.append({k: get(n) for k, n in L.items()})
        self.state = [None] * self.n_layers

    def ln(self, x, w, b, eps=None):
        if w is None:
            return x
        if self.mlp:
            return x / np.sqrt(np.mean(x * x) + self.eps) * w
        y = (x - x.mean()) / np.sqrt(np.var(x) + (self.eps if eps is None else eps))
        return y * w + b

    def mm(self, w, x):
        if isinstance(w, tuple):
            # A few million weights at a time: a 7B model's head would take GBs at once.
            rows, cols = w[1][0], w[1][-1]
            step = max(1, (1 << 22) // cols)
            return np.concatenate([dequant_rows(self.data, w, r, min(r + step, rows)).astype(np.float64) @ x
                                   for r in range(0, rows, step)])
        return w.astype(np.float64) @ x

    def step(self, tok, pos):
        if pos == 0:
            self.state = [(np.zeros(self.dim), np.zeros(self.dim), np.zeros((self.nh, self.hs, self.hs)))
                          for _ in range(self.n_layers)]
        x = self.ln(dequant_rows(self.data, self.embed, tok, tok + 1)[0].astype(np.float64), *self.tok_norm)
        v_first = None
        for i, L in enumerate(self.layers):
            att_prev, ffn_prev, S = self.state[i]
            xa = self.ln(x, L["attn_norm"], L.get("attn_norm.bias"))
            if self.v7:
                out, S, v_first = self.time_mix7(L, xa, att_prev, S, v_first)
            else:
                out, S = self.time_mix6(L, xa, att_prev, S)
            x = x + out
            if self.mlp:
                xf = self.ln(x, L["ffn_norm"], None)
                gt, up = self.mm(L["ffn_gate"], xf), self.mm(L["ffn_up"], xf)
                x = x + self.mm(L["ffn_down"], gt / (1.0 + np.exp(-gt)) * up)
                self.state[i] = (xa, xf, S)
                continue
            xf = self.ln(x, L["attn_norm_2"], L["attn_norm_2.bias"])
            sx = ffn_prev - xf
            xk = xf + sx * L["channel_mix_lerp_k"]
            k = np.maximum(self.mm(L["channel_mix_key"], xk), 0.0) ** 2
            if self.v7:
                out = self.mm(L["channel_mix_value"], k)
            else:
                xr = xf + sx * L["channel_mix_lerp_r"]
                r = 1.0 / (1.0 + np.exp(-self.mm(L["channel_mix_receptance"], xr)))
                out = r * self.mm(L["channel_mix_value"], k)
            x = x + out
            if self.rescale and (i + 1) % self.rescale == 0:
                x = x * 0.5
            self.state[i] = (xa, xf, S)
        x = self.ln(x, *self.out_norm)
        return self.mm(self.head, x)

    def group_norm(self, y, w, b):
        y = y.reshape(self.nh, self.hs)
        y = (y - y.mean(axis=1, keepdims=True)) / np.sqrt(y.var(axis=1, keepdims=True) + 64e-5)
        return y.reshape(-1) * w + b

    def time_mix7(self, L, xa, prev, S, v_first):
        sig = lambda z: 1.0 / (1.0 + np.exp(-z))
        sx = prev - xa
        lf = L["time_mix_lerp_fused"].reshape(-1, self.dim)
        xr, xw, xk, xv, xx, xg = ([xa + sx * lf[j] for j in range(len(lf))] + [None])[:6]
        r = self.mm(L["time_mix_receptance"], xr)
        w = L["time_mix_w0"] + self.mm(L["time_mix_w2"], np.tanh(self.mm(L["time_mix_w1"], xw)))
        w = np.exp(-0.606531 * sig(w))
        k = self.mm(L["time_mix_key"], xk)
        v = self.mm(L["time_mix_value"], xv)
        if v_first is None:
            v_first = v
        else:
            mix = sig(L["time_mix_v0"] + self.mm(L["time_mix_v2"], self.mm(L["time_mix_v1"], xv)))
            v = v + (v_first - v) * mix
        g = None
        if "time_mix_g1" in L:
            g = self.mm(L["time_mix_g2"], sig(self.mm(L["time_mix_g1"], xg)))
        a = sig(L["time_mix_a0"] + self.mm(L["time_mix_a2"], self.mm(L["time_mix_a1"], xx)))
        kk = (k * L["time_mix_k_k"]).reshape(self.nh, self.hs)
        kk = kk / np.maximum(np.sqrt((kk * kk).sum(axis=1, keepdims=True)), 1e-12)
        kk = kk.reshape(-1)
        ka = k * L["time_mix_k_a"]
        k = k + (a * ka - ka)
        H, n = self.nh, self.hs
        r2, w2, k2, v2 = r.reshape(H, n), w.reshape(H, n), k.reshape(H, n), v.reshape(H, n)
        aa, bb = (-kk).reshape(H, n), (kk * a).reshape(H, n)
        # S[h][i][j]: i the value's index, j the key's.
        sa = np.einsum("hij,hj->hi", S, aa)
        S = S * w2[:, None, :] + v2[:, :, None] * k2[:, None, :] + sa[:, :, None] * bb[:, None, :]
        y = np.einsum("hij,hj->hi", S, r2).reshape(-1)
        if "time_mix_ln" in L:
            y = self.group_norm(y, L["time_mix_ln"], L["time_mix_ln.bias"])
        rk = (k2 * r2 * L["time_mix_r_k"].reshape(H, n)).sum(axis=1)
        y = y + (v2 * rk[:, None]).reshape(-1)
        if g is not None:
            y = y * g
        return self.mm(L["time_mix_output"], y), S, v_first

    def time_mix6(self, L, xa, prev, S):
        sx = prev - xa
        xxx = xa + sx * L["time_mix_lerp_x"]
        hid = np.tanh(self.mm(L["time_mix_w1"], xxx))
        w2 = L["time_mix_w2"]  # (5, dim, extra)
        ex = w2.shape[-1]
        lf = L["time_mix_lerp_fused"].reshape(5, self.dim)
        xs = [xa + sx * (self.mm(w2[j], hid[j * ex:(j + 1) * ex]) + lf[j]) for j in range(5)]
        xw, xk, xv, xr, xg = xs
        bias = lambda name: L[name].astype(np.float64) if name in L else 0.0
        r = self.mm(L["time_mix_receptance"], xr) + bias("time_mix_receptance.bias")
        k = self.mm(L["time_mix_key"], xk) + bias("time_mix_key.bias")
        v = self.mm(L["time_mix_value"], xv) + bias("time_mix_value.bias")
        gg = self.mm(L["time_mix_gate"], xg)
        qrwkv = "time_mix_first" not in L
        g = 1.0 / (1.0 + np.exp(-gg)) if qrwkv else gg / (1.0 + np.exp(-gg))
        w = self.mm(L["time_mix_decay_w2"], np.tanh(self.mm(L["time_mix_decay_w1"], xw))) + L["time_mix_decay"]
        w = np.exp(-np.exp(w))
        H, n = self.nh, self.hs
        if self.nkv != H:
            # Each of the nkv key and value heads read by H / nkv heads (ggml's repeat).
            k = np.repeat(k.reshape(self.nkv, n), H // self.nkv, axis=0).reshape(-1)
            v = np.repeat(v.reshape(self.nkv, n), H // self.nkv, axis=0).reshape(-1)
        if qrwkv:
            # ggml's gated_linear_attn: S' = diag(w) S + k v^T, y = (r / sqrt(n)) S'.
            k = k * (1.0 - w)
            r2, k2, v2, w2_ = r.reshape(H, n), k.reshape(H, n), v.reshape(H, n), w.reshape(H, n)
            S = S * w2_[:, :, None] + k2[:, :, None] * v2[:, None, :]
            y = np.einsum("hi,hij->hj", r2 / np.sqrt(n), S).reshape(-1)
            return self.mm(L["time_mix_output"], y * g), S
        r2, k2, v2, w2_ = r.reshape(H, n), k.reshape(H, n), v.reshape(H, n), w.reshape(H, n)
        u = L["time_mix_first"].reshape(H, n)
        # S[h][i][j]: i the key's index, j the value's.
        kv = k2[:, :, None] * v2[:, None, :]
        y = np.einsum("hi,hij->hj", r2, u[:, :, None] * kv + S).reshape(-1)
        S = S * w2_[:, :, None] + kv
        y = self.group_norm(y, L["time_mix_ln"], L["time_mix_ln.bias"])
        y = y * g
        return self.mm(L["time_mix_output"], y), S
