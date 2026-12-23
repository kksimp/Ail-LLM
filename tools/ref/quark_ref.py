"""Quark's decoder in float64, as llama.cpp's quark graph computes it (src/models/quark.cpp):
window layers that blend sink attention with a gated short convolution, layer 0's values mixed
into every later layer's, post norms and a residual whose variance stays 1. The reference for
src/llm/quark.ail."""
import numpy as np

from gguf_ref import GModel, dequant, dequant_rows, read_gguf


class QuarkModel(GModel):
    def __init__(self, path):
        super().__init__(path)
        data, meta, t = read_gguf(path)
        self.data, self.t = data, t
        g = lambda k, d=None: meta.get(f"quark.{k}", d)
        f64 = lambda name: dequant(data, t[name]).astype(np.float64)
        n = self.n_layers
        per = lambda v: list(v) if isinstance(v, (list, tuple, np.ndarray)) else [v] * n
        self.nkv = [int(x) for x in per(g("attention.head_count_kv"))]
        pat = g("attention.sliding_window_pattern", 4)
        self.win = [bool(x) for x in pat] if isinstance(pat, (list, tuple, np.ndarray)) else [i % pat < pat - 1 for i in range(n)]
        self.nwin = g("attention.sliding_window")
        nr = g("rope.dimension_count", self.hd)
        ar = np.arange(nr // 2, dtype=np.float64) * 2.0 / nr
        self.fg = 1.0 / g("rope.freq_base", 10000.0) ** ar
        if "rope_freqs.weight" in t:
            self.fg = self.fg / f64("rope_freqs.weight")
        self.fw = 1.0 / g("rope.freq_base_swa") ** ar
        self.att = g("rope.scaling.attn_factor", 1.0)
        self.en = f64("token_embd_norm.weight")
        self.on = f64("output_norm.weight")
        self.q = []
        for i in range(n):
            p = f"blk.{i}."
            names = ["attn_q", "attn_k", "attn_v", "attn_output", "attn_q_norm", "attn_k_norm", "attn_norm", "ffn_norm",
                     "post_attention_norm", "post_ffw_norm", "ffn_gate", "ffn_up", "ffn_down"]
            if i:
                names += ["attn_value_res_z", "attn_value_res_lambda"]
            if self.win[i]:
                names += ["attn_sinks", "local_mix", "shortconv.conv", "shortconv.in_proj", "shortconv.out_proj"]
            self.q.append({x: f64(p + x + ".weight") for x in names})
        self.kk, self.vv, self.bx = [[] for _ in range(n)], [[] for _ in range(n)], [[] for _ in range(n)]

    def turn(self, x, pos, f, ms):
        c, s = np.cos(pos * f) * ms, np.sin(pos * f) * ms
        h = len(f)
        y = x.copy()
        y[:, :h], y[:, h:2 * h] = x[:, :h] * c - x[:, h:2 * h] * s, x[:, h:2 * h] * c + x[:, :h] * s
        return y

    def step(self, tok, pos):
        hd, nh, d, n0 = self.hd, self.n_heads, self.dim, self.nkv[0]
        x = self.rms(dequant_rows(self.data, self.t["token_embd.weight"], tok, tok + 1)[0].astype(np.float64), self.en)
        v0 = None
        for i, L in enumerate(self.q):
            nkv, win = self.nkv[i], self.win[i]
            h = self.rms(x, L["attn_norm"])
            q = np.stack([self.rms(r, L["attn_q_norm"]) for r in (L["attn_q"] @ h).reshape(nh, hd)])
            k = np.stack([self.rms(r, L["attn_k_norm"]) for r in (L["attn_k"] @ h).reshape(nkv, hd)])
            v = (L["attn_v"] @ h).reshape(nkv, hd)
            if i == 0:
                v0 = v
            else:
                z = L["attn_value_res_z"] @ h / np.sqrt(d)
                mix = np.tanh(z[nkv:]).reshape(nkv, n0) + L["attn_value_res_lambda"].reshape(nkv, n0)
                v = v * (2.0 / (1.0 + np.exp(-z[:nkv])))[:, None] + mix @ v0
            f, ms = (self.fw, 1.0) if win else (self.fg, self.att)
            q, k = self.turn(q, pos, f, ms), self.turn(k, pos, f, ms)
            self.kk[i].append(k)
            self.vv[i].append(v)
            a0 = max(0, pos + 1 - self.nwin) if win else 0
            K, V = np.stack(self.kk[i][a0:]), np.stack(self.vv[i][a0:])
            out = np.empty((nh, hd))
            for j in range(nh):
                r = j // (nh // nkv)
                sc = K[:, r] @ q[j] / np.sqrt(hd)
                if win:
                    sc = np.append(sc, L["attn_sinks"][j])
                w = np.exp(sc - sc.max())
                w /= w.sum()
                out[j] = w[:len(V)] @ V[:, r]
            y = L["attn_output"] @ out.reshape(-1)
            if win:
                b, c, xx = np.split(L["shortconv.in_proj"] @ h, 3)
                self.bx[i].append(b * xx)
                w = L["shortconv.conv"]
                past = self.bx[i][-w.shape[1]:]
                s = sum(w[:, w.shape[1] - len(past) + j] * r for j, r in enumerate(past))
                yc = L["shortconv.out_proj"] @ (c * s)
                y = yc + (y - yc) * L["local_mix"]
            n = 2.0 * i + 2.0
            x = x * np.sqrt((n - 1) / n) + self.rms(y, L["post_attention_norm"]) / np.sqrt(n)
            h = self.rms(x, L["ffn_norm"])
            y = L["ffn_down"] @ (np.maximum(L["ffn_gate"] @ h, 0.0) ** 2 * (L["ffn_up"] @ h))
            x = x * np.sqrt(n / (n + 1)) + self.rms(y, L["post_ffw_norm"]) / np.sqrt(n + 1)
        x = self.rms(x, self.on)
        return self.head.astype(np.float64) @ x
