"""HRM-Text in float64, as llama.cpp's hrm_text graph computes it (src/models/hrm-text.cpp): a low
and a high stack of pre-norm layers (RMSNorms without weights, a sigmoid gate on every attention
feature, SwiGLU), run in cycles on zH + zL, each pass with keys and values of its own, each stack
ending in an RMSNorm without a weight, no final norm. The reference for src/llm/hrm.ail."""
import numpy as np

from gguf_ref import dequant, dequant_rows, read_gguf


class HrmModel:
    def __init__(self, path):
        from gguf_ref import GModel
        data, meta, t = read_gguf(path)
        self.data, self.t = data, t
        g = lambda k, d=None: meta.get(f"hrm_text.{k}", d)
        self.lps, self.hc, self.lc = g("hrm.layers_per_stack"), g("hrm.h_cycles"), g("hrm.l_cycles")
        self.dim, self.nh, self.nkv = g("embedding_length"), g("attention.head_count"), g("attention.head_count_kv")
        self.hd = g("attention.key_length", self.dim // self.nh)
        self.eps = g("attention.layer_norm_rms_epsilon")
        self.emb_scale = g("embedding_scale", 1.0)
        nr = g("rope.dimension_count", self.hd)
        self.inv = 1.0 / (g("rope.freq_base", 10000.0) ** (np.arange(nr // 2, dtype=np.float64) * 2.0 / nr))
        get = lambda name: GModel.cached(path, data, t[name])
        self.L = [{k: get(f"blk.{i}.{n}.weight") for k, n in (
            ("q", "attn_q"), ("k", "attn_k"), ("v", "attn_v"), ("g", "attn_gate"), ("o", "attn_output"),
            ("gate", "ffn_gate"), ("up", "ffn_up"), ("down", "ffn_down"))} for i in range(2 * self.lps)]
        self.z_init = dequant(data, t["hrm.z_l_init"]).astype(np.float64)
        self.head = get("output.weight") if "output.weight" in t else get("token_embd.weight")
        self.K = [[] for _ in range(self.lps * self.hc * (self.lc + 1))]
        self.V = [[] for _ in range(len(self.K))]
        self.cfg = {"eos_token_id": [meta.get("tokenizer.ggml.eos_token_id")]}

    def rms(self, x):
        return x / np.sqrt(np.mean(x * x) + self.eps)

    def rope(self, x, pos):
        half = len(self.inv)
        c, s = np.cos(pos * self.inv), np.sin(pos * self.inv)
        a, b = x[:, :half].copy(), x[:, half:2 * half].copy()
        out = x.copy()
        out[:, :half] = a * c - b * s
        out[:, half:2 * half] = b * c + a * s
        return out

    def stack(self, x, base, slot, pos):
        hd, nh, nkv = self.hd, self.nh, self.nkv
        for il in range(self.lps):
            L, s = self.L[base + il], slot + il
            h = self.rms(x)
            q = self.rope((L["q"] @ h).reshape(nh, hd), pos)
            k = self.rope((L["k"] @ h).reshape(nkv, hd), pos)
            self.K[s].append(k)
            self.V[s].append((L["v"] @ h).reshape(nkv, hd))
            K, V = np.stack(self.K[s]), np.stack(self.V[s])
            rep = nh // nkv
            out = np.empty((nh, hd))
            for hh in range(nh):
                sc = (K[:, hh // rep, :] @ q[hh]) / np.sqrt(hd)
                sc = np.exp(sc - sc.max())
                out[hh] = (sc / sc.sum()) @ V[:, hh // rep, :]
            att = out.reshape(-1) / (1.0 + np.exp(-(L["g"] @ h)))
            x = x + L["o"] @ att
            h2 = self.rms(x)
            gt = L["gate"] @ h2
            x = x + L["down"] @ (gt / (1.0 + np.exp(-gt)) * (L["up"] @ h2))
        return self.rms(x)

    def step(self, tok, pos):
        zh = dequant_rows(self.data, self.t["token_embd.weight"], tok, tok + 1)[0].astype(np.float64) * self.emb_scale
        zl = self.z_init
        for h in range(self.hc):
            for l in range(self.lc):
                zl = self.stack(zh + zl, 0, (h * (self.lc + 1) + l) * self.lps, pos)
            zh = self.stack(zh + zl, self.lps, (h * (self.lc + 1) + self.lc) * self.lps, pos)
        return np.concatenate([self.head[r:r + 16384].astype(np.float64) @ zh for r in range(0, len(self.head), 16384)])
