"""Talkie in float64, as llama.cpp's talkie graph computes it (src/models/talkie.cpp): the embedding
through an RMSNorm without a weight; pre-norm layers (RMSNorms without weights, NeoX rotation, then
the query normed with one gain a head and the key without one, SwiGLU) whose attention output and down
products are times their weight scales (NAME.scale), each layer adding the normed embedding times its
layer_output_scale; a final RMSNorm without a weight and the logits times logit_scale. The reference
for src/llm/talkie.ail."""
import numpy as np

from gguf_ref import dequant, dequant_rows, read_gguf


class TalkieModel:
    def __init__(self, path):
        from gguf_ref import GModel
        data, meta, t = read_gguf(path)
        self.data, self.t = data, t
        g = lambda k, d=None: meta.get(f"talkie.{k}", d)
        self.n_layers = g("block_count")
        self.dim, self.nh = g("embedding_length"), g("attention.head_count")
        self.nkv = g("attention.head_count_kv", self.nh)
        self.hd = g("attention.key_length", self.dim // self.nh)
        self.eps = g("attention.layer_norm_rms_epsilon")
        self.logit_scale = g("logit_scale", 1.0)
        nr = g("rope.dimension_count", self.hd)
        self.inv = 1.0 / (g("rope.freq_base", 10000.0) ** (np.arange(nr // 2, dtype=np.float64) * 2.0 / nr))
        get = lambda name: GModel.cached(path, data, t[name])
        one = lambda name, d: float(dequant(data, t[name]).reshape(-1)[0]) if name in t else d
        self.L = []
        for i in range(self.n_layers):
            p = f"blk.{i}"
            L = {k: get(f"{p}.{n}.weight") for k, n in (
                ("q", "attn_q"), ("k", "attn_k"), ("v", "attn_v"), ("o", "attn_output"),
                ("gate", "ffn_gate"), ("up", "ffn_up"), ("down", "ffn_down"))}
            L["qn"] = dequant(data, t[f"{p}.attn_q_norm.weight"]).astype(np.float64).reshape(-1)
            L["o_s"], L["down_s"] = one(f"{p}.attn_output.scale", 1.0), one(f"{p}.ffn_down.scale", 1.0)
            L["skip"] = one(f"{p}.layer_output_scale.weight", 0.0)
            self.L.append(L)
        self.head = get("output.weight")
        self.K = [[] for _ in range(self.n_layers)]
        self.V = [[] for _ in range(self.n_layers)]
        self.cfg = {"eos_token_id": [meta.get("tokenizer.ggml.eos_token_id")]}

    def rms(self, x):
        return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + self.eps)

    def rope(self, x, pos):
        half = len(self.inv)
        c, s = np.cos(pos * self.inv), np.sin(pos * self.inv)
        a, b = x[:, :half].copy(), x[:, half:2 * half].copy()
        out = x.copy()
        out[:, :half] = a * c - b * s
        out[:, half:2 * half] = b * c + a * s
        return out

    def step(self, tok, pos):
        hd, nh, nkv = self.hd, self.nh, self.nkv
        e = self.rms(dequant_rows(self.data, self.t["token_embd.weight"], tok, tok + 1)[0].astype(np.float64))
        x = e
        for i, L in enumerate(self.L):
            h = self.rms(x)
            q = self.rms(self.rope((L["q"] @ h).reshape(nh, hd), pos)) * L["qn"][:, None]
            k = self.rms(self.rope((L["k"] @ h).reshape(nkv, hd), pos))
            self.K[i].append(k)
            self.V[i].append((L["v"] @ h).reshape(nkv, hd))
            K, V = np.stack(self.K[i]), np.stack(self.V[i])
            rep = nh // nkv
            out = np.empty((nh, hd))
            for hh in range(nh):
                sc = (K[:, hh // rep, :] @ q[hh]) / np.sqrt(hd)
                sc = np.exp(sc - sc.max())
                out[hh] = (sc / sc.sum()) @ V[:, hh // rep, :]
            x = x + (L["o"] @ out.reshape(-1)) * L["o_s"]
            h2 = self.rms(x)
            gt = L["gate"] @ h2
            x = x + (L["down"] @ (gt / (1.0 + np.exp(-gt)) * (L["up"] @ h2))) * L["down_s"]
            x = x + e * L["skip"]
        x = self.rms(x)
        return self.logit_scale * (self.head @ x)
