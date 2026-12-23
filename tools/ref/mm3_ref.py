"""MiniMax-M3 (minimax-m3) in float64, as llama.cpp's graph computes it (src/models/minimax-m3.cpp).
The reference for src/llm/mm3.ail.

Pre-norm layers: attention whose queries and keys are RMS-normed a head (one weight for every head)
and turned on their first rope.dimension_count features (NEOX); the first leading_dense_block_count
MLPs dense, the rest sigmoid-routed experts (selection bias, weights summed to one when
expert_weights_norm, times expert_weights_scale) plus a shared expert; every SwiGLU is gpt-oss's
(gate clamped above at 7, up to +-7, gate * sigmoid(1.702 gate) * (up + 1)).

Sparse attention (MSA) on the layers attention.indexer.types marks: the indexer key
rms(indexer.k_proj x) k_norm, turned as the attention's; one indexer query a key head,
rms(indexer.q_proj x) q_norm, turned; position t scores q . key_t; a block of block_size positions
scores its best; past top_k blocks, the last local_blocks blocks and then the best (ties to the
earlier block) make top_k, and the key head's query heads attend over their positions."""
import numpy as np

from gguf_ref import dequant, dequant_rows, read_gguf, stop_ids


def oai(g, u):
    x = np.minimum(g, 7.0)
    y = np.clip(u, -7.0, 7.0)
    return x / (1.0 + np.exp(-1.702 * x)) * (y + 1.0)


class Mm3Model:
    arch = "minimax-m3"
    act = staticmethod(oai)

    def __init__(self, path):
        from gguf_ref import GModel
        data, meta, t = read_gguf(path)
        self.data, self.t = data, t
        g = lambda k, d=None: meta.get(f"{self.arch}.{k}", d)
        self.n_layers = g("block_count") - g("nextn_predict_layers", 0)
        self.dim, self.nh = g("embedding_length"), g("attention.head_count")
        self.nkv = g("attention.head_count_kv", self.nh)
        self.hd = g("attention.key_length", self.dim // self.nh)
        self.eps = g("attention.layer_norm_rms_epsilon")
        self.used = g("expert_used_count")
        self.norm_w = bool(g("expert_weights_norm", False))
        self.scale = g("expert_weights_scale", 0.0)
        self.nr = g("rope.dimension_count", self.hd)
        self.inv = 1.0 / (g("rope.freq_base", 10000.0) ** (np.arange(self.nr // 2, dtype=np.float64) * 2.0 / self.nr))
        lead = g("leading_dense_block_count", 0)
        types = g("attention.indexer.types", [int(i >= lead) for i in range(self.n_layers)])
        self.top, self.blk = g("attention.indexer.top_k"), g("attention.indexer.block_size")
        self.local, self.nih = g("attention.indexer.local_blocks", 0), g("attention.indexer.head_count")
        get = lambda name: GModel.cached(path, data, t[name]).astype(np.float64)
        vec = lambda name: dequant(data, t[name]).astype(np.float64).reshape(-1)
        self.L = []
        for i in range(self.n_layers):
            p = f"blk.{i}"
            L = {"an": vec(f"{p}.attn_norm.weight"), "fn": vec(f"{p}.ffn_norm.weight"),
                 "q": get(f"{p}.attn_q.weight"), "k": get(f"{p}.attn_k.weight"), "v": get(f"{p}.attn_v.weight"),
                 "o": get(f"{p}.attn_output.weight"), "qn": vec(f"{p}.attn_q_norm.weight"),
                 "kn": vec(f"{p}.attn_k_norm.weight"), "K": [], "V": []}
            if types[i]:
                L["iq"], L["ik"] = get(f"{p}.indexer.q_proj.weight"), get(f"{p}.indexer.k_proj.weight")
                L["iqn"], L["ikn"] = vec(f"{p}.indexer.q_norm.weight"), vec(f"{p}.indexer.k_norm.weight")
                L["IK"] = []
            if i < lead:
                L["dense"] = [get(f"{p}.ffn_{n}.weight") for n in ("gate", "up", "down")]
            else:
                L["dense"] = None
                L["router"] = get(f"{p}.ffn_gate_inp.weight")
                L["probs_b"] = vec(f"{p}.exp_probs_b.bias") if f"{p}.exp_probs_b.bias" in t else None
                L["exps"] = [t[f"{p}.ffn_{n}_exps.weight"] for n in ("gate", "up", "down")]
                L["sh"] = [get(f"{p}.ffn_{n}_shexp.weight") for n in ("gate", "up", "down")]
            self.L.append(L)
        self.embed_t = t["token_embd.weight"]
        self.out_norm = vec("output_norm.weight")
        self.head = get("output.weight")
        self.cfg = {"eos_token_id": stop_ids(meta)}

    def rms(self, x, w):
        return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + self.eps) * w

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
        probs = 1.0 / (1.0 + np.exp(-(L["router"] @ h)))
        sel = probs + L["probs_b"] if L["probs_b"] is not None else probs
        ids = sorted(range(len(sel)), key=lambda e: (-sel[e], e))[:self.used]
        w = np.array([probs[e] for e in ids])
        if self.norm_w:
            w = w / max(w.sum(), 6.103515625e-5)
        if self.scale and self.scale != 1.0:
            w = w * self.scale
        out = np.zeros(len(h))
        for j, e in enumerate(ids):
            wg, wu, wd = (self.expert(info, e) for info in L["exps"])
            out += w[j] * (wd @ self.act(wg @ h, wu @ h))
        sg, su, sd = L["sh"]
        return out + sd @ self.act(sg @ h, su @ h)

    def blocks(self, iq, keys, n):
        nblk = (n + self.blk - 1) // self.blk
        sc = keys[:n] @ iq
        bs = np.array([sc[b * self.blk:min(n, (b + 1) * self.blk)].max() for b in range(nblk)])
        last = (n - 1) // self.blk
        bs = bs + np.array([1e30 if b > last - self.local else 0.0 for b in range(nblk)])
        picked = sorted(sorted(range(nblk), key=lambda b: (-bs[b], b))[:self.top])
        return [t for b in picked for t in range(b * self.blk, min(n, (b + 1) * self.blk))]

    def sparse(self, n):
        return (n + self.blk - 1) // self.blk > self.top

    def att(self, L, h, pos):
        nh, nkv, hd = self.nh, self.nkv, self.hd
        q = self.rope(self.rms((L["q"] @ h).reshape(nh, hd), L["qn"]), pos)
        L["K"].append(self.rope(self.rms((L["k"] @ h).reshape(nkv, hd), L["kn"]), pos))
        L["V"].append((L["v"] @ h).reshape(nkv, hd))
        n = pos + 1
        K, V = np.stack(L["K"]), np.stack(L["V"])
        rep = nh // nkv
        sel = [list(range(n))] * nkv
        if "iq" in L:
            L["IK"].append(self.rope(self.rms((L["ik"] @ h)[None], L["ikn"]), pos)[0])
            if self.sparse(n):
                iq = self.rope(self.rms((L["iq"] @ h).reshape(self.nih, -1), L["iqn"]), pos)
                keys = np.stack(L["IK"])
                sel = [self.blocks(iq[g], keys, n) for g in range(nkv)]
        out = np.empty((nh, hd))
        for hh in range(nh):
            s = sel[hh // rep]
            sc = (K[s, hh // rep, :] @ q[hh]) / np.sqrt(hd)
            sc = np.exp(sc - sc.max())
            out[hh] = (sc / sc.sum()) @ V[s, hh // rep, :]
        return L["o"] @ out.reshape(-1)

    def step(self, tok, pos):
        x = dequant_rows(self.data, self.embed_t, tok, tok + 1).astype(np.float64).reshape(-1)
        for L in self.L:
            x = x + self.att(L, self.rms(x, L["an"]), pos)
            h2 = self.rms(x, L["fn"])
            if L["dense"] is not None:
                gt, u, dn = L["dense"]
                x = x + dn @ self.act(gt @ h2, u @ h2)
            else:
                x = x + self.moe(L, h2)
        return self.head @ self.rms(x, self.out_norm)
