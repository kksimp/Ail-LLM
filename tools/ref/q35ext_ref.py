"""Two models built on Qwen 3.5 in float64, as their own code computes them: Matilda Quokka 1
(quokka, modeling_quokka.py) and Obit Mallard (mallard, modeling_mallard.py). The reference for
src/llm/relay.ail and src/llm/mallard.ail; everything else is gguf_ref.GModel's Qwen 3.5.

Quokka maps the state after layer `relay_after_layer`: x = relay.weight x + relay.bias.
Mallard's attention keeps, for each position, a latent c and the rotated part of the keys in Q4_1
(blocks of 32: 16 steps from the least to the largest, both in half precision), the scale of each
key group (1 / RMS of `attn_k h`) and an index key in FP8 E4M3 over a half-precision scale. Keys and
values are made from them at each read. Past `top_k` positions a query reads the `top_k` best by
sum over the indexer's heads of relu(q . k), ties to the lower position."""
import numpy as np

import gguf_ref
from gguf_ref import GModel, dequant, read_gguf

real_read = read_gguf


def as_qwen35(path):
    """The file as Qwen 3.5's; a Mallard layer's `attn_k` stands in for the values GModel wants."""
    data, meta, t = real_read(path)
    arch = meta["general.architecture"]
    m2 = {(k.replace(f"{arch}.", "qwen35.", 1) if k.startswith(f"{arch}.") else k): v for k, v in meta.items()
          if "kv_lora_rank" not in k and ".indexer." not in k}
    m2["general.architecture"] = "qwen35"
    own = ("attn_kv_a_mqa", "attn_k_b", "attn_v_b", "indexer.", "relay.")
    t2 = {k: v for k, v in t.items() if not any(o in k for o in own)}
    for k in t:
        if k.endswith(".attn_kv_a_mqa.weight"):
            p = k[:-len("attn_kv_a_mqa.weight")]
            t2[p + "attn_v.weight"] = t[p + "attn_k.weight"]
    return data, m2, t2


class Q35Ext(GModel):
    def __init__(self, path):
        gguf_ref.read_gguf = as_qwen35
        try:
            super().__init__(path)
        finally:
            gguf_ref.read_gguf = real_read
        self.data, self.meta, self.tt = real_read(path)
        self.f64 = lambda name: dequant(self.data, self.tt[name]).astype(np.float64)

    def after(self, i, x):
        return x

    def step(self, tok, pos):
        x = self.embed[tok].astype(np.float64)
        for i, L in enumerate(self.layers):
            h = self.norm(x, L["ln1"], L["ln1b"])
            x = x + (self.gdn(L["gdn"], h) if L["gdn"] is not None else self.attn_block(i, L, h, pos))
            x = self.after(i, x + self.mlp(L, self.norm(x, L["ln2"], L["ln2b"])))
        x = self.norm(x, self.norm_w, self.norm_b)
        return np.concatenate([self.head[r:r + 16384] @ x for r in range(0, self.head.shape[0], 16384)])


class QuokkaModel(Q35Ext):
    def __init__(self, path):
        super().__init__(path)
        self.at = self.meta["quokka.relay_after_layer"]
        self.rw, self.rb = self.f64("relay.weight"), self.f64("relay.bias").reshape(-1)

    def after(self, i, x):
        return self.rw @ x + self.rb if i == self.at else x


half = lambda v: np.float64(np.float16(v))


def q41(x):
    x = x.reshape(-1, 32)
    lo, hi = x.min(1, keepdims=True), x.max(1, keepdims=True)
    d = np.where(hi > lo, (hi - lo) / 15.0, 1.0)
    return (np.clip(np.round((x - lo) / d), 0, 15) * half(d) + half(lo)).reshape(-1)


def fp8(x):
    s = half(np.abs(x).max() / 448.0) or 1.0
    a = np.minimum(np.abs(x / s), 448.0)
    step = np.exp2(np.maximum(np.floor(np.log2(np.maximum(a, 2.0 ** -9))), -6.0) - 3.0)
    return np.sign(x) * np.minimum(np.round(a / step) * step, 448.0) * s


class MallardModel(Q35Ext):
    def __init__(self, path):
        super().__init__(path)
        g = lambda k: self.meta[f"mallard.{k}"]
        self.top, self.nih, self.idim = (g(f"attention.indexer.{k}") for k in ("top_k", "head_count", "key_length"))
        self.rot, self.theta = g("rope.dimension_count"), g("rope.freq_base")
        self.C = {}
        for i, L in enumerate(self.layers):
            p = f"blk.{i}."
            if p + "attn_kv_a_mqa.weight" in self.tt:
                a = {n: self.f64(p + n + ".weight") for n in ("attn_k", "attn_kv_a_mqa", "attn_k_b", "attn_v_b",
                                                              "indexer.attn_k", "indexer.attn_q_b")}
                nkv = L["nkv"]
                a["kb"] = a["attn_k_b"].reshape(nkv, -1, self.hd - self.rot)
                a["vb"] = a["attn_v_b"].reshape(nkv, self.hd, -1)
                a["cache"] = []
                self.C[i] = a

    def turn(self, x, pos):
        """The first `rot` features of each row turned, half and half."""
        n = self.rot // 2
        a = pos * self.theta ** (-np.arange(n) / n)
        c, s = np.cos(a), np.sin(a)
        u, v = x[:, :n], x[:, n:2 * n]
        return np.concatenate([u * c - v * s, v * c + u * s, x[:, 2 * n:]], axis=1)

    def attn_block(self, i, L, h, pos):
        a, nh, nkv, hd, rot = self.C[i], L["nh"], L["nkv"], self.hd, self.rot
        qg = (L["q_proj"] @ h).reshape(nh, 2, hd)
        rn = lambda x: 1.0 / np.sqrt(np.mean(x * x, axis=1, keepdims=True) + self.eps)
        q = self.turn(qg[:, 0] * rn(qg[:, 0]) * L["qn"], pos)
        s = rn((a["attn_k"] @ h).reshape(nkv, hd))
        kva = a["attn_kv_a_mqa"] @ h
        r = len(kva) - nkv * rot
        kr = self.turn(kva[r:].reshape(nkv, rot) * s * L["kn"][:rot], pos)
        ik = fp8(self.turn((a["indexer.attn_k"] @ h)[None], pos)[0])
        a["cache"].append((q41(kva[:r]), q41(kr.reshape(-1)).reshape(nkv, rot), s, ik))
        rows = list(range(pos + 1))
        if pos + 1 > self.top:
            iq = self.turn((a["indexer.attn_q_b"] @ h).reshape(self.nih, self.idim), pos)
            sc = np.maximum(np.array([e[3] for e in a["cache"]]) @ iq.T, 0.0).sum(1)
            rows = sorted(sorted(rows, key=lambda j: (-sc[j], j))[:self.top])
        K, V = [], []
        for j in rows:
            c, kt, sj, _ = a["cache"][j]
            K.append(np.concatenate([kt, np.einsum("r,grn->gn", c, a["kb"]) * sj * L["kn"][rot:]], axis=1))
            V.append(a["vb"] @ c)
        K, V = np.array(K), np.array(V)
        rep = nh // nkv
        out = []
        for hh in range(nh):
            sc = K[:, hh // rep] @ q[hh] / np.sqrt(hd)
            p = np.exp(sc - sc.max())
            out.append(p / p.sum() @ V[:, hh // rep] / (1.0 + np.exp(-qg[hh, 1])))
        return L["o_proj"] @ np.concatenate(out)
