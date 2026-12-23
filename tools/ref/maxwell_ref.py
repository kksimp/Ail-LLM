"""Maxwell V1 (maxwell-moe) in float64, as the model's own code computes it (modeling_maxwell_moe.py, Apache-2.0).
The reference for src/llm/maxwell.ail.

MiniMax-M3's layers (mm3_ref.py) with SiLU, in DeepSeek V4's streams (ds4_ref.py): a sublayer's streams are
normed by sqrt(mean square) + eps, the output read's by sqrt(mean square + eps).

A key head's query at position p reads the blocks 0..prefix up to its own, its last `local` blocks, and the
`top_k` best of the whole blocks between them, a block's score its best indexer key. The queries before
`dense_prefix_tokens` (16,384 where the file does not say) read every position, as the model card says."""
import numpy as np

from ds4_ref import Ds4Model
from ernie5_ref import Ernie5Model
from gguf_ref import GModel, dequant, dequant_rows, read_gguf
from mm3_ref import Mm3Model

sig = lambda v: 1.0 / (1.0 + np.exp(-v))


class MaxwellModel(Mm3Model):
    arch = "maxwell-moe"
    act = staticmethod(lambda g, u: g * sig(g) * u)
    hc_pre, hc_post, flat = Ernie5Model.hc_pre, Ds4Model.hc_post, Ernie5Model.flat

    def __init__(self, path):
        super().__init__(path)
        meta = read_gguf(path)[1]
        g = lambda k, d=None: meta.get(f"maxwell-moe.{k}", d)
        self.hc, self.iters, self.heps = (g(f"hyper_connection.{k}") for k in ("count", "sinkhorn_iterations", "epsilon"))
        self.pre = g("attention.indexer.prefix_blocks", 0)
        self.first = g("attention.indexer.dense_prefix_tokens", 16384)
        get = lambda n: GModel.cached(path, self.data, self.t[n + ".weight"]).astype(np.float64)
        vec = lambda n: dequant(self.data, self.t[n + ".weight"]).astype(np.float64).reshape(-1)
        maps = lambda p: (get(p + "_fn"), vec(p + "_base"), vec(p + "_scale"))
        for i, L in enumerate(self.L):
            L["ha"], L["hf"] = maps(f"blk.{i}.hc_attn"), maps(f"blk.{i}.hc_ffn")
        self.hhead = maps("output_hc")

    def sparse(self, n):
        return n > self.first

    def blocks(self, iq, keys, n):
        cur, B = (n - 1) // self.blk, self.blk
        start = max(cur - self.local + 1, 0)
        far = {b: (keys[b * B:(b + 1) * B] @ iq).max() for b in range(self.pre, start)}
        best = sorted(far, key=lambda b: (-far[b], b))[:self.top]
        fixed = [b for b in range(self.pre) if b <= cur] + [b for b in range(start, cur + 1) if b >= self.pre]
        return [t for b in sorted(fixed + best) for t in range(b * B, min(n, (b + 1) * B))]

    def mlp(self, L, h):
        if L["dense"] is None:
            return self.moe(L, h)
        gt, u, dn = L["dense"]
        return dn @ self.act(gt @ h, u @ h)

    def step(self, tok, pos):
        x = dequant_rows(self.data, self.embed_t, tok, tok + 1).astype(np.float64).reshape(-1)
        xs = [x] * self.hc
        for L in self.L:
            cur, post, c = self.hc_pre(xs, L["ha"])
            xs = self.hc_post(self.att(L, self.rms(cur, L["an"]), pos), xs, post, c)
            cur, post, c = self.hc_pre(xs, L["hf"])
            xs = self.hc_post(self.mlp(L, self.rms(cur, L["fn"])), xs, post, c)
        fn, base, sc = self.hhead
        f = np.concatenate(xs)
        pre = sig(fn @ (f / np.sqrt(np.mean(f * f) + self.heps)) * sc[0] + base) + self.heps
        return self.head @ self.rms(sum(p * v for p, v in zip(pre, xs)), self.out_norm)
