"""Xing 4.0 (xing4_0) in float64, as llama.cpp's graph computes it by default
(src/models/xing4-0.cpp with its fused stream kernels). The reference for xing4_0 in
src/llm/g5n.ail.

DeepSeek 2's absorbed latent attention and experts (gguf_ref.GModel) in GLM-5.3-Flash's
streams (mHC, g5n_ref.py) with two differences: the read weights are `sigmoid(m * scale0 +
base)` without the epsilon, and the mix the Sinkhorn kernel returns (`c[dst + src * hc]` in
its terms) is read the other way round: stream d becomes `post[d] * out + sum_s c[d, s] *
stream_s`, i.e. `c[s + d * hc]` of the flat result. The output norm reads the streams' mean."""
import numpy as np

from gguf_ref import GModel, dequant, read_gguf


class XingModel(GModel):
    def __init__(self, path):
        super().__init__(path)
        data, meta, t = read_gguf(path)
        arch = meta["general.architecture"]
        g = lambda k, d=None: meta.get(f"{arch}.{k}", d)
        get = lambda name: GModel.cached(path, data, t[name]).astype(np.float64)
        vec = lambda name: dequant(data, t[name]).astype(np.float64).reshape(-1)
        self.hc = g("hyper_connection.count")
        self.iters = g("hyper_connection.sinkhorn_iterations")
        self.heps = float(g("hyper_connection.epsilon"))
        self.maps = []
        for i in range(len(self.layers)):
            p = f"blk.{i}"
            self.maps.append([(get(f"{p}.hc_{s}_fn.weight"), vec(f"{p}.hc_{s}_base.weight"),
                               vec(f"{p}.hc_{s}_scale.weight")) for s in ("attn", "ffn")])

    def hc_pre(self, xs, maps):
        fn, base, sc = maps
        hc = self.hc
        flat = np.concatenate(xs)
        m = fn @ (flat / np.sqrt(np.mean(flat * flat) + self.eps))
        sig = lambda v: 1.0 / (1.0 + np.exp(-v))
        pre = sig(m[:hc] * sc[0] + base[:hc])
        post = 2.0 * sig(m[hc:2 * hc] * sc[1] + base[hc:2 * hc])
        c = (m[2 * hc:] * sc[2] + base[2 * hc:]).reshape(hc, hc)  # kernel's [src][dst]
        c = np.exp(c - c.max(axis=1, keepdims=True))
        c = c / c.sum(axis=1, keepdims=True) + self.heps
        c = c / (c.sum(axis=0, keepdims=True) + self.heps)
        for _ in range(1, self.iters):
            c = c / (c.sum(axis=1, keepdims=True) + self.heps)
            c = c / (c.sum(axis=0, keepdims=True) + self.heps)
        cur = sum(pre[h] * xs[h] for h in range(hc))
        # Stream d reads the kernel's row d: c[d][s] (flat s + d * hc).
        return cur, post, c

    def hc_post(self, y, xs, post, c):
        return [post[d] * y + sum(c[d, s] * xs[s] for s in range(self.hc)) for d in range(self.hc)]

    def step(self, tok, pos):
        x = self.embed[tok].astype(np.float64)
        self.x0 = x
        xs = [x.copy() for _ in range(self.hc)]
        for i, L in enumerate(self.layers):
            cur, post, c = self.hc_pre(xs, self.maps[i][0])
            self.x_in = cur
            o = self.attn_block(i, L, self.norm(cur, L["ln1"], L["ln1b"]), pos)
            xs = self.hc_post(o, xs, post, c)
            cur, post, c = self.hc_pre(xs, self.maps[i][1])
            xs = self.hc_post(self.mlp(L, self.norm(cur, L["ln2"], L["ln2b"])), xs, post, c)
        x = self.norm(sum(xs) / self.hc, self.norm_w, self.norm_b)
        return np.concatenate([self.head[r:r + 16384] @ x for r in range(0, self.head.shape[0], 16384)])
