"""SenseNova Loop (sensenova_loop) in float64, as the model's own code computes it
(modeling_sensenova_loop.py). The reference for src/llm/snloop.ail.

Qwen 3.5's layers (gguf_ref.GModel) run in the order of `loop.*`: layers `start` to `end`
`count` times over, each run with its own cache, the weights shared. From layer
`hyper_connection.start` to `end` the state is S streams, S copies on entering and their mean on
leaving. Each half of such a layer has a router over the streams side by side, normed together:
S sigmoids to read the streams by (times `pre_scale`), S doubled sigmoids to write the output by,
and an S x S mix of the old streams (a Sinkhorn form in logs, or the identity)."""
import numpy as np

import gguf_ref
from gguf_ref import GModel, dequant, read_gguf

ARCH = "sensenova_loop"


def order(meta):
    """Each run's layer in the file, and its number among the model's own layers."""
    g = lambda k, d: meta.get(f"{ARCH}.{k}", d)
    n = g("block_count", 0) - g("nextn_predict_layers", 0)
    s, e, c = g("loop.start", 0), g("loop.end", 0), g("loop.count", 1)
    out = []
    for i in range(n):
        if s <= i < s + c * (e - s):
            f = s + (i - s) % (e - s)
            out.append((f, f))
        else:
            out.append((i, i if i < s else i - (c - 1) * (e - s)))
    return out


def as_qwen35(path):
    """The file as Qwen 3.5's, every run of a layer named as a layer."""
    data, meta, t = read_gguf(path)
    m2 = {(k.replace(f"{ARCH}.", "qwen35.", 1) if k.startswith(f"{ARCH}.") else k): v for k, v in meta.items()}
    m2["general.architecture"] = "qwen35"
    t2 = {k: v for k, v in t.items() if not k.startswith("blk.")}
    for i, (f, _) in enumerate(order(meta)):
        p = f"blk.{f}."
        t2.update({f"blk.{i}.{k[len(p):]}": v for k, v in t.items() if k.startswith(p)})
    return data, m2, t2


class SnLoopModel(GModel):
    def __init__(self, path):
        gguf_ref.read_gguf = as_qwen35
        try:
            super().__init__(path)
        finally:
            gguf_ref.read_gguf = read_gguf
        data, meta, t = read_gguf(path)
        g = lambda k, d=None: meta.get(f"{ARCH}.hyper_connection.{k}", d)
        self.hc, self.iters = g("count", 1), g("sinkhorn_iterations", 0)
        self.fixed, self.pre = g("fixed_identity", False), g("pre_scale", 1.0)
        self.hs, self.he = g("start", 0), g("end", 0)
        self.own = [o for _, o in order(meta)]
        f64 = lambda name: dequant(data, t[name]).astype(np.float64)
        self.maps = []
        for f, o in order(meta):
            self.maps.append([(f64(f"blk.{f}.hc_{s}_fn.weight"), f64(f"blk.{f}.hc_{s}_fn.bias").reshape(-1))
                              for s in ("attn", "ffn")] if self.hs <= o < self.he else None)

    def route(self, xs, m):
        s = self.hc
        flat = xs.reshape(-1)
        v = m[0].reshape(-1, flat.size) @ (flat / np.sqrt(np.mean(flat * flat) + 1e-6)) + m[1]
        sig = lambda a: 1.0 / (1.0 + np.exp(-a))
        mix = np.eye(s)
        if not self.fixed:
            c = v[2 * s:].reshape(s, s)
            for _ in range(self.iters):
                c = c - np.logaddexp.reduce(c, axis=1, keepdims=True)
                c = c - np.logaddexp.reduce(c, axis=0, keepdims=True)
            mix = np.exp(c)
        return sig(v[:s]) @ xs * self.pre, 2.0 * sig(v[s:2 * s]), mix

    def mixer(self, i, L, x, pos):
        h = self.norm(x, L["ln1"], L["ln1b"])
        return self.gdn(L["gdn"], h) if L["gdn"] is not None else self.attn_block(i, L, h, pos)

    def step(self, tok, pos):
        x = self.embed[tok].astype(np.float64)
        ffn = lambda L, x: self.mlp(L, self.norm(x, L["ln2"], L["ln2b"]))
        for i, L in enumerate(self.layers):
            m = self.maps[i]
            if m is None:
                x = x + self.mixer(i, L, x, pos)
                x = x + ffn(L, x)
                continue
            if self.own[i] == self.hs:
                xs = np.stack([x] * self.hc)
            cur, post, mix = self.route(xs, m[0])
            xs = mix @ xs + post[:, None] * self.mixer(i, L, cur, pos)
            cur, post, mix = self.route(xs, m[1])
            xs = mix @ xs + post[:, None] * ffn(L, cur)
            if self.own[i] == self.he - 1:
                x = xs.mean(axis=0)
        x = self.norm(x, self.norm_w, self.norm_b)
        return np.concatenate([self.head[r:r + 16384] @ x for r in range(0, self.head.shape[0], 16384)])
