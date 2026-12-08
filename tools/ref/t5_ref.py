#!/usr/bin/env python3
"""The NumPy reference for a GGUF encoder-decoder (`t5`), in float64, as
llama.cpp's t5.cpp computes it: the encoder reads the prompt ids, the decoder
starts from `decoder_start_token_id` and decodes greedily. gguf_ref.py calls
`main` for such a file; the output has its lines (`tok ...`, `gen_ids ...`).

    t5_ref.py FILE.gguf "ID ID ..." [N]
"""
import math
import sys

import numpy as np

from gguf_ref import dequant, read_gguf


def bucket(key, query, n_buckets, bidirectional):
    # llama.cpp's llama_relative_position_bucket (maximum distance 128).
    nb = n_buckets // 2 if bidirectional else n_buckets
    exact = nb // 2
    rp = key - query
    b = 0
    if bidirectional:
        b += nb if rp > 0 else 0
        rp = abs(rp)
    else:
        rp = -min(rp, 0)
    if rp < exact:
        return b + rp
    lg = float(np.float32(math.log(rp / exact)))
    return b + min(int(math.floor(exact + lg * (nb - exact) / math.log(128 / exact))), nb - 1)


def gelu(x):
    return 0.5 * x * (1.0 + np.tanh(0.7978845608028654 * (x + 0.044715 * x ** 3)))


class T5:
    def __init__(self, path):
        data, meta, t = read_gguf(path)
        self.data, self.t, self.cache = data, t, {}
        arch = meta.get("general.architecture", "t5")
        g = lambda k, d=None: meta.get(f"{arch}.{k}", d)
        self.nh = g("attention.head_count")
        self.hd = g("attention.key_length", g("embedding_length") // self.nh)
        self.eps = g("attention.layer_norm_rms_epsilon", 1e-6)
        self.nb = g("attention.relative_buckets_count", 32)
        self.n_enc = g("block_count")
        self.n_dec = g("decoder_block_count", self.n_enc)
        start = g("decoder_start_token_id")
        self.start = start if start is not None else meta.get("tokenizer.ggml.bos_token_id", 0)
        self.eos = [meta.get("tokenizer.ggml.eos_token_id", 1)]
        self.emb = self.w("token_embd.weight")
        self.head = self.w("output.weight") if "output.weight" in t else self.emb

    def w(self, name):
        if name not in self.cache:
            self.cache[name] = dequant(self.data, self.t[name]).astype(np.float64)
        return self.cache[name]

    def has(self, name):
        return name in self.t

    def rms(self, x, w):
        return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + self.eps) * w

    def attn(self, q, k, v, bias):
        # q [nq, nh*hd], k and v [nk, nh*hd], bias [nh, nq, nk] or None; no scaling.
        nq, nk, nh, hd = q.shape[0], k.shape[0], self.nh, self.hd
        qh = q.reshape(nq, nh, hd).transpose(1, 0, 2)
        kh = k.reshape(nk, nh, hd).transpose(1, 0, 2)
        vh = v.reshape(nk, nh, hd).transpose(1, 0, 2)
        s = qh @ kh.transpose(0, 2, 1)
        if bias is not None:
            s = s + bias
        s = s - s.max(axis=-1, keepdims=True)
        p = np.exp(s)
        p /= p.sum(axis=-1, keepdims=True)
        return (p @ vh).transpose(1, 0, 2).reshape(nq, nh * hd)

    def mlp(self, p, h):
        up = h @ self.w(f"{p}.ffn_up.weight").T
        if self.has(f"{p}.ffn_gate.weight"):
            a = gelu(h @ self.w(f"{p}.ffn_gate.weight").T) * up
        else:
            a = np.maximum(up, 0.0)
        return a @ self.w(f"{p}.ffn_down.weight").T

    def rel(self, kind, i):
        name = f"{kind}.blk.{i}.attn_rel_b.weight"
        if not self.has(name):
            name = f"{kind}.blk.0.attn_rel_b.weight"
        if not self.has(name):
            return None
        return self.w(name).reshape(self.nb, self.nh)

    def encode(self, ids):
        x = self.emb[ids]
        n = len(ids)
        bk = np.array([[bucket(j, i, self.nb, True) for j in range(n)] for i in range(n)])
        for i in range(self.n_enc):
            p = f"enc.blk.{i}"
            h = self.rms(x, self.w(f"{p}.attn_norm.weight"))
            q, k, v = (h @ self.w(f"{p}.attn_{c}.weight").T for c in "qkv")
            r = self.rel("enc", i)
            bias = None if r is None else r[bk].transpose(2, 0, 1)
            x = x + self.attn(q, k, v, bias) @ self.w(f"{p}.attn_o.weight").T
            x = x + self.mlp(p, self.rms(x, self.w(f"{p}.ffn_norm.weight")))
        return self.rms(x, self.w("enc.output_norm.weight"))

    def decode(self, enc, toks):
        # The whole decoder input at once (causal), the logits of the last token.
        x = self.emb[toks]
        n = len(toks)
        bk = np.array([[bucket(j, i, self.nb, False) for j in range(n)] for i in range(n)])
        causal = np.where(np.arange(n)[None, :] > np.arange(n)[:, None], -np.inf, 0.0)
        for i in range(self.n_dec):
            p = f"dec.blk.{i}"
            h = self.rms(x, self.w(f"{p}.attn_norm.weight"))
            q, k, v = (h @ self.w(f"{p}.attn_{c}.weight").T for c in "qkv")
            r = self.rel("dec", i)
            bias = causal[None] if r is None else r[bk].transpose(2, 0, 1) + causal[None]
            x = x + self.attn(q, k, v, bias) @ self.w(f"{p}.attn_o.weight").T
            h = self.rms(x, self.w(f"{p}.cross_attn_norm.weight"))
            q = h @ self.w(f"{p}.cross_attn_q.weight").T
            k = enc @ self.w(f"{p}.cross_attn_k.weight").T
            v = enc @ self.w(f"{p}.cross_attn_v.weight").T
            x = x + self.attn(q, k, v, None) @ self.w(f"{p}.cross_attn_o.weight").T
            x = x + self.mlp(p, self.rms(x, self.w(f"{p}.ffn_norm.weight")))
        x = self.rms(x[-1], self.w("dec.output_norm.weight"))
        return self.head @ x


def main(path, ids, n):
    print("prompt_ids", " ".join(map(str, ids)))
    m = T5(path)
    enc = m.encode(ids)
    toks = [m.start]
    out = []
    for _ in range(n):
        logits = m.decode(enc, toks)
        nxt = int(np.argmax(logits))
        top = np.sort(logits)[-2:]
        print(f"tok {nxt} logit {logits[nxt]:.4f} margin {top[1] - top[0]:.4f}", flush=True)
        if nxt in m.eos:
            break
        out.append(nxt)
        toks.append(nxt)
    print("gen_ids", " ".join(map(str, out)))


if __name__ == "__main__":
    main(sys.argv[1], [int(x) for x in sys.argv[2].split()], int(sys.argv[3]) if len(sys.argv) > 3 else 16)
