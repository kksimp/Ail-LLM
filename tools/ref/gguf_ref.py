#!/usr/bin/env python3
"""The NumPy reference (ref.py) on a GGUF file: every tensor dequantized to
float32 as the format defines it, then the same forward pass in float64.

    gguf_ref.py FILE.gguf "ID ID ..." [N]

The prompt is given as token ids (`ail-llm tokenize FILE.gguf PROMPT_FILE`);
the output has ref.py's lines. Formats: F32, F16, Q4_0, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K.
"""
import struct
import sys

import numpy as np

from ref import Model

SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 8: "Q8_0", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K"}
BLOCK = {"F32": (1, 4), "F16": (1, 2), "Q4_0": (32, 18), "Q8_0": (32, 34), "Q4_K": (256, 144), "Q6_K": (256, 210),
         "Q2_K": (256, 84), "Q3_K": (256, 110), "Q5_K": (256, 176)}


def read_gguf(path):
    data = np.memmap(path, dtype=np.uint8, mode="r")
    at = [0]

    def take(fmt):
        n = struct.calcsize("<" + fmt)
        v = struct.unpack_from("<" + fmt, data, at[0])[0]
        at[0] += n
        return v

    def text():
        n = take("Q")
        s = bytes(data[at[0]:at[0] + n]).decode("utf-8", "replace")
        at[0] += n
        return s

    def value(t):
        if t == 8:
            return text()
        if t == 9:
            et, n = take("I"), take("Q")
            if et == 8:
                for _ in range(n):
                    at[0] += 8 + struct.unpack_from("<Q", data, at[0])[0]
                return None
            at[0] += n * struct.calcsize("<" + SCALAR[et])
            return None
        return take(SCALAR[t])

    if bytes(data[:4]) != b"GGUF":
        raise SystemExit("not a GGUF file")
    at[0] = 4
    take("I")
    n_tensors, n_meta = take("Q"), take("Q")
    meta = {}
    for _ in range(n_meta):
        key = text()
        meta[key] = value(take("I"))
    infos = []
    for _ in range(n_tensors):
        name = text()
        dims = [take("Q") for _ in range(take("I"))]
        infos.append((name, dims[::-1], take("I"), take("Q")))
    align = meta.get("general.alignment", 32)
    base = (at[0] + align - 1) // align * align
    tensors = {}
    for name, shape, ty, off in infos:
        if ty not in TYPES:
            raise SystemExit(f"{name}: GGUF tensor type {ty} is not in this reference")
        tensors[name] = (TYPES[ty], shape, base + off)
    return data, meta, tensors


def dequant(data, info):
    kind, shape, off = info
    n = int(np.prod(shape))
    per, size = BLOCK[kind]
    raw = np.asarray(data[off:off + n // per * size])
    if kind == "F32":
        return raw.view(np.float32).reshape(shape)
    if kind == "F16":
        return raw.view(np.float16).astype(np.float32).reshape(shape)
    b = raw.reshape(-1, size)
    if kind == "Q4_0":
        d = b[:, :2].copy().view(np.float16).astype(np.float32)
        q = np.concatenate([b[:, 2:] & 15, b[:, 2:] >> 4], axis=1).astype(np.float32) - 8.0
        return (q * d).reshape(shape)
    if kind == "Q8_0":
        d = b[:, :2].copy().view(np.float16).astype(np.float32)
        q = b[:, 2:].copy().view(np.int8).astype(np.float32)
        return (q * d).reshape(shape)
    if kind in ("Q4_K", "Q5_K"):
        # d, dmin, 12 bytes of 6-bit scales and minimums, then (Q5_K) 32 bytes
        # of fifth bits, then 128 bytes of nibbles.
        d = b[:, 0:2].copy().view(np.float16).astype(np.float64)
        dmin = b[:, 2:4].copy().view(np.float16).astype(np.float64)
        s = b[:, 4:16].astype(np.int64)
        sc = np.concatenate([s[:, 0:4] & 63, (s[:, 8:12] & 15) | ((s[:, 0:4] >> 6) << 4)], axis=1)
        mn = np.concatenate([s[:, 4:8] & 63, (s[:, 8:12] >> 4) | ((s[:, 4:8] >> 6) << 4)], axis=1)
        qs = b[:, size - 128:].reshape(-1, 4, 32).astype(np.int64)
        q = np.stack([qs & 15, qs >> 4], axis=2).reshape(-1, 8, 32)
        if kind == "Q5_K":
            # Bit j of qh[l] is the fifth bit of weight l of sub-block j.
            qh = b[:, 16:48].astype(np.int64)
            q = q + 16 * np.stack([(qh >> j) & 1 for j in range(8)], axis=1)
        q = q.astype(np.float64)
        # One rounding to float32 of the exact value, as the usual f32 code gives.
        w = (d * sc)[:, :, None] * q - (dmin * mn)[:, :, None]
        return w.astype(np.float32).reshape(shape)
    if kind in ("Q2_K", "Q3_K"):
        # Weight k = 128n + 32j + l is bits 2j, 2j + 1 of qs[32n + l]; scale k // 16.
        qoff = 16 if kind == "Q2_K" else 32
        qs = b[:, qoff:qoff + 64].astype(np.int64).reshape(-1, 2, 1, 32)
        q = ((qs >> (2 * np.arange(4)).reshape(1, 1, 4, 1)) & 3).reshape(-1, 256)
        if kind == "Q2_K":
            # 16 bytes: a 4-bit scale low, a 4-bit minimum high; qs; d; dmin.
            s = b[:, :16].astype(np.int64)
            d = b[:, 80:82].copy().view(np.float16).astype(np.float64)
            dmin = b[:, 82:84].copy().view(np.float16).astype(np.float64)
            w = np.repeat(d * (s & 15), 16, axis=1) * q - np.repeat(dmin * (s >> 4), 16, axis=1)
        else:
            # hmask 32, qs 64, 12 bytes of 6-bit scales, d. A weight is q - 4
            # where bit 4n + j of hmask[l] is clear.
            hm = b[:, :32].astype(np.int64).reshape(-1, 1, 1, 32)
            bit = (4 * np.arange(2).reshape(1, 2, 1, 1) + np.arange(4).reshape(1, 1, 4, 1))
            q = q - 4 * (1 - ((hm >> bit) & 1)).reshape(-1, 256)
            s = b[:, 96:108].astype(np.int64)
            i = np.arange(16)
            sc = (((s[:, i % 8] >> (4 * (i // 8))) & 15) | (((s[:, 8 + i % 4] >> (2 * (i // 4))) & 3) << 4)) - 32
            d = b[:, 108:110].copy().view(np.float16).astype(np.float64)
            w = np.repeat(d * sc, 16, axis=1) * q
        return w.astype(np.float32).reshape(shape)
    # Q6_K: 128 bytes of low nibbles, 64 of high 2-bit pairs, 16 i8 scales, d.
    ql, qh = b[:, :128], b[:, 128:192]
    sc = b[:, 192:208].copy().view(np.int8).astype(np.float32)
    d = b[:, 208:210].copy().view(np.float16).astype(np.float32)
    out = np.empty((b.shape[0], 256), dtype=np.float32)
    for half in range(2):
        l4 = ql[:, 64 * half:64 * half + 64]
        h2 = qh[:, 32 * half:32 * half + 32]
        parts = [
            (l4[:, :32] & 15) | ((h2 & 3) << 4),
            (l4[:, 32:] & 15) | (((h2 >> 2) & 3) << 4),
            (l4[:, :32] >> 4) | (((h2 >> 4) & 3) << 4),
            (l4[:, 32:] >> 4) | (((h2 >> 6) & 3) << 4),
        ]
        for j, part in enumerate(parts):
            q = part.astype(np.float32) - 32.0
            for sub in range(2):
                s = d[:, 0] * sc[:, 8 * half + 2 * j + sub]
                lo = 128 * half + 32 * j + 16 * sub
                out[:, lo:lo + 16] = s[:, None] * q[:, 16 * sub:16 * sub + 16]
    return out.reshape(shape)


class GModel(Model):
    def __init__(self, path):
        data, meta, t = read_gguf(path)
        arch = meta["general.architecture"]
        eos = [meta.get(k, -1) for k in ["tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id"]]
        self.cfg = {"eos_token_id": eos}
        self.n_layers = meta[f"{arch}.block_count"]
        self.n_heads = meta[f"{arch}.attention.head_count"]
        self.n_kv = meta.get(f"{arch}.attention.head_count_kv", self.n_heads)
        self.dim = meta[f"{arch}.embedding_length"]
        self.hd = meta.get(f"{arch}.attention.key_length", self.dim // self.n_heads)
        self.eps = meta.get(f"{arch}.attention.layer_norm_rms_epsilon", 1e-6)
        self.theta = meta.get(f"{arch}.rope.freq_base", 10000.0)
        # llama.cpp's "normal" rotation (pairs side by side) for these
        # architectures, as its rope kernel computes it on the file's rows.
        self.rope_norm = arch in ROPE_NORM
        get = lambda name: dequant(data, t[name])
        half = self.hd // 2
        self.inv = 1.0 / (self.theta ** (np.arange(half, dtype=np.float64) * 2.0 / self.hd))
        if "rope_freqs.weight" in t:
            self.inv = self.inv / get("rope_freqs.weight").astype(np.float64)
        self.embed = get("token_embd.weight")
        self.head = get("output.weight") if "output.weight" in t else self.embed
        names = {"q_proj": "attn_q", "k_proj": "attn_k", "v_proj": "attn_v", "o_proj": "attn_output",
                 "gate_proj": "ffn_gate", "up_proj": "ffn_up", "down_proj": "ffn_down"}
        self.layers = []
        for i in range(self.n_layers):
            L = {ours: get(f"blk.{i}.{theirs}.weight") for ours, theirs in names.items()}
            for ours in ["q_proj", "k_proj", "v_proj"]:
                bias = f"blk.{i}.{names[ours]}.bias"
                L[ours + ".b"] = get(bias) if bias in t else 0.0
            L["ln1"] = get(f"blk.{i}.attn_norm.weight")
            L["ln2"] = get(f"blk.{i}.ffn_norm.weight")
            self.layers.append(L)
        self.norm = get("output_norm.weight")
        self.k = [[] for _ in range(self.n_layers)]
        self.v = [[] for _ in range(self.n_layers)]


ROPE_NORM = {"llama", "mistral3", "granite", "smollm3", "arcee", "internlm2", "minicpm", "xverse", "baichuan",
             "olmo", "plm", "ernie4_5", "deci", "command-r", "cohere2", "chatglm"}


def rope(self, x, pos):
    ang = pos * self.inv
    c, s = np.cos(ang), np.sin(ang)
    if self.rope_norm:
        a, b = x[..., 0::2], x[..., 1::2]
        out = np.empty_like(x)
        out[..., 0::2] = a * c - b * s
        out[..., 1::2] = b * c + a * s
        return out
    half = self.hd // 2
    a, b = x[..., :half], x[..., half:]
    return np.concatenate([a * c - b * s, b * c + a * s], axis=-1)


GModel.rope = rope


def main():
    path, ids = sys.argv[1], [int(x) for x in sys.argv[2].split()]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    print("prompt_ids", " ".join(map(str, ids)))
    m = GModel(path)
    logits = None
    for pos, tok in enumerate(ids):
        logits = m.step(tok, pos)
    out = []
    pos = len(ids)
    for _ in range(n):
        nxt = int(np.argmax(logits))
        top = np.sort(logits)[-2:]
        print(f"tok {nxt} logit {logits[nxt]:.4f} margin {top[1] - top[0]:.4f}", flush=True)
        out.append(nxt)
        if nxt in m.cfg["eos_token_id"]:
            break
        logits = m.step(nxt, pos)
        pos += 1
    print("gen_ids", " ".join(map(str, out)))


if __name__ == "__main__":
    main()
