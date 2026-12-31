#!/usr/bin/env python3
"""The NumPy reference (ref.py) on a GGUF file: every tensor dequantized to
float32 as the format defines it, then the same forward pass in float64.

    gguf_ref.py FILE.gguf "ID ID ..." [N]

The prompt is given as token ids (`ail-llm tokenize FILE.gguf PROMPT_FILE`);
the output has ref.py's lines. Formats: F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K to Q6_K, MXFP4, IQ4_NL, IQ4_XS,
and (through gguf-py, llama.cpp's own Python package, MIT) IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS,
IQ2_S, IQ3_XXS and IQ3_S.
"""
import math
import os
import struct
import sys

import numpy as np

from ref import Model
import ssm_ref

SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 20: "IQ4_NL", 23: "IQ4_XS", 30: "BF16", 34: "TQ1_0", 35: "TQ2_0", 143: "PTQ1_0", 39: "MXFP4", 26: "I32",
         16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 21: "IQ3_S", 22: "IQ2_S", 29: "IQ1_M"}
BLOCK = {"I32": (1, 4), "MXFP4": (32, 17), "IQ4_NL": (32, 18), "IQ4_XS": (256, 136), "F32": (1, 4), "F16": (1, 2), "BF16": (1, 2), "Q4_0": (32, 18), "Q4_1": (32, 20), "Q5_0": (32, 22), "Q5_1": (32, 24), "Q8_0": (32, 34), "Q4_K": (256, 144), "Q6_K": (256, 210),
         "Q2_K": (256, 84), "Q3_K": (256, 110), "Q5_K": (256, 176), "TQ1_0": (256, 54), "TQ2_0": (256, 66), "PTQ1_0": (128, 28),
         "IQ2_XXS": (256, 66), "IQ2_XS": (256, 74), "IQ2_S": (256, 82), "IQ3_XXS": (256, 98), "IQ3_S": (256, 110), "IQ1_S": (256, 50), "IQ1_M": (256, 56)}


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
            if key[0].startswith("prism.hadamard."):
                # The folded matrices' names and signs (`unfolder`).
                return [text() if et == 8 else take(SCALAR[et]) for _ in range(n)]
            if et == 8:
                # Strings are skipped, but for the vocabulary's end-of-turn texts (stop_ids).
                found = {}
                for i in range(n):
                    k = struct.unpack_from("<Q", data, at[0])[0]
                    if key[0] == "tokenizer.ggml.tokens" and k < 64:
                        w = bytes(data[at[0] + 8:at[0] + 8 + k]).decode("utf-8", "replace")
                        if w in EOT_TEXTS and w not in found:
                            found[w] = i
                    at[0] += 8 + k
                if key[0] == "tokenizer.ggml.tokens":
                    meta["tokenizer.ggml.eot_texts"] = found
                return None
            if n > 4096 and key[0].endswith(".engram.token_map"):
                # Engram's token map (hy4f_ref.py): one entry a token.
                size = struct.calcsize("<" + SCALAR[et])
                out = np.frombuffer(bytes(data[at[0]:at[0] + n * size]), dtype="<" + SCALAR[et]).tolist()
                at[0] += n * size
                return out
            if n > 4096:
                size = struct.calcsize("<" + SCALAR[et])
                if key[0] == "tokenizer.ggml.token_type" and "tokenizer.ggml.eot_texts" in meta:
                    # Only control and user-defined tokens end a generation (ail-llm's specials).
                    meta["tokenizer.ggml.eot_texts"] = {
                        w: i for w, i in meta["tokenizer.ggml.eot_texts"].items()
                        if struct.unpack_from("<" + SCALAR[et], data, at[0] + i * size)[0] in (3, 4)}
                at[0] += n * size
                return None
            # A short array of numbers (per-layer values: LFM2's head_count_kv; OpenELM's and
            # DeciLM's head counts and widths; Apertus's xIELU).
            return [take(SCALAR[et]) for _ in range(n)]
        return take(SCALAR[t])

    if bytes(data[:4]) != b"GGUF":
        raise SystemExit("not a GGUF file")
    at[0] = 4
    take("I")
    n_tensors, n_meta = take("Q"), take("Q")
    meta = {}
    key = [""]
    for _ in range(n_meta):
        key[0] = text()
        meta[key[0]] = value(take("I"))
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


def dequant_rows(data, info, r0, r1):
    """Rows r0 to r1 - 1 of a 2-D or 3-D tensor seen as a matrix of all its rows
    (a 3-D tensor of experts is n_expert * rows rows)."""
    kind, shape, off = info
    cols = shape[-1]
    per, size = BLOCK[kind]
    rowb = cols // per * size
    return dequant(data, (kind, [r1 - r0, cols], off + r0 * rowb))


def dequant(data, info):
    kind, shape, off = info
    n = int(np.prod(shape))
    per, size = BLOCK[kind]
    raw = np.asarray(data[off:off + n // per * size])
    if kind == "F32":
        return raw.view(np.float32).reshape(shape)
    if kind == "F16":
        return raw.view(np.float16).astype(np.float32).reshape(shape)
    if kind == "BF16":
        return (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(shape)
    b = raw.reshape(-1, size)
    if kind == "Q4_0":
        d = b[:, :2].copy().view(np.float16).astype(np.float32)
        q = np.concatenate([b[:, 2:] & 15, b[:, 2:] >> 4], axis=1).astype(np.float32) - 8.0
        return (q * d).reshape(shape)
    if kind == "IQ4_NL":
        # Q4_0's layout, each nibble an index into llama.cpp's kvalues_iq4nl.
        kv = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], dtype=np.float32)
        d = b[:, :2].copy().view(np.float16).astype(np.float32)
        q = np.concatenate([b[:, 2:] & 15, b[:, 2:] >> 4], axis=1)
        return (kv[q] * d).reshape(shape)
    if kind == "IQ4_XS":
        # d, scales_h (two high bits of eight 6-bit scales), scales_l (their low
        # nibbles), 128 bytes of nibbles: block ib of 32 is IQ4_NL's with d * (ls - 32).
        kv = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], dtype=np.float64)
        d = b[:, :2].copy().view(np.float16).astype(np.float64)
        sh = b[:, 2:4].copy().view(np.uint16).astype(np.int64)
        out = np.empty((len(b), 256), dtype=np.float32)
        for ib in range(8):
            ls = ((b[:, 4 + ib // 2].astype(np.int64) >> (4 * (ib % 2))) & 15) | (((sh[:, 0] >> (2 * ib)) & 3) << 4)
            qs = b[:, 8 + 16 * ib:24 + 16 * ib]
            q = np.concatenate([qs & 15, qs >> 4], axis=1)
            out[:, 32 * ib:32 * ib + 32] = (d[:, 0] * (ls - 32))[:, None] * kv[q]
        return out.reshape(shape)
    if kind == "MXFP4":
        # An E8M0 exponent e, 16 bytes of nibbles; weight kvalues[nibble] * 2^(e - 128).
        kv = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=np.float64)
        s = np.ldexp(1.0, b[:, 0].astype(np.int64) - 128)
        q = np.concatenate([b[:, 1:] & 15, b[:, 1:] >> 4], axis=1)
        return (kv[q] * s[:, None]).astype(np.float32).reshape(shape)
    if kind in ("Q4_1", "Q5_0", "Q5_1"):
        # d (and m for _1), then (Q5) 32 fifth bits, then 16 bytes of nibbles:
        # weight j < 16 the low nibble of byte j, weight j + 16 the high one.
        d = b[:, :2].copy().view(np.float16).astype(np.float32)
        at = 4 if kind != "Q5_0" else 2
        m = b[:, 2:4].copy().view(np.float16).astype(np.float32) if kind != "Q5_0" else None
        qs = b[:, size - 16:].astype(np.int64)
        q = np.concatenate([qs & 15, qs >> 4], axis=1)
        if kind != "Q4_1":
            qh = b[:, at:at + 4].copy().view(np.uint32).astype(np.int64)
            q = q | (((qh >> np.arange(32)) & 1) << 4)
        if kind == "Q5_0":
            return ((q - 16).astype(np.float32) * d).reshape(shape)
        return (q.astype(np.float32) * d + m).reshape(shape)
    if kind.startswith("IQ") and kind not in ("IQ4_NL", "IQ4_XS"):
        # The codebook formats, by gguf-py's dequantize (llama.cpp's own port of
        # ggml's dequantize_row_iq*): an implementation apart from ail-llm's iq.ail.
        from gguf import GGMLQuantizationType, quants
        return quants.dequantize(raw, GGMLQuantizationType[kind]).astype(np.float32).reshape(shape)
    if kind == "TQ2_0":
        # ggml's dequantize_row_tq2_0: byte j + m of each half holds weights
        # j * 4 + 32 l + m in bit pairs l; the weight (q - 1) * d.
        d = b[:, 64:66].copy().view(np.float16).astype(np.float32)
        qs = b[:, :64].astype(np.int64).reshape(-1, 2, 1, 32)
        q = ((qs >> (2 * np.arange(4)).reshape(1, 1, 4, 1)) & 3).reshape(-1, 256)
        return ((q - 1).astype(np.float32) * d).reshape(shape)
    if kind == "TQ1_0":
        # ggml's dequantize_row_tq1_0: base-3 digits, the first the most significant.
        d = b[:, 52:54].copy().view(np.float16).astype(np.float32)
        p3 = np.array([1, 3, 9, 27, 81], dtype=np.int64)

        def digits(qb, n):
            return ((((qb[:, None, :] * p3[:n, None]) & 255) * 3) >> 8).reshape(qb.shape[0], -1)
        qa = b[:, :32].astype(np.int64)
        qb = b[:, 32:48].astype(np.int64)
        qh = b[:, 48:52].astype(np.int64)
        q = np.concatenate([digits(qa, 5), digits(qb, 5), digits(qh, 4)], axis=1)
        return ((q - 1).astype(np.float32) * d).reshape(shape)
    if kind == "PTQ1_0":
        # ggml's dequantize_row_ptq1_0: TQ1_0's digits in blocks of 128.
        d = b[:, 26:28].copy().view(np.float16).astype(np.float32)
        out = []
        for lo, hi, n in ((0, 16, 5), (16, 24, 5), (24, 26, 4)):
            qb = b[:, None, lo:hi].astype(np.int64) * 3 ** np.arange(n)[:, None]
            out.append((((qb & 255) * 3) >> 8).reshape(len(b), -1))
        return ((np.concatenate(out, axis=1) - 1).astype(np.float32) * d).reshape(shape)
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


class LazyMat:
    """A quantized matrix (all its rows, as dequant_rows sees a 3-D tensor) dequantized to
    float32 a few rows at a time whenever it is used: the same values as dequant's."""

    def __init__(self, data, info, r0=0, r1=None):
        self.data, self.info = data, info
        rows = int(np.prod(info[1][:-1]))
        self.r0, self.r1 = r0, rows if r1 is None else r1
        self.shape = (self.r1 - self.r0, info[1][-1])
        self.ndim = 2

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, i):
        if isinstance(i, slice):
            a, b, st = i.indices(self.shape[0])
            assert st == 1
            return LazyMat(self.data, self.info, self.r0 + a, self.r0 + b)
        if i < 0:
            i += self.shape[0]
        return dequant_rows(self.data, self.info, self.r0 + i, self.r0 + i + 1)[0]

    def __matmul__(self, x):
        step = max(1, (1 << 22) // self.shape[1])
        return np.concatenate([dequant_rows(self.data, self.info, r, min(r + step, self.r1)) @ x
                               for r in range(self.r0, self.r1, step)])


# The texts ail-llm and llama.cpp take as an end of generation wherever a vocabulary has
# them (src/llm/tok.ail EOG_TEXTS).
EOT_TEXTS = ["<|eot_id|>", "<|eot|>", "<|im_end|>", "<|end|>", "<|return|>", "<|call|>", "<end_of_turn>",
             "<|endoftext|>", "<|eom_id|>", "<EOT>", "_<EOT>", "[EOT]", "[EOS]", "<|end_of_text|>",
             "<end_of_utterance>", "<\uff5cend\u2581of\u2581sentence\uff5c>", "</s>", "<|flush|>", "<|calls|>",
             "<eos>", "<turn|>", "<|tool_response>", "[e~[", "<|ifm|im_end|>"]


def stop_ids(meta):
    """The ids that end generation: the end token, the file's eot_token_id and every token of
    the vocabulary's EOT_TEXTS (llama.cpp's end-of-generation set)."""
    ids = [meta.get("tokenizer.ggml.eos_token_id", -1), meta.get("tokenizer.ggml.eot_token_id", -1)]
    return ids + list(meta.get("tokenizer.ggml.eot_texts", {}).values())


def get_opt(data, t, name):
    return dequant(data, t[name]).astype(np.float64) if name in t else None


ROPE_NORM = {"llama", "llada", "llama4", "deci", "baichuan", "internlm2", "minicpm", "xverse", "command-r", "cohere2", "cohere2moe", "olmo", "arctic", "deepseek", "deepseek2", "deepseek32", "deepseek4", "deepseek41", "muse-glimmer", "xing4_0", "muse-spark", "plm", "chatglm", "granite", "granitemoe", "granitemoeshared", "granitehybrid", "graniteswitch", "granite_swa", "chameleon", "bailingmoe", "neo-bert", "smollm3", "arcee", "ernie4_5", "ernie4_5-moe", "mistral3", "eagle3", "mistral4", "mistral-large4", "llama-embed", "maincoder", "glm-dsa", "dots3note", "nanbeige", "pockettts", "moshi", "zonos3", "limite", "tiny-voca", "ergo", "hy_v4", "ernie5_5"}
SWA_PATTERN = {"llama4": 4, "exaone-moe": 4, "afmoe": 4, "smallthinker": 4, "gpt-oss": 2, "openai-moe": 2, "gemma2": 2, "gemma3": 6, "olmo2": 4, "exaone4": 4, "cohere2": 4, "gemma3n": 5, "gemma4": 5, "granite_swa": 0, "lfm3": 0, "spark2_5": 0, "plamo3": 8, "domynedge": 0, "limite": 4, "mellum": 4, "maple": 0, "bienenelfe1": 0, "kolibri1": 0, "maion-coder": 0, "flint": 0, "ricursive": 5, "ergo": 4, "muse-glimmer": 4, "beam": 0, "muse-spark": 0, "laguna": 4, "mimo2": 0, "step35": 0, "dots3note": 0, "cohere2moe": 4, "aion": 0}
LN_ARCHS = {"jais", "jais2", "gpt2", "gptneox", "phi2", "stablelm", "starcoder", "starcoder2", "falcon", "bloom", "mpt", "command-r",
            "cohere2", "orion", "nemotron", "codeshell", "olmo", "dbrx"}
PARALLEL = {"phi2", "falcon", "command-r", "cohere2", "cohere2moe", "plamo"}
RELU_SQR = {"arcee", "nemotron", "plm", "jais2", "ergo"}
MROPE_ARCHS = {"qwen2vl", "qwen3vl", "qwen3vlmoe", "hunyuan_vl", "qwen35", "qwen35moe", "paddleocr"}
IMROPE_ARCHS = {"qwen3vl", "qwen3vlmoe", "qwen35", "qwen35moe"}


def mrope_rotates(secs, imrope, half):
    """ggml's M-RoPE for a text token, positions [p, p, p, 0]: 1.0 for each frequency
    pair that turns by p (sections t, h, w), 0.0 for those of the fourth section,
    which turn by 0 (ggml_mrope_cache_init; interleaved for Qwen3-VL)."""
    s = list(secs) + [0] * (4 - len(secs))
    tot = sum(s[:4])
    out = np.ones(half)
    for i in range(half):
        sec = i % tot
        if imrope:
            turns = ((sec % 3 == 1 and sec < 3 * s[1]) or (sec % 3 == 2 and sec < 3 * s[2])
                     or (sec % 3 == 0 and sec < 3 * s[0]))
        else:
            turns = sec < s[0] + s[1] + s[2]
        out[i] = 1.0 if turns else 0.0
    return out


NO_ROPE = {"gpt2", "starcoder", "bloom", "mpt", "refact", "jais", "kimi-linear"}


def unfolder(meta):
    """Turns the Hadamard-folded matrices of a file (`prism.hadamard.*`) back into the plain
    ones: a folded row is the plain row times the signs of its columns, then transformed
    in blocks (the transform undoes itself), and so is a row of a folded embedding. A function
    of a tensor's name and value."""
    m = lambda k, d=None: meta.get(f"prism.hadamard.{k}", d)
    if m("version") is None:
        return lambda name, w: w
    names, block = set(m("weight_names")) | set(m("inverse_weight_names", [])), m("block_size")
    if m("tied_output"):
        names.add("token_embd.weight")
    signs, at = {}, 0
    if m("sign_mode") == "explicit":
        for n in m("sign_widths"):
            signs[n] = np.array(m("sign_values")[at:at + n], dtype=np.float32)
            at += n

    def f(name, w):
        if name not in names:
            return w
        x = w.reshape(-1, block).copy()
        s = 1
        while s < block:
            y = x.reshape(len(x), -1, 2, s)
            x = np.stack([y[:, :, 0] + y[:, :, 1], y[:, :, 0] - y[:, :, 1]], axis=2)
            s *= 2
        x = x.reshape(w.shape) / np.sqrt(block).astype(np.float32)
        return x * signs[w.shape[-1]] if w.shape[-1] in signs else x
    return f


class GModel(Model):
    """The decoder as llama.cpp's graphs for these architectures compute it, in float64:
    llama/qwen2/qwen3/gemma2/gemma3 (RMSNorm, GQA, rotary, gated MLP, optional q/k norms,
    post norms, sliding windows and soft caps)."""

    def __init__(self, path):
        data, meta, t = read_gguf(path)
        arch = meta["general.architecture"]
        g = lambda k, d=None: meta.get(f"{arch}.{k}", d)
        self.cfg = {"eos_token_id": stop_ids(meta)}
        self.n_layers = g("block_count") - g("nextn_predict_layers", 0)
        # Head counts and MLP widths may be per layer (OpenELM, DeciLM): lists. A KV head
        # count of 0 marks a layer without attention (LFM2's short convolutions, lfm.ail).
        per = lambda v: list(v)[:self.n_layers] if isinstance(v, list) else [v] * self.n_layers
        self.nh_l = per(g("attention.head_count", 0))
        nkv = per(g("attention.head_count_kv", self.nh_l))
        self.recr = [k == 0 for k in nkv]
        self.nkv_l = [k or h for k, h in zip(nkv, self.nh_l)]
        self.ffn_l = per(g("feed_forward_length"))
        self.n_heads = max(self.nh_l)
        self.n_kv = max(k for k, r in zip(self.nkv_l, self.recr) if not r) if not all(self.recr) else self.n_heads
        self.dim = g("embedding_length")
        h0 = next((h for h in self.nh_l if h), 0)  # a state-space layer has no heads (ssm_ref.py)
        self.hd = g("attention.key_length", self.dim // h0 if h0 else 0)
        if g("attention.kv_lora_rank_swa") is not None:
            # dots.llm3: each layer's latent attention rows padded with zeros to the widest.
            self.hd = max(self.hd, g("attention.key_length_swa", self.hd))
        self.eps = g("attention.layer_norm_rms_epsilon", g("attention.layer_norm_epsilon", 1e-6))
        # Cohere 2 MoE: LayerNorms where the file gives no RMS epsilon.
        self.ln = arch in LN_ARCHS or (arch == "cohere2moe" and g("attention.layer_norm_rms_epsilon") is None)
        # K2-Horizon: the hidden state's RMSNorms over equal groups of its features.
        self.groups = max(1, g("attention.group_norm_groups", 1)) if arch == "k2-horizon" else 1
        self.alibi = g("attention.max_alibi_bias",
                       8.0 if arch in ("bloom", "refact") or (arch == "baichuan" and self.n_layers == 40) else 0.0)
        self.relu_sqr = arch in RELU_SQR
        # GPT-NeoX: the file's activation, else the exact GELU (llama.cpp; the 20B says gelu_fast).
        self.neox_act = None
        if arch == "gptneox":
            big = self.n_layers == 44 and self.ffn_l[0] == 24576
            self.neox_act = g("hidden_activation", "gelu_fast" if big else "gelu")
        self.clamp = g("attention.clamp_kqv", 0.0)
        self.theta = g("rope.freq_base", 10000.0)
        if arch == "hunyuan_vl" and g("rope.scaling.alpha", 0.0) > 0.0:
            # XDRoPE's NTK-aware base (llama.cpp's hunyuan_vl)
            self.theta *= g("rope.scaling.alpha") ** (self.hd / (self.hd - 2))
        gemma = arch in ("gemma", "gemma2", "gemma3")
        # GLM 4 rotates pairs too, unless the file has M-RoPE sections (rows in NeoX order).
        self.rope_norm = arch in ROPE_NORM or (arch in ("glm4", "bailingmoe3")
                                               and f"{arch}.rope.dimension_sections" not in meta)
        self.gelu = gemma
        self.gelu_erf = arch == "spark2_5"
        self.emb_scale = float(np.sqrt(self.dim)) if gemma or arch == "afmoe" else g("embedding_scale", 78.38367176906169 if arch == "grok" else 1.0)
        scale = g("attention.scale", 0.0)
        if arch == "grok":
            scale = g("attention.output_scale", 0.08838834764831845)  # then capped at 30
        if not scale and gemma:
            big = (arch == "gemma2" and self.n_layers == 46) or (arch == "gemma3" and self.n_layers == 62)
            scale = 1.0 / np.sqrt(self.dim / self.n_heads if big else self.hd)
        if not scale and arch == "bailingmoe":
            scale = 1.0 / np.sqrt(g("rope.dimension_count", self.hd))
        if not scale and arch == "jais":
            scale = 1.0 / self.hd
        self.scale = scale or 1.0 / np.sqrt(self.hd or 1)
        self.qk_after = arch in ("hunyuan-dense", "hunyuan-moe", "hunyuan_vl", "maincoder")
        self.rms_bias = arch == "phimoe"  # llama.cpp's phi3 graph adds the RMSNorms' biases
        self.att_cap = g("attn_logit_softcapping", 50.0 if arch == "gemma2" else 30.0 if arch == "grok" else 0.0)
        self.fin_cap = g("final_logit_softcapping", 30.0 if arch in ("gemma2", "gemma3n") else 0.0)
        swa = g("attention.sliding_window", {"gemma2": 4096, "exaone-moe": 128}.get(arch, 0)) if arch in SWA_PATTERN else 0
        self.l4 = arch == "llama4"
        self.softplus_gate = arch == "laguna"
        # MiMo-V2: values narrower than the keys, and the attention's output scaled.
        self.v_scale = g("attention.value_scale", 1.0) or 1.0
        if self.l4:
            # Chunks of 8192 unless the file sets a window of 0; the 128-expert model
            # has no norm of its rotated heads.
            swa = 0 if g("attention.sliding_window", 1) == 0 else 8192
            self.l4_chunk = swa > 0
            self.l4_kq_norm = g("expert_count") != 128
        if arch == "smallthinker" and swa:
            swa = 4096  # llama.cpp's window for SmallThinker, whatever the file says
        pat = g("attention.sliding_window_pattern", SWA_PATTERN.get(arch, 0))
        dense_first = arch in ("smallthinker", "laguna", "cohere2moe")
        if isinstance(pat, list):
            self.swa = [swa if (i < len(pat) and pat[i]) else 0 for i in range(self.n_layers)]
        elif dense_first:
            self.swa = [swa if (pat == 0 or i % pat != 0) and pat != 1 else 0 for i in range(self.n_layers)]
        else:
            self.swa = [swa if (pat == 0 or i % pat < pat - 1) and pat != 1 else 0 for i in range(self.n_layers)]
        nz = lambda x: x or 1.0
        minicpm = arch in ("minicpm", "minicpm3")
        self.res_scale = nz(g("residual_scale", 1.4 / np.sqrt(self.n_layers) if minicpm else 1.0))
        self.logit_scale = nz(g("logit_scale", 256.0 / self.dim if minicpm else 0.5773502691896257 if arch == "grok" else 1.0))
        if minicpm and not gemma:
            self.emb_scale = g("embedding_scale", 12.0)
        if arch in ("command-r", "cohere2", "cohere2moe", "grok", "minicpm3", "muse-glimmer", "muse-spark"):
            self.logit_scale = 1.0 / self.logit_scale
        if not gemma:
            self.emb_scale = nz(self.emb_scale)
        if arch in NO_ROPE or (arch == "baichuan" and self.n_layers != 32):
            self.rope_on = [False] * self.n_layers
        elif arch == "smollm3":
            self.rope_on = [(i + 1) % 4 != 0 for i in range(self.n_layers)]
        elif arch in ("exaone4", "cohere2") and swa:
            self.rope_on = [bool(w) for w in self.swa]
        elif arch == "cohere2moe":
            lead = g("leading_dense_block_count", 0)
            self.rope_on = [bool(w) or i < lead for i, w in enumerate(self.swa)]
        elif arch == "jamba" or (arch == "granitehybrid" and not g("rope.scaling.finetuned", True)):
            self.rope_on = [False] * self.n_layers  # llama.cpp's rope switch for Granite 4
        elif arch in ("exaone-moe", "limite", "maple", "bienenelfe1", "kolibri1", "maion-coder", "ricursive", "ergo", "muse-glimmer", "beam", "muse-spark"):
            self.rope_on = [bool(w) for w in self.swa]
        elif arch == "llama4" and swa:
            self.rope_on = [(i + 1) % 4 != 0 for i in range(self.n_layers)]
        elif arch == "afmoe":
            self.rope_on = [(i + 1) % 4 != 0 for i in range(self.n_layers)]
        elif arch == "smallthinker" and swa:
            self.rope_on = [i % 4 != 0 for i in range(self.n_layers)]
        else:
            self.rope_on = [True] * self.n_layers
        rp = g("attention.rope_pattern")
        if isinstance(rp, list):
            # llama.cpp's per-layer rope_pattern (Granite SWA, Domyn-Edge).
            self.rope_on = [i < len(rp) and bool(rp[i]) for i in range(self.n_layers)]
        unfold = unfolder(meta)
        get = lambda name: unfold(name, self.cached(path, data, t[name]))
        opt = lambda name: get(name).astype(np.float64) if name in t else None
        # A post norm named NAME.weight, or NAME alone (PLaMo 3's files).
        post = lambda name: opt(name + ".weight") if name + ".weight" in t else opt(name)
        self.n_rot = g("rope.dimension_count", self.hd)
        if arch == "deepseek2-ocr":
            self.n_rot = self.hd  # llama.cpp rotates the whole head whatever the file says
        # SenseNova U1: a text token turns each head's temporal half only; its q/k norms are
        # over the two halves apart.
        self.qk_parts = 2 if arch == "sensenova_u1" else 1
        # Beam: full layers' queries times (1 + (pos + 1) / length) ^ scale; residual sums
        # weighing branch i by 1 / sqrt(i) and the stream by sqrt((i - 1) / i).
        self.beam = arch == "beam"
        self.chameleon = arch == "chameleon"
        self.spark = arch == "muse-spark"
        self.beam_temp = (g("attention.temperature_scale", 0.1), g("attention.temperature_length", 2048))
        if arch == "sensenova_u1":
            self.n_rot = self.hd // 2
        # Step 3.5: the full layers turn half the file's count, the window ones all of it.
        n_rot_file = self.n_rot
        if arch == "step35":
            self.n_rot //= 2
        half = self.n_rot // 2
        ar = np.arange(half, dtype=np.float64) * 2.0 / self.n_rot
        self.inv = 1.0 / (self.theta ** ar)
        self.mscale = 1.0
        if "rope_freqs.weight" in t:
            # Step 3.5's table is for its widest rotation; the full layers take its first factors.
            self.inv = self.inv / get("rope_freqs.weight").astype(np.float64)[:half]
        elif "rope_factors_short.weight" in t:
            self.inv = self.inv / get("rope_factors_short.weight").astype(np.float64)
            self.mscale = g("rope.scaling.attn_factor", 1.0)
        else:
            factor = g("rope.scaling.factor", 0.0) or g("rope.scale_linear", 0.0)
            if factor and factor != 1.0 and g("rope.scaling.type") != "yarn":
                self.inv = self.inv / factor
        secs = g("rope.dimension_sections")
        if arch in MROPE_ARCHS and secs and secs[0] > 0 and secs[1] > 0:
            self.inv = self.inv * mrope_rotates(secs, arch in IMROPE_ARCHS, half)
        self.inv_swa = None
        self.swa_plain = False
        # OLMo 2/3, Cohere 2 and EXAONE 4 rotate their window layers with the global base.
        swa_global = arch in ("olmo2", "cohere2", "cohere2moe", "exaone4", "flint", "ergo")
        if not swa_global and (arch in ("gemma3", "gemma3n") or n_rot_file != self.n_rot or g("rope.freq_base_swa") is not None):
            # The window layers may rotate their own count (rope.dimension_count_swa).
            nrs = g("rope.dimension_count_swa", n_rot_file)
            self.inv_swa = 1.0 / (g("rope.freq_base_swa", 10000.0 if arch in ("gemma3", "gemma3n") else self.theta) ** (np.arange(nrs // 2, dtype=np.float64) * 2.0 / nrs))
        factor = g("rope.scaling.factor", 0.0)
        if g("rope.scaling.type") == "yarn" and factor and factor != 1.0:
            # ggml's rope_yarn, ext_factor 1, truncated correction dims; the magnitude as
            # llama-context works it out (see src/llm/yarn.ail).
            n_orig = g("rope.scaling.original_context_length", g("context_length"))
            corr = lambda beta: self.n_rot * np.log(n_orig / (beta * 2 * np.pi)) / (2 * np.log(self.theta))
            lo = max(0.0, np.floor(corr(g("rope.scaling.yarn_beta_fast", 32.0))))
            hi = min(self.n_rot - 1.0, np.ceil(corr(g("rope.scaling.yarn_beta_slow", 1.0))))
            ramp = 1.0 - np.clip((np.arange(half) - lo) / max(0.001, hi - lo), 0.0, 1.0)
            mix = (1.0 / factor) * (1.0 - ramp) + ramp
            if arch == "olmo2" and swa:
                # OLMo 3: plain RoPE on the window layers, no YaRN frequencies or magnitude.
                self.inv_swa = self.inv.copy()
                self.swa_plain = True
            if arch in ("plamo3", "laguna") and swa:
                # PLaMo 3, Laguna: the window layers' frequency scale stays 1 (their own base, plain).
                self.swa_plain = True
            if arch in ("mellum", "aion") and swa:
                # Mellum, Aion: so do their window layers, by the global base where the file has none.
                if self.inv_swa is None:
                    self.inv_swa = self.inv.copy()
                self.swa_plain = True
            self.inv = self.inv * mix
            if self.inv_swa is not None and not self.swa_plain:
                self.inv_swa = self.inv_swa * mix
            ms = 1.0 + 0.1 * np.log(factor)
            raw = 0.0 if arch == "glm-dsa" else g("rope.scaling.yarn_log_multiplier", 0.0)  # GLM 5 reads none
            if raw and arch == "deepseek2":
                ms = 1.0
            elif raw and arch in ("mistral4", "deepseek32", "xing4_0"):
                # DeepSeek 2's loader (the key over 0.1), the generic attention factor.
                ms = (1.0 + 0.1 * np.log(factor)) / (1.0 + 0.1 * (raw / 0.1) * np.log(factor))
            elif raw:
                ms = (1.0 + 0.1 * np.log(factor)) / (1.0 + 0.1 * raw * np.log(factor))
            if arch == "olmo2" and g("rope.scaling.attn_factor", 1.0) != 1.0:
                ms = 1.0  # OLMo 3's files: the attention factor is the whole magnitude (llama.cpp's olmo2)
            self.mscale = ms * g("rope.scaling.attn_factor", 1.0)
        self.embed = get("token_embd.weight" if "token_embd.weight" in t else "output.weight")
        self.head = get("output.weight") if "output.weight" in t else self.embed
        names = {"q_proj": "attn_q", "k_proj": "attn_k", "v_proj": "attn_v", "o_proj": "attn_output",
                 "gate_proj": "ffn_gate", "up_proj": "ffn_up", "down_proj": "ffn_down"}
        self.layers = []
        for i in range(self.n_layers):
            nq, nk, ffn = self.nh_l[i] * self.hd, self.nkv_l[i] * self.hd, self.ffn_l[i]
            L = {ours: get(f"blk.{i}.{theirs}.weight") for ours, theirs in names.items()
                 if f"blk.{i}.{theirs}.weight" in t}
            L["ssm"] = ssm_ref.load(meta, arch, t, get, i)
            if "up_proj" not in L and f"blk.{i}.ffn_gate_inp.weight" not in t:
                L["up_proj"] = None  # no MLP (Mamba)
            if f"blk.{i}.attn_qkv.weight" in t:
                w = get(f"blk.{i}.attn_qkv.weight")
                L["q_proj"], L["k_proj"], L["v_proj"] = w[:nq], w[nq:nq + nk], w[nq + nk:]
            if f"blk.{i}.ffn_gate_inp.weight" in t:
                L.pop("gate_proj", None)
                L.pop("up_proj", None)
            elif L["up_proj"] is None:
                L["gate_proj"] = None
            elif "gate_proj" not in L:
                if len(L["up_proj"]) == ffn:
                    L["gate_proj"] = None
                else:
                    L["gate_proj"], L["up_proj"] = L["up_proj"][:ffn], L["up_proj"][ffn:]
            if f"blk.{i}.attn_qkv.bias" in t:
                b = get(f"blk.{i}.attn_qkv.bias").astype(np.float64)
                L["q_proj.b"], L["k_proj.b"], L["v_proj.b"] = b[:nq], b[nq:nq + nk], b[nq + nk:]
            for ours in ["o_proj", "up_proj", "down_proj", "gate_proj"]:
                bias = f"blk.{i}.{names[ours]}.bias"
                L[ours + ".b"] = get(bias).astype(np.float64) if bias in t else 0.0
            if arch in ("ernie4_5", "ernie4_5-moe", "falcon-h1"):
                L["o_proj.b"] = 0.0  # llama.cpp's ERNIE 4.5 graph has no wo_b
            for ours in ["q_proj", "k_proj", "v_proj"]:
                if ours + ".b" in L:
                    continue
                bias = f"blk.{i}.{names[ours]}.bias"
                L[ours + ".b"] = get(bias) if bias in t else 0.0
            # Falcon 40B: attn_norm is the MLP's (ln_mlp), attn_norm_2 the attention's (ln_attn).
            swapped = arch == "falcon" and f"blk.{i}.attn_norm_2.weight" in t
            n1 = "attn_norm_2" if swapped else "attn_norm"
            L["ln1"] = opt(f"blk.{i}.{n1}.weight")
            n2 = "ffn_norm" if f"blk.{i}.ffn_norm.weight" in t else (
                "post_attention_norm" if arch in ("seed_oss", "glm4moe", "qwen3next", "qwen35", "qwen35moe", "clover_moe") else "attn_norm_2")
            grok_post = f"blk.{i}.attn_output_norm.weight" in t and n2 == "ffn_norm"  # Grok's post norm
            if f"blk.{i}.attn_output_norm.weight" in t and not grok_post:
                n2 = "attn_output_norm"  # DBRX
            oss = arch in ("gpt-oss", "openai-moe")
            if oss:
                n2 = "post_attention_norm"
            if swapped:
                n2 = "attn_norm"
            L["ln2"] = opt(f"blk.{i}.{n2}.weight")
            if f"blk.{i}.ffn_norm" in t:
                L["ln2"] = get(f"blk.{i}.ffn_norm").astype(np.float64)  # Falcon-H1's name
            L["ln1b"] = opt(f"blk.{i}.{n1}.bias")
            L["ln2b"] = opt(f"blk.{i}.{n2}.bias")
            L["qn"] = opt(f"blk.{i}.attn_q_norm.weight")
            L["kn"] = opt(f"blk.{i}.attn_k_norm.weight")
            L["qnb"], L["knb"] = opt(f"blk.{i}.attn_q_norm.bias"), opt(f"blk.{i}.attn_k_norm.bias")
            L["post1"] = None if oss or n2 == "post_attention_norm" else post(f"blk.{i}.post_attention_norm")
            if grok_post:
                L["post1"] = get(f"blk.{i}.attn_output_norm.weight").astype(np.float64)
            L["sinks"] = opt(f"blk.{i}.attn_sinks.weight")
            # Ergo's per-feature residual scales: the output plus the input times them.
            L["ares"], L["fres"] = opt(f"blk.{i}.attn_resid_scale.weight"), opt(f"blk.{i}.ffn_resid_scale.weight")
            # Ricursive: the values read the scaled embedding plus sigmoid(lambda) times the normed
            # input's difference from it; its SwiGLU clamped (llama.cpp's ggml_swiglu_clamp).
            lam = opt(f"blk.{i}.attn_vres_lambda.weight")
            L["vres"] = None if lam is None else 1.0 / (1.0 + np.exp(-float(lam[0])))
            sc = g("swiglu_clamp", 0.0) if arch == "ricursive" else 0.0
            L["swclamp"] = float(sc[i] if isinstance(sc, list) else sc)
            L["att_gate_b"] = opt(f"blk.{i}.attn_gate.bias")
            # Muse Spark: the stream and the branch each scaled per feature (alpha, beta).
            L["rab"] = [opt(f"blk.{i}.{n}.weight") for n in ("attn_resid_alpha", "attn_resid_beta", "ffn_resid_alpha", "ffn_resid_beta")]
            L["att_gate"] = get(f"blk.{i}.attn_gate.weight") if (f"blk.{i}.attn_gate.weight" in t and f"blk.{i}.ssm_ba.weight" not in t) else None
            L["mla"] = None
            L["nh"], L["nkv"] = self.nh_l[i], self.nkv_l[i]
            if f"blk.{i}.attn_kv_a_mqa.weight" in t or f"blk.{i}.attn_k_b.weight" in t:
                p = f"blk.{i}"
                # Mistral Large 4: a layer that does not rotate keeps zeros in place of the
                # rotated part; one without attn_kv_a_mqa reads another's cache (kv_source_map).
                rl = self.n_rot if self.rope_on[i] else 0
                srcs = g("attention.kv_source_map", list(range(self.n_layers)))
                M = {"rank": g("attention.kv_lora_rank"), "rope": rl, "pad": self.n_rot - rl,
                     "src": srcs[i], "vd": g("attention.value_length", self.dim // self.n_heads)}
                M["ss"], M["sb"] = opt(f"{p}.attn_ssmax.weight"), opt(f"{p}.attn_ssmax.bias")
                # dots.llm3: the window layers' own latent, heads and key head (*_swa keys), the
                # rotated key RMS-normed, scores over each layer's own key head.
                own = g("attention.kv_lora_rank_swa") is not None
                sw = "_swa" if own and self.swa[i] else ""
                M["nh"], M["kn"], M["own"], M["sw"] = self.nh_l[i], opt(f"{p}.attn_k_norm.weight"), own, sw
                if sw:
                    M["rank"] = g("attention.kv_lora_rank_swa")
                if f"{p}.attn_q_a.weight" in t:
                    M["q"] = [get(f"{p}.attn_q_a.weight"), get(f"{p}.attn_q_b.weight")]
                    M["qn"] = opt(f"{p}.attn_q_a_norm.weight")
                else:
                    M["q"] = [get(f"{p}.attn_q.weight")]
                M["kv_a"] = get(f"{p}.attn_kv_a_mqa.weight") if srcs[i] == i else None
                M["kvn"] = opt(f"{p}.attn_kv_a_norm.weight")
                if f"{p}.attn_k_b.weight" in t:
                    # The absorbed form: per-head k_b (rank x nope) and v_b (vd x rank).
                    M["k_b"] = get(f"{p}.attn_k_b.weight").astype(np.float64)
                    M["v_b"] = get(f"{p}.attn_v_b.weight").astype(np.float64)
                    M["hk"] = g("attention.key_length_mla" + M["sw"])
                    M["vd"] = g("attention.value_length_mla" + M["sw"])
                    if M["own"]:
                        M["sc"] = 1.0 / np.sqrt(M["hk"])
                else:
                    M["kv_b"] = get(f"{p}.attn_kv_b.weight")
                # DeepSeek 3.2 / GLM 5's lightning indexer (dsa.ail): its own on the layers whose
                # attention.indexer.types entry is true, else the earlier layer's pick.
                top_k = g("attention.indexer.top_k", 0)
                if top_k and arch in ("deepseek32", "glm-dsa", "mistral-large4", "dots3note"):
                    types = g("attention.indexer.types", None)
                    if types is None:
                        long = arch == "glm-dsa" and g("context_length", 0) >= 1048576  # GLM 5.2's default
                        types = [i < 2 or (i < 78 and (i - 2) % 4 == 0) if long else True for i in range(self.n_layers)]
                    eps = {"deepseek32": 1e-6, "dots3note": 1e-6, "glm-dsa": 0.0}.get(arch, g("attention.layer_norm_epsilon", 1e-5))
                    self.dsa = {"top_k": top_k, "nih": g("attention.indexer.head_count"),
                                "eps": eps, "neox": arch not in ("glm-dsa", "mistral-large4")}
                    if types[i] and f"{p}.indexer.attn_q_b.weight" in t:
                        M["dsa"] = {n: get(f"{p}.indexer.{n}.weight").astype(np.float64) for n in ("attn_q_b", "attn_k", "proj")}
                        M["dsa"]["kn"] = get(f"{p}.indexer.k_norm.weight").astype(np.float64)
                        M["dsa"]["knb"] = get(f"{p}.indexer.k_norm.bias").astype(np.float64)
                        M["dsa"]["keys"] = []
                        # Mistral Large 4: queries from a LayerNorm of the input, SSMax a head.
                        for n in ("q_norm.weight", "q_norm.bias", "ssmax.weight", "ssmax.bias"):
                            M["dsa"][n] = opt(f"{p}.indexer.{n}")
                L["mla"] = M
                L["kn"] = None  # latent attention norms its rotated key itself (M["kn"])
            L["post2"] = post(f"blk.{i}.post_ffw_norm")
            if arch == "grok" and f"blk.{i}.layer_output_norm.weight" in t:
                L["post2"] = get(f"blk.{i}.layer_output_norm.weight").astype(np.float64)
            # BitNet's norms of the heads before attn_output and of the activations before ffn_down.
            L["sub1"] = opt(f"blk.{i}.attn_sub_norm.weight")
            L["sub2"] = opt(f"blk.{i}.ffn_sub_norm.weight")
            L["xielu"] = None
            if "xielu.alpha_n" in meta:
                # Apertus: ggml_xielu's alpha_n = beta + softplus(alpha_n), alpha_p = softplus(alpha_p).
                an, ap, be, ep = [(lambda v: v[i] if isinstance(v, list) else v)(meta[f"xielu.{k}"])
                                  for k in ("alpha_n", "alpha_p", "beta", "eps")]
                sp = lambda x: x if x > 20.0 else np.log1p(np.exp(x))
                L["xielu"] = (be + sp(an), sp(ap), be, ep)
            L["moe"] = self.load_moe(arch, meta, t, data, i) if f"blk.{i}.ffn_gate_inp.weight" in t else None
            L["conv"] = None
            L["gdn"] = None
            # unsloth's Qwen 3.5 files keep ssm_beta and ssm_alpha apart: the halves of ssm_beta_alpha.
            apart = f"blk.{i}.ssm_alpha.weight" in t and f"blk.{i}.ssm_beta_alpha.weight" not in t
            tiled = f"blk.{i}.ssm_beta_alpha.weight" in t or apart
            L["qgate"] = arch in ("qwen3next", "qwen35", "qwen35moe", "clover_moe") and f"blk.{i}.ssm_ba.weight" not in t and not tiled
            if f"blk.{i}.ssm_ba.weight" in t or tiled:
                p = f"blk.{i}"
                hk, nk, nv = g("ssm.state_size"), g("ssm.group_count"), g("ssm.time_step_rank")
                hv = g("ssm.inner_size") // nv
                if f"{p}.attn_qkv_gate.weight" in t:
                    # Qwen 3.5: qkv and the gate z in one matrix, z last.
                    both = get(f"{p}.attn_qkv_gate.weight")
                    qkv, z = both[:len(both) - nv * hv], both[len(both) - nv * hv:]
                else:
                    qkv, z = get(f"{p}.attn_qkv.weight"), get(f"{p}.attn_gate.weight")
                L["gdn"] = {"qkv": qkv, "z": z, "tiled": tiled,
                            "ba": np.concatenate([get(f"{p}.ssm_beta.weight"), get(f"{p}.ssm_alpha.weight")]) if apart
                            else get(f"{p}.ssm_beta_alpha.weight" if tiled else f"{p}.ssm_ba.weight"),
                            "out": get(f"{p}.ssm_out.weight"),
                            "w": get(f"{p}.ssm_conv1d.weight").astype(np.float64),
                            "dt": opt(f"{p}.ssm_dt.bias"), "a": opt(f"{p}.ssm_a"),
                            "norm": opt(f"{p}.ssm_norm.weight"),
                            "hk": hk, "nk": nk, "nv": nv, "hv": g("ssm.inner_size") // nv,
                            "hist": [], "S": None}
            if f"blk.{i}.ssm_f_a.weight" in t:
                # Kimi Linear's delta attention (KDA): q, k, v each convolved, a decay per key feature.
                p = f"blk.{i}"
                hk, nh = g("kda.head_dim"), self.nh_l[i]
                w = np.concatenate([get(f"{p}.ssm_conv1d_{c}.weight").astype(np.float64).reshape(nh * hk, -1)
                                    for c in "qkv"])
                L["gdn"] = {"kda": True, "q": get(f"{p}.attn_q.weight"), "k": get(f"{p}.attn_k.weight"),
                            "v": get(f"{p}.attn_v.weight"), "fa": get(f"{p}.ssm_f_a.weight"),
                            "fb": opt(f"{p}.ssm_f_b.weight"), "ga": get(f"{p}.ssm_g_a.weight"),
                            "gb": opt(f"{p}.ssm_g_b.weight"), "beta": get(f"{p}.ssm_beta.weight"),
                            # Ling 3's safe gate: lb * sigmoid((f + dt) * A), lb < 0.
                            "lb": 0.0 if meta.get(f"{arch}.kda.safe_gate", 1) == 0
                            else float(g("kda.gate_lower_bound", 0.0)),
                            "out": get(f"{p}.attn_output.weight"), "w": w,
                            "dt": opt(f"{p}.ssm_dt.bias"), "a": opt(f"{p}.ssm_a").reshape(-1),
                            "norm": opt(f"{p}.ssm_norm.weight"), "tiled": False,
                            "hk": hk, "nk": nh, "nv": nh, "hv": hk, "hist": [], "S": None}
            if f"blk.{i}.shortconv.in_proj.weight" in t:
                L["conv"] = {"in": get(f"blk.{i}.shortconv.in_proj.weight"),
                             "w": get(f"blk.{i}.shortconv.conv.weight").astype(np.float64),
                             "out": get(f"blk.{i}.shortconv.out_proj.weight"), "hist": []}
            self.layers.append(L)
        loops = g("num_loops", 1)
        if loops > 1:
            # Nanbeige's looped layers: the file's layers again for each loop, each run with
            # its own KV cache, the final norm between loops (llama.cpp's nanbeige graph).
            phys, skip = self.layers, g("skip_loop_final_norm", False)
            self.layers = [dict(L, loop_norm=not skip and i == len(phys) - 1 and j < loops - 1)
                           for j in range(loops) for i, L in enumerate(phys)]
            self.swa, self.rope_on, self.recr = self.swa * loops, self.rope_on * loops, self.recr * loops
            self.n_layers = len(self.layers)
        lfm = arch in ("lfm2", "lfm2moe")
        # LFM2's final norm is named token_embd_norm (llama.cpp's OUTPUT_NORM_LFM2).
        self.norm_w = opt("token_embd_norm.weight" if lfm else "output_norm.weight")
        self.norm_b = opt("output_norm.bias")
        self.head_b = opt("output.bias")
        self.pos_embd = get("position_embd.weight") if "position_embd.weight" in t else None
        self.embd_norm = (None, None) if lfm else (opt("token_embd_norm.weight"), opt("token_embd_norm.bias"))
        # Muse Glimmer: the embedding RMS-normed without a weight; post norms at an epsilon of 1e-8.
        self.post_eps = 1e-8 if arch == "muse-glimmer" else None
        if arch == "muse-spark":
            self.post_eps = g("post_norm_epsilon")
        if arch in ("muse-glimmer", "muse-spark"):
            self.embd_norm = (np.ones(self.dim), None)
        self.parallel = (arch in PARALLEL or (arch == "gptneox" and meta.get("gptneox.use_parallel_residual", True))
                         or (arch == "stablelm" and self.layers[0]["ln2"] is None))
        if any(L["mla"] is not None for L in self.layers):
            # Latent attention: one key and value head a query head (one for all in the
            # absorbed form), scores scaled by mscale squared (llama.cpp's deepseek2 graph).
            absorbed = any(L["mla"] is not None and "k_b" in L["mla"] for L in self.layers)
            self.n_kv = 1 if absorbed else self.n_heads
            for L in self.layers:
                L["nkv"] = 1 if absorbed else L["nh"]
            msc = g("rope.scaling.attn_factor", 1.0)
            factor = g("rope.scaling.factor", 0.0)
            if g("rope.scaling.type") == "yarn" and factor and factor != 1.0:
                # The rotation's magnitude times 1 + 0.1 log_mul ln(factor) (llama.cpp's
                # deepseek2 graph: attn_factor_org times it).
                lm = 0.0 if arch == "glm-dsa" else g("rope.scaling.yarn_log_multiplier", 0.0)
                msc = (self.mscale if arch in ("deepseek2", "deepseek32", "glm-dsa", "mistral4", "xing4_0") else msc) * (1.0 + 0.1 * (lm / 0.1) * np.log(factor))
            if not g("attention.scale", 0.0) and arch != "minicpm3":
                self.scale = msc * msc / np.sqrt(g("attention.key_length_mla") if absorbed else self.hd)
            if arch == "mistral-large4":
                self.scale = 1.0 / np.sqrt(g("attention.key_length_mla"))  # YaRN without magnitude in the scores
        self.k = [[] for _ in range(self.n_layers)]
        self.v = [[] for _ in range(self.n_layers)]
        self.ss = [ssm_ref.new_state(L["ssm"]) if L["ssm"] else None for L in self.layers]

    def mla_qkv(self, M, h):
        """DeepSeek 2's latent attention without absorption, each head as [rotated part,
        the rest] for q and k and the value padded to the key's width (as mla.ail)."""
        q = M["q"][0] @ h
        if len(M["q"]) == 2:
            q = M["q"][1] @ self.rms(q, M["qn"])
        rank, rope, vd, nh, hk = M["rank"], M["rope"], M["vd"], M.get("nh", self.n_heads), self.hd
        if "k_b" in M:
            # Absorbed: queries [rotated (or pad zeros), k_b @ nope part], one key [rotated
            # (or zeros), latent], the value the latent padded to the key's width.
            hq, pad = M["hk"], M["pad"]
            q = q.reshape(nh, hq)
            qa = np.stack([M["k_b"][hh] @ q[hh, :hq - rope] for hh in range(nh)])
            tail = self.hd - (rope + pad + rank) if M.get("own") else 0
            q = np.concatenate([q[:, hq - rope:], np.zeros((nh, pad)), qa, np.zeros((nh, tail))], axis=1)
            if M["kv_a"] is None:
                return q.reshape(-1), None, None
            kva = M["kv_a"] @ h
            c = self.rms(kva[:rank], M["kvn"])
            pe = kva[rank:rank + rope] if M.get("kn") is None else self.rms(kva[rank:rank + rope], M["kn"])
            k = np.concatenate([pe, np.zeros(pad), c, np.zeros(tail)]).reshape(1, -1)
            v = np.concatenate([c, np.zeros(rope + pad + tail)]).reshape(1, -1)
            return q.reshape(-1), k.reshape(-1), v
        kva = M["kv_a"] @ h
        nope = hk - rope
        kv = (M["kv_b"] @ self.rms(kva[:rank], M["kvn"])).reshape(nh, nope + vd)
        q = q.reshape(nh, hk)
        q = np.concatenate([q[:, nope:], q[:, :nope]], axis=1)
        pe = np.tile(kva[rank:rank + rope], (nh, 1))
        k = np.concatenate([pe, kv[:, :nope]], axis=1)
        v = np.concatenate([kv[:, nope:], np.zeros((nh, hk - vd))], axis=1)
        return q.reshape(-1), k.reshape(-1), v

    def load_moe(self, arch, meta, t, data, i):
        """llama.cpp's build_moe_ffn: the router, the experts' tensors (dequantized one
        expert at a time when picked), the shared expert."""
        g = lambda k, d=None: meta.get(f"{arch}.{k}", d)
        p = f"blk.{i}"
        n = g("expert_count")
        used = g("expert_used_count")
        if isinstance(used, list):
            used = used[i]
        fused = f"{p}.ffn_gate_up_exps.weight" in t
        gname = f"{p}.ffn_gate_up_exps.weight" if fused else f"{p}.ffn_gate_exps.weight"
        uname = f"{p}.ffn_gate_up_exps.weight" if fused else f"{p}.ffn_up_exps.weight"
        ergo = arch == "ergo"
        if ergo:
            gname = uname  # Ergo's experts have no gate: up, ReLU squared, down
        rows = t[gname][1][0] * t[gname][1][1]
        ffn = rows // (2 * n if fused else n)
        bias = lambda name: get_opt(data, t, name)
        gating = g("expert_gating_func", 0) or (2 if arch in ("afmoe", "minicpm5_moe", "glm4moe", "ergo", "beam", "step35", "hy_v3", "cohere2moe") else 1)
        if arch in ("gpt-oss", "openai-moe"):
            gating = 3
        if arch == "llama4":
            gating = 2
        if arch in ("deepseek", "ernie4_5-moe", "bailingmoe", "hunyuan-moe", "phimoe", "dbrx", "grovemoe", "qwen35moe", "qwen3vlmoe", "grok", "clover_moe", "arctic"):
            gating = 1
        M = {
            "n": n, "used": used, "ffn": ffn, "data": data,
            "router": dequant(data, t[f"{p}.ffn_gate_inp.weight"]).astype(np.float64),
            "router_b": bias(f"{p}.ffn_gate_inp.bias"),
            "gate": t[gname], "up": t[uname], "down": t[f"{p}.ffn_down_exps.weight"],
            "gate_b": bias(f"{p}.ffn_gate_exps.bias"), "up_b": bias(f"{p}.ffn_up_exps.bias"),
            "down_b": bias(f"{p}.ffn_down_exps.bias"),
            "gstride": 2 * ffn if fused else ffn, "uoff": ffn if fused else 0,
            "gating": gating,
            "norm": arch in ("qwen3moe", "llama", "granitemoe", "granitemoeshared", "mistral3", "smallthinker", "ernie4_5-moe",
                             "hunyuan-moe", "phimoe", "dbrx", "grovemoe", "lfm2moe", "qwen3next", "kimi-linear", "maion-coder", "mimo2", "qwen35moe", "qwen3vlmoe", "minimax-m2", "grok", "clover_moe", "arctic")
            or bool(g("expert_weights_norm", arch == "mellum")),
            "relu": arch == "smallthinker", "before": arch == "llama4", "router_raw": arch == "smallthinker" or f"{p}.ffn_latent_down.weight" in t,
            "groups": g("expert_group_count", 0), "groups_used": g("expert_group_used_count", 0),
            "scale": 0.0 if arch == "lfm2moe" else g("expert_weights_scale", 0.0),
            "oai": arch in ("gpt-oss", "openai-moe"),
            # The experts' SwiGLU limit (swiglu_clamp_exp): the gate clamped before the SiLU
            # for llama.cpp's ggml_swiglu_clamp archs, after it for the rest.
            "clamp": (lambda c: float(c[i] if isinstance(c, list) else c))(g("swiglu_clamp_exp", 0.0)),
            "clamp_gate": arch in ("maple", "deepseek4", "deepseek41", "glm5-next", "hy_v4", "hy_v4_flash"),
            "sel_b": bias(f"{p}.exp_probs_b" if f"{p}.exp_probs_b" in t else f"{p}.exp_probs_b.bias"),
            "sel_logits": arch in ("bienenelfe1", "kolibri1"),
            # The shared expert's limit (swiglu_clamp_shexp), after the SiLU.
            "sh_clamp": (lambda c: float(c[i] if isinstance(c, list) else c))(g("swiglu_clamp_shexp", 0.0)),
            "sh_scale": 0.5 if arch == "cohere2moe" else 1.0,
            "gelu": arch == "grok",
            "sh": None, "sh_inp": bias(f"{p}.ffn_gate_inp_shexp.weight"),
        }
        # Dequantized experts kept for later tokens: about 3 GB of float32 over all layers
        # (REF_MOE_CACHE bytes where it is set).
        per = 3 * ffn * self.dim * 4
        M["cache_max"] = max(1, int(float(os.environ.get("REF_MOE_CACHE", "3e9")) / (per * self.n_layers)))
        M["ch"] = None
        M["lat"], M["dim"] = None, self.dim
        if f"{p}.ffn_latent_down.weight" in t:
            M["lat"] = [dequant(data, t[f"{p}.ffn_latent_{w}.weight"]).astype(np.float64) for w in ("down", "up")]
            M["dim"] = g("moe_latent_size")
        if f"{p}.ffn_down_chexps.weight" in t:
            # GroveMoE's chunk experts.
            M["ch"] = [dequant(data, t[f"{p}.ffn_{w}_chexps.weight"]).astype(np.float64) for w in ("gate", "up", "down")]
            M["ch_group"] = g("experts_per_group", 1)
            M["ch_scale"] = g("expert_group_scale", 1.0)
        if arch == "grok" and f"{p}.ffn_up.weight" in t:
            # Grok 2's dense MLP beside the experts, their sum times sqrt(2) / 2.
            M["sh"] = [dequant(data, t[f"{p}.ffn_{w}.weight"]).astype(np.float64) for w in ("gate", "up", "down")]
            M["sh_scale"] = np.sqrt(2.0) / 2.0
        M["arctic"] = None
        if f"{p}.ffn_norm_exps.weight" in t:
            # Arctic: the experts read the layer's input through their own norm, beside a dense
            # SwiGLU of the MLP's normed input.
            M["arctic"] = (dequant(data, t[f"{p}.ffn_norm_exps.weight"]).astype(np.float64),
                           [dequant(data, t[f"{p}.ffn_{w}.weight"]).astype(np.float64) for w in ("gate", "up", "down")])
        if f"{p}.ffn_down_shexp.weight" in t:
            M["sh"] = [dequant(data, t[f"{p}.ffn_{w}_shexp.weight"]).astype(np.float64) if not (ergo and w == "gate") else None
                       for w in ("gate", "up", "down")]
        # Ergo: each expert's output RMS-normed and times its own row, the shared expert's its own.
        M["ergo"] = ergo
        if ergo:
            M["exp_norm"] = get_opt(data, t, f"{p}.ffn_post_exp_norm.weight").reshape(n, self.dim)
        # Muse Spark: the latent input RMS-normed with a weight, each expert's output times a
        # weight then RMS-normed at the post norm epsilon.
        M["spark"] = None
        if arch == "muse-spark":
            M["spark"] = (get_opt(data, t, f"{p}.ffn_pre_exp_norm.weight"), get_opt(data, t, f"{p}.ffn_post_exp_norm.weight"))
            M["sh_norm"] = get_opt(data, t, f"{p}.ffn_post_shexp_norm.weight")
        return M

    def moe_fwd(self, M, h, x0):
        data, dim = M["data"], M["dim"]
        lg = M["router"] @ (x0 if M["router_raw"] else h)
        if M["router_b"] is not None:
            lg = lg + M["router_b"]
        if M["gating"] == 1:
            e = np.exp(lg - lg.max())
            probs = e / e.sum()
        elif M["gating"] == 2:
            probs = 1.0 / (1.0 + np.exp(-lg))
        else:
            probs = lg
        # Bienenelfe adds the selection bias to the logits.
        base = lg if M["sel_logits"] else probs
        sel = base + M["sel_b"] if M["sel_b"] is not None else base
        if M["groups"] > 1:
            # Group-limited routing: groups scored by their two best, the best kept.
            per = len(sel) // M["groups"]
            gs = [sum(sorted(sel[k * per:(k + 1) * per])[-2:]) for k in range(M["groups"])]
            keep = sorted(range(M["groups"]), key=lambda k: (-gs[k], k))[:M["groups_used"]]
            sel = np.array([sel[e] if e // per in keep else -np.inf for e in range(len(sel))])
        ids = sorted(range(len(sel)), key=lambda e: (-sel[e], e))[:M["used"]]
        w = np.array([probs[e] for e in ids])
        if M["gating"] == 3:
            w = np.exp(w - w.max())
            w = w / w.sum()
        if M["norm"]:
            w = w / max(w.sum(), 6.103515625e-5)
        if M["scale"] and M["scale"] != 1.0:
            w = w * M["scale"]
        out = np.zeros(dim)
        ffn = M["ffn"]
        for j, e in enumerate(ids):
            r0 = e * M["gstride"]
            cache = M.setdefault("cache", {})
            if e not in cache:
                if len(cache) >= M["cache_max"]:
                    cache.pop(next(iter(cache)))
                cache[e] = (dequant_rows(data, M["gate"], r0, r0 + ffn),
                            dequant_rows(data, M["up"], r0 + M["uoff"], r0 + M["uoff"] + ffn),
                            dequant_rows(data, M["down"], e * dim, (e + 1) * dim))
            wg, wu, wd = cache[e]
            hin = h * w[j] if M["before"] else h
            gt = wg @ hin
            u = wu @ hin
            if M["gate_b"] is not None:
                gt = gt + M["gate_b"][e]
            if M["up_b"] is not None:
                u = u + M["up_b"][e]
            if M["oai"]:
                xg = np.minimum(gt, 7.0)
                y = np.clip(u, -7.0, 7.0)
                a = xg / (1.0 + np.exp(-1.702 * xg)) * (y + 1.0)
            elif M["ergo"]:
                a = np.maximum(u, 0.0) ** 2
            elif M["gelu"]:
                a = 0.5 * gt * (1.0 + np.tanh(0.7978845608028654 * (gt + 0.044715 * gt ** 3))) * u
            elif M["relu"]:
                a = np.maximum(gt, 0.0) * u
            elif M["clamp"] > 0.0:
                L = M["clamp"]
                y = np.clip(u, -L, L)
                if M["clamp_gate"]:
                    xg = np.minimum(gt, L)
                    a = xg / (1.0 + np.exp(-xg)) * y
                else:
                    a = np.minimum(gt / (1.0 + np.exp(-gt)), L) * y
            else:
                a = gt / (1.0 + np.exp(-gt)) * u
            y = wd @ a
            if M["down_b"] is not None:
                y = y + M["down_b"][e]
            if M["ergo"]:
                y = self.rms(y, M["exp_norm"][e])
            if M["spark"] is not None:
                y = y * M["spark"][1]
                y = y / np.sqrt(np.mean(y * y) + self.post_eps)
            out = out + (y if M["before"] else y * w[j])
        if M["ch"] is not None:
            # llama.cpp's GroveMoE graph: chunk experts on the experts' input, picked by
            # the top logits (expert e standing for chunk e // group), weighed by the
            # softmax at the chunk's index, normed and scaled.
            cg, cu, cd = M["ch"]
            n_ch = cg.shape[0]
            top = sorted(range(len(lg)), key=lambda e: (-lg[e], e))[:min(M["used"], n_ch)]
            sm = np.exp(lg - lg.max())
            sm = sm / sm.sum()
            cs = [e // M["ch_group"] for e in top]
            cw = np.array([sm[c] for c in cs])
            cw = cw / max(cw.sum(), 6.103515625e-5)
            if M["scale"] and M["scale"] != 1.0:
                cw = cw * M["scale"]
            adj = np.zeros(dim)
            for j, c in enumerate(cs):
                gt, u = cg[c] @ h, cu[c] @ h
                adj = adj + (cd[c] @ (gt / (1.0 + np.exp(-gt)) * u)) * cw[j]
            out = out + adj * M["ch_scale"]
        if M["sh"] is not None:
            sg, su, sd = M["sh"]
            if M["ergo"]:
                y = self.rms(sd @ (np.maximum(su @ h, 0.0) ** 2), M["sh_norm"])
            else:
                gt, u = sg @ h, su @ h
                if M["sh_clamp"] > 0.0:
                    Lc = M["sh_clamp"]
                    y = sd @ (np.minimum(gt / (1.0 + np.exp(-gt)), Lc) * np.clip(u, -Lc, Lc))
                elif M["gelu"]:
                    y = sd @ (0.5 * gt * (1.0 + np.tanh(0.7978845608028654 * (gt + 0.044715 * gt ** 3))) * u)
                else:
                    y = sd @ (gt / (1.0 + np.exp(-gt)) * u)
            if M["sh_inp"] is not None:
                y = y / (1.0 + np.exp(-(M["sh_inp"] @ h)))
            out = out + y
            if M["sh_scale"] != 1.0:
                out = out * M["sh_scale"]  # Cohere 2 MoE's mean, Grok 2's sqrt(2) / 2
        return out

    @staticmethod
    def cached(path, data, info):
        """A tensor dequantized once to float32 into build/refcache as .npy, a few million
        weights at a time, then mapped: the OS pages it in and out, so a model's reference
        needs little committed memory (REF_CACHE=0: in memory as before; REF_CACHE=lazy:
        nothing kept, each product dequantizes its rows again, for models whose float32
        copy fits neither memory nor disk)."""
        kind, shape, off = info
        if len(shape) < 2:
            return dequant(data, info)
        if os.environ.get("REF_CACHE") == "lazy":
            return LazyMat(data, info)
        if os.environ.get("REF_CACHE", "1") == "0":
            # In memory, dequantized a few million weights at a time (no float64 copy of
            # the whole tensor).
            rows, cols = int(np.prod(shape[:-1])), shape[-1]
            per, size = BLOCK[kind]
            rb = cols // per * size
            out = np.empty((rows, cols), dtype=np.float32)
            step = max(1, (1 << 22) // cols)
            for r in range(0, rows, step):
                n = min(step, rows - r)
                out[r:r + n] = dequant(data, (kind, [n, cols], off + r * rb))
            return out.reshape(shape)
        st = os.stat(path)
        d = os.path.join("build", "refcache", f"{os.path.basename(path)}-{st.st_size}-{int(st.st_mtime)}")
        f = os.path.join(d, f"{off}.npy")
        if not os.path.exists(f):
            os.makedirs(d, exist_ok=True)
            rows, cols = int(np.prod(shape[:-1])), shape[-1]
            per, size = BLOCK[kind]
            rb = cols // per * size
            out = np.lib.format.open_memmap(f + ".tmp.npy", mode="w+", dtype=np.float32, shape=(rows, cols))
            step = max(1, (1 << 22) // cols)
            for r in range(0, rows, step):
                n = min(step, rows - r)
                out[r:r + n] = dequant(data, (kind, [n, cols], off + r * rb))
            out.flush()
            del out
            os.replace(f + ".tmp.npy", f)
        return np.load(f, mmap_mode="r").reshape(shape)

    def norm(self, x, w, b=None):
        if not self.ln and self.groups > 1 and len(x) == self.dim:
            n = self.groups
            return np.concatenate([self.rms(p, q) for p, q in zip(np.split(x, n), np.split(w, n))])
        if not self.ln:
            y = self.rms(x, w)
            return y + b if b is not None and self.rms_bias else y
        x = x.astype(np.float64)
        y = (x - x.mean()) / np.sqrt(np.var(x) + self.eps)
        if w is not None:
            y = y * w
        return y + b if b is not None else y

    def qk_norm(self, cur, w, nh):
        each = w is not None and w.ndim == 2
        if w is not None and not each and len(w) == nh * self.hd and nh > 1:
            cur = self.norm(cur, w)
        cur = cur.reshape(nh, self.hd)
        if w is not None and not each and len(w) == self.hd and self.qk_parts > 1:
            p = self.hd // self.qk_parts
            return np.stack([np.concatenate([self.norm(r[j * p:(j + 1) * p], w[j * p:(j + 1) * p])
                                             for j in range(self.qk_parts)]) for r in cur])
        if each:
            cur = np.stack([self.norm(r, w[j]) for j, r in enumerate(cur)])
        elif w is not None and len(w) == self.hd:
            cur = np.stack([self.norm(r, w) for r in cur])
        return cur

    def slope(self, h):
        p = 1 << (self.n_heads.bit_length() - 1)
        m0, m1 = 2.0 ** (-self.alibi / p), 2.0 ** (-self.alibi / 2.0 / p)
        return m0 ** (h + 1) if h < p else m1 ** (2 * (h - p) + 1)

    def post_rms(self, x, w):
        if self.post_eps is None:
            return self.rms(x, w)
        return x / np.sqrt(np.mean(x * x) + self.post_eps) * w

    def mlp(self, L, h):
        if L["moe"] is not None:
            M = L["moe"]
            if M["arctic"] is not None:
                rn, (wg, wu, wd) = M["arctic"]
                xe = self.rms(self.x_in, rn)
                gt = wg @ h
                return wd @ (gt / (1.0 + np.exp(-gt)) * (wu @ h)) + self.moe_fwd(M, xe, xe)
            if M["lat"] is not None:
                # Maion-Coder: the experts in a latent width, the router on the normed input.
                lat = M["lat"][0] @ h
                if M["spark"] is not None:
                    lat = self.rms(lat, M["spark"][0])
                return M["lat"][1] @ self.moe_fwd(M, lat, h)
            return self.moe_fwd(M, h, self.x_in)
        u = L["up_proj"] @ h + L["up_proj.b"]
        if L["gate_proj"] is None and L["xielu"] is not None:
            an, ap, be, ep = L["xielu"]
            a = np.where(u > 0.0, ap * u * u + be * u, np.expm1(np.minimum(u, ep)) * an - u * an + be * u)
        elif L["gate_proj"] is None and self.relu_sqr:
            a = np.maximum(u, 0.0) ** 2
        elif L["gate_proj"] is None and self.neox_act in ("gelu", "gelu_python"):
            a = 0.5 * u * np.array([math.erfc(-x * 0.7071067811865476) for x in u.tolist()])
        elif L["gate_proj"] is None and self.neox_act in ("silu", "swish"):
            a = u / (1.0 + np.exp(-u))
        elif L["gate_proj"] is None and self.neox_act == "relu":
            a = np.maximum(u, 0.0)
        elif L["gate_proj"] is None:
            a = 0.5 * u * (1.0 + np.tanh(0.7978845608028654 * (u + 0.044715 * u ** 3)))
        else:
            gt = L["gate_proj"] @ h + L["gate_proj.b"]
            if L.get("swclamp", 0.0) > 0.0:
                lim = L["swclamp"]
                gc = np.minimum(gt, lim)
                a = gc / (1.0 + np.exp(-gc)) * np.clip(u, -lim, lim)
            elif self.gelu_erf:
                a = 0.5 * gt * (1.0 + np.vectorize(math.erf)(gt * math.sqrt(0.5))) * u
            elif self.gelu:
                a = 0.5 * gt * (1.0 + np.tanh(0.7978845608028654 * (gt + 0.044715 * gt ** 3))) * u
            else:
                a = gt / (1.0 + np.exp(-gt)) * u
        if L["sub2"] is not None:
            a = self.rms(a, L["sub2"])
        return L["down_proj"] @ a + L["down_proj.b"]

    def dsa_pick(self, M, h, pos, inv, rope=True):
        """The positions DeepSeek's sparse attention reads (dsa.ail), None for all: past top_k,
        position s scores sum_h relu(iq_h . ik_s) iw_h, the indexer's queries and keys rotated
        on their first n_rot features (halves for DeepSeek 3.2, pairs for GLM 5); the highest
        win, ties to the earlier position. A layer without an indexer reads the last pick."""
        D, I, n = self.dsa, M.get("dsa"), pos + 1
        rot = lambda x: x if not rope else self.rope_neox(x, pos, inv) if D["neox"] else self.rope_pairs(x, pos, inv)
        ln = lambda x, w, b: (x - x.mean()) / np.sqrt(np.var(x) + D["eps"]) * w + b
        if I is not None:
            I["keys"].append(rot(ln(I["attn_k"] @ h, I["kn"], I["knb"]).reshape(1, -1))[0])
            if n > D["top_k"]:
                if I.get("q_norm.weight") is not None:
                    # Mistral Large 4: queries from a LayerNorm of the input, SSMax a head.
                    iq = (I["attn_q_b"] @ ln(h, I["q_norm.weight"], I["q_norm.bias"])).reshape(D["nih"], -1)
                    iq = iq * (I["ssmax.weight"] * np.log(n) + I["ssmax.bias"])[:, None]
                    iq = rot(iq)
                else:
                    iq = rot((I["attn_q_b"] @ self.rms(M["q"][0] @ h, M["qn"])).reshape(D["nih"], -1))
                iw = (I["proj"] @ h) / np.sqrt(iq.size)
                sc = [np.sum(np.maximum(iq @ k, 0.0) * iw) for k in I["keys"]]
                self.dsa_sel = sorted(sorted(range(n), key=lambda s: (-sc[s], s))[:D["top_k"]])
        return self.dsa_sel if n > D["top_k"] else None

    def rope_neox(self, x, pos, inv):
        nr = 2 * len(inv)
        c, s = np.cos(pos * inv) * self.mscale, np.sin(pos * inv) * self.mscale
        out = x.copy()
        a, b = x[..., :nr // 2], x[..., nr // 2:nr]
        out[..., :nr // 2] = a * c - b * s
        out[..., nr // 2:nr] = b * c + a * s
        return out

    def rope_pairs(self, x, pos, inv):
        nr = 2 * len(inv)
        c, s = np.cos(pos * inv) * self.mscale, np.sin(pos * inv) * self.mscale
        out = x.copy()
        a, b = x[..., 0:nr:2], x[..., 1:nr:2]
        out[..., 0:nr:2] = a * c - b * s
        out[..., 1:nr:2] = b * c + a * s
        return out

    def rope_at(self, x, pos, inv, ms=None):
        ang = pos * inv
        ms = self.mscale if ms is None else ms
        c, s = np.cos(ang) * ms, np.sin(ang) * ms
        nr = 2 * len(inv)
        out = x.copy()
        if self.rope_norm:
            a, b = x[..., 0:nr:2], x[..., 1:nr:2]
            out[..., 0:nr:2] = a * c - b * s
            out[..., 1:nr:2] = b * c + a * s
            return out
        half = nr // 2
        a, b = x[..., :half], x[..., half:nr]
        out[..., :half] = a * c - b * s
        out[..., half:nr] = b * c + a * s
        return out

    def shortconv(self, C, h):
        """LFM2's short convolution (llama.cpp's build_lfm_shortconv): in_proj gives b, c
        and x; b * x goes through a causal depthwise convolution of l_cache taps over the
        last positions (zeros before the first), times c, then out_proj."""
        bcx = C["in"] @ h
        d = self.dim
        C["hist"].append(bcx[:d] * bcx[2 * d:])
        taps = C["w"].shape[1]
        y = np.zeros(d)
        for k in range(taps):
            j = len(C["hist"]) - taps + k
            if j >= 0:
                y = y + C["hist"][j] * C["w"][:, k]
        return C["out"] @ (bcx[d:2 * d] * y)

    def gdn(self, G, h):
        """Qwen3-Next's gated delta net (llama.cpp's build_layer_attn_linear and ggml's
        gated_delta_net, src/llm/gdn.ail): a causal convolution and SiLU of qkv, L2-normed
        queries and keys, per value head a state decayed by exp(g) that learns v against k
        at rate beta and is read by q / sqrt(hv), then a gated RMSNorm and ssm_out."""
        hk, nk, nv, hv = G["hk"], G["nk"], G["nv"], G["hv"]
        r = nv // nk
        kda = G.get("kda", False)
        if kda:
            # Kimi Linear: g = softplus(f_b(f_a(h)) + dt) * A a key feature, beta = sigmoid(ssm_beta(h)).
            mixed = np.concatenate([G["q"] @ h, G["k"] @ h, G["v"] @ h])
            z = G["ga"] @ h if G["gb"] is None else G["gb"] @ (G["ga"] @ h)
            x = (G["fa"] @ h if G["fb"] is None else G["fb"] @ (G["fa"] @ h)) + G["dt"]
            if G["lb"] != 0.0:
                gate = G["lb"] / (1.0 + np.exp(-x.reshape(nv, hk) * G["a"][:, None]))
            else:
                gate = (np.where(x > 20.0, x, np.log1p(np.exp(np.minimum(x, 20.0)))).reshape(nv, hk)
                        * G["a"][:, None])
            beta = 1.0 / (1.0 + np.exp(-(G["beta"] @ h)))
        elif G["tiled"]:
            # Qwen 3.5 (ssm_beta_alpha): every head's b, then every head's a.
            ba = G["ba"] @ h
            b, a = ba[:nv], ba[nv:]
        else:
            ba = (G["ba"] @ h).reshape(nk, 2 * r)
            b, a = ba[:, :r].reshape(-1), ba[:, r:].reshape(-1)
        if not kda:
            mixed = G["qkv"] @ h
            z = G["z"] @ h
            beta = 1.0 / (1.0 + np.exp(-b))
            x = a + G["dt"]
            gate = np.where(x > 20.0, x, np.log1p(np.exp(np.minimum(x, 20.0)))) * G["a"]
        G["hist"].append(mixed)
        dc = G["w"].shape[1]
        c = np.zeros(len(mixed))
        for k in range(dc):
            j = len(G["hist"]) - dc + k
            if j >= 0:
                c = c + G["hist"][j] * G["w"][:, k]
        c = c / (1.0 + np.exp(-c))
        kd = nk * hk
        l2 = lambda v: v / np.sqrt(np.sum(v * v) + self.eps)
        qs = [l2(c[i * hk:(i + 1) * hk]) for i in range(nk)]
        ks = [l2(c[kd + i * hk:kd + (i + 1) * hk]) for i in range(nk)]
        if G["S"] is None:
            G["S"] = np.zeros((nv, hv, hk))
        out = np.empty((nv, hv))
        for hh in range(nv):
            # Qwen 3.5: value head hh reads key head hh % nk (ggml's broadcast).
            kh = hh % nk if G["tiled"] else hh // r
            q, k = qs[kh], ks[kh]
            v = c[2 * kd + hh * hv:2 * kd + (hh + 1) * hv]
            S = G["S"][hh] * np.exp(gate[hh])  # KDA: a decay per key feature (columns)
            dl = (v - S @ k) * beta[hh]
            S = S + np.outer(dl, k)
            G["S"][hh] = S
            o = S @ q / np.sqrt(hv)
            zz = z[hh * hv:(hh + 1) * hv]
            out[hh] = self.rms(o, G["norm"]) * (1.0 / (1.0 + np.exp(-zz)) if kda or G.get("sig") else zz / (1.0 + np.exp(-zz)))
        return G["out"] @ out.reshape(-1)

    def attn_block(self, i, L, h, pos):
        """Layer i's attention of normed input h at pos (its output projection's result)."""
        nh, nkv = L["nh"], L["nkv"]
        clip = (lambda y: np.clip(y, -self.clamp, self.clamp)) if self.clamp else (lambda y: y)
        if L["mla"] is not None:
            q, k, v = self.mla_qkv(L["mla"], h)
        else:
            q = clip(L["q_proj"] @ h + L["q_proj.b"])
            if L["qgate"]:
                # Qwen3-Next: each head's query rows, then its gate's.
                qg = q.reshape(nh, 2, self.hd)
                q, qgate = qg[:, 0].reshape(-1), qg[:, 1].reshape(-1)
            k = clip(L["k_proj"] @ h + L["k_proj.b"])
            hv = h if L["vres"] is None else self.x0 + (h - self.x0) * L["vres"]
            v = clip(L["v_proj"] @ hv + L["v_proj.b"]).reshape(nkv, -1)
        q = q.reshape(nh, self.hd) if self.qk_after else q
        k = k.reshape(nkv, self.hd) if self.qk_after else k
        inv = self.inv_swa if (self.swa[i] and self.inv_swa is not None) else self.inv
        ms = 1.0 if (self.swa[i] and self.swa_plain) else None
        if self.qk_after and self.rope_on[i]:
            q = self.rope_at(q, pos, inv, ms)
            k = self.rope_at(k, pos, inv, ms)
        if self.chameleon and L["qn"] is not None:
            # Chameleon: a LayerNorm a head, its own weight and bias, at torch's 1e-5.
            ln = lambda r, w, b: (r - r.mean()) / np.sqrt(np.var(r) + 1e-5) * w + (0.0 if b is None else b)
            qw, kw = L["qn"].reshape(nh, self.hd), L["kn"].reshape(nkv, self.hd)
            qb = None if L["qnb"] is None else L["qnb"].reshape(nh, self.hd)
            kb = None if L["knb"] is None else L["knb"].reshape(nkv, self.hd)
            q = np.stack([ln(r, qw[j], None if qb is None else qb[j]) for j, r in enumerate(q.reshape(nh, self.hd))])
            k = np.stack([ln(r, kw[j], None if kb is None else kb[j]) for j, r in enumerate(k.reshape(nkv, self.hd))])
        else:
            q = self.qk_norm(q.reshape(-1), L["qn"], nh)
            k = None if k is None else self.qk_norm(k.reshape(-1), L["kn"], nkv)
        if not self.qk_after and self.rope_on[i]:
            q = self.rope_at(q, pos, inv, ms)
            k = None if k is None else self.rope_at(k, pos, inv, ms)
        M = L["mla"]
        if M is not None and M.get("ss") is not None:
            # Mistral Large 4's SSMax: each query head times ss ln(pos + 1) + sb.
            q = q * (M["ss"] * np.log(pos + 1.0) + M["sb"])[:, None]
        if self.l4 and self.rope_on[i] and self.l4_kq_norm:
            # Llama 4: the rotated heads RMS-normed without a weight.
            q = np.stack([self.rms(r, 1.0) for r in q.reshape(self.n_heads, self.hd)])
            k = np.stack([self.rms(r, 1.0) for r in k.reshape(self.n_kv, self.hd)])
        if self.beam and not self.swa[i]:
            ts, tl = self.beam_temp
            q = q * (1.0 + (pos + 1.0) / tl) ** ts
        if self.l4 and self.l4_chunk and not self.rope_on[i]:
            # Llama 4's temperature on the layers that do not rotate.
            q = q * (np.log(np.floor((pos + 1.0) / 8192.0) + 1.0) * 0.1 + 1.0)
        src = i if M is None else M.get("src", i)
        if k is not None:
            self.k[i].append(k)
            self.v[i].append(v)
        K = np.stack(self.k[src])
        V = np.stack(self.v[src])
        start = max(0, pos + 1 - self.swa[i]) if self.swa[i] else 0
        if getattr(self, "dsa", None) and L["mla"] is not None and not self.swa[i]:
            sel = self.dsa_pick(L["mla"], h, pos, inv, self.rope_on[i])
            if sel is not None:
                K, V = K[sel], V[sel]
        if self.swa[i] and self.l4:
            start = pos // self.swa[i] * self.swa[i]  # Llama 4's chunks
        rep = nh // nkv
        out = np.empty((nh, V.shape[2]))
        for hh in range(nh):
            kv = hh // rep
            sc = K[start:, kv, :] @ q[hh] * (self.scale if M is None or "sc" not in M else M["sc"])
            if self.alibi:
                sc = sc + self.slope(hh) * (np.arange(start, pos + 1) - pos)
            if self.att_cap:
                sc = self.att_cap * np.tanh(sc / self.att_cap)
            mx = sc.max() if L["sinks"] is None else max(sc.max(), L["sinks"][hh])
            sc = np.exp(sc - mx)
            tot = sc.sum() + (0.0 if L["sinks"] is None else np.exp(L["sinks"][hh] - mx))
            sc /= tot
            out[hh] = sc @ V[start:, kv, :]
        if L["mla"] is not None and "v_b" in L["mla"]:
            M = L["mla"]
            out = np.stack([M["v_b"][hh] @ out[hh, :M["rank"]] for hh in range(nh)])
        elif L["mla"] is not None:
            out = out[:, :L["mla"]["vd"]]
        if L["qgate"]:
            out = out * (1.0 / (1.0 + np.exp(-qgate.reshape(nh, self.hd))))
        if self.spark:
            # Muse Spark: each head RMS-normed without a weight.
            out = np.stack([self.rms(r, 1.0) for r in out])
        att = out.reshape(-1) * self.v_scale
        if L["sub1"] is not None:
            att = self.rms(att, L["sub1"])
        if L["att_gate"] is not None:
            # AFMoE / MiniCPM 5 MoE: the output times the sigmoid of a gate of the input;
            # one gate a head (LFM3, Spark-X 2.5) multiplies all of its head's features.
            gt = L["att_gate"] @ h
            if L["att_gate_b"] is not None:
                gt = gt + np.repeat(L["att_gate_b"], self.hd)  # Beam's bias, one a head
            gt = np.repeat(gt, len(att) // len(gt))
            if self.softplus_gate:
                att = att * np.where(gt > 20.0, gt, np.log1p(np.exp(np.minimum(gt, 20.0))))  # softplus
            else:
                att = att / (1.0 + np.exp(-gt))
        o = L["o_proj"] @ att + L["o_proj.b"]
        if L["ssm"] is not None:
            # Falcon-H1: the mixer beside the attention, on the same input.
            o = o + ssm_ref.forward(L["ssm"], self.ss[i], h, self.eps)
        if L["post1"] is not None:
            o = self.post_rms(o, L["post1"])
        if self.spark:
            o = o / np.sqrt(np.mean(o * o) + self.post_eps)
        return o

    def step(self, tok, pos):
        x = self.embed[tok].astype(np.float64) * self.emb_scale
        if self.pos_embd is not None:
            x = x + self.pos_embd[pos]
        if self.embd_norm[0] is not None:
            x = self.norm(x, *self.embd_norm)
        self.x0 = x
        for i, L in enumerate(self.layers):
            self.x_in = x  # the layer's input, which SmallThinker's router reads
            h = self.norm(x, L["ln1"], L["ln1b"]) if L["ln1"] is not None or self.ln else x
            if L["ssm"] is not None and "q_proj" not in L:
                o = ssm_ref.forward(L["ssm"], self.ss[i], h, self.eps)
                x = x + o * self.res_scale
                if L.get("up_proj") is None and L["moe"] is None:
                    continue
                h = self.norm(x, L["ln2"], L["ln2b"])
                x = x + self.mlp(L, h) * self.res_scale
                continue
            if L["conv"] is not None or L["gdn"] is not None:
                o = self.shortconv(L["conv"], h) if L["conv"] is not None else self.gdn(L["gdn"], h)
                if L["post1"] is not None:
                    o = self.rms(o, L["post1"])  # LFM3's sandwich norms around the convolutions too
            else:
                o = self.attn_block(i, L, h, pos)
            if self.parallel:
                h2 = h if L["ln2"] is None else self.norm(x, L["ln2"], L["ln2b"])
                x = x + (o + self.mlp(L, h2))
                continue
            if self.beam:
                a = 2 * (i + 1)
                x = o / np.sqrt(a) + x * np.sqrt((a - 1) / a)
            elif self.spark:
                x = x * L["rab"][0] + o * L["rab"][1]
            else:
                x = x + o * self.res_scale if L.get("ares") is None else o + x * L["ares"]
            h = self.norm(x, L["ln2"], L["ln2b"]) if L["ln2"] is not None or self.ln else x
            dn = self.mlp(L, h)
            if self.spark:
                dn = dn * L["post2"]
                dn = dn / np.sqrt(np.mean(dn * dn) + self.post_eps)
                x = x * L["rab"][2] + dn * L["rab"][3]
            elif L["post2"] is not None:
                dn = self.post_rms(dn, L["post2"])
            if self.spark:
                pass
            elif self.beam:
                a = 2 * (i + 1) + 1
                x = dn / np.sqrt(a) + x * np.sqrt((a - 1) / a)
            else:
                x = x + dn * self.res_scale if L.get("fres") is None else dn + x * L["fres"]
            if L.get("loop_norm"):
                x = self.norm(x, self.norm_w, self.norm_b)
        x = self.norm(x, self.norm_w, self.norm_b)
        # The head a few rows at a time: a float64 copy of a large vocabulary's whole head
        # would double the memory.
        y = np.concatenate([self.head[r:r + 16384] @ x for r in range(0, self.head.shape[0], 16384)])
        if self.head_b is not None:
            y = y + self.head_b
        y = y / self.logit_scale
        if self.fin_cap:
            y = self.fin_cap * np.tanh(y / self.fin_cap)
        if self.chameleon:
            y[4:8196] = -np.finfo(np.float32).max  # the image tokens, as llama.cpp's graph
        return y


def main():
    path, ids = sys.argv[1], [int(x) for x in sys.argv[2].split()]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    if read_gguf(path)[1].get("general.architecture") == "t5":
        # An encoder-decoder: t5_ref.py.
        import t5_ref
        t5_ref.main(path, ids, n)
        return
    print("prompt_ids", " ".join(map(str, ids)))
    arch = read_gguf(path)[1]["general.architecture"]
    meta = read_gguf(path)[1]
    two_widths = meta.get(f"{arch}.attention.key_length_swa", meta.get(f"{arch}.attention.key_length")) != meta.get(f"{arch}.attention.key_length") and f"{arch}.attention.kv_lora_rank_swa" not in meta
    if arch == "gemma3n":
        from gemma3n_ref import G3nModel
        m = G3nModel(path)
    elif arch == "hrm_text":
        from hrm_ref import HrmModel
        m = HrmModel(path)
    elif arch == "talkie":
        from talkie_ref import TalkieModel
        m = TalkieModel(path)
    elif arch == "metis16":
        from metis_ref import MetisModel
        m = MetisModel(path)
    elif arch == "zaya1":
        from zaya_ref import ZayaModel
        m = ZayaModel(path)
    elif arch in ("inkling2", "inkling2_loop"):
        from inkling_ref import InklingModel
        m = InklingModel(path)
    elif arch in ("kimi-k3", "kimi-k31"):
        from kimik3_ref import KimiK3Model
        m = KimiK3Model(path)
    elif arch in ("glm5-next", "hy_v4"):
        from g5n_ref import G5Model
        m = G5Model(path)
    elif arch == "minimax-m3":
        from mm3_ref import Mm3Model
        m = Mm3Model(path)
    elif arch == "deepseek4":
        from ds4_ref import Ds4Model
        m = Ds4Model(path)
    elif arch == "deepseek41":
        from ds41_ref import Ds41Model
        m = Ds41Model(path)
    elif arch == "graniteswitch":
        from gsw_ref import GswModel
        m = GswModel(path)
    elif arch == "raon1":
        from raon_ref import RaonModel
        m = RaonModel(path)
    elif arch == "raon1nano":
        from rnano_ref import RNanoModel
        m = RNanoModel(path)
    elif arch == "xing4_0":
        from xing_ref import XingModel
        m = XingModel(path)
    elif arch == "qwen4exp":
        from q4x_ref import Q4xModel
        m = Q4xModel(path)
    elif arch == "hy_v4_flash":
        from hy4f_ref import Hy4fModel
        m = Hy4fModel(path)
    elif arch == "minimax-01":
        from mm01_ref import Mm01Model
        m = Mm01Model(path)
    elif arch == "sensenova_loop":
        from snloop_ref import SnLoopModel
        m = SnLoopModel(path)
    elif arch in ("quokka", "mallard"):
        from q35ext_ref import MallardModel, QuokkaModel
        m = (QuokkaModel if arch == "quokka" else MallardModel)(path)
    elif arch == "olala":
        from olala_ref import OlalaModel
        m = OlalaModel(path)
    elif arch == "ernie5_5":
        from ernie5_ref import Ernie5Model
        m = Ernie5Model(path)
    elif arch == "maxwell-moe":
        from maxwell_ref import MaxwellModel
        m = MaxwellModel(path)
    elif arch == "nemochonk":
        from nemo_ref import NemoModel
        m = NemoModel(path)
    elif arch == "dory2":
        from dory_ref import DoryModel
        m = DoryModel(path)
    elif arch == "quark":
        from quark_ref import QuarkModel
        m = QuarkModel(path)
    elif arch == "limite":
        from limite_ref import LimModel
        m = LimModel(path)
    elif arch == "gemma4" or two_widths:
        from gemma4_ref import G4Model
        m = G4Model(path)
    elif arch in ("rwkv6", "rwkv7", "arwkv7", "rwkv6qwen2"):
        from rwkv_ref import RwkvModel
        m = RwkvModel(path)
    else:
        m = GModel(path)
    logits = None
    for pos, tok in enumerate(ids):
        logits = m.step(tok, pos)
    out = []
    pos = len(ids)
    for _ in range(n):
        # The file's suppressed tokens never win (llama.cpp's common sampler).
        logits = np.array(logits, dtype=np.float64)
        logits[[t for t in meta.get("tokenizer.ggml.suppress_tokens", []) if t < len(logits)]] = -np.inf
        nxt = int(np.argmax(logits))
        top = np.sort(logits)[-2:]
        print(f"tok {nxt} logit {logits[nxt]:.4f} margin {top[1] - top[0]:.4f}", flush=True)
        if nxt in m.cfg["eos_token_id"]:
            # ail-llm stops before an end token and does not print it.
            break
        out.append(nxt)
        logits = m.step(nxt, pos)
        pos += 1
    print("gen_ids", " ".join(map(str, out)))


if __name__ == "__main__":
    main()
