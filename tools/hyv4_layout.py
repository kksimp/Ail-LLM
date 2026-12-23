#!/usr/bin/env python3
"""Writes test files for src/llm/hyv4.ail and src/llm/stq.ail.

    tools/hyv4_layout.py name HY_V4.gguf OUT.gguf      the header as Hy4 preview's own files have it
    tools/hyv4_layout.py stq FILE.gguf OUTDIR [NUM]    the matrices as STQ1_0 (type NUM, default 44)

`name` must give the logits of the file it was made from. `stq` writes `tq2.gguf` and `stq.gguf`: every
matrix whose width is a multiple of 256, but the embedding and the head, made ternary (in each group of
four the smallest weight is 0, the others their signs), once in TQ2_0 and once in STQ1_0. Both must give
the same logits, in each mode; the text is noise. Needs gguf-py (GGUF_PY, as tiny_gguf.py).
"""
import enum
import os
import sys

import numpy as np

sys.path.insert(0, os.environ.get("GGUF_PY", ""))
import gguf  # noqa: E402
from gguf.quants import dequantize  # noqa: E402


def header(r, arch, rename=lambda k: k):
    out = []
    for k, f in r.fields.items():
        if not k.startswith("GGUF.") and k != "general.architecture":
            out.append((rename(k), f.contents(), f.types[0]))
    return arch, out


def begin(path, head):
    arch, meta = head
    w = gguf.GGUFWriter(path, arch)
    for k, v, ty in meta:
        if isinstance(v, list):
            w.add_array(k, v)
        else:
            w.add_key_value(k, v, ty)
    return w


def end(w):
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def name(src, out):
    r = gguf.GGUFReader(src)
    meta = []
    for k, v, ty in header(r, "")[1]:
        k = k.replace("hy_v4.", "hyv4.", 1)
        if k == "hyv4.attention.indexer.types":
            k, v = "hyv4.attention.indexer.is_full", [int(x) for x in v]
        elif k == "hyv4.rope.dimension_sections":
            continue
        elif k == "tokenizer.ggml.pre":
            v = "hyv4"
        meta.append((k, v, ty))
    w = begin(out, ("hyv4", meta))
    for t in r.tensors:
        w.add_tensor(t.name, np.array(t.data), raw_dtype=t.tensor_type)
    end(w)


def slots():
    """For each (place of the 0, signs of the others): slot | flip << 4."""
    out = np.zeros((4, 8), np.uint8)
    for z in range(4):
        for s in range(8):
            a, b, c = s & 1, (s >> 1) & 1, (s >> 2) & 1  # 1 where negative, in order
            out[z, s] = z << 2 | (b ^ a) | (c ^ a) << 1 | a << 4
    return out


SLOTS = slots()


def ternary(x):
    """Rows of floats as the bytes of TQ2_0 and of STQ1_0, the same weights."""
    n = x.shape[-1]
    b = x.reshape(-1, 256)
    d = np.abs(b).mean(axis=1).astype(np.float16)
    g = b.reshape(-1, 4, 4, 16)  # block, chunk, one of the four, group
    z = np.abs(g).argmin(axis=2)
    neg = g < 0
    q = np.where(neg, -1, 1)
    np.put_along_axis(q, z[:, :, None, :], 0, axis=2)
    code = (q.reshape(-1, 256) + 1).astype(np.uint8)
    db = d[:, None].view(np.uint8)
    h = code.reshape(-1, 2, 4, 32)
    tq2 = np.concatenate([(h[:, :, 0] | h[:, :, 1] << 2 | h[:, :, 2] << 4 | h[:, :, 3] << 6).reshape(-1, 64), db], axis=1)
    signs = np.zeros(z.shape, np.uint8)
    at = np.zeros(z.shape, np.uint8)
    for p in range(4):
        use = z != p
        signs |= (neg[:, :, p] & use).astype(np.uint8) << at
        at += use
    s = SLOTS[z, signs].reshape(-1, 64)
    nib = s & 15
    qs = nib[:, 0::2] | nib[:, 1::2] << 4
    flip = np.packbits((s >> 4).astype(bool), axis=1, bitorder="little")
    stq = np.concatenate([qs, flip, db], axis=1)
    rows = x.shape[:-1]
    return tq2.reshape(*rows, n // 256 * 66), stq.reshape(*rows, n // 256 * 42)


def stq(src, out, num):
    os.makedirs(out, exist_ok=True)
    kind = enum.IntEnum("Kind", {"STQ1_0": num})
    gguf.GGML_QUANT_SIZES[kind.STQ1_0] = (256, 42)
    r = gguf.GGUFReader(src)
    head = header(r, r.fields["general.architecture"].contents())
    a, b = begin(os.path.join(out, "tq2.gguf"), head), begin(os.path.join(out, "stq.gguf"), head)
    done = 0
    for t in r.tensors:
        data = np.array(t.data)
        width = int(t.shape[0])
        if len(t.shape) > 1 and width % 256 == 0 and t.name.startswith("blk."):
            x = dequantize(data, t.tensor_type)
            p, q = ternary(x)
            a.add_tensor(t.name, p, raw_dtype=gguf.GGMLQuantizationType.TQ2_0)
            b.add_tensor(t.name, q, raw_dtype=kind.STQ1_0)
            done += 1
        else:
            for w in (a, b):
                w.add_tensor(t.name, data, raw_dtype=t.tensor_type)
    end(a)
    end(b)
    print(done, "matrices")


if __name__ == "__main__":
    if sys.argv[1] == "name":
        name(sys.argv[2], sys.argv[3])
    else:
        stq(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 44)
