#!/usr/bin/env python3
"""Writes a small Ergo file with its residuals' logits, as src/llm/ergo_logits.ail reads them.

    tools/tiny_gguf.py ergo tiny.gguf VOCAB.gguf
    tools/ergo_layout.py tiny.gguf OUTDIR

OUTDIR gets `base.gguf` (llama.cpp's layout, scales and post norms made from logits as its converter
makes them) and `logits.gguf` (the other layout). Both must give the same logits. The tokenizer stays
as it is: check it with a published file's header. Needs gguf-py (GGUF_PY, as tiny_gguf.py).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.environ.get("GGUF_PY", ""))
import gguf  # noqa: E402

NAMES = {
    "post_attention_norm.weight": "post_attn_norm.weight", "post_ffw_norm.weight": "post_ffn_norm.weight",
    "attn_resid_scale.weight": "attn_residual.weight", "ffn_resid_scale.weight": "ffn_residual.weight",
    "ffn_post_exp_norm.weight": "ffn_exp_norm.weight", "ffn_post_shexp_norm.weight": "ffn_shexp_norm.weight",
    "exp_probs_b.bias": "exp_probs_b.weight",
}
# Not in that layout's metadata.
DROPPED = ("expert_gating_func", "expert_weights_norm", "expert_shared_count", "attention.value_length",
           "attention.sliding_window_pattern")
PAIRS = (("attn_resid_scale", "post_attention_norm"), ("ffn_resid_scale", "post_ffw_norm"))


def write(path, meta, tensors):
    w = gguf.GGUFWriter(path, "ergo")
    for k, (v, ty) in meta.items():
        if k == "general.architecture":
            continue
        if isinstance(v, list):
            w.add_array(k, v)
        else:
            w.add_key_value(k, v, ty)
    for n, a in tensors.items():
        w.add_tensor(n, np.ascontiguousarray(a))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def main():
    src, out = sys.argv[1:3]
    os.makedirs(out, exist_ok=True)
    r = gguf.GGUFReader(src)
    meta = {k: (f.contents(), f.types[0]) for k, f in r.fields.items() if not k.startswith("GGUF.")}
    base = {t.name: np.array(t.data) for t in r.tensors}
    other = dict(base)
    rng = np.random.default_rng(5)
    for i in range(meta["ergo.block_count"][0]):
        for scale, post in PAIRS:
            s, p = f"blk.{i}.{scale}.weight", f"blk.{i}.{post}.weight"
            x = (rng.normal(size=base[s].shape) * 1.5).astype(np.float32)
            g = 1 / (1 + np.exp(-x.astype(np.float64)))
            other[s], base[s] = x, np.sqrt(1 - g * g).astype(np.float32)
            base[p] = (g * base[p]).astype(np.float32)
    # One matrix for the queries, keys and values.
    for i in range(meta["ergo.block_count"][0]):
        qkv = [other.pop(f"blk.{i}.attn_{k}.weight", None) for k in "qkv"]
        if qkv[0] is not None:
            other[f"blk.{i}.attn_qkv.weight"] = np.concatenate(qkv)
    renamed = {}
    for n, a in other.items():
        tail = n.split(".", 2)[-1]
        renamed[n[:-len(tail)] + NAMES.get(tail, tail) if n.startswith("blk.") else n] = a
    keys = {k: v for k, v in meta.items() if k.removeprefix("ergo.") not in DROPPED}
    keys["ergo.attention.global_period"] = (4, gguf.GGUFValueType.UINT32)
    write(f"{out}/base.gguf", meta, base)
    write(f"{out}/logits.gguf", keys, renamed)


if __name__ == "__main__":
    main()
