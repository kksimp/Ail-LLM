#!/usr/bin/env python3
"""Writes a small DeepSeek V4.1 file with config.json's keys, as src/llm/ds41_config.ail reads them.

    tools/ds41_layout.py TINY.gguf OUTDIR

TINY.gguf is a small `deepseek41` file with Engram and F32 weights (llama.cpp's test-llama-archs
writes one). OUTDIR gets `base.gguf` (llama.cpp's layout, Engram's table 256 wide with numbers that
E4M3 holds) and `config.gguf` (the other layout). Both must give the same logits. Needs gguf-py
(GGUF_PY, as tiny_gguf.py).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.environ.get("GGUF_PY", ""))
import gguf  # noqa: E402

A = "deepseek41."
T = gguf.GGUFValueType
KEYS = {
    "hidden_size": "embedding_length", "moe_intermediate_size": "expert_feed_forward_length",
    "num_hidden_layers": "block_count", "num_attention_heads": "attention.head_count",
    "num_key_value_heads": "attention.head_count_kv", "head_dim": "attention.key_length",
    "qk_rope_head_dim": "rope.dimension_count", "q_lora_rank": "attention.q_lora_rank",
    "o_lora_rank": "attention.output_lora_rank", "o_groups": "attention.output_group_count",
    "n_routed_experts": "expert_count", "n_shared_experts": "expert_shared_count",
    "num_experts_per_tok": "expert_used_count", "max_position_embeddings": "context_length",
    "sliding_window": "attention.sliding_window", "index_n_heads": "attention.indexer.head_count",
    "index_head_dim": "attention.indexer.key_length", "index_topk": "attention.indexer.top_k",
    "index_source_layer_ids": "attention.indexer.source_layers",
    "candidate_source_layer_id": "attention.indexer.candidate_source_layer",
    "candidate_topk_blocks": "attention.indexer.candidate_top_k_blocks",
    "candidate_block_size": "attention.indexer.candidate_block_size",
    "kv_source_layer_ids": "attention.kv_source_layers",
    "compress_ratios": "attention.compress_ratios",
    "compress_rope_theta": "attention.compress_rope_freq_base", "hc_mult": "hyper_connection.count",
    "hc_sinkhorn_iters": "hyper_connection.sinkhorn_iterations",
    "hc_eps": "hyper_connection.epsilon", "rope_theta": "rope.freq_base",
    "rope_scaling.factor": "rope.scaling.factor",
    "rope_scaling.beta_fast": "rope.scaling.yarn_beta_fast",
    "rope_scaling.beta_slow": "rope.scaling.yarn_beta_slow",
    "rope_scaling.original_max_position_embeddings": "rope.scaling.original_context_length",
    "rms_norm_eps": "attention.layer_norm_rms_epsilon", "routed_scaling_factor": "expert_weights_scale",
    "norm_topk_prob": "expert_weights_norm", "engram.token_map": "engram.token_map",
    "engram.layer_ids": "ple.layers", "engram.primes": "ple.head_vocab_sizes",
    "engram.multipliers": "ple.layer_multipliers", "engram.pad_id": "engram.pad_token_id",
}


def write(path, meta, tensors):
    w = gguf.GGUFWriter(path, "deepseek41")
    for k, (v, ty, *sub) in meta.items():
        if k == "general.architecture" or v == []:
            continue
        if isinstance(v, list):
            w.add_key_value(k, v, ty, sub_type=sub[0])
        else:
            w.add_key_value(k, v, ty)
    for n, a in tensors.items():
        w.add_tensor(n, np.ascontiguousarray(a))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def e4m3(b):
    e, m = (b >> 3) & 15, (b & 7) / 8
    return np.where(b & 128, -1.0, 1.0) * np.where(e == 0, m / 64, (1 + m) * 2.0 ** (e.astype(int) - 7))


def main():
    src, out = sys.argv[1:3]
    os.makedirs(out, exist_ok=True)
    r = gguf.GGUFReader(src)
    meta = {k: (f.contents(), f.types[0], f.types[-1]) for k, f in r.fields.items() if not k.startswith("GGUF.")}
    base = {t.name: np.array(t.data) for t in r.tensors}
    meta[A + "rope.scaling.type"] = ("yarn", T.STRING)
    meta[A + "rope.scaling.factor"] = (16.0, T.FLOAT32)
    meta[A + "embedding_length_per_layer_input"] = (256, T.UINT32)
    rng = np.random.default_rng(5)

    layers, sizes = meta[A + "ple.layers"][0], meta[A + "ple.head_vocab_sizes"][0]
    rows = sum(sizes)
    codes = rng.integers(0, 256, (rows, 256), dtype=np.uint8)
    codes[(codes & 127) > 0x50] = 0x38  # nothing over 16, no NaN
    scales = rng.integers(122, 126, (rows, 8), dtype=np.uint8)
    table = e4m3(codes) * np.repeat(2.0 ** (scales.astype(int) - 127), 32, axis=1)
    base["per_layer_token_embd.weight"] = table.astype(np.float32)
    packed = np.concatenate([codes, scales], axis=1)
    heads = len(sizes) // len(layers)
    norms = {}
    for i in layers:
        n = f"blk.{i}.engram_kv.weight"
        base[n] = (rng.normal(size=(base[n].shape[0], heads * 256)) * 0.02).astype(np.float32)
        q, k = (rng.normal(size=base[f"blk.{i}.engram_gate.weight"].shape).astype(np.float32) for _ in "qk")
        base[f"blk.{i}.engram_gate.weight"] = q * k
        norms[i] = (q, k)

    other = dict(base)
    del other["per_layer_token_embd.weight"]
    at = 0
    for e, i in enumerate(layers):
        del other[f"blk.{i}.engram_gate.weight"]
        other[f"blk.{i}.engram_q_norm.weight"], other[f"blk.{i}.engram_k_norm.weight"] = norms[i]
        n = sum(sizes[e * heads:(e + 1) * heads])
        other[f"blk.{i}.engram_embd.weight"] = packed[at:at + n].astype(np.int8, casting="unsafe")
        at += n
    keys = {k: v for k, v in meta.items() if not k.startswith(A)}
    for k, theirs in KEYS.items():
        if A + theirs in meta:
            keys[A + k] = meta[A + theirs]
    keys[A + "swiglu_limit"] = (meta[A + "swiglu_clamp_exp"][0][0], T.FLOAT32)
    n = keys[A + "rope_scaling.original_max_position_embeddings"][0]
    keys[A + "rope_scaling.original_max_position_embeddings"] = (float(n), T.FLOAT32)
    keys[A + "scoring_func"] = ("sqrtsoftplus", T.STRING)
    keys[A + "engram.encoding"] = ("e4m3_e8m0_32_row264", T.STRING)
    write(f"{out}/base.gguf", meta, base)
    write(f"{out}/config.gguf", keys, other)


if __name__ == "__main__":
    main()
