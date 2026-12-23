#!/usr/bin/env python3
"""Writes a small NemoChonk file in the three layouts published files use (src/llm/mistral5.ail).

    tools/tiny_gguf.py nemochonk tiny.gguf VOCAB.gguf
    tools/nemo_layouts.py tiny.gguf OUTDIR

OUTDIR gets `base.gguf` (llama.cpp's `nemochonk`, with stream weights that sigmoids can give),
`wide.gguf` (`mistral5`, the same layers, `*_wide_res_*`) and `blocks.gguf` (`mistral5`, `gdp_*`, a
dense MLP as a block of its own). All three must give the same logits (`--ids ... --logits FILE`).
Needs gguf-py (GGUF_PY, as tiny_gguf.py).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.environ.get("GGUF_PY", ""))
import gguf  # noqa: E402

FORGET, UPDATES = 0.1, 3
U32, F32, STR = gguf.GGUFValueType.UINT32, gguf.GGUFValueType.FLOAT32, gguf.GGUFValueType.STRING

# llama.cpp's names, then the other layout's.
WIDE = {
    "hc_attn_read": "attn_wide_res_read", "hc_attn_write": "attn_wide_res_write",
    "hc_attn_mix": "attn_wide_res_retention", "hc_ffn_read": "ffn_wide_res_read",
    "hc_ffn_write": "ffn_wide_res_write", "hc_ffn_mix": "ffn_wide_res_retention",
    "hc_moe_read": "ffn_shortcut_wide_res_read", "ffn_pre_exp_norm": "ffn_shortcut_norm",
    "ffn_latent_down": "ffn_routed_down", "ffn_latent_up": "ffn_routed_up",
}
BLOCKS = {
    "hc_attn_read": "attn_read", "hc_attn_write": "attn_write", "hc_attn_mix": "attn_retain",
    "hc_ffn_read": "ffn_read", "hc_ffn_write": "ffn_write", "hc_ffn_mix": "ffn_retain",
    "hc_moe_read": "moe_sc_read", "ffn_pre_exp_norm": "moe_sc_norm",
    "ffn_latent_down": "moe_down_proj", "ffn_latent_up": "moe_up_proj",
    "ffn_routed_norm": "moe_up_norm",
}
DELTA = {
    "attn_q": "gdp_q", "attn_k": "gdp_k", "attn_v": "gdp_v", "attn_output": "gdp_out",
    "attn_gate": "gdp_gate", "ssm_alpha": "gdp_decay", "ssm_beta": "gdp_beta",
    "ssm_norm": "gdp_o_norm", "ssm_dt": "gdp_dt_bias",
}
INDEXER = {
    "q_norm": "idx_q_norm", "k_norm": "idx_k_norm", "attn_q_b": "idx_wq_b", "attn_k": "idx_wk",
    "proj": "idx_weights",
}
WIDE_KEYS = {
    "hyper_connection.count": "wide_residual.stream_count",
    "moe_latent_size": "expert_latent_length",
}
BLOCKS_KEYS = {
    "hyper_connection.count": "wide_residual.count", "moe_latent_size": "expert_latent_dim",
    "expert_weights_scale": "expert_weight_scale", "ssm.group_count": "gdp.qk_head_count",
    "ssm.time_step_rank": "gdp.v_head_count", "ssm.state_size": "gdp.qk_head_dim",
    "ssm.conv_kernel": "gdp.conv_kernel", "ssm.decay_min": "gdp.decay_lower_bound",
    "attention.indexer.head_count": "dsa.head_count",
    "attention.indexer.key_length": "dsa.head_dim", "attention.indexer.top_k": "dsa.top_k",
    # Left out by that writer.
    "ssm.inner_size": None, "expert_gating_func": None, "expert_weights_norm": None,
}
PER_LAYER = ("attention.head_count_kv", "feed_forward_length", "expert_feed_forward_length")


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def write(path, arch, meta, tensors):
    w = gguf.GGUFWriter(path, arch)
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


def renamed(meta, names):
    out = {}
    for k, v in meta.items():
        if k.startswith("nemochonk."):
            k = k[len("nemochonk."):]
            k = names.get(k, k)
            if k is None:
                continue
            k = f"mistral5.{k}"
        out[k] = v
    return out


def main():
    src, out = sys.argv[1:3]
    os.makedirs(out, exist_ok=True)
    r = gguf.GGUFReader(src)
    meta = {k: (f.contents(), f.types[0]) for k, f in r.fields.items() if not k.startswith("GGUF.")}
    base = {t.name: np.array(t.data) for t in r.tensors}

    def key(k):
        return meta[f"nemochonk.{k}"][0]

    # Streams' weights that the other layouts' logits can give.
    rng = np.random.default_rng(5)
    logits = {}
    for n in base:
        if n.startswith("hc_") or ".hc_" in n:
            logits[n] = (rng.normal(size=3) * 1.5).astype(np.float32)
            x = logits[n].astype(np.float64)
            y = np.diag(1 - FORGET * sigmoid(-x)) if "mix" in n else sigmoid(x) * (2 if "write" in n else 1)
            base[n] = y.astype(np.float32)
    write(f"{out}/base.gguf", "nemochonk", meta, base)

    nh, dc = key("ssm.group_count"), key("ssm.conv_kernel")
    recurrent = [n == 0 for n in key("attention.head_count_kv")]

    def by_head(a):
        """Rows that go update by update, head by head."""
        return a.reshape(UPDATES, nh, -1).transpose(1, 0, 2).reshape(a.shape)

    def taps(a):
        nq = nh * key("ssm.state_size")
        a = a.reshape(-1, dc)
        return a[:nq], by_head(a[nq:(1 + UPDATES) * nq]), by_head(a[(1 + UPDATES) * nq:])

    wide = {}
    for n, a in base.items():
        a = logits.get(n, a)
        p = n.split(".")
        if n == "hc_head_read.weight":
            n = "wide_res_readout.weight"
        elif p[0] == "blk":
            t = WIDE.get(p[2], p[2])
            if recurrent[int(p[1])]:
                if t in ("attn_k", "attn_v", "ssm_beta"):
                    a = by_head(a)
                elif t == "ssm_conv1d":
                    a = np.concatenate(taps(a))
                elif t == "attn_output":
                    t = "ssm_out"
            n = ".".join([*p[:2], t, *p[3:]])
            if t == "ssm_a":
                n = n.removesuffix(".weight")
        wide[n] = a
    keys = renamed(meta, WIDE_KEYS)
    keys["mistral5.wide_residual.max_forget"] = (FORGET, F32)
    keys["mistral5.gdp.householder_count"] = (UPDATES, U32)
    keys["mistral5.activation.relu_sqr_clamp"] = (16.0, F32)
    write(f"{out}/wide.gguf", "mistral5", keys, wide)

    # Each layer's blocks: its mixer's, and its MLP's (one of its own when dense).
    pattern, n_blocks, at = "", 0, []
    for i, rec in enumerate(recurrent):
        mixer = n_blocks
        pattern += "M" if rec else "*"
        n_blocks += 1
        if key("feed_forward_length")[i]:
            pattern += "-"
            n_blocks += 1
        elif key("expert_feed_forward_length")[i]:
            pattern += "E"
        at.append((mixer, n_blocks - 1))
    blocks = {}
    for n, a in base.items():
        a = logits.get(n, a)
        p = n.split(".")
        if n == "hc_head_read.weight":
            blocks["output_wide_read.weight"] = a
            continue
        if p[0] != "blk":
            blocks[n] = a
            continue
        i, t, tail = int(p[1]), p[2], ".".join(p[3:])
        b = f"blk.{at[i][t.startswith(('ffn', 'hc_ffn'))]}"
        if t == "indexer":
            blocks[f"{b}.{INDEXER[p[3]]}.{p[4]}"] = a
        elif t == "exp_probs_b":
            blocks[f"{b}.ffn_exp_probs_b"] = a
        elif t == "ssm_conv1d":
            for part, x in zip("qkv", taps(a)):
                blocks[f"{b}.gdp_{part}_conv.weight"] = x
        elif t == "ssm_a":
            blocks[f"{b}.gdp_a_log.weight"] = np.log(-a)
        elif recurrent[i] and t in DELTA:
            a = by_head(a) if t in ("attn_k", "attn_v", "ssm_beta") else a
            blocks[f"{b}.{DELTA[t]}.weight"] = a
        else:
            blocks[f"{b}.{BLOCKS.get(t, t)}.{tail}"] = a
    blocks["mtp.enorm.weight"] = np.zeros(key("embedding_length"), np.float32)
    keys = renamed(meta, BLOCKS_KEYS)
    for k in PER_LAYER:
        keys[f"mistral5.{k}"] = (max(key(k)), U32)
    keys["mistral5.wide_residual.max_forget"] = (FORGET, F32)
    keys["mistral5.gdp.num_householder"] = (UPDATES, U32)
    keys["mistral5.gdp.v_head_dim"] = (key("ssm.inner_size") // nh, U32)
    keys["mistral5.squared_relu_tanh_clamp_scale"] = (16.0, F32)
    keys["mistral5.hybrid_layer_pattern"] = (pattern, STR)
    keys["mistral5.block_count"] = (n_blocks, U32)
    keys["mistral5.nextn_predict_layers"] = (1, U32)
    write(f"{out}/blocks.gguf", "mistral5", keys, blocks)
    print(f"{out}: {pattern}, {n_blocks} blocks for {len(recurrent)} layers")


if __name__ == "__main__":
    main()
