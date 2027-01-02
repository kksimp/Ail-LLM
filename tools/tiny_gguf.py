#!/usr/bin/env python3
"""A tiny random GGUF file of an architecture, for checking the graph
(tools/check.py, and against llama.cpp) where every real checkpoint is too big for the
machine. Its weights are random F32 numbers and its text is noise; only the arithmetic is
being checked. The tokenizer is copied from another GGUF file's metadata (tools/vocab_head.py makes
one from the first bytes of a model too big to download).

    tools/tiny_gguf.py ARCH OUT.gguf VOCAB_FROM.gguf [--seed N] [--size KEY=N,...] [--experts F16|BF16|Q8_0|Q4_0]

--experts stores the routed experts' matrices (`*_exps`) in that type instead of F32 (the
float-expert rows of tools/prefixcheck.py).

Needs numpy and llama.cpp's gguf-py (GGUF_PY names its directory, default
../llama.cpp/gguf-py). ARCH is one of the keys of SPECS below.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.environ.get("GGUF_PY", os.path.join(os.path.dirname(__file__), "..", "..", "llama.cpp", "gguf-py")))
import gguf  # noqa: E402

# Common sizes: 64 wide, 4 query heads of 16 and 2 key heads, 4 layers, 8 experts of 32
# of which 2 are used, a shared expert of 32, a dense MLP of 96.
BASE = dict(dim=64, heads=4, kv=2, hd=16, layers=4, ffn=96, n_exp=8, used=2, ffn_exp=32, ffn_sh=32,
            lead=1, shared=1, rope=16, qk_norm=False, probs_b=False, gating=0, norm=None, scale=0.0,
            groups=0, groups_used=0, qkv_fused=False, qkv_bias=False, o_bias=False, att_gate=False,
            post_attn_norm=False, post_norms=False, swa=0, extra={}, sh_len_key=True, norm_bias=False,
            head_bias=False, mla=False, out_norm=False, moe_step=1, grove=False, latent=0, sinks=False, vres=False,
            no_gate=False, ergo=False, gate_b=False, qk_ln=False, spark=False, vis=False, heads_arr=None,
            gate_heads=False, kv_arr=None, hd_v=0, rope_freqs=0, probs_b_bare=False, lead_key=True, qk_full=False, parallel=False, grok=False,
            gdn=0, qgate=False, sh_gate=False, arctic=False, dsa=None, large4=False, dots3=False, mhc=0, pos=False, ff_bias=False, no_norms=False, kda=0, ihc=False, ds4=None, ple=None, post_ffw=False)

# Plain decoders, no experts: a LayerNorm's biases and the matrices', as their files have them.
BARE = dict(lead=4, shared=0, n_exp=0)
ALL_B = dict(BARE, norm_bias=True, qkv_bias=True, o_bias=True, ff_bias=True)

# Kimi K3 and K3.1, the second with an indexer.
K3 = dict(mla=True, probs_b=True, gating=2, norm=True, scale=1.5, rope=8, kda=3, layers=6, att_gate=True, latent=64, k3=True,
          kv_arr=[0, 0, 1, 0, 0, 1],
          extra={"ssm.conv_kernel": 4, "kda.head_dim": 32, "kda.gate_lower_bound": -5.0, "attn_res.block_size": 2,
                 "activation.situ_beta": 4.0, "activation.situ_linear_beta": 25.0, "expert_latent_length": 64})

SPECS = {
    "gptj": dict(ALL_B, qkv_bias=False, o_bias=False, no_gate=True, parallel=True, head_bias=True),
    "starcoder": dict(ALL_B, qkv_fused=True, no_gate=True, pos=True),
    "mpt": dict(BARE, qkv_fused=True, no_gate=True, extra={"attention.max_alibi_bias": 8.0, "attention.clamp_kqv": 0.9}),
    "refact": dict(BARE),
    "command-r": dict(BARE, parallel=True, extra={"logit_scale": 0.0625}),
    "cohere2": dict(BARE, parallel=True, swa=8),
    "internlm2": dict(BARE),
    "seed_oss": dict(BARE, qkv_bias=True),
    "orion": dict(BARE, norm_bias=True),
    "arcee": dict(BARE, no_gate=True),
    # Blocks of 4 positions, one last and two more of them read.
    "minimax-m3": dict(qk_norm=True, kv=2, hd=32, rope=32, probs_b=True, gating=2, norm=True, blocks=True,
                       extra={"attention.indexer.head_count": 2, "attention.indexer.key_length": 32,
                              "attention.indexer.top_k": 3, "attention.indexer.block_size": 4,
                              "attention.indexer.local_blocks": 1}),
    # Two stacks of two layers, run in 2 high cycles of 2 low ones each: 12 cache slots.
    "hrm_text": dict(BARE, no_norms=True, att_gate=True, slots=12,
                     extra={"hrm.layers_per_stack": 2, "hrm.h_cycles": 2, "hrm.l_cycles": 2}),
    # Lightning attention in three layers of four, experts in all, each half added to 0.7 of its normed input.
    "minimax-01": dict(hd=32, rope=16, lead=0, shared=0, lead_key=False, lightning=4,
                       extra={"full_attention_interval": 4, "residual_scale": 0.7}),
    "talkie": dict(BARE, no_norms=True, talkie=True, extra={"logit_scale": 0.5}),
    "nemotron": dict(ALL_B, no_gate=True),
    "codeshell": dict(ALL_B, qkv_fused=True, no_gate=True),
    "olmo": dict(BARE, no_norms=True, extra={"attention.clamp_kqv": 0.9}),
    "plamo": dict(BARE, parallel=True),
    # Diffusion models: each token sees every position (`ail-llm diffuse`).
    "dream": dict(BARE, qkv_bias=True, mask=True, extra={"attention.causal": False}),
    "llada": dict(BARE, mask=True, extra={"attention.causal": False}),
    "llada-moe": dict(qk_norm=True, lead=0, shared=0, lead_key=False, mask=True, extra={"attention.causal": False}),
    "rnd1": dict(qk_norm=True, lead=0, shared=0, lead_key=False, mask=True, extra={"attention.causal": False}),
    "baichuan": dict(BARE),
    "gemma": dict(BARE),
    "jais": dict(ALL_B, qkv_fused=True, extra={"attention.max_alibi_bias": 8.0}),
    "jais2": dict(ALL_B, no_gate=True),
    "glm4": dict(BARE, post_norms=True),
    "hunyuan-dense": dict(BARE, qk_norm=True),
    "hunyuan_vl": dict(BARE, qk_norm=True),
    "maincoder": dict(BARE, qk_norm=True),
    "apertus": dict(BARE, qk_norm=True, no_gate=True,
                    extra={"xielu.alpha_n": [0.5] * 4, "xielu.alpha_p": [0.6] * 4, "xielu.beta": [0.4] * 4,
                           "xielu.eps": [-1.0] * 4}),
    "granite_swa": dict(BARE, swa=8, extra={"attention.sliding_window_pattern": [True, False, True, False]}),
    "mellum": dict(BARE, swa=8, qk_norm=True),
    "openelm": dict(BARE, qk_norm=True, heads_arr=[2, 4, 4, 6], kv_arr=[1, 2, 2, 3]),
    "deci": dict(BARE, heads_arr=[4, 4, 4, 4], kv_arr=[4, 2, 1, 2]),
    "pangu-embedded": dict(BARE, qkv_bias=True, o_bias=True),
    "plm": dict(ALL_B, norm_bias=False, no_gate=True),
    "deepseek": dict(scale=1.5),
    "ernie4_5-moe": dict(probs_b=True, extra={"interleave_moe_layer_step": 1}, o_bias=True),
    "bailingmoe": dict(norm=True, scale=1.0, qkv_fused=True, lead=0),
    "bailingmoe2": dict(qk_norm=True, probs_b=True, gating=2, norm=True, scale=2.5, groups=4, groups_used=2,
                        qkv_fused=True, rope=8),
    "dots1": dict(kv=4, qk_norm=True, probs_b=True, gating=2, norm=True, scale=2.5),
    "hunyuan-moe": dict(qk_norm=True, lead=0, ffn=32),
    "exaone-moe": dict(qk_norm=True, probs_b=True, gating=2, norm=True, scale=2.5, swa=8,
                       extra={"attention.sliding_window_pattern": 4}),
    "glm4moe": dict(qkv_bias=True, probs_b=True, gating=2, norm=True, scale=2.5, post_attn_norm=True, rope=8),
    "minicpm5_moe": dict(att_gate=True, probs_b=True, gating=2, norm=True, scale=2.5),
    # DeepSeek 2/3's latent attention in the absorbed form (attn_k_b, attn_v_b): a query
    # latent of 32, a key and value latent of 32, heads of 16 + 8 rotating, values of 16.
    "deepseek2": dict(mla=True, probs_b=True, gating=2, norm=True, scale=2.5, groups=4, groups_used=2, rope=8),
    # Kimi Linear: delta attention (4 heads of 32, low-rank gates) on two layers of three, latent attention that
    # does not rotate on the third. Ling 3: gates of full rank, a safe gate, a gated latent attention that rotates.
    "kimi-linear": dict(mla=True, probs_b=True, gating=2, norm=True, scale=2.5, rope=8, kda=3, layers=6,
                        kv_arr=[0, 0, 1, 0, 0, 1], extra={"ssm.conv_kernel": 4, "kda.head_dim": 32}),
    "bailingmoe3": dict(mla=True, probs_b=True, gating=2, norm=True, scale=2.5, rope=8, kda=3, layers=6, att_gate=True,
                        kv_arr=[0, 0, 1, 0, 0, 1],
                        extra={"ssm.conv_kernel": 4, "kda.head_dim": 32, "kda.safe_gate": True,
                               "kda.gate_lower_bound": -5.0}),
    # Kimi K3: Kimi Linear's layers with gates of full rank and a gated latent attention that does not turn, a depth mix that
    # starts again every second layer, SiTU, experts in a latent of 64 with a norm of their sum. K3.1: an indexer that picks 4.
    "kimi-k3": dict(K3),
    "kimi-k31": dict(K3, dsa=dict(nih=32, idim=64, top_k=4, types=[False, False, True, False, False, True])),
    # Raon-1: delta attention with a write gate, streams that mix by a chart, SiTU.
    "raon1": dict(mla=True, probs_b=True, gating=2, norm=True, scale=2.5, rope=8, kda=3, layers=6, mhc=4, chart=True,
                  kv_arr=[0, 0, 1, 0, 0, 1],
                  extra={"ssm.conv_kernel": 4, "kda.head_dim": 32, "activation.situ_beta": 4.0,
                         "activation.situ_linear_beta": 25.0, "attention.latent_norm_rms_epsilon": 1e-5,
                         "hyper_connection.count": 4, "hyper_connection.epsilon": 1e-5, "hyper_connection.magnitude": 2.0}),
    # Granite Switch: two adapters of rank 8 on every matrix, which Qwen's tokens " a" and " the" turn on.
    "graniteswitch": dict(BARE, lora=8, lead_key=False,
                          extra={"embedding_scale": 0.3, "residual_scale": 0.8, "logit_scale": 2.0, "attention.scale": 0.2,
                                 "adapters.count": 2, "adapters.lora_rank": 8, "adapters.router_gain": 15.0,
                                 "adapters.token_ids_activate": [264, 279], "adapters.token_ids_substitute": [303, 321]}),
    # GLM-5.3-Flash: Ling 3's delta attention, latent attention that reads the best 2 pools of 4 positions and the one
    # that fills, mixed streams, limits on the gates.
    "glm5-next": dict(mla=True, probs_b=True, gating=2, norm=True, scale=2.5, rope=8, kda=3, layers=6, mhc=4,
                      kv_arr=[0, 0, 1, 0, 0, 1], dsa=dict(nih=32, idim=64, top_k=8, pool=4),
                      extra={"ssm.conv_kernel": 4, "kda.head_dim": 32, "kda.gate_lower_bound": -5.0,
                             "attention.indexer.kpool": 4, "attention.indexer.kpool_select_tail": True,
                             "swiglu_clamp_exp": [0.9] * 6, "swiglu_clamp_shexp": [0.7] * 6,
                             "hyper_connection.count": 4, "hyper_connection.sinkhorn_iterations": 5,
                             "hyper_connection.epsilon": 1e-6}),
    # Hy4: independent streams, latent attention with sinks and a gate, an indexer that turns the heads' last numbers.
    "hy_v4": dict(mla=True, probs_b=True, gating=2, norm=True, scale=2.5, rope=8, mhc=4, ihc=True, sinks=True,
                  att_gate=True, dsa=dict(nih=32, idim=64, top_k=4),
                  extra={"swiglu_clamp_exp": [0.9] * 4, "swiglu_clamp_shexp": [0.0] * 4,
                         "hyper_connection.count": 4, "hyper_connection.magnitude": 2.0,
                         "hyper_connection.epsilon": 1e-6}),
    # Hy4-Flash: Hy4 with windows of 6 on layers 1 and 2, pools of 2 positions of which the indexer picks 2 beside the one that
    # fills, Engram before layers 1 and 3, experts in a latent of 32 and a norm after the MLP.
    "hy_v4_flash": dict(mla=True, probs_b=True, gating=2, norm=True, scale=2.5, rope=8, mhc=4, ihc=True, sinks=True,
                        att_gate=True, swa=6, latent=32, post_ffw=True,
                        dsa=dict(nih=8, idim=64, top_k=6, types=[True, False, False, True], kpool=2), ple=[1, 3],
                        extra={"swiglu_clamp_exp": [0.9] * 4, "swiglu_clamp_shexp": [0.0] * 4,
                               "hyper_connection.count": 4, "hyper_connection.magnitude": 2.0,
                               "hyper_connection.epsilon": 1e-6, "rope.freq_base_swa": 5000.0,
                               "attention.sliding_window_pattern": [False, True, True, False],
                               "attention.indexer.kpool": 2, "attention.indexer.kpool_select_tail": 1,
                               "ple.layers": [1, 3], "ple.ngram_size": 3, "ple.heads_per_ngram": 2,
                               "ple.head_offsets": [0, 101, 204, 311, 0, 101, 204, 311],
                               "ple.head_vocab_sizes": [101, 103, 107, 109] * 2, "engram.pad_token_id": 7}),
    # DeepSeek 4: streams that mix, one key head of 64 that is its value, a window of 6, keys pooled from blocks of 4 (which
    # an indexer picks 3 of) or 8 positions, the first layer's experts by the token, an output of 4 groups through a rank of 32.
    "deepseek4": dict(probs_b=True, gating=4, norm=True, scale=1.5, rope=8, hd=64, kv=1, lead=0, mhc=4, sinks=True,
                      ds4=dict(ratios=[0, 4, 8, 4], nhash=1, rank=32, groups=4, nih=8, ihd=64),
                      extra={"hyper_connection.count": 4, "hyper_connection.sinkhorn_iterations": 20,
                             "hyper_connection.epsilon": 1e-6, "hash_layer_count": 1,
                             "attention.compress_ratios": [0, 4, 8, 4], "attention.sliding_window": 6,
                             "attention.output_group_count": 4, "attention.output_lora_rank": 32,
                             "attention.indexer.head_count": 8, "attention.indexer.key_length": 64,
                             "attention.indexer.top_k": 3, "attention.compress_rope_freq_base": 5000.0}),
    # DeepSeek 4.1: pooled keys of blocks of 2 from layer 0 and of 1 from layer 3, picked by layers 0, 3 and 4, layer 3 also keeping
    # 3 blocks of 2 keys; Engram before layers 1 and 4.
    "deepseek41": dict(probs_b=True, gating=4, norm=True, scale=1.5, rope=8, hd=64, kv=1, lead=0, layers=6, mhc=4, sinks=True,
                       ds4=dict(ratios=[2, 2, 0, 1, 1, 1], nhash=0, rank=32, groups=4, nih=8, ihd=64, src=[0, 3], isrc=[0, 3, 4]),
                       ple=[1, 4],
                       extra={"hyper_connection.count": 4, "hyper_connection.sinkhorn_iterations": 20,
                              "hyper_connection.epsilon": 1e-6, "attention.compress_ratios": [2, 2, 0, 1, 1, 1],
                              "attention.kv_source_layers": [0, 3], "attention.indexer.source_layers": [0, 3, 4],
                              "attention.indexer.candidate_source_layer": 3, "attention.indexer.candidate_block_size": 2,
                              "attention.indexer.candidate_top_k_blocks": 3, "attention.sliding_window": 6,
                              "attention.output_group_count": 4, "attention.output_lora_rank": 32,
                              "attention.indexer.head_count": 8, "attention.indexer.key_length": 64,
                              "attention.indexer.top_k": 4, "ple.layers": [1, 4], "ple.ngram_size": 3, "ple.heads_per_ngram": 2,
                              "ple.head_offsets": [0, 101, 204, 311, 0, 101, 204, 311],
                              "ple.head_vocab_sizes": [101, 103, 107, 109] * 2, "engram.pad_token_id": 7}),
    # DeepSeek 3.2: DeepSeek 2 with a lightning indexer on every layer (32 heads of 64, the top 4
    # positions), YaRN (factor 4 over 64 positions, log multiplier 0.0707).
    "deepseek32": dict(mla=True, probs_b=True, gating=2, norm=True, scale=2.5, rope=8,
                       dsa=dict(nih=32, idim=64, top_k=4),
                       extra={"rope.scaling.type": "yarn", "rope.scaling.factor": 4.0,
                              "rope.scaling.original_context_length": 64, "rope.scaling.yarn_beta_fast": 32.0,
                              "rope.scaling.yarn_beta_slow": 1.0, "rope.scaling.yarn_log_multiplier": 0.0707}),
    # GLM 5: the same with layers 1 and 3 reading the pick of the layer before (no indexer of
    # their own) and the YaRN log multiplier its loader ignores.
    "glm-dsa": dict(mla=True, probs_b=True, gating=2, norm=True, scale=2.5, rope=8,
                    dsa=dict(nih=32, idim=64, top_k=4, types=[True, False, True, False]),
                    extra={"rope.scaling.type": "yarn", "rope.scaling.factor": 4.0,
                           "rope.scaling.original_context_length": 64, "rope.scaling.yarn_beta_fast": 32.0,
                           "rope.scaling.yarn_beta_slow": 1.0, "rope.scaling.yarn_log_multiplier": 0.0707}),
    # Mistral 4: DeepSeek 2's absorbed latent attention and softmax experts with YaRN (factor 32
    # over 64 positions, log multiplier 0.0707: llama.cpp's own attention factor, not DeepSeek 2's).
    "mistral4": dict(mla=True, norm=True, scale=1.0, lead=0, rope=8,
                     extra={"rope.scaling.type": "yarn", "rope.scaling.factor": 32.0,
                            "rope.scaling.original_context_length": 64, "rope.scaling.yarn_beta_fast": 32.0,
                            "rope.scaling.yarn_beta_slow": 1.0, "rope.scaling.yarn_log_multiplier": 0.0707}),
    # Mistral Large 4: absorbed latent attention with queries from attn_q, layers 1 and 2 not
    # rotating (zeros in place of the rotated part), layer 2 reading layer 1's cache and its
    # pick, SSMax on the queries and the indexer's (whose queries come from a LayerNorm of the
    # input), learned frequencies (rope_freqs), YaRN with llama.cpp's generic factor, capped logits.
    "mistral-large4": dict(mla=True, norm=True, scale=1.0, gating=1, rope=8, rope_freqs=4, large4=True,
                           dsa=dict(nih=32, idim=64, top_k=4, types=[True, True, False, True]),
                           extra={"rope.scaling.type": "yarn", "rope.scaling.factor": 4.0,
                                  "rope.scaling.original_context_length": 64, "rope.scaling.yarn_beta_fast": 32.0,
                                  "rope.scaling.yarn_beta_slow": 1.0, "rope.scaling.yarn_log_multiplier": 0.0707,
                                  "attention.layer_norm_epsilon": 1e-5, "final_logit_softcapping": 30.0,
                                  "attention.rope_pattern": [True, False, False, True], "attention.kv_source_map": [0, 1, 1, 3]}),
    # dots.llm3: absorbed latent attention whose window layers (1 and 2, window 3, their own
    # rope base) have 2 heads, a latent of 48 and query heads of 24 + 8, the full layers 4
    # heads, a latent of 32, heads of 16 + 8 and an indexer; the rotated key RMS-normed, a
    # sigmoid gate a head before attn_output, sigmoid experts with a bias and a shared one.
    "xing4_0": dict(mla=True, probs_b=True, gating=2, norm=True, scale=2.5, rope=8, mhc=4,
                    extra={"hyper_connection.count": 4, "hyper_connection.sinkhorn_iterations": 20,
                           "hyper_connection.epsilon": 1e-6, "rope.scaling.type": "yarn",
                           "rope.scaling.factor": 64.0, "rope.scaling.original_context_length": 4096,
                           "rope.scaling.yarn_beta_fast": 32.0, "rope.scaling.yarn_beta_slow": 1.0,
                           "rope.scaling.yarn_log_multiplier": 0.1}),
    "dots3note": dict(mla=True, dots3=True, probs_b=True, gating=2, norm=True, scale=1.0, rope=8,
                      heads_arr=[4, 2, 2, 4], dsa=dict(nih=32, idim=64, top_k=4, types=[True, False, False, True]),
                      extra={"attention.sliding_window": 3, "rope.freq_base_swa": 5000.0,
                             "attention.sliding_window_pattern": [False, True, True, False],
                             "attention.kv_lora_rank_swa": 48, "attention.key_length_swa": 56,
                             "attention.value_length_swa": 48, "attention.key_length_mla_swa": 32,
                             "attention.value_length_mla_swa": 16}),
    "dbrx": dict(lead=0, shared=0, ffn=32, qkv_fused=True, out_norm=True, extra={"attention.clamp_kqv": 8.0,
                                                                      "attention.layer_norm_epsilon": 1e-5}),
    # Every second layer's MLP a mixture; the fourth layer does not rotate.
    "llama4": dict(lead=0, moe_step=2, extra={"interleave_moe_layer_step": 2}),
    # 8 experts in groups of 2, so 4 chunk experts of 16.
    "grovemoe": dict(lead=0, shared=0, qk_norm=True, grove=True,
                     extra={"experts_per_group": 2, "expert_group_scale": 0.5, "expert_chunk_feed_forward_length": 32}),
    # Every second layer a mixture in a latent width of 32; rotation on the window layers only
    # (window 8, every fourth layer full); post norms; q and k norms.
    "maion-coder": dict(lead=0, shared=0, qk_norm=True, post_norms=True, moe_step=2, latent=32, norm=True, swa=8,
                        extra={"interleave_moe_layer_step": 2, "moe_latent_size": 32,
                               "attention.sliding_window_pattern": [True, True, True, False]}),
    # Window 8 on three of four layers, rotation on all but the last (its own pattern), attention
    # sinks, q and k norms, sigmoid routing with a selection bias; a window base the graph ignores.
    "flint": dict(qk_norm=True, sinks=True, probs_b=True, gating=2, norm=True, scale=2.5, swa=8,
                  extra={"attention.sliding_window_pattern": [True, True, True, False],
                         "attention.rope_pattern": [1, 1, 1, 0],
                         "rope.freq_base_swa": 500.0}),
    # Dense, five layers: windows and rotation on four of five, the fifth full and unrotated;
    # an output gate, post norms, values mixed with the scaled embedding, clamped SwiGLUs.
    "ricursive": dict(layers=5, lead=5, shared=0, qk_norm=True, att_gate=True, post_norms=True, swa=8,
                      vres=True, extra={"embedding_scale": 1.5, "swiglu_clamp": [0.8, 0.0, 1.5, 0.8, 0.0]}),
    # One dense layer then experts with a shared one, all ReLU-squared with no gate; per-feature
    # residual scales, post norms (each expert's its own); windows and rotation on three of four.
    "ergo": dict(qk_norm=True, post_norms=True, probs_b=True, norm=True, scale=2.0, swa=8, no_gate=True,
                 ergo=True),
    # Dense: an output gate, post norms, windows and rotation on three of four, logits scaled
    # then capped.
    "muse-glimmer": dict(lead=4, shared=0, qk_norm=True, att_gate=True, post_norms=True, swa=8,
                         extra={"logit_scale": 0.5, "final_logit_softcapping": 15.0}),
    # Dense, Qwen 3's layout; q/k norms over each head's halves, a text token turning the first.
    "sensenova_u1": dict(lead=4, shared=0, qk_norm=True, extra={"rope.freq_base_spatial": 5000.0}),
    # One dense layer then experts; an output gate with a bias a head, post norms, windows and
    # rotation on three of four, the full layer's queries scaled by a short temperature length.
    "beam": dict(shared=0, qk_norm=True, att_gate=True, gate_b=True, post_norms=True, probs_b=True,
                 norm=True, scale=2.0, swa=8,
                 extra={"attention.sliding_window_pattern": [True, True, True, False],
                        "attention.temperature_scale": 0.5, "attention.temperature_length": 4}),
    # Dense, a LayerNorm a head on q and k with its own weight and bias.
    "chameleon": dict(lead=4, shared=0, qk_ln=True),
    # Experts on every layer in a latent of 32 (normed in, each expert's output normed), an
    # output gate, per-head norms of the attention output, residuals scaled per feature (alpha,
    # beta), windows and rotation on three of four with a window base, logits scaled then capped.
    "muse-spark": dict(lead=0, shared=0, qk_norm=True, att_gate=True, probs_b=True, gating=2, norm=True,
                       scale=2.5, latent=32, swa=8, spark=True,
                       extra={"attention.sliding_window_pattern": [True, True, True, False],
                              "rope.freq_base_swa": 500.0, "logit_scale": 0.5, "final_logit_softcapping": 15.0,
                              "post_norm_epsilon": 1e-5, "moe_latent_size": 32}),
    # Dense, one fused q/k/v of full width; the image expert's weights (unused by text) beside.
    "cogvlm": dict(lead=4, shared=0, kv=4, qkv_fused=True, vis=True),
    # Laguna: per-layer query heads (6 on the full layers, 4 on the window ones), window 8 on
    # three of four from the second (dense first), one dense layer then experts with a shared
    # one, sigmoid routing with a selection bias, a softplus output gate a head, q and k norms;
    # YaRN over 8 features on the full layers, plain rotation over all 16 on the window ones.
    "laguna": dict(layers=6, heads_arr=[6, 4, 4, 4, 6, 4], qk_norm=True, att_gate=True, gate_heads=True,
                   probs_b=True, gating=2, norm=True, scale=2.5, swa=8, rope=8,
                   extra={"rope.freq_base": 500000.0, "rope.dimension_count_swa": 16, "rope.freq_base_swa": 10000.0,
                          "rope.scaling.type": "yarn", "rope.scaling.factor": 4.0,
                          "rope.scaling.original_context_length": 64, "rope.scaling.yarn_attn_factor": 1.0,
                          "rope.scaling.yarn_beta_fast": 32.0, "rope.scaling.yarn_beta_slow": 1.0}),
    # MiMo-V2: KV heads a layer (1 on the full layers, 2 on the window ones), keys of 24 with 8
    # rotating and values of 16, sinks, a value scale, window 8 by its own base on four of five
    # (the file's pattern), one dense layer then 8 sigmoid-routed experts with a selection bias.
    "mimo2": dict(layers=6, shared=0, kv=2, kv_arr=[1, 2, 2, 2, 2, 1], hd=24, hd_v=16, rope=8, sinks=True,
                  probs_b=True, gating=2, swa=8,
                  extra={"attention.sliding_window_pattern": [0, 1, 1, 1, 1, 0], "rope.freq_base_swa": 500.0,
                         "attention.value_scale": 0.707}),
    # Step 3.5: per-layer query heads (4 on the full layers, 6 on the window ones), window 8 by
    # the file's pattern, the full layers turning half their 16 features with a shared table of
    # long-context factors, the window ones all 16 by their own base with none; q and k norms, a
    # sigmoid gate a head, one dense layer then sigmoid-routed experts with a selection bias and a
    # shared one, the last layers' SwiGLUs limited to 0.5 (routed) and 0.4 (shared).
    "step35": dict(layers=6, heads_arr=[4, 6, 6, 6, 4, 6], qk_norm=True, att_gate=True, gate_heads=True,
                   probs_b=True, gating=2, norm=True, scale=3.0, swa=8, rope=16, rope_freqs=8,
                   extra={"rope.freq_base": 500000.0, "rope.freq_base_swa": 10000.0,
                          "attention.sliding_window_pattern": [False, True, True, True, False, True],
                          "swiglu_clamp_exp": [0.0, 0.0, 0.0, 0.0, 0.5, 0.5],
                          "swiglu_clamp_shexp": [0.0, 0.0, 0.0, 0.0, 0.0, 0.4]}),
    # Hy3: q and k norms, one dense layer (no key: llama.cpp tells by the router), then
    # sigmoid-routed experts with a selection bias named without `.bias`, and a shared expert.
    "hy_v3": dict(qk_norm=True, probs_b=True, probs_b_bare=True, lead_key=False, gating=2, norm=True,
                  scale=2.826),
    # Qwen3-VL MoE's text model: q and k norms, interleaved M-RoPE (text positions turn all
    # sections alike), softmax-routed experts normalized whatever the file says, no shared one.
    "qwen3vlmoe": dict(lead=0, shared=0, qk_norm=True, extra={"rope.dimension_sections": [3, 3, 2, 0]}),
    # MiniMax-M2: q and k norms over all heads together, 8 of 16 features rotated, sigmoid-routed
    # experts with a selection bias, normalized whatever the file says, no shared one.
    "minimax-m2": dict(lead=0, shared=0, ffn=32, qk_full=True, rope=8, probs_b=True, gating=2),
    # Cohere 2 MoE: LayerNorms (no RMS epsilon), attention and MLP in parallel, window 8 on three
    # of four layers from the second, the full ones without rotation but for the dense first,
    # sigmoid-routed experts averaged with a shared one, a logit scale.
    "cohere2moe": dict(lead=1, swa=8, parallel=True, norm=True, extra={"attention.layer_norm_epsilon": 1e-5, "logit_scale": 2.0}),
    # Grok 2: a post norm after the attention (`attn_output_norm`) and after the MLP
    # (`layer_output_norm`), scores times `attention.output_scale` then capped at 30, GeGLU
    # experts by softmax, normalized, with a dense MLP beside them (sum times sqrt(2) / 2),
    # llama.cpp's defaults for the embedding and logit scales.
    "grok": dict(lead=0, shared=0, grok=True, extra={"attention.output_scale": 0.25}),
    # Arctic: experts of 32 (`feed_forward_length`) on the layer's input through `ffn_norm_exps`,
    # beside a dense SwiGLU of the width.
    "arctic": dict(lead=0, shared=0, ffn=32, arctic=True),
    # Gated delta nets on three of four layers (2 key heads, 4 value heads of 16, kernel 4); gated
    # queries with q and k norms on the fourth; a gated shared expert; post-attention norms.
    "clover_moe": dict(lead=0, gdn=4, qgate=True, qk_norm=True, sh_gate=True, post_attn_norm=True, norm=True,
                       rope=8, extra={"full_attention_interval": 4, "ssm.conv_kernel": 4, "ssm.state_size": 16,
                                      "ssm.group_count": 2, "ssm.time_step_rank": 4, "ssm.inner_size": 64}),
    # Qwen 3.5 and 3.6 with experts, and Qwen3-Next: gated delta nets on three of four layers, gated queries on the
    # fourth, a gated shared expert; Qwen3-Next's value heads read their key heads in another order.
    "qwen35moe": dict(lead=0, gdn=4, qgate=True, qk_norm=True, sh_gate=True, post_attn_norm=True, rope=8,
                      extra={"full_attention_interval": 4, "ssm.conv_kernel": 4, "ssm.state_size": 16,
                             "ssm.group_count": 2, "ssm.time_step_rank": 4, "ssm.inner_size": 64,
                             "rope.dimension_sections": [2, 1, 1, 0]}),
    "qwen3next": dict(lead=0, gdn=4, qgate=True, qk_norm=True, sh_gate=True, post_attn_norm=True, rope=8,
                      extra={"ssm.conv_kernel": 4, "ssm.state_size": 16, "ssm.group_count": 2,
                             "ssm.time_step_rank": 4, "ssm.inner_size": 64}),
    # Experts limited in the gate and the up, rotation on the window layers only.
    "maple": dict(lead=0, shared=0, qk_norm=True, swa=8,
                  extra={"attention.sliding_window_pattern": [True, True, True, False], "swiglu_clamp_exp": [0.5] * 4}),
    # Post norms, rotation on the window layers only, a selection bias on the logits, a shared expert.
    "bienenelfe1": dict(lead=0, qk_norm=True, post_norms=True, probs_b=True, gating=2, norm=True, scale=2.0, swa=8,
                        extra={"attention.sliding_window_pattern": [True, True, True, False]}),
    # Dense: windows that rotate without the full layers' YaRN.
    "aion": dict(BARE, swa=8, extra={"attention.sliding_window_pattern": [True, True, True, False],
                                     "rope.scaling.type": "yarn", "rope.scaling.factor": 4.0,
                                     "rope.scaling.original_context_length": 64}),
    "phimoe": dict(lead=0, shared=0, ffn=32, norm_bias=True, head_bias=True, qkv_bias=True, o_bias=True),
}


def main():
    arch, out, vocab_from = sys.argv[1], sys.argv[2], sys.argv[3]
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 1
    if arch in ("inkling2", "inkling2_loop"):
        return inkling(arch, out, vocab_from, seed)
    if arch in ENCODERS:
        return encoder(arch, out, vocab_from, seed)
    if arch in ("rwkv7", "arwkv7"):
        return rwkv7(arch, out, vocab_from, seed)
    if arch == "gemma4":
        return gemma4(out, vocab_from, seed, "--moe" in sys.argv)
    if arch == "rwkv6":
        return rwkv6(out, vocab_from, seed)
    if arch in ("nemotron_h", "nemotron_h_moe", "falcon_mamba", "granitehybrid", "lfm2moe"):
        return mambas(arch, out, vocab_from, seed)
    if arch == "sensenova_loop":
        return snloop(out, vocab_from, seed, "--fixed" in sys.argv)
    if arch in ("quokka", "mallard"):
        return qwen35_kin(arch, out, vocab_from, seed)
    if arch == "olala":
        return olala(out, vocab_from, seed)
    if arch == "metis16":
        return metis(out, vocab_from, seed)
    if arch == "ernie5_5":
        return ernie5(out, vocab_from, seed)
    if arch == "maxwell-moe":
        return maxwell(out, vocab_from, seed)
    if arch == "raon1nano":
        return rnano(out, vocab_from, seed)
    if arch == "qwen4exp":
        return qwen4(out, vocab_from, seed, "--apart" in sys.argv)
    if arch == "nemochonk":
        return nemochonk(out, vocab_from, seed, "logit" if "--logit-bias" in sys.argv else "score")
    if arch == "dory2":
        loops = int(sys.argv[sys.argv.index("--loops") + 1]) if "--loops" in sys.argv else 3
        return dory2(out, vocab_from, seed, loops, "last_loop" if "--last-loop" in sys.argv else "per_loop",
                     32 if "--rank32" in sys.argv else 8)
    s = dict(BASE)
    s.update(SPECS[arch])
    # --size KEY=N,...: sizes of BASE in place of the tiny ones (dim, heads, kv, hd, layers, ffn,
    # n_exp, used, ffn_exp, ffn_sh, rope, swa), for timing a graph at realistic widths.
    if "--size" in sys.argv:
        for kv in sys.argv[sys.argv.index("--size") + 1].split(","):
            key, v = kv.split("=")
            s[key] = int(v)
    # --delta H: the delta nets' heads of H numbers in place of 16.
    if "--delta" in sys.argv:
        h = int(sys.argv[sys.argv.index("--delta") + 1])
        s["extra"] = dict(s["extra"], **{"ssm.state_size": h, "ssm.inner_size": 4 * h})
    rng = np.random.default_rng(seed)
    src = gguf.GGUFReader(vocab_from)
    vocab = len(src.fields["tokenizer.ggml.tokens"].data)
    w = gguf.GGUFWriter(out, arch)
    dim, nh, nkv, hd, nl = s["dim"], s["heads"], s["kv"], s["hd"], s["layers"]
    k = lambda name, v: w.add_key_value(f"{arch}.{name}", v, kind(v))
    k("context_length", 4096)
    k("embedding_length", dim)
    k("block_count", s.get("slots", nl))
    k("feed_forward_length", s["ffn"])
    if not s["heads_arr"]:
        k("attention.head_count", nh)
    else:
        w.add_key_value(f"{arch}.attention.head_count", s["heads_arr"], gguf.GGUFValueType.ARRAY,
                        sub_type=gguf.GGUFValueType.UINT32)
    q_rank, kv_rank, nope, rope = s.get("q_rank", 32), s.get("kv_rank", 32), hd, s["rope"]
    if s["mla"]:
        k("attention.key_length", kv_rank + rope)
        k("attention.value_length", kv_rank)
        k("attention.key_length_mla", nope + rope)
        k("attention.value_length_mla", hd)
        k("attention.q_lora_rank", q_rank)
        k("attention.kv_lora_rank", kv_rank)
        nkv = 1
    else:
        k("attention.key_length", hd)
        k("attention.value_length", s["hd_v"] or hd)
    if s["kv_arr"]:
        w.add_key_value(f"{arch}.attention.head_count_kv", s["kv_arr"], gguf.GGUFValueType.ARRAY,
                        sub_type=gguf.GGUFValueType.UINT32)
    else:
        k("attention.head_count_kv", nkv)
    if "attention.layer_norm_epsilon" not in s["extra"] or s["large4"]:
        k("attention.layer_norm_rms_epsilon", 1e-6)
    if "rope.freq_base" not in s["extra"]:
        k("rope.freq_base", 10000.0)
    k("rope.dimension_count", s["rope"])
    if s["n_exp"]:
        k("expert_count", s["n_exp"])
        k("expert_used_count", s["used"])
        k("expert_feed_forward_length", s["ffn_exp"])
    if s["shared"]:
        k("expert_shared_count", s["shared"])
        k("expert_shared_feed_forward_length", s["ffn_sh"])
    if s["lead_key"]:
        k("leading_dense_block_count", s["lead"])
    if s["gating"]:
        k("expert_gating_func", s["gating"])
    if s["norm"] is not None:
        k("expert_weights_norm", s["norm"])
    if s["scale"]:
        k("expert_weights_scale", s["scale"])
    if s["groups"]:
        k("expert_group_count", s["groups"])
        k("expert_group_used_count", s["groups_used"])
    if s["swa"]:
        k("attention.sliding_window", s["swa"])
    if s["dsa"]:
        x = s["dsa"]
        k("attention.indexer.head_count", x["nih"])
        k("attention.indexer.key_length", x["idim"])
        k("attention.indexer.top_k", x["top_k"])
        if x.get("types"):
            w.add_key_value(f"{arch}.attention.indexer.types", x["types"], gguf.GGUFValueType.ARRAY,
                            sub_type=gguf.GGUFValueType.BOOL)
    for name, v in s["extra"].items():
        if isinstance(v, list):
            w.add_key_value(f"{arch}.{name}", v, gguf.GGUFValueType.ARRAY, sub_type=kind(v[0]))
        else:
            k(name, v)
    for name, f in src.fields.items():
        if name.startswith("tokenizer."):
            v = f.contents()
            if f.types[0] == gguf.GGUFValueType.ARRAY:
                w.add_key_value(name, v, gguf.GGUFValueType.ARRAY, sub_type=f.types[-1])
            else:
                w.add_key_value(name, v, f.types[0])

    if s.get("mask"):
        w.add_key_value("tokenizer.ggml.mask_token_id", 1000, gguf.GGUFValueType.UINT32)
    if s["ple"]:
        # Engram's hash multipliers, and its own ids of the tokens (some have none).
        w.add_key_value(f"{arch}.ple.layer_multipliers", [int(v) | 1 for v in rng.integers(1 << 40, 1 << 62, 6)],
                        gguf.GGUFValueType.ARRAY, sub_type=gguf.GGUFValueType.UINT64)
        w.add_key_value(f"{arch}.engram.token_map", [5 if j == 7 else int(v) for j, v in enumerate(rng.integers(-1, 30, vocab))],
                        gguf.GGUFValueType.ARRAY, sub_type=gguf.GGUFValueType.INT32)
    etype = sys.argv[sys.argv.index("--experts") + 1] if "--experts" in sys.argv else None

    def t(name, *shape, sd=None, one=False):
        if one:
            a = 1.0 + 0.1 * rng.standard_normal(shape)
        else:
            a = rng.standard_normal(shape) * (sd if sd is not None else 1.0 / np.sqrt(shape[-1]))
        if etype and "_exps" in name and shape[-1] % 32 == 0:
            from gguf import quants
            qt = getattr(gguf.GGMLQuantizationType, etype)
            q = quants.quantize(a.astype(np.float32), qt)
            w.add_tensor(name, q, raw_shape=q.shape, raw_dtype=qt)
            return
        w.add_tensor(name, a.astype(np.float32))
        base = name.removesuffix(".weight")
        if s.get("lora") and base != name and base.startswith("blk.") and "norm" not in name:
            slots = s["extra"]["adapters.count"] + 1
            w.add_tensor(f"{base}.lora_a", (rng.standard_normal((slots, s["lora"], shape[1])) / np.sqrt(shape[1])).astype(np.float32))
            w.add_tensor(f"{base}.lora_b", (0.5 * rng.standard_normal((slots, shape[0], s["lora"]))).astype(np.float32))

    t("token_embd.weight", vocab, dim, sd=1.0)
    if s["ple"]:
        t("per_layer_token_embd.weight", 420, 32, sd=1.0)
    if s["pos"]:
        t("position_embd.weight", 4096, dim, sd=0.1)
    if not s["no_norms"]:
        t("output_norm.weight", dim, one=True)
    if s["rope_freqs"]:
        w.add_tensor("rope_freqs.weight", (1.0 + 3.0 * np.abs(rng.standard_normal(s["rope_freqs"]))).astype(np.float32))
    if s["norm_bias"]:
        t("output_norm.bias", dim, sd=0.1)
    if s.get("k3"):
        t("output_res_score.weight", dim, sd=0.5)
    if arch == "hrm_text":
        t("hrm.z_l_init", dim, sd=1.0)
    # A head of large weights, so that the top two logits are far apart.
    t("output.weight", vocab, dim, sd=0.6)
    if s["head_bias"]:
        t("output.bias", vocab, sd=0.5)
    if s["ihc"] or s["ds4"] and "src" not in s["ds4"]:
        t("output_hc_fn.weight", s["mhc"], s["mhc"] * dim)
        t("output_hc_base.weight", s["mhc"], sd=0.5)
        t("output_hc_scale.weight", 1, one=True)
    for i in range(nl):
        p = f"blk.{i}"
        nhi = s["heads_arr"][i] if s["heads_arr"] else nh
        nq = nhi * hd
        nkvi = s["kv_arr"][i] if s["kv_arr"] else nkv
        nk = nkvi * hd
        nv = nkvi * (s["hd_v"] or hd)
        if not s["no_norms"]:
            t(f"{p}.attn_norm.weight", dim, one=True)
        if s["norm_bias"]:
            t(f"{p}.attn_norm.bias", dim, sd=0.1)
        if s["gdn"] and (i + 1) % s["gdn"] != 0:
            # A gated delta net (llama.cpp's Qwen3.5 tensors): 2 key heads, 4 value heads of 16.
            gk, gv, gh, gc = 2, 4, s["extra"]["ssm.state_size"], 4
            cd = 2 * gk * gh + gv * gh
            t(f"{p}.attn_qkv.weight", cd, dim)
            t(f"{p}.attn_gate.weight", gv * gh, dim)
            t(f"{p}.ssm_conv1d.weight", cd, gc, sd=0.5)
            t(f"{p}.ssm_dt.bias", gv, sd=0.5)
            w.add_tensor(f"{p}.ssm_a", (-np.abs(1.0 + 0.5 * rng.standard_normal(gv))).astype(np.float32))
            if arch == "qwen3next":
                t(f"{p}.ssm_ba.weight", 2 * gv, dim)
            elif arch == "qwen35moe":
                t(f"{p}.ssm_beta_alpha.weight", 2 * gv, dim)
            else:
                t(f"{p}.ssm_beta.weight", gv, dim)
                t(f"{p}.ssm_alpha.weight", gv, dim)
            t(f"{p}.ssm_norm.weight", gh, one=True)
            t(f"{p}.ssm_out.weight", dim, gv * gh)
        elif s["kda"] and (i + 1) % s["kda"] != 0:
            hk, full = s["extra"]["kda.head_dim"], arch != "kimi-linear"
            wide = nh * hk
            for c in "qkv":
                t(f"{p}.attn_{c}.weight", wide, dim)
                t(f"{p}.ssm_conv1d_{c}.weight", wide, 4, sd=0.5)
            for c in "fg":
                if s.get("k3") and c == "g":
                    t(f"{p}.ssm_g.weight", wide, dim)
                    continue
                low = not full or s.get("k3")
                t(f"{p}.ssm_{c}_a.weight", 32 if low else wide, dim)
                if low:
                    t(f"{p}.ssm_{c}_b.weight", wide, 32)
            if s.get("chart"):
                t(f"{p}.ssm_rda.weight", nh, dim)
            t(f"{p}.ssm_beta.weight", nh, dim)
            t(f"{p}.ssm_dt.bias", wide, sd=0.5)
            w.add_tensor(f"{p}.ssm_a", ((1 if full else -1) * np.abs(1.0 + 0.5 * rng.standard_normal(nh))).astype(np.float32))
            t(f"{p}.ssm_norm.weight", hk, one=True)
        elif s.get("lightning") and (i + 1) % s["lightning"] != 0:
            t(f"{p}.attn_qkv.weight", 3 * nq, dim)
            t(f"{p}.attn_gate.weight", nq, dim)
            t(f"{p}.attn_norm_2.weight", nq, one=True)
        elif s["ds4"]:
            x = s["ds4"]
            ratio, rd = x["ratios"][i], x["rank"]
            t(f"{p}.attn_q_a.weight", q_rank, dim)
            t(f"{p}.attn_q_a_norm.weight", q_rank, one=True)
            t(f"{p}.attn_q_b.weight", nh * hd, q_rank)
            t(f"{p}.attn_kv.weight", hd, dim)
            t(f"{p}.attn_kv_a_norm.weight", hd, one=True)
            t(f"{p}.attn_output_a.weight", x["groups"] * rd, nh * hd // x["groups"])
            t(f"{p}.attn_output_b.weight", dim, x["groups"] * rd)
            if "src" in x:
                if i in x["src"]:
                    t(f"{p}.attn_compressor_kv.weight", hd, dim)
                    if ratio > 1:
                        t(f"{p}.attn_compressor_gate.weight", hd, dim)
                    t(f"{p}.attn_compressor_norm.weight", hd, one=True)
                    t(f"{p}.indexer.attn_k.weight", x["ihd"], hd)
                    t(f"{p}.indexer.k_norm.weight", x["ihd"], one=True)
                if i in x["isrc"]:
                    t(f"{p}.indexer.attn_q_b.weight", x["nih"] * x["ihd"], q_rank)
                    t(f"{p}.indexer.proj.weight", x["nih"], dim)
            for pre, d, on in (("attn_compressor", hd, ratio > 0), ("indexer_compressor", x["ihd"], ratio == 4)):
                if on and "src" not in x:
                    wide = 2 * d if ratio == 4 else d
                    t(f"{p}.{pre}_kv.weight", wide, dim)
                    t(f"{p}.{pre}_gate.weight", wide, dim)
                    t(f"{p}.{pre}_ape.weight", ratio, wide, sd=0.5)
                    t(f"{p}.{pre}_norm.weight", d, one=True)
            if ratio == 4 and "src" not in x:
                t(f"{p}.indexer.attn_q_b.weight", x["nih"] * x["ihd"], q_rank)
                t(f"{p}.indexer.proj.weight", x["nih"], dim)
            if i < x["nhash"]:
                w.add_tensor(f"{p}.ffn_gate_tid2eid.weight",
                             np.argsort(rng.random((vocab, s["n_exp"])), axis=1)[:, :s["used"]].astype(np.int32))
        elif s["dots3"]:
            sw = s["extra"]["attention.sliding_window_pattern"][i]
            rank = s["extra"]["attention.kv_lora_rank_swa"] if sw else kv_rank
            hk = s["extra"]["attention.key_length_mla_swa"] if sw else nope + rope
            t(f"{p}.attn_q_a.weight", q_rank, dim)
            t(f"{p}.attn_q_a_norm.weight", q_rank, one=True)
            t(f"{p}.attn_q_b.weight", nhi * hk, q_rank)
            t(f"{p}.attn_kv_a_mqa.weight", rank + rope, dim)
            t(f"{p}.attn_kv_a_norm.weight", rank, one=True)
            t(f"{p}.attn_k_norm.weight", rope, one=True)
            t(f"{p}.attn_k_b.weight", nhi, rank, hk - rope)
            t(f"{p}.attn_v_b.weight", nhi, hd, rank)
            t(f"{p}.attn_gate.weight", nhi, dim, sd=0.5)
            x = s["dsa"]
            if x["types"][i]:
                t(f"{p}.indexer.attn_q_b.weight", x["nih"] * x["idim"], q_rank)
                t(f"{p}.indexer.attn_k.weight", x["idim"], dim)
                t(f"{p}.indexer.k_norm.weight", x["idim"], one=True)
                t(f"{p}.indexer.k_norm.bias", x["idim"], sd=0.1)
                t(f"{p}.indexer.proj.weight", x["nih"], dim)
        elif s["large4"]:
            rl = rope if s["extra"]["attention.rope_pattern"][i] else 0
            t(f"{p}.attn_q.weight", nh * (nope + rope), dim)
            if s["extra"]["attention.kv_source_map"][i] == i:
                t(f"{p}.attn_kv_a_mqa.weight", kv_rank + rl, dim)
                t(f"{p}.attn_kv_a_norm.weight", kv_rank, one=True)
            t(f"{p}.attn_k_b.weight", nh, kv_rank, nope + rope - rl)
            t(f"{p}.attn_v_b.weight", nh, hd, kv_rank)
            t(f"{p}.attn_ssmax.weight", nh, sd=0.3)
            t(f"{p}.attn_ssmax.bias", nh, one=True)
            x = s["dsa"]
            if x["types"][i]:
                t(f"{p}.indexer.q_norm.weight", dim, one=True)
                t(f"{p}.indexer.q_norm.bias", dim, sd=0.1)
                t(f"{p}.indexer.attn_q_b.weight", x["nih"] * x["idim"], dim)
                t(f"{p}.indexer.attn_k.weight", x["idim"], dim)
                t(f"{p}.indexer.k_norm.weight", x["idim"], one=True)
                t(f"{p}.indexer.k_norm.bias", x["idim"], sd=0.1)
                t(f"{p}.indexer.proj.weight", x["nih"], dim)
                t(f"{p}.indexer.ssmax.weight", x["nih"], sd=0.3)
                t(f"{p}.indexer.ssmax.bias", x["nih"], one=True)
        elif s["mla"]:
            t(f"{p}.attn_q_a.weight", q_rank, dim)
            t(f"{p}.attn_q_a_norm.weight", q_rank, one=True)
            t(f"{p}.attn_q_b.weight", nh * (nope + rope), q_rank)
            t(f"{p}.attn_kv_a_mqa.weight", kv_rank + rope, dim)
            t(f"{p}.attn_kv_a_norm.weight", kv_rank, one=True)
            t(f"{p}.attn_k_b.weight", nh, kv_rank, nope)
            t(f"{p}.attn_v_b.weight", nh, hd, kv_rank)
            x = s["dsa"]
            if x and (not x.get("types") or x["types"][i]):
                t(f"{p}.indexer.attn_q_b.weight", x["nih"] * x["idim"], q_rank)
                t(f"{p}.indexer.attn_k.weight", x["idim"], dim)
                t(f"{p}.indexer.k_norm.weight", x["idim"], one=True)
                t(f"{p}.indexer.k_norm.bias", x["idim"], sd=0.1)
                t(f"{p}.indexer.proj.weight", x["nih"], dim)
                if x.get("kpool"):
                    t(f"{p}.indexer_compressor_value.weight", x["idim"], x["idim"])
                    t(f"{p}.indexer_compressor_gate.weight", x["idim"], x["idim"])
                    t(f"{p}.indexer_compressor_ape.weight", x["kpool"], x["idim"], sd=0.5)
                    t(f"{p}.indexer_compressor_norm.weight", x["idim"], one=True)
                if x.get("pool"):
                    t(f"{p}.indexer_compressor_gate.weight", x["idim"], dim)
                    t(f"{p}.indexer_compressor_ape.weight", x["pool"], x["idim"], sd=0.5)
        elif s["qkv_fused"]:
            t(f"{p}.attn_qkv.weight", nq + 2 * nk, dim)
            if s["qkv_bias"]:
                t(f"{p}.attn_qkv.bias", nq + 2 * nk, sd=0.2)
        else:
            t(f"{p}.attn_q.weight", 2 * nq if s["qgate"] else nq, dim)
            t(f"{p}.attn_k.weight", nk, dim)
            t(f"{p}.attn_v.weight", nv, dim)
            if s["qkv_bias"]:
                t(f"{p}.attn_q.bias", nq, sd=0.2)
                t(f"{p}.attn_k.bias", nk, sd=0.2)
                t(f"{p}.attn_v.bias", nv, sd=0.2)
        delta = s["kda"] and (i + 1) % s["kda"] != 0
        if not (s["gdn"] and (i + 1) % s["gdn"] != 0) and not s["ds4"]:
            t(f"{p}.attn_output.weight", dim, nh * s["extra"]["kda.head_dim"] if delta else nhi * (s["hd_v"] or hd))
        if s["o_bias"]:
            t(f"{p}.attn_output.bias", dim, sd=0.2)
        if s["qk_norm"] and not (s["gdn"] and (i + 1) % s["gdn"] != 0):
            t(f"{p}.attn_q_norm.weight", hd, one=True)
            t(f"{p}.attn_k_norm.weight", hd, one=True)
        if s["qk_full"]:
            t(f"{p}.attn_q_norm.weight", nh * hd, one=True)
            t(f"{p}.attn_k_norm.weight", nkv * hd, one=True)
        if s["qk_ln"]:
            t(f"{p}.attn_q_norm.weight", nh, hd, one=True)
            t(f"{p}.attn_k_norm.weight", nkv, hd, one=True)
            t(f"{p}.attn_q_norm.bias", nh, hd, sd=0.2)
            t(f"{p}.attn_k_norm.bias", nkv, hd, sd=0.2)
        if s.get("blocks") and i >= s["lead"]:
            t(f"{p}.indexer.q_proj.weight", nkv * 32, dim)
            t(f"{p}.indexer.k_proj.weight", 32, dim)
            t(f"{p}.indexer.q_norm.weight", 32, one=True)
            t(f"{p}.indexer.k_norm.weight", 32, one=True)
        if s.get("talkie"):
            t(f"{p}.attn_q_norm.weight", nh, 1, one=True)
            t(f"{p}.layer_output_scale.weight", 1, sd=0.5)
            t(f"{p}.attn_output.scale", 1, one=True)
            t(f"{p}.ffn_down.scale", 1, one=True)
        if s["sinks"]:
            t(f"{p}.attn_sinks.weight", nh, sd=1.0)
        if s["att_gate"] and not delta:
            t(f"{p}.attn_gate.weight", nhi if s["gate_heads"] else nq, dim)
            if s["gate_b"]:
                t(f"{p}.attn_gate.bias", nh, sd=0.5)
        if s["vres"]:
            t(f"{p}.attn_vres_lambda.weight", 1, sd=1.0)
        if s["grok"]:
            t(f"{p}.attn_output_norm.weight", dim, one=True)
            t(f"{p}.layer_output_norm.weight", dim, one=True)
        if s["out_norm"]:
            t(f"{p}.attn_output_norm.weight", dim, one=True)
        elif s["post_attn_norm"]:
            t(f"{p}.post_attention_norm.weight", dim, one=True)
        elif s["post_norms"]:
            t(f"{p}.post_attention_norm.weight", dim, one=True)
            t(f"{p}.ffn_norm.weight", dim, one=True)
            t(f"{p}.post_ffw_norm.weight", dim, one=True)
        elif not s["parallel"] and not s["no_norms"]:
            t(f"{p}.ffn_norm.weight", dim, one=True)
            if s["norm_bias"]:
                t(f"{p}.ffn_norm.bias", dim, sd=0.1)
        if s["post_ffw"]:
            t(f"{p}.post_ffw_norm.weight", dim, one=True)
        if s["ple"] and i in s["ple"]:
            t(f"{p}.engram_kv.weight", (s["mhc"] + 1) * dim, 4 * 32)
            t(f"{p}.engram_gate.weight", s["mhc"] * dim, one=True)
            if s["ihc"]:
                t(f"{p}.engram_kv_b.weight", (s["mhc"] + 1) * dim, sd=0.1)
                t(f"{p}.engram_lookup_norm.weight", 4 * 32, one=True)
                t(f"{p}.engram_pre_gamma.weight", dim, sd=0.5)
                t(f"{p}.engram_hc_scale.weight", s["mhc"] * dim, sd=0.5)
        if s["mhc"]:
            # Streams (mHC): read, write and mix weights from all streams at once.
            hd_, md = s["mhc"] * dim, (2 if s["ihc"] else 2 + s["mhc"]) * s["mhc"]
            if s.get("chart"):
                md = 2 * s["mhc"] + (s["mhc"] - 1) ** 2
            for sub in ("attn", "ffn"):
                t(f"{p}.hc_{sub}_fn.weight", md, hd_)
                t(f"{p}.hc_{sub}_base.weight", md, sd=0.5)
                t(f"{p}.hc_{sub}_scale.weight", 2 if s["ihc"] else 4 if s.get("chart") else 3, one=True)
        if s["vis"]:
            t(f"{p}.vis_attn_qkv.weight", nq + 2 * nk, dim)
            t(f"{p}.vis_attn_output.weight", dim, nq)
            t(f"{p}.vis_gate.weight", s["ffn"], dim)
            t(f"{p}.vis_up.weight", s["ffn"], dim)
            t(f"{p}.vis_down.weight", dim, s["ffn"])
        if s.get("k3"):
            t(f"{p}.attn_res_score.weight", dim, sd=0.5)
            t(f"{p}.ffn_res_score.weight", dim, sd=0.5)
        if s["spark"]:
            t(f"{p}.post_ffw_norm.weight", dim, one=True)
            for n in ("attn_resid_alpha", "attn_resid_beta", "ffn_resid_alpha", "ffn_resid_beta"):
                t(f"{p}.{n}.weight", dim, one=True)
        if s["ergo"]:
            t(f"{p}.attn_resid_scale.weight", dim, one=True)
            t(f"{p}.ffn_resid_scale.weight", dim, one=True)
        if i < s["lead"] or (i + 1) % s["moe_step"] != 0:
            if not s["no_gate"]:
                t(f"{p}.ffn_gate.weight", s["ffn"], dim)
            t(f"{p}.ffn_up.weight", s["ffn"], dim)
            t(f"{p}.ffn_down.weight", dim, s["ffn"])
            if s["ff_bias"]:
                for n, rows in (("gate", s["ffn"]), ("up", s["ffn"]), ("down", dim)):
                    if n != "gate" or not s["no_gate"]:
                        t(f"{p}.ffn_{n}.bias", rows, sd=0.2)
            continue
        if s["arctic"]:
            t(f"{p}.ffn_norm_exps.weight", dim, one=True)
            t(f"{p}.ffn_gate.weight", dim, dim)
            t(f"{p}.ffn_up.weight", dim, dim)
            t(f"{p}.ffn_down.weight", dim, dim)
        if s["grok"]:
            t(f"{p}.ffn_gate.weight", s["ffn"], dim)
            t(f"{p}.ffn_up.weight", s["ffn"], dim)
            t(f"{p}.ffn_down.weight", dim, s["ffn"])
        ne, fe = s["n_exp"], s["ffn_exp"]
        # A router of large weights, so that the picks are not near ties.
        t(f"{p}.ffn_gate_inp.weight", ne, dim, sd=0.5)
        if s["probs_b"]:
            t(f"{p}.exp_probs_b" if s["probs_b_bare"] else f"{p}.exp_probs_b.bias", ne, sd=0.1)
        ed = s["latent"] or dim
        if s["latent"]:
            kin = "routed" if s.get("k3") else "latent"
            t(f"{p}.ffn_{kin}_down.weight", ed, dim)
            t(f"{p}.ffn_{kin}_up.weight", dim, ed)
            if s.get("k3"):
                t(f"{p}.ffn_routed_norm.weight", ed, one=True)
        if not s["no_gate"]:
            t(f"{p}.ffn_gate_exps.weight", ne, fe, ed)
        t(f"{p}.ffn_up_exps.weight", ne, fe, ed)
        t(f"{p}.ffn_down_exps.weight", ne, ed, fe)
        if s["grove"]:
            nc, fc = ne // s["extra"]["experts_per_group"], s["extra"]["expert_chunk_feed_forward_length"]
            t(f"{p}.ffn_gate_chexps.weight", nc, fc, dim)
            t(f"{p}.ffn_up_chexps.weight", nc, fc, dim)
            t(f"{p}.ffn_down_chexps.weight", nc, dim, fc)
        if s["shared"]:
            fs = s["ffn_sh"] * s["shared"]
            if not s["no_gate"]:
                t(f"{p}.ffn_gate_shexp.weight", fs, dim)
            t(f"{p}.ffn_up_shexp.weight", fs, dim)
            t(f"{p}.ffn_down_shexp.weight", dim, fs)
            if s["sh_gate"]:
                t(f"{p}.ffn_gate_inp_shexp.weight", dim, sd=0.5)
        if s["spark"]:
            t(f"{p}.ffn_pre_exp_norm.weight", ed, one=True)
            t(f"{p}.ffn_post_exp_norm.weight", ed, one=True)
        if s["ergo"]:
            t(f"{p}.ffn_post_exp_norm.weight", ne, dim, one=True)
            if s["shared"]:
                t(f"{p}.ffn_post_shexp_norm.weight", dim, one=True)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def inkling(arch, out, vocab_from, seed):
    """Inkling 2 (and its looped form): 64 wide, 4 query heads of 32 and 2 key heads, a window of 8
    on all but every third layer, relative biases of 4 numbers over 12 distances, residual blocks
    of 2 layers, 8 experts of 32 (2 used), a vocabulary padded by 64; the looped form 6 layers with
    layers 2 to 3 run 3 times."""
    rng = np.random.default_rng(seed)
    src = gguf.GGUFReader(vocab_from)
    vocab = len(src.fields["tokenizer.ggml.tokens"].data)
    vp = vocab + 64
    loop = arch == "inkling2_loop"
    dim, nh, nkv, hd, nl, nrel, ext, swa, nconv, ne, fe = 64, 4, 2, 32, 6 if loop else 4, 4, 12, 8, 4, 8, 32
    pat = [(i + 1) % 3 != 0 for i in range(nl)]
    w = gguf.GGUFWriter(out, arch)
    k = lambda name, v: w.add_key_value(f"{arch}.{name}", v, kind(v))
    for name, v in [("context_length", 4096), ("embedding_length", dim), ("block_count", nl),
                    ("feed_forward_length", fe), ("attention.head_count", nh), ("attention.head_count_kv", nkv),
                    ("attention.key_length", hd), ("attention.value_length", hd),
                    ("attention.key_length_swa", hd), ("attention.value_length_swa", hd),
                    ("attention.layer_norm_rms_epsilon", 1e-6), ("attention.qk_clip", 3.0),
                    ("attn_res.block_size", 2), ("shortconv.l_cache", nconv),
                    ("attention.relative_length", nrel), ("attention.relative_extent", ext),
                    ("attention.relative_clip", 2.0), ("attention.log_scale_floor", 2),
                    ("attention.log_scale_alpha", 0.3), ("vocab_size", vp), ("vocab_size_unpadded", vocab),
                    ("expert_count", ne), ("expert_used_count", 2), ("expert_feed_forward_length", fe),
                    ("activation.situ_beta", 1.5), ("activation.situ_linear_beta", 2.0),
                    ("expert_weights_scale", 2.0), ("final_logit_softcapping", 15.0),
                    ("rope.dimension_count", 0), ("attention.sliding_window", swa)]:
        k(name, v)
    w.add_key_value(f"{arch}.attention.sliding_window_pattern", pat, gguf.GGUFValueType.ARRAY,
                    sub_type=gguf.GGUFValueType.BOOL)
    if loop:
        for name, v in [("loop.start", 2), ("loop.end", 4), ("loop.count", 3), ("loop.gate_rank", 32)]:
            k(name, v)
        w.add_key_value(f"{arch}.loop.varying", False, gguf.GGUFValueType.BOOL)
    for name, f in src.fields.items():
        if name.startswith("tokenizer."):
            v = f.contents()
            if f.types[0] == gguf.GGUFValueType.ARRAY:
                w.add_key_value(name, v, gguf.GGUFValueType.ARRAY, sub_type=f.types[-1])
            else:
                w.add_key_value(name, v, f.types[0])

    def t(name, *shape, sd=None, one=False):
        if one:
            a = 1.0 + 0.1 * rng.standard_normal(shape)
        else:
            a = rng.standard_normal(shape) * (sd if sd is not None else 1.0 / np.sqrt(shape[-1]))
        w.add_tensor(name, a.astype(np.float32))

    t("token_embd.weight", vp, dim, sd=1.0)
    t("token_embd_norm.weight", dim, one=True)
    t("output.weight", vp, dim, sd=0.6)
    t("output_norm.weight", dim, one=True)
    t("output_res_query.weight", dim, sd=1.0)
    nk = nkv * hd
    for i in range(nl):
        p = f"blk.{i}"
        nhi = nh
        nq = nhi * hd
        t(f"{p}.attn_q.weight", nq, dim)
        t(f"{p}.attn_k.weight", nk, dim)
        t(f"{p}.attn_v.weight", nk, dim)
        t(f"{p}.attn_output.weight", dim, nq)
        t(f"{p}.attn_gate.weight", nq, dim)
        t(f"{p}.attn_q_clip.weight", nh, hd, one=True)
        t(f"{p}.attn_sink_proj.weight", nh, dim)
        t(f"{p}.attn_rel.weight", nh * nrel, dim)
        t(f"{p}.attn_rel_bias.weight", swa if pat[i] else ext, nrel, sd=1.0)
        t(f"{p}.attn_rel_clip.weight", nh, nrel, one=True)
        t(f"{p}.attn_k_conv.weight", nk, nconv, sd=0.5)
        t(f"{p}.attn_v_conv.weight", nk, nconv, sd=0.5)
        t(f"{p}.attn_post_conv.weight", dim, nconv, sd=0.5)
        t(f"{p}.ffn_post_conv.weight", dim, nconv, sd=0.5)
        if pat[i]:
            t(f"{p}.attn_norm.weight", dim, one=True)
        else:
            for n in ("q", "k", "v"):
                t(f"{p}.attn_{n}_inp_norm.weight", dim, one=True)
            t(f"{p}.attn_k_conv_proj.weight", nconv * nkv, dim)
            t(f"{p}.attn_v_conv_proj.weight", nconv * nkv, dim)
        if i > 0:
            t(f"{p}.attn_res_query.weight", 1 if pat[i] else 3, dim, sd=1.0)
        t(f"{p}.ffn_res_query.weight", dim, sd=1.0)
        t(f"{p}.ffn_norm.weight", dim, one=True)
        # A router of moderate weights: sigmoids away from 1, so that the picks are not near ties.
        t(f"{p}.ffn_gate_inp.weight", ne, dim, sd=0.2)
        t(f"{p}.exp_probs_b.bias", ne, sd=0.1)
        t(f"{p}.ffn_gate_up_exps.weight", ne, 2 * fe, dim)
        t(f"{p}.ffn_down_exps.weight", ne, dim, fe)
        if loop and 2 <= i < 4:
            t(f"{p}.loop_msg_query.weight", 4, dim, sd=1.0)
            for c in ("q", "k", "v", "ffn"):
                t(f"{p}.loop_{c}_ctrl_down.weight", 32, 2 * dim)
                t(f"{p}.loop_{c}_ctrl_gain.weight", dim, 32)
                t(f"{p}.loop_{c}_ctrl_forget.weight", dim, 32)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


class Tiny:
    """A file of architecture `arch` with the vocabulary of `vocab_from`: settings by `k`, random
    F32 matrices and vectors by `t`."""

    def __init__(self, arch, out, vocab_from, seed):
        self.arch, self.rng, self.w = arch, np.random.default_rng(seed), gguf.GGUFWriter(out, arch)
        src = gguf.GGUFReader(vocab_from)
        self.vocab = len(src.fields["tokenizer.ggml.tokens"].data)
        for name, f in src.fields.items():
            if name.startswith("tokenizer."):
                if f.types[0] == gguf.GGUFValueType.ARRAY:
                    self.w.add_key_value(name, f.contents(), gguf.GGUFValueType.ARRAY, sub_type=f.types[-1])
                else:
                    self.w.add_key_value(name, f.contents(), f.types[0])

    def k(self, **settings):
        for name, v in settings.items():
            self.w.add_key_value(f"{self.arch}.{name.replace('__', '.')}", v, kind(v))

    def t(self, name, *shape, one=False, size=1.0):
        a = self.rng.standard_normal(shape)
        a = (size * (1.0 + 0.1 * a if one else a / np.sqrt(shape[-1]))).astype(np.float32)
        if "--experts" in sys.argv and "_exps" in name:
            from gguf import quants
            qt = getattr(gguf.GGMLQuantizationType, sys.argv[sys.argv.index("--experts") + 1])
            q = quants.quantize(a, qt)
            self.w.add_tensor(name, q, raw_shape=q.shape, raw_dtype=qt)
            return
        self.w.add_tensor(name, a)

    def end(self):
        self.w.write_header_to_file()
        self.w.write_kv_data_to_file()
        self.w.write_tensors_to_file()
        self.w.close()


ENCODERS = ("bert", "nomic-bert", "jina-bert-v2", "modern-bert", "t5encoder", "gemma-embedding")


def encoder(arch, out, vocab_from, seed):
    """An encoder: 2 layers, 64 wide, 4 heads of 16, an MLP of 96, 128 positions."""
    f = Tiny(arch, out, vocab_from, seed)
    dim, nh, hd, ffn, nl, ctx = 64, 4, 16, 96, 2, 128
    t5, gemma, modern = arch == "t5encoder", arch == "gemma-embedding", arch == "modern-bert"
    post = not (t5 or gemma or modern)
    f.k(context_length=ctx, embedding_length=dim, block_count=nl, feed_forward_length=ffn, attention__head_count=nh,
        attention__causal=False, pooling_type=1)
    f.k(**{"attention__layer_norm_rms_epsilon" if t5 or gemma else "attention__layer_norm_epsilon": 1e-6})
    if t5:
        f.k(attention__relative_buckets_count=32)
    if gemma or modern:
        f.k(attention__sliding_window=8, rope__freq_base=10000.0, rope__freq_base_swa=1000.0)
    if gemma:
        f.k(attention__head_count_kv=2, attention__key_length=hd, attention__value_length=hd)
    f.t("token_embd.weight", f.vocab, dim)
    if post:
        f.t("token_types.weight", 2, dim)
        f.t("token_embd_norm.weight", dim, one=True)
        f.t("token_embd_norm.bias", dim)
    if arch == "bert":
        f.t("position_embd.weight", ctx, dim)
    if modern:
        f.t("token_embd_norm.weight", dim, one=True)
    if not post:
        f.t(("enc." if t5 else "") + "output_norm.weight", dim, one=True)
    if gemma:
        f.t("dense_2.weight", 80, dim)
        f.t("dense_3.weight", dim, 80)
    for i in range(nl):
        p = f"enc.blk.{i}" if t5 else f"blk.{i}"
        nkv = 2 if gemma else nh
        if modern or arch == "nomic-bert":
            f.t(f"{p}.attn_qkv.weight", 3 * nh * hd, dim)
        else:
            for n, rows in (("q", nh * hd), ("k", nkv * hd), ("v", nkv * hd)):
                f.t(f"{p}.attn_{n}.weight", rows, dim)
                if arch in ("bert", "jina-bert-v2"):
                    f.t(f"{p}.attn_{n}.bias", rows)
        o = "attn_o" if t5 else "attn_output"
        f.t(f"{p}.{o}.weight", dim, nh * hd)
        f.t(f"{p}.ffn_up.weight", 2 * ffn if modern or arch == "jina-bert-v2" else ffn, dim)
        f.t(f"{p}.ffn_down.weight", dim, ffn)
        if arch in ("nomic-bert", "t5encoder", "gemma-embedding"):
            f.t(f"{p}.ffn_gate.weight", ffn, dim)
        if arch == "bert":
            for n, rows in ((o, dim), ("ffn_up", ffn), ("ffn_down", dim)):
                f.t(f"{p}.{n}.bias", rows)
        if post:
            for n in ("attn_output_norm", "layer_output_norm"):
                f.t(f"{p}.{n}.weight", dim, one=True)
                f.t(f"{p}.{n}.bias", dim)
        else:
            if i > 0 or not modern:
                f.t(f"{p}.attn_norm.weight", dim, one=True)
            f.t(f"{p}.ffn_norm.weight", dim, one=True)
        if gemma:
            for n in ("attn_q_norm", "attn_k_norm"):
                f.t(f"{p}.{n}.weight", hd, one=True)
            for n in ("post_attention_norm", "post_ffw_norm"):
                f.t(f"{p}.{n}.weight", dim, one=True)
        if t5 and i == 0:
            f.t(f"{p}.attn_rel_b.weight", 32, nh)
    f.end()


def rwkv7(arch, out, vocab_from, seed):
    """RWKV 7, or ARWKV 7 with its MLP and no gate: 3 layers, 64 wide, 4 heads of 16, LoRAs of 8."""
    f = Tiny(arch, out, vocab_from, seed)
    dim, hs, ffn, nl, lo, mlp = 64, 16, 96, 3, 8, arch == "arwkv7"
    f.k(context_length=4096, embedding_length=dim, block_count=nl, feed_forward_length=ffn, wkv__head_size=hs,
        attention__head_count=0, token_shift_count=1 if mlp else 2, attention__decay_lora_rank=lo, attention__iclr_lora_rank=lo,
        attention__value_residual_mix_lora_rank=lo, attention__gate_lora_rank=0 if mlp else lo)
    f.k(**{"attention__layer_norm_rms_epsilon" if mlp else "attention__layer_norm_epsilon": 1e-5})
    f.t("token_embd.weight", f.vocab, dim)
    f.t("output.weight", f.vocab, dim)
    for n in ("output_norm",) if mlp else ("token_embd_norm", "output_norm"):
        f.t(f"{n}.weight", dim, one=True)
        if not mlp:
            f.t(f"{n}.bias", dim)
    for i in range(nl):
        p = f"blk.{i}"
        for n in ("attn_norm", "ffn_norm") if mlp else ("attn_norm", "attn_norm_2", "time_mix_ln"):
            f.t(f"{p}.{n}.weight", dim, one=True)
            if not mlp:
                f.t(f"{p}.{n}.bias", dim)
        for n in "wav" + ("" if mlp else "g"):
            if n != "g":
                f.t(f"{p}.time_mix_{n}0.weight", dim)
            f.t(f"{p}.time_mix_{n}1.weight", lo, dim)
            f.t(f"{p}.time_mix_{n}2.weight", dim, lo)
        f.t(f"{p}.time_mix_lerp_fused.weight", 5 if mlp else 6, 1, 1, dim)
        for n in ("k_k", "k_a", "r_k"):
            f.t(f"{p}.time_mix_{n}.weight", dim, one=True)
        for n in ("key", "value", "receptance", "output"):
            f.t(f"{p}.time_mix_{n}.weight", dim, dim)
        if mlp:
            f.t(f"{p}.ffn_gate.weight", ffn, dim)
            f.t(f"{p}.ffn_up.weight", ffn, dim)
            f.t(f"{p}.ffn_down.weight", dim, ffn)
        else:
            f.t(f"{p}.channel_mix_lerp_k.weight", 1, 1, dim)
            f.t(f"{p}.channel_mix_key.weight", ffn, dim)
            f.t(f"{p}.channel_mix_value.weight", dim, ffn)
    f.end()


def gemma4(out, vocab_from, seed, experts):
    """Gemma 4's small decoders: 6 layers, window, window, global, then a window and two global ones that share the caches of the
    layers before, 64 wide, 4 heads of 64 (32 in the window layers) with 2 of keys (norms of 0.3: at 1 the scores of random heads
    are so far apart that a rounding changes the text), a window of 24, per-layer inputs of 32.
    With `--moe` as the 26B: no per-layer inputs, no shared caches, 8 experts of 32, 3 used, beside each dense MLP."""
    f = Tiny("gemma4", out, vocab_from, seed)
    dim, nh, nkv, pl, nl, swa = 64, 4, 2, 32, 6, [True, True, False, True, False, False]
    f.k(context_length=32768, embedding_length=dim, block_count=nl, attention__head_count=nh, attention__head_count_kv=nkv,
        rope__freq_base=1000000.0, rope__freq_base_swa=10000.0, attention__layer_norm_rms_epsilon=1e-6, attention__key_length=64,
        attention__value_length=64, attention__key_length_swa=32, attention__value_length_swa=32, final_logit_softcapping=30.0,
        attention__sliding_window=24, 
        **({"expert_count": 8, "expert_used_count": 3, "expert_feed_forward_length": 32} if experts else
           {"attention__shared_kv_layers": 3, "embedding_length_per_layer_input": pl}),
        rope__dimension_count=64, rope__dimension_count_swa=32)
    f.w.add_array("gemma4.feed_forward_length", [96] * 3 + [160] * 3)
    f.w.add_array("gemma4.attention.sliding_window_pattern", swa)
    f.t("token_embd.weight", f.vocab, dim)
    f.t("output_norm.weight", dim, one=True)
    f.t("rope_freqs.weight", 32, one=True)
    if not experts:
        f.t("per_layer_token_embd.weight", f.vocab, nl * pl)
        f.t("per_layer_model_proj.weight", nl * pl, dim)
        f.t("per_layer_proj_norm.weight", pl, one=True)
    for i, w in enumerate(swa):
        p, hd, ffn = f"blk.{i}", 32 if w else 64, 96 if i < 3 else 160
        for name in ("attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm") + (() if experts else ("post_norm",)):
            f.t(f"{p}.{name}.weight", dim, one=True)
        for name in ("attn_q_norm", "attn_k_norm"):
            f.t(f"{p}.{name}.weight", hd, one=True, size=0.3)
        f.t(f"{p}.layer_output_scale.weight", 1, one=True)
        f.t(f"{p}.attn_q.weight", nh * hd, dim)
        f.t(f"{p}.attn_k.weight", nkv * hd, dim)
        f.t(f"{p}.attn_v.weight", nkv * hd, dim)
        f.t(f"{p}.attn_output.weight", dim, nh * hd)
        f.t(f"{p}.ffn_gate.weight", ffn, dim)
        f.t(f"{p}.ffn_up.weight", ffn, dim)
        f.t(f"{p}.ffn_down.weight", dim, ffn)
        if experts:
            for name in ("pre_ffw_norm_2.weight", "post_ffw_norm_1.weight", "post_ffw_norm_2.weight", "ffn_gate_inp.scale"):
                f.t(f"{p}.{name}", dim, one=True)
            # As the router of NemoChonk: no near ties.
            f.t(f"{p}.ffn_gate_inp.weight", 8, dim, size=2.0)
            f.t(f"{p}.ffn_gate_up_exps.weight", 8, 64, dim)
            f.t(f"{p}.ffn_down_exps.weight", 8, dim, 32)
            continue
        f.t(f"{p}.inp_gate.weight", pl, dim)
        f.t(f"{p}.proj.weight", dim, pl)
    f.end()


def rwkv6(out, vocab_from, seed):
    """RWKV 6: 3 layers, 64 wide, heads of 32, LoRAs of 8, the residual halved after every second layer. VOCAB_FROM is an RWKV file."""
    f = Tiny("rwkv6", out, vocab_from, seed)
    dim, r, ffn = 64, 8, 96
    f.k(context_length=32768, embedding_length=dim, block_count=3, attention__layer_norm_epsilon=1e-5, wkv__head_size=32,
        rescale_every_n_layers=2, time_mix_extra_dim=r, time_decay_extra_dim=r, feed_forward_length=ffn, attention__head_count=0)
    f.t("token_embd.weight", f.vocab, dim)
    f.t("output.weight", f.vocab, dim)
    for name in ("token_embd_norm", "output_norm"):
        f.t(f"{name}.weight", dim, one=True)
        f.t(f"{name}.bias", dim)
    for i in range(3):
        p = f"blk.{i}"
        for name in ("attn_norm", "attn_norm_2", "time_mix_ln"):
            f.t(f"{p}.{name}.weight", dim, one=True)
            f.t(f"{p}.{name}.bias", dim)
        for name in ("time_mix_lerp_x", "channel_mix_lerp_k", "channel_mix_lerp_r", "time_mix_first", "time_mix_decay"):
            f.t(f"{p}.{name}.weight", dim, one=True)
        f.t(f"{p}.time_mix_lerp_fused.weight", 5 * dim, one=True)
        f.t(f"{p}.time_mix_w1.weight", 5 * r, dim)
        f.t(f"{p}.time_mix_w2.weight", 5, dim, r)
        f.t(f"{p}.time_mix_decay_w1.weight", r, dim)
        f.t(f"{p}.time_mix_decay_w2.weight", dim, r)
        for name in ("key", "value", "receptance", "gate", "output"):
            f.t(f"{p}.time_mix_{name}.weight", dim, dim)
        f.t(f"{p}.channel_mix_key.weight", ffn, dim)
        f.t(f"{p}.channel_mix_value.weight", dim, ffn)
        f.t(f"{p}.channel_mix_receptance.weight", dim, dim)
    f.end()


def mambas(arch, out, vocab_from, seed):
    """Nemotron-H: a Mamba 2 mixer, a ReLU squared MLP, attention, a mixer and an MLP, 64 wide, 8 heads of 16 in 2 groups,
    32 state numbers. Falcon Mamba (`mamba` with normed time steps, B and C): 2 mixers, 16 state numbers. Granite 4.0 H and LFM2
    (short convolutions of 3) with 8 experts, 3 used, and Granite's shared expert, after each mixer or attention."""
    nmoe = arch == "nemotron_h_moe"
    v2, gran, lfm = arch in ("nemotron_h", "nemotron_h_moe", "granitehybrid"), arch == "granitehybrid", arch == "lfm2moe"
    f = Tiny("mamba" if arch == "falcon_mamba" else arch, out, vocab_from, seed)
    dim, di, ds, rank, ng, nh, nkv, hd, ffn = 64, 128, 32 if v2 else 16, 8 if v2 else 4, 2 if v2 else 1, 4, 2, 32, 96
    kinds = {"nemotron_h": "MFAMF", "nemotron_h_moe": "MEAME", "granitehybrid": "MAM", "lfm2moe": "CAC"}.get(arch, "MM")
    f.k(context_length=32768, embedding_length=dim, block_count=len(kinds), attention__layer_norm_rms_epsilon=1e-5,
        rope__freq_base=10000.0)
    if not lfm:
        f.k(ssm__conv_kernel=4, ssm__inner_size=di, ssm__state_size=ds, ssm__time_step_rank=rank)
    if gran or lfm:
        f.k(expert_count=8, expert_used_count=3, expert_feed_forward_length=32, expert_shared_feed_forward_length=ffn)
    if nmoe:
        # Experts with no gate in a latent of 32 (`--latent`), the router's biases to pick by, a shared expert.
        f.k(expert_count=8, expert_used_count=3, expert_feed_forward_length=32, expert_shared_feed_forward_length=ffn, expert_shared_count=1,
            expert_weights_norm=True, expert_weights_scale=2.5, expert_gating_func=2)
    if gran:
        f.k(attention__scale=0.05, embedding_scale=3.0, residual_scale=0.3, logit_scale=2.0, rope__scaling__finetuned=False)
    if lfm:
        f.k(shortconv__l_cache=3, leading_dense_block_count=1, expert_gating_func=2)
    if v2 or lfm:
        f.k(ssm__group_count=ng, attention__head_count=nh, attention__key_length=hd, attention__value_length=hd)
        for name, xs in (("attention.head_count_kv", [nkv * (c == "A") for c in kinds]), ("feed_forward_length", [ffn * (c in "FE" or gran or lfm) for c in kinds])):
            f.w.add_key_value(f"{arch}.{name}", xs, gguf.GGUFValueType.ARRAY, sub_type=gguf.GGUFValueType.UINT32)
    else:
        f.k(ssm__dt_b_c_rms=True, feed_forward_length=0, attention__head_count=0)
    f.t("token_embd.weight", f.vocab, dim)
    f.t("output.weight", f.vocab, dim)
    f.t("token_embd_norm.weight" if lfm else "output_norm.weight", dim, one=True)
    for i, c in enumerate(kinds):
        p = f"blk.{i}"
        f.t(f"{p}.attn_norm.weight", dim, one=True)
        if gran or lfm:
            f.t(f"{p}.ffn_norm.weight", dim, one=True)
            if lfm and i == 0:
                names = [("gate", ""), ("up", ""), ("down", "")]
            else:
                f.t(f"{p}.ffn_gate_inp.weight", 8, dim)
                for n in "gate", "up":
                    f.t(f"{p}.ffn_{n}_exps.weight", 8, 32, dim)
                f.t(f"{p}.ffn_down_exps.weight", 8, dim, 32)
                if lfm:
                    f.t(f"{p}.exp_probs_b.bias", 8)
                names = [("gate", "_shexp"), ("up", "_shexp"), ("down", "_shexp")] if gran else []
            for n, tail in names:
                f.t(f"{p}.ffn_{n}{tail}.weight", *((dim, ffn) if n == "down" else (ffn, dim)))
        if c == "C":
            f.t(f"{p}.shortconv.in_proj.weight", 3 * dim, dim)
            f.t(f"{p}.shortconv.out_proj.weight", dim, dim)
            f.t(f"{p}.shortconv.conv.weight", dim, 3)
        elif c == "E":
            ed = 32 if "--latent" in sys.argv else dim
            f.t(f"{p}.ffn_gate_inp.weight", 8, dim, size=3.0)
            f.t(f"{p}.exp_probs_b.bias", 8)
            if ed != dim:
                f.t(f"{p}.ffn_latent_down.weight", ed, dim)
                f.t(f"{p}.ffn_latent_up.weight", dim, ed)
            f.t(f"{p}.ffn_up_exps.weight", 8, 32, ed)
            f.t(f"{p}.ffn_down_exps.weight", 8, ed, 32)
            f.t(f"{p}.ffn_up_shexp.weight", ffn, dim)
            f.t(f"{p}.ffn_down_shexp.weight", dim, ffn)
        elif c == "F":
            f.t(f"{p}.ffn_up.weight", ffn, dim)
            f.t(f"{p}.ffn_down.weight", dim, ffn)
        elif c == "A":
            for n, r in ("q", nh), ("k", nkv), ("v", nkv):
                f.t(f"{p}.attn_{n}.weight", r * hd, dim)
                if lfm and n != "v":
                    f.t(f"{p}.attn_{n}_norm.weight", hd, one=True)
            f.t(f"{p}.attn_output.weight", dim, nh * hd)
        else:
            ch = di + 2 * ng * ds if v2 else di
            f.t(f"{p}.ssm_in.weight", 2 * di + (2 * ng * ds + rank if v2 else 0), dim)
            f.t(f"{p}.ssm_out.weight", dim, di)
            f.t(f"{p}.ssm_conv1d.weight", ch, *([1] if v2 else []), 4)
            f.t(f"{p}.ssm_conv1d.bias", ch)
            f.w.add_tensor(f"{p}.ssm_a", -np.exp(f.rng.standard_normal((rank,) if v2 else (di, ds))).astype(np.float32))
            f.t(f"{p}.ssm_d", rank if v2 else di, one=True)
            if v2:
                f.t(f"{p}.ssm_norm.weight", ng, di // ng, one=True)
                f.t(f"{p}.ssm_dt.bias", rank)
            else:
                f.t(f"{p}.ssm_x.weight", rank + 2 * ds, di)
                f.t(f"{p}.ssm_dt.weight", di, rank)
                f.t(f"{p}.ssm_dt.bias", di)
    f.end()


def nemochonk(out, vocab_from, seed, bias):
    """NemoChonk: 64 wide, recurrent layers of 2 heads and, second and last, attention layers of 4
    query heads and an indexer that picks 8 positions; a dense MLP, none, then 8 experts of 32 (3
    used) in a latent width of 32."""
    rng = np.random.default_rng(seed)
    src = gguf.GGUFReader(vocab_from)
    vocab = len(src.fields["tokenizer.ggml.tokens"].data)
    arch = "nemochonk"
    dim, nh, hd, nl, ih, idim, h, d, v, r, ne, fe, lat = 64, 4, 32, 5, 2, 32, 2, 128, 64, 3, 8, 32, 32
    att = [i in (1, 4) for i in range(nl)]
    ffn = [96, 0, 0, 0, 0]
    exps = [0, 0, fe, fe, fe]
    w = gguf.GGUFWriter(out, arch)
    k = lambda name, x: w.add_key_value(f"{arch}.{name}", x, kind(x))
    arr = lambda name, x: w.add_key_value(f"{arch}.{name}", x, gguf.GGUFValueType.ARRAY, sub_type=gguf.GGUFValueType.UINT32)
    for name, x in [("context_length", 4096), ("embedding_length", dim), ("block_count", nl),
                    ("attention.head_count", nh), ("attention.key_length", hd), ("attention.value_length", hd),
                    ("attention.layer_norm_rms_epsilon", 1e-6), ("attention.layer_norm_epsilon", 1e-5),
                    ("attention.indexer.head_count", ih), ("attention.indexer.key_length", idim),
                    ("attention.indexer.top_k", 8), ("ssm.conv_kernel", 4), ("ssm.inner_size", v * h),
                    ("ssm.state_size", d), ("ssm.time_step_rank", h), ("ssm.group_count", h),
                    ("ssm.decay_min", -0.4), ("hyper_connection.count", 3), ("moe_latent_size", lat),
                    ("expert_count", ne), ("expert_used_count", 3), ("expert_shared_count", 1),
                    ("expert_weights_scale", 1.5), ("expert_weights_norm", True), ("expert_gating_func", 2),
                    ("router_bias_space", bias)]:
        k(name, x)
    arr("attention.head_count_kv", [int(a) for a in att])
    arr("feed_forward_length", ffn)
    arr("expert_feed_forward_length", exps)
    for name, f in src.fields.items():
        if name.startswith("tokenizer."):
            x = f.contents()
            if f.types[0] == gguf.GGUFValueType.ARRAY:
                w.add_key_value(name, x, gguf.GGUFValueType.ARRAY, sub_type=f.types[-1])
            else:
                w.add_key_value(name, x, f.types[0])

    def t(name, *shape, sd=None, one=False):
        if one:
            a = 1.0 + 0.1 * rng.standard_normal(shape)
        else:
            a = rng.standard_normal(shape) * (sd if sd is not None else 1.0 / np.sqrt(shape[-1]))
        w.add_tensor(name, a.astype(np.float32))

    def hc(p, name):
        t(f"{p}.hc_{name}_read.weight", 3, sd=0.6)
        t(f"{p}.hc_{name}_write.weight", 3, sd=0.6)
        w.add_tensor(f"{p}.hc_{name}_mix.weight", (np.eye(3) + 0.1 * rng.standard_normal((3, 3))).astype(np.float32))

    t("token_embd.weight", vocab, dim, sd=1.0)
    t("output.weight", vocab, dim, sd=0.6)
    t("output_norm.weight", dim, one=True)
    t("hc_head_read.weight", 3, one=True)
    for i in range(nl):
        p = f"blk.{i}"
        t(f"{p}.attn_norm.weight", dim, one=True)
        hc(p, "attn")
        if att[i]:
            t(f"{p}.attn_q.weight", nh * hd, dim)
            t(f"{p}.attn_k.weight", hd, dim)
            t(f"{p}.attn_v.weight", hd, dim)
            t(f"{p}.attn_output.weight", dim, nh * hd)
            t(f"{p}.indexer.q_norm.weight", dim, one=True)
            t(f"{p}.indexer.q_norm.bias", dim, sd=0.1)
            t(f"{p}.indexer.k_norm.weight", idim, one=True)
            t(f"{p}.indexer.k_norm.bias", idim, sd=0.1)
            t(f"{p}.indexer.attn_q_b.weight", idim * ih, dim)
            t(f"{p}.indexer.attn_k.weight", idim, dim)
            t(f"{p}.indexer.proj.weight", ih, dim)
        else:
            t(f"{p}.attn_q.weight", d * h, dim)
            t(f"{p}.attn_k.weight", d * h * r, dim)
            t(f"{p}.attn_v.weight", v * h * r, dim)
            t(f"{p}.attn_output.weight", dim, v * h)
            t(f"{p}.attn_gate.weight", v * h, dim)
            t(f"{p}.ssm_conv1d.weight", h * (d + r * (d + v)), 4, sd=0.5)
            t(f"{p}.ssm_alpha.weight", h, dim)
            t(f"{p}.ssm_beta.weight", h * r, dim)
            w.add_tensor(f"{p}.ssm_a.weight", -np.abs(0.3 * rng.standard_normal(h)).astype(np.float32))
            t(f"{p}.ssm_dt.bias", h, sd=0.3)
            t(f"{p}.ssm_norm.weight", v * h, one=True)
        if not ffn[i] and not exps[i]:
            continue
        t(f"{p}.ffn_norm.weight", dim, one=True)
        hc(p, "ffn")
        if ffn[i]:
            t(f"{p}.ffn_up.weight", ffn[i], dim, sd=0.3)
            t(f"{p}.ffn_down.weight", dim, ffn[i])
            continue
        t(f"{p}.hc_moe_read.weight", 3, sd=0.6)
        t(f"{p}.ffn_pre_exp_norm.weight", dim, one=True)
        # A router of moderate weights: sigmoids away from 1, so that the picks are not near ties.
        t(f"{p}.ffn_gate_inp.weight", ne, dim, sd=0.2)
        t(f"{p}.exp_probs_b.bias", ne, sd=0.1)
        t(f"{p}.ffn_latent_down.weight", lat, dim)
        t(f"{p}.ffn_latent_up.weight", dim, lat)
        t(f"{p}.ffn_routed_norm.weight", lat, one=True)
        t(f"{p}.ffn_up_exps.weight", ne, fe, lat, sd=0.5)
        t(f"{p}.ffn_down_exps.weight", ne, lat, fe)
        t(f"{p}.ffn_up_shexp.weight", fe, dim, sd=0.3)
        t(f"{p}.ffn_down_shexp.weight", dim, fe)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def dory2(out, vocab_from, seed, loops, cache, rank=8):
    """Dory 2.0: 2 input, 4 recurrent (run `loops` times) and 3 output layers of 64. DeltaProducts of 2
    key heads of 32 and 4 value heads of 16 with three updates a token, attention of 4 heads and 2 key
    heads of 32, MLPs of 96; a condition of 16 features and adapters of rank 8 (32 with --rank32: whole
    blocks, which --gpu-token dory needs)."""
    rng = np.random.default_rng(seed)
    src = gguf.GGUFReader(vocab_from)
    vocab = len(src.fields["tokenizer.ggml.tokens"].data)
    arch, pattern = "dory2", "M-M*-MM*-"
    dim, nh, nk, hd, ffn, cond = 64, 4, 2, 32, 96, 16
    gk, gv, sk, inner, m = 2, 4, 32, 64, 3
    w = gguf.GGUFWriter(out, arch)
    for name, x in [("context_length", 4096), ("embedding_length", dim), ("block_count", len(pattern)),
                    ("feed_forward_length", ffn), ("attention.head_count", nh), ("attention.head_count_kv", nk),
                    ("attention.key_length", hd), ("attention.value_length", hd), ("attention.layer_norm_rms_epsilon", 1e-5),
                    ("input_layer_count", 2), ("recurrent_layer_count", 4), ("output_layer_count", 3), ("num_loops", loops),
                    ("layer_pattern", pattern), ("recurrent_kv_cache_mode", cache), ("loop_conditioning.hidden_size", cond),
                    ("loop_conditioning.max_loops", 4), ("loop_adapter_rank", rank), ("loop_input_mixing", True),
                    ("ssm.conv_kernel", 4), ("ssm.inner_size", inner), ("ssm.state_size", sk), ("ssm.time_step_rank", gv),
                    ("ssm.group_count", gk), ("ssm.householder_count", m)]:
        w.add_key_value(f"{arch}.{name}", x, gguf.GGUFValueType.STRING if isinstance(x, str) else kind(x))
    for name, f in src.fields.items():
        if name.startswith("tokenizer."):
            x = f.contents()
            if f.types[0] == gguf.GGUFValueType.ARRAY:
                w.add_key_value(name, x, gguf.GGUFValueType.ARRAY, sub_type=f.types[-1])
            else:
                w.add_key_value(name, x, f.types[0])

    def t(name, *shape, sd=None, one=False):
        if one:
            a = 1.0 + 0.1 * rng.standard_normal(shape)
        else:
            a = rng.standard_normal(shape) * (sd if sd is not None else 1.0 / np.sqrt(shape[-1]))
        w.add_tensor(name, a.astype(np.float32))

    def lin(name, rows, cols, sd=None):
        t(f"{name}.weight", rows, cols, sd=sd)
        t(f"{name}.bias", rows, sd=0.1)

    t("token_embd.weight", vocab, dim, sd=1.0)
    t("output.weight", vocab, dim, sd=0.6)
    t("output_norm.weight", dim, one=True)
    lin("loop_cond_up", cond, 2 * cond)
    lin("loop_cond_down", cond, cond, sd=0.5)
    for name in ("loop_entry_gamma", "loop_entry_beta", "loop_exit_gate", "loop_input_mix"):
        lin(name, dim, cond)
    lin("state_update", dim, dim)
    t("loop_entry_norm.weight", dim, one=True)
    t("state_alpha.weight", dim, sd=0.5)
    for i, kd in enumerate(pattern):
        p = f"blk.{i}"
        t(f"{p}.attn_norm.weight", dim, one=True)
        if i >= 2:
            for name in ("loop_gamma", "loop_beta", "loop_gate"):
                lin(f"{p}.{name}", dim, cond)
            lin(f"{p}.loop_adapter_gate", rank, cond)
            t(f"{p}.loop_adapter_down.weight", rank, dim)
            t(f"{p}.loop_adapter_up.weight", dim, rank)
        if kd == "-":
            t(f"{p}.ffn_up.weight", ffn, dim)
            t(f"{p}.ffn_down.weight", dim, ffn)
        elif kd == "*":
            t(f"{p}.attn_q.weight", nh * hd, dim)
            t(f"{p}.attn_k.weight", nk * hd, dim)
            t(f"{p}.attn_v.weight", nk * hd, dim)
            t(f"{p}.attn_output.weight", dim, nh * hd)
        else:
            t(f"{p}.attn_q.weight", gk * sk, dim)
            t(f"{p}.attn_k.weight", m * gk * sk, dim)
            t(f"{p}.attn_v.weight", m * inner, dim)
            t(f"{p}.attn_gate.weight", inner, dim)
            t(f"{p}.ssm_alpha.weight", gv, dim)
            t(f"{p}.ssm_beta.weight", m * gv, dim)
            w.add_tensor(f"{p}.ssm_a", -np.abs(0.3 * rng.standard_normal(gv)).astype(np.float32))
            t(f"{p}.ssm_dt.bias", gv, sd=0.3)
            t(f"{p}.ssm_conv1d.weight", m * inner + (m + 1) * gk * sk, 4, sd=0.5)
            t(f"{p}.ssm_norm.weight", inner, one=True)
            t(f"{p}.ssm_out.weight", dim, inner)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def snloop(out, vocab_from, seed, fixed):
    """SenseNova Loop: 7 layers of 64 (attention of 4 heads and 2 key heads of 32 on layers 3 and 6,
    delta nets of 2 key and 4 value heads of 32 on the others). Layers 1 to 4 run twice, 2 and 3 of
    them with 4 streams, a mix of 20 rounds and a read scale of 0.7; with `fixed`, layers 5 and 6
    have 2 streams that do not mix."""
    rng = np.random.default_rng(seed)
    src = gguf.GGUFReader(vocab_from)
    vocab = len(src.fields["tokenizer.ggml.tokens"].data)
    arch, dim, nl, s0, e0, runs = "sensenova_loop", 64, 7, 1, 5, 2
    hs, he, hc = (5, 7, 2) if fixed else (2, 4, 4)
    att = [i in (3, 6) for i in range(nl)]
    plan = [*range(s0), *(list(range(s0, e0)) * runs), *range(e0, nl)]
    w = gguf.GGUFWriter(out, arch)
    k = lambda name, x: w.add_key_value(f"{arch}.{name}", x, kind(x))
    for name, x in [("context_length", 4096), ("embedding_length", dim), ("block_count", len(plan)),
                    ("feed_forward_length", 128), ("attention.head_count", 4), ("attention.head_count_kv", 2),
                    ("attention.key_length", 32), ("attention.value_length", 32),
                    ("attention.layer_norm_rms_epsilon", 1e-6), ("rope.dimension_count", 8),
                    ("rope.freq_base", 10000.0), ("rope.scaling.type", "yarn"), ("rope.scaling.factor", 2.0),
                    ("rope.scaling.original_context_length", 64), ("ssm.conv_kernel", 4), ("ssm.state_size", 32),
                    ("ssm.group_count", 2), ("ssm.time_step_rank", 4), ("ssm.inner_size", 128),
                    ("loop.start", s0), ("loop.end", e0), ("loop.count", runs), ("hyper_connection.start", hs),
                    ("hyper_connection.end", he), ("hyper_connection.count", hc),
                    ("hyper_connection.sinkhorn_iterations", 20), ("hyper_connection.fixed_identity", fixed),
                    ("hyper_connection.pre_scale", 0.7)]:
        k(name, x)
    w.add_key_value(f"{arch}.rope.dimension_sections", [2, 1, 1, 0], gguf.GGUFValueType.ARRAY,
                    sub_type=gguf.GGUFValueType.INT32)
    w.add_key_value(f"{arch}.attention.recurrent_layers", [not att[i] for i in plan], gguf.GGUFValueType.ARRAY,
                    sub_type=gguf.GGUFValueType.BOOL)
    for name, f in src.fields.items():
        if name.startswith("tokenizer."):
            x = f.contents()
            if f.types[0] == gguf.GGUFValueType.ARRAY:
                w.add_key_value(name, x, gguf.GGUFValueType.ARRAY, sub_type=f.types[-1])
            else:
                w.add_key_value(name, x, f.types[0])

    def t(name, *shape, sd=None, one=False):
        if one:
            a = 1.0 + 0.1 * rng.standard_normal(shape)
        else:
            a = rng.standard_normal(shape) * (sd if sd is not None else 1.0 / np.sqrt(shape[-1]))
        w.add_tensor(name, a.astype(np.float32))

    t("token_embd.weight", vocab, dim, sd=1.0)
    t("output.weight", vocab, dim, sd=0.6)
    t("output_norm.weight", dim, one=True)
    for i in range(nl):
        p = f"blk.{i if i < e0 else i + (runs - 1) * (e0 - s0)}"
        t(f"{p}.attn_norm.weight", dim, one=True)
        t(f"{p}.post_attention_norm.weight", dim, one=True)
        for n, a, b in (("gate", 128, dim), ("up", 128, dim), ("down", dim, 128)):
            t(f"{p}.ffn_{n}.weight", a, b)
        if att[i]:
            t(f"{p}.attn_q.weight", 256, dim)
            t(f"{p}.attn_k.weight", 64, dim)
            t(f"{p}.attn_v.weight", 64, dim)
            t(f"{p}.attn_output.weight", dim, 128)
            t(f"{p}.attn_q_norm.weight", 32, one=True)
            t(f"{p}.attn_k_norm.weight", 32, one=True)
        else:
            t(f"{p}.attn_qkv_gate.weight", 384, dim)
            t(f"{p}.ssm_beta_alpha.weight", 8, dim)
            t(f"{p}.ssm_conv1d.weight", 256, 4, sd=0.5)
            t(f"{p}.ssm_out.weight", dim, 128)
            t(f"{p}.ssm_dt.bias", 4, sd=0.5)
            w.add_tensor(f"{p}.ssm_a", -(0.05 + 4.0 * rng.random(4)).astype(np.float32))
            t(f"{p}.ssm_norm.weight", 32, one=True)
        if hs <= i < he:
            rows = 2 * hc + (0 if fixed else hc * hc)
            for n in ("attn", "ffn"):
                t(f"{p}.hc_{n}_fn.weight", rows, hc * dim)
                t(f"{p}.hc_{n}_fn.bias", rows, sd=1.0)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def qwen35_kin(arch, out, vocab_from, seed):
    """Qwen 3.5's layout with 6 layers of 64: attention of 4 heads and 2 key heads of 64 (16 features turned) on
    layers 2 and 5, delta nets on the others. `quokka` maps the state after layer 3; `mallard` keeps latents of
    64 and 32 in place of the keys and values, and past 6 positions reads 6."""
    rng = np.random.default_rng(seed)
    src = gguf.GGUFReader(vocab_from)
    vocab = len(src.fields["tokenizer.ggml.tokens"].data)
    dim, nl, hd, rot = 64, 6, 64, 16
    att = [i in (2, 5) for i in range(nl)]
    ranks = [{2: 64, 5: 32}.get(i, 0) for i in range(nl)]
    w = gguf.GGUFWriter(out, arch)
    k = lambda name, x: w.add_key_value(f"{arch}.{name}", x, kind(x))
    for name, x in [("context_length", 4096), ("embedding_length", dim), ("block_count", nl),
                    ("feed_forward_length", 128), ("attention.head_count", 4), ("attention.head_count_kv", 2),
                    ("attention.key_length", hd), ("attention.value_length", hd),
                    ("attention.layer_norm_rms_epsilon", 1e-6), ("rope.dimension_count", rot),
                    ("rope.freq_base", 10000.0), ("ssm.conv_kernel", 4), ("ssm.state_size", 32),
                    ("ssm.group_count", 2), ("ssm.time_step_rank", 4), ("ssm.inner_size", 128),
                    ("full_attention_interval", 3)]:
        k(name, x)
    w.add_key_value(f"{arch}.rope.dimension_sections", [3, 3, 2, 0], gguf.GGUFValueType.ARRAY,
                    sub_type=gguf.GGUFValueType.INT32)
    if arch == "quokka":
        k("relay_after_layer", 3)
        w.add_key_value(f"{arch}.attention.recurrent_layers", [not a for a in att], gguf.GGUFValueType.ARRAY,
                        sub_type=gguf.GGUFValueType.BOOL)
    else:
        w.add_key_value(f"{arch}.attention.kv_lora_rank", ranks, gguf.GGUFValueType.ARRAY,
                        sub_type=gguf.GGUFValueType.INT32)
        for name, x in [("rope_group_count", 2), ("indexer.head_count", 2), ("indexer.key_length", 32),
                        ("indexer.rope_dimension_count", rot), ("indexer.head_weight", 0.5), ("indexer.top_k", 6)]:
            k(f"attention.{name}", x)
    for name, f in src.fields.items():
        if name.startswith("tokenizer."):
            x = f.contents()
            if f.types[0] == gguf.GGUFValueType.ARRAY:
                w.add_key_value(name, x, gguf.GGUFValueType.ARRAY, sub_type=f.types[-1])
            else:
                w.add_key_value(name, x, f.types[0])

    def t(name, *shape, sd=None, one=False):
        if one:
            a = 1.0 + 0.1 * rng.standard_normal(shape)
        else:
            a = rng.standard_normal(shape) * (sd if sd is not None else 1.0 / np.sqrt(shape[-1]))
        w.add_tensor(name, a.astype(np.float32))

    t("token_embd.weight", vocab, dim, sd=1.0)
    t("output.weight", vocab, dim, sd=0.6)
    t("output_norm.weight", dim, one=True)
    if arch == "quokka":
        t("relay.weight", dim, dim)
        t("relay.bias", dim, sd=0.3)
    for i in range(nl):
        p = f"blk.{i}"
        t(f"{p}.attn_norm.weight", dim, one=True)
        t(f"{p}.post_attention_norm.weight", dim, one=True)
        for n, a, b in (("gate", 128, dim), ("up", 128, dim), ("down", dim, 128)):
            t(f"{p}.ffn_{n}.weight", a, b)
        if att[i]:
            t(f"{p}.attn_q.weight", 2 * 4 * hd, dim)
            t(f"{p}.attn_k.weight", 2 * hd, dim)
            t(f"{p}.attn_output.weight", dim, 4 * hd)
            t(f"{p}.attn_q_norm.weight", hd, one=True)
            t(f"{p}.attn_k_norm.weight", hd, one=True)
            if arch == "quokka":
                t(f"{p}.attn_v.weight", 2 * hd, dim)
            else:
                t(f"{p}.attn_kv_a_mqa.weight", ranks[i] + 2 * rot, dim)
                t(f"{p}.attn_k_b.weight", 2, ranks[i], hd - rot, sd=1.0 / np.sqrt(ranks[i]))
                t(f"{p}.attn_v_b.weight", 2, hd, ranks[i])
                t(f"{p}.indexer.attn_k.weight", 32, dim)
                t(f"{p}.indexer.attn_q_b.weight", 64, dim)
        else:
            t(f"{p}.attn_qkv.weight", 256, dim)
            t(f"{p}.attn_gate.weight", 128, dim)
            t(f"{p}.ssm_beta_alpha.weight", 8, dim)
            t(f"{p}.ssm_conv1d.weight", 256, 4, sd=0.5)
            t(f"{p}.ssm_out.weight", dim, 128)
            t(f"{p}.ssm_dt.bias", 4, sd=0.5)
            w.add_tensor(f"{p}.ssm_a", -(0.05 + 4.0 * rng.random(4)).astype(np.float32))
            t(f"{p}.ssm_norm.weight", 32, one=True)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def qwen4(out, vocab_from, seed, apart):
    """Qwen4-Exp: 6 layers of 128 in 2 streams; attention of 4 heads and 2 key heads of 32 on layers 2 (blocks of
    4 positions, the best 4 of them) and 5 (every position), delta nets on the others, the n-gram layer before
    layer 1, 8 experts of 64 (2 picked) and a shared one. `apart`: the streams' weights in matrices of their own."""
    f = Tiny("qwen4exp", out, vocab_from, seed)
    dim, nl, hc, lr, rot, hd, hk = 128, 6, 2, 32, 16, 32, 32
    att = [i in (2, 5) for i in range(nl)]
    f.k(context_length=32768, embedding_length=dim, block_count=nl, feed_forward_length=128, attention__head_count=4,
        attention__head_count_kv=2, attention__key_length=hd, attention__value_length=hd,
        attention__layer_norm_rms_epsilon=1e-6, rope__dimension_count=rot, rope__freq_base=10000.0,
        ssm__conv_kernel=4, ssm__state_size=hk, ssm__group_count=2, ssm__time_step_rank=4, ssm__inner_size=128,
        full_attention_interval=3, hyper_connection__count=hc, hyper_connection__low_rank=lr,
        attention__indexer__head_count=2, attention__indexer__key_length=hd, attention__indexer__top_k=16,
        expert_count=8, expert_used_count=2, expert_feed_forward_length=64, expert_shared_feed_forward_length=64,
        expert_shared_count=1, ple__ngram_size=3, ple__heads_per_ngram=2, ple__eos_token_id=2, ple__conv_kernel=4)
    arr = lambda name, v, ty: f.w.add_key_value(f"qwen4exp.{name}", v, gguf.GGUFValueType.ARRAY, sub_type=ty)
    i32, u64 = gguf.GGUFValueType.INT32, gguf.GGUFValueType.UINT64
    arr("rope.dimension_sections", [3, 3, 2, 0], i32)
    arr("attention.compress_ratios", [4 if i == 2 else 0 for i in range(nl)], i32)
    arr("ple.layers", [1], i32)
    arr("ple.layer_multipliers", [0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9], u64)
    arr("ple.head_offsets", [0, 101, 204, 311], i32)
    arr("ple.head_vocab_sizes", [101, 103, 107, 109], i32)

    def streams(p, inject):
        f.t(f"{p}_norm.weight", hc * dim, one=True)
        f.t(f"{p}_up.weight", hc * dim, lr, size=3.0)
        if inject and not apart:
            f.t(f"{p}_down_inject.weight", lr + hc, hc * dim, size=3.0)
            return
        f.t(f"{p}_down.weight", lr, hc * dim, size=3.0)
        if inject:
            f.t(f"{p}_inject.weight", hc, hc * dim, size=3.0)

    f.t("token_embd.weight", f.vocab, dim)
    f.t("output.weight", f.vocab, dim, size=6.0)
    f.t("per_layer_token_embd.weight", 420, dim, size=11.0)
    streams("output_hc", False)
    for i in range(nl):
        p = f"blk.{i}"
        streams(f"{p}.hc_attn", True)
        streams(f"{p}.hc_ffn", True)
        if i == 1:
            f.t(f"{p}.ple_key.weight", hc * dim, 4 * dim)
            f.t(f"{p}.ple_value.weight", dim, 4 * dim)
            for n in ("key", "query", "conv"):
                f.t(f"{p}.ple_norm_{n}.weight", hc * dim, one=True)
            f.t(f"{p}.ple_conv1d.weight", hc * dim, 4)
        if att[i]:
            f.t(f"{p}.attn_q.weight", 2 * 4 * hd, dim)
            f.t(f"{p}.attn_k.weight", 2 * hd, dim)
            f.t(f"{p}.attn_v.weight", 2 * hd, dim)
            f.t(f"{p}.attn_output.weight", dim, 4 * hd)
            f.t(f"{p}.attn_q_norm.weight", hd, one=True)
            f.t(f"{p}.attn_k_norm.weight", hd, one=True)
            if i == 2:
                f.t(f"{p}.indexer.q_proj.weight", 2 * hd, dim)
                f.t(f"{p}.indexer.k_proj.weight", hd, dim)
                f.t(f"{p}.indexer.q_norm.weight", hd, one=True)
                f.t(f"{p}.indexer.k_norm.weight", hd, one=True)
        else:
            f.t(f"{p}.attn_qkv.weight", 2 * 2 * hk + 128, dim)
            f.t(f"{p}.attn_gate.weight", 128, dim)
            f.t(f"{p}.ssm_beta_alpha.weight", 8, dim)
            f.t(f"{p}.ssm_conv1d.weight", 2 * 2 * hk + 128, 4)
            f.t(f"{p}.ssm_out.weight", dim, 128)
            f.t(f"{p}.ssm_dt.bias", 4)
            f.w.add_tensor(f"{p}.ssm_a", -(0.05 + 4.0 * f.rng.random(4)).astype(np.float32))
            f.t(f"{p}.ssm_norm.weight", hk, one=True)
        f.t(f"{p}.ffn_gate_inp.weight", 8, dim)
        for n, a, b in (("gate", 64, dim), ("up", 64, dim), ("down", dim, 64)):
            f.t(f"{p}.ffn_{n}_exps.weight", 8, a, b)
            f.t(f"{p}.ffn_{n}_shexp.weight", a, b)
        f.t(f"{p}.ffn_gate_inp_shexp.weight", 1, dim)
    f.end()


def rnano(out, vocab_from, seed):
    """Raon-1 nano: 6 layers of 64 in 4 streams (delta attention of 2 heads of 32, latent attention of 4
    heads on layers 2 and 5, 8 of a head's 24 key features shared), MLPs of 128, per-layer inputs of 32."""
    rng = np.random.default_rng(seed)
    src = gguf.GGUFReader(vocab_from)
    vocab = len(src.fields["tokenizer.ggml.tokens"].data)
    arch, dim, nl, hc, hk, rk, lat, pl = "raon1nano", 64, 6, 4, 32, 32, 32, 32
    att = [i % 3 == 2 for i in range(nl)]
    w = gguf.GGUFWriter(out, arch)
    for name, x in [("context_length", 4096), ("embedding_length", dim), ("block_count", nl),
                    ("feed_forward_length", 128), ("attention.layer_norm_rms_epsilon", 1e-6),
                    ("attention.key_length", lat + 8), ("attention.value_length", lat), ("ssm.conv_kernel", 4),
                    ("ssm.time_step_rank", rk), ("kda.head_dim", hk), ("kda.gate_lower_bound", -5.0),
                    ("attention.q_lora_rank", 32), ("attention.kv_lora_rank", lat), ("rope.dimension_count", 8),
                    ("attention.key_length_mla", 24), ("attention.value_length_mla", 16),
                    ("attention.latent_norm_rms_epsilon", 1e-6), ("embedding_length_per_layer_input", pl),
                    ("hyper_connection.count", hc), ("hyper_connection.epsilon", 1e-5),
                    ("hyper_connection.magnitude", 1.0)]:
        w.add_key_value(f"{arch}.{name}", x, kind(x))
    for name, x in (("head_count", [4 if a else 2 for a in att]), ("head_count_kv", [int(a) for a in att])):
        w.add_key_value(f"{arch}.attention.{name}", x, gguf.GGUFValueType.ARRAY, sub_type=gguf.GGUFValueType.INT32)
    for name, f in src.fields.items():
        if name.startswith("tokenizer."):
            x = f.contents()
            if f.types[0] == gguf.GGUFValueType.ARRAY:
                w.add_key_value(name, x, gguf.GGUFValueType.ARRAY, sub_type=f.types[-1])
            else:
                w.add_key_value(name, x, f.types[0])

    def t(name, *shape, sd=None, one=False):
        if one:
            a = 1.0 + 0.1 * rng.standard_normal(shape)
        else:
            a = rng.standard_normal(shape) * (sd if sd is not None else 1.0 / np.sqrt(shape[-1]))
        w.add_tensor(name, a.astype(np.float32))

    def chart(name, gm):
        """The table of Raon-1's stream mix with step `gm`: E's weights, -1 / (gm B), (1 - gm) I + gm B."""
        q = np.zeros((hc, hc - 1))
        for j in range(1, hc):
            q[:j, j - 1], q[j, j - 1] = 1.0, -j
            q[:, j - 1] /= np.sqrt(j * (j + 1))
        a = np.zeros((hc * hc, 2 * hc + (hc - 1) ** 2))
        a[:, 2 * hc:] = gm * np.einsum("im,jk->jimk", q, q).reshape(hc * hc, -1)
        b = 0.5 * np.eye(hc) + 0.5 / hc
        tab = np.concatenate([a.ravel(), -1.0 / (gm * b.ravel()), ((1 - gm) * np.eye(hc) + gm * b).ravel()])
        w.add_tensor(name, tab.astype(np.float32))

    t("token_embd.weight", vocab, dim, sd=1.0)
    t("output_norm.weight", dim, one=True)
    t("per_layer_token_embd.weight", vocab, nl * pl, sd=0.3)
    t("per_layer_model_proj.weight", nl * pl, dim)
    t("per_layer_proj_norm.weight", pl, one=True)
    for i in range(nl):
        p = f"blk.{i}"
        t(f"{p}.attn_norm.weight", dim, one=True)
        t(f"{p}.ffn_norm.weight", dim, one=True)
        t(f"{p}.ffn_up.weight", 256, dim)
        t(f"{p}.ffn_down.weight", dim, 128)
        t(f"{p}.inp_gate.weight", pl, dim)
        t(f"{p}.proj.weight", dim, pl)
        t(f"{p}.post_norm.weight", dim, sd=0.3)
        for n in ("attn", "ffn"):
            t(f"{p}.hc_{n}_fn.weight", 2 * hc + (hc - 1) ** 2, hc * dim)
            t(f"{p}.hc_{n}_base.weight", 2 * hc + (hc - 1) ** 2, sd=1.0)
            chart(f"{p}.hc_{n}_chart.weight", 0.1 + 0.8 * rng.random())
        if att[i]:
            t(f"{p}.attn_q_a.weight", 32, dim)
            t(f"{p}.attn_q_a_norm.weight", 32, one=True)
            t(f"{p}.attn_q_b.weight", 4 * 24, 32)
            t(f"{p}.attn_kv_a_mqa.weight", lat + 8, dim)
            t(f"{p}.attn_kv_a_norm.weight", lat, one=True)
            t(f"{p}.attn_k_b.weight", 4, lat, 16)
            t(f"{p}.attn_v_b.weight", 4, 16, lat)
            t(f"{p}.attn_gate.weight", 64, dim)
            t(f"{p}.attn_output.weight", dim, 64)
        else:
            t(f"{p}.attn_qkv.weight", 4 * 2 * hk, dim)
            t(f"{p}.ssm_conv1d.weight", 3 * 2 * hk, 4, sd=0.5)
            t(f"{p}.ssm_f_a.weight", rk + 2 * 2, dim)
            t(f"{p}.ssm_f_b.weight", 2 * hk, rk)
            t(f"{p}.ssm_dt.bias", 2 * hk, sd=1.0)
            t(f"{p}.ssm_norm.weight", hk, one=True)
            t(f"{p}.attn_output.weight", dim, 2 * hk)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def metis(out, vocab_from, seed):
    """Metis: 3 layers of 64 (a Mamba 2 mixer, attention of 4 heads of 32 in 2 groups, a mixer) run twice over 4 streams, a memory
    of 32 numbers and routing features of 32; 8 experts of 32, all used, and a shared one in a latent width of 32."""
    f = Tiny("metis16", out, vocab_from, seed)
    dim, di, ds, rank, ng, nh, nkv, hd, ns, nm, nr, lat, ne, fe, np_, kinds = 64, 128, 32, 8, 2, 4, 2, 32, 4, 32, 32, 32, 8, 32, 2, "MAM"
    f.k(context_length=32768, embedding_length=dim, block_count=np_ * len(kinds), attention__layer_norm_rms_epsilon=1e-5,
        ssm__conv_kernel=4, ssm__inner_size=di, ssm__state_size=ds, ssm__time_step_rank=rank, ssm__group_count=ng,
        attention__head_count=nh, attention__key_length=hd, attention__value_length=hd, feed_forward_length=0,
        metis__pass_count=np_, metis__memory_length=nm, metis__route_length=nr, metis__continuation_logit_limit=4.0,
        hyper_connection__count=ns, moe_latent_size=lat, expert_count=ne, expert_used_count=ne, expert_feed_forward_length=fe,
        expert_shared_count=1, expert_shared_feed_forward_length=64)
    f.w.add_key_value("metis16.attention.head_count_kv", [nkv * (c == "A") for c in kinds] * np_, gguf.GGUFValueType.ARRAY,
                      sub_type=gguf.GGUFValueType.UINT32)
    f.t("token_embd.weight", f.vocab, dim, size=8.0)
    f.t("output.weight", f.vocab, dim)
    f.t("output_norm.weight", dim, one=True)
    f.t("stream_embd.weight", dim, ns)
    for n, r, c in (("state_write", nm, dim), ("meta_write", nm, nr + 3), ("query", nm, dim), ("key", nm, nm), ("value", nm, nm),
                    ("out", dim, nm), ("route_state", nr, dim), ("route_retr", nr, dim), ("route_diff", nr, dim), ("route_hist", nr, nr)):
        f.t(f"depth_mem_{n}.weight", r, c)
    for n, r in ("query", nm), ("key", nm), ("value", nm), ("out", dim), ("route", nr), ("stream_gate", ns):
        f.t(f"depth_mem_{n}.bias", r)
    f.t("depth_mem_entry_bias.weight", np_ * (kinds.count("A") + 1), nm)
    f.t("depth_mem_stream_gate.weight", ns, dim)
    for n, c in ("state", dim), ("retr", dim), ("diff", dim), ("route", nr):
        f.t(f"cont_hidden_{n}.weight", nr, c)
    f.t("cont_hidden.bias", nr)
    f.t("cont_output.weight", 1, nr)
    f.t("cont_output.bias", 1)
    for i, c in enumerate(kinds):
        p = f"blk.{i}"
        for n in "attn", "ffn":
            f.t(f"{p}.{n}_norm.weight", dim, one=True)
            f.t(f"{p}.hc_{n}_mix.weight", np_, ns, ns)
            f.t(f"{p}.hc_{n}_read.weight", np_, ns)
            f.t(f"{p}.hc_{n}_write.weight", np_, ns, size=2.0)
        if c == "A":
            w = (nh + 2 * nkv) * hd
            f.t(f"{p}.attn_qkv.weight", w, dim)
            f.t(f"{p}.attn_output.weight", dim, nh * hd)
            f.t(f"{p}.attn_pass_lora_down.weight", 8, dim)
            f.t(f"{p}.attn_pass_lora_up.weight", w, 8)
            f.t(f"{p}.attn_pass_gate.weight", np_, one=True)
        else:
            ch = di + 2 * ng * ds
            f.t(f"{p}.ssm_in.weight", 2 * di + 2 * ng * ds + rank, dim)
            f.t(f"{p}.ssm_out.weight", dim, di)
            f.t(f"{p}.ssm_conv1d.weight", ch, 1, 4)
            f.t(f"{p}.ssm_conv1d.bias", ch)
            f.w.add_tensor(f"{p}.ssm_a", -np.exp(f.rng.standard_normal((rank,))).astype(np.float32))
            f.t(f"{p}.ssm_d", rank, one=True)
            f.t(f"{p}.ssm_norm.weight", ng, di // ng, one=True)
            f.t(f"{p}.ssm_dt.bias", rank)
        f.t(f"{p}.ffn_latent_down.weight", lat, dim)
        f.t(f"{p}.ffn_latent_up.weight", dim, lat)
        f.t(f"{p}.ffn_gate_inp.weight", ne, lat + nr)
        f.t(f"{p}.ffn_gate_inp.bias", ne)
        f.t(f"{p}.exp_probs_b.bias", ne)
        f.t(f"{p}.ffn_exp_embd.weight", ne, nr, size=4.0)
        for n in "gate", "up":
            f.t(f"{p}.ffn_{n}_exps.weight", ne, fe, lat)
            f.t(f"{p}.ffn_{n}_shexp.weight", 64, lat)
        f.t(f"{p}.ffn_down_exps.weight", ne, lat, fe)
        f.t(f"{p}.ffn_down_shexp.weight", lat, 64)
    f.end()


def olala(out, vocab_from, seed):
    """Olala: 6 layers of 64, Mamba-3 (4 heads of 16, 32 states, 4 inputs and outputs each, 2 for an even seed) and, third and
    fifth, attention (8 query heads on 2 of tensor rank 3, a window of 24); 8 experts of 32 (3 used) in a
    latent width of 32."""
    rng = np.random.default_rng(seed)
    src = gguf.GGUFReader(vocab_from)
    vocab = len(src.fields["tokenizer.ggml.tokens"].data)
    arch, dim, types, h, p_, n_, r, nh, nkv, hd, rk = "olala", 64, "MMVMVM", 4, 16, 32, 2 + 2 * (seed % 2), 8, 2, 32, 3
    ne, fe, lat, ang = 8, 32, 32, n_ // 4
    w = gguf.GGUFWriter(out, arch)
    for name, x in [("context_length", 4096), ("embedding_length", dim), ("block_count", len(types)),
                    ("feed_forward_length", 0), ("attention.head_count", nh), ("attention.head_count_kv", nkv),
                    ("attention.key_length", hd), ("attention.value_length", hd),
                    ("attention.layer_norm_rms_epsilon", 1e-6), ("attention.sliding_window", 24),
                    ("attn_logit_softcapping", 150.0), ("expert_count", ne), ("expert_used_count", 3),
                    ("expert_feed_forward_length", fe), ("expert_shared_feed_forward_length", 96),
                    ("expert_shared_count", 1), ("expert_weights_scale", 2.45), ("expert_gating_func", 2),
                    ("moe_latent_size", lat), ("ssm.inner_size", h * p_), ("ssm.state_size", n_),
                    ("ssm.group_count", 1), ("ssm.time_step_rank", p_), ("mamba_mimo_dim", r), ("mamba_headdim", p_),
                    ("num_signal_heads", nh - nkv), ("num_noise_heads", nkv), ("tpa_rank", rk),
                    ("num_rope_angles", ang), ("layer_types", types), ("zero_centered_gamma", True),
                    ("gate_bias", 1.15), ("gate_attn", True), ("gate_gdn", True), ("geodesic_update", True),
                    ("final_norm", False)]:
        w.add_key_value(f"{arch}.{name}", x, kind(x))
    for name, f in src.fields.items():
        if name.startswith("tokenizer."):
            x = f.contents()
            if f.types[0] == gguf.GGUFValueType.ARRAY:
                w.add_key_value(name, x, gguf.GGUFValueType.ARRAY, sub_type=f.types[-1])
            else:
                w.add_key_value(name, x, f.types[0])

    def t(name, *shape, sd=None, one=False):
        a = 1.0 + 0.3 * rng.standard_normal(shape) if one else rng.standard_normal(shape) * (
            sd if sd is not None else 1.0 / np.sqrt(shape[-1]))
        w.add_tensor(name, a.astype(np.float32))

    # The state has length 1, so a matrix of unit rows of `sd` gives numbers of about `sd / 8`.
    t("token_embd.weight", vocab, dim, sd=1.0)
    t("output.weight", vocab, dim, sd=4.0)
    for i, kd in enumerate(types):
        p = f"blk.{i}"
        for s in ("mixer", "mlp"):
            t(f"{p}.geo_{s}_scale", 1, sd=1.0)
            t(f"{p}.geo_{s}_bias", 1, sd=1.5)
        if kd == "M":
            t(f"{p}.ssm_in.weight", h * (2 * p_ + 3), dim, sd=2.0)
            t(f"{p}.ssm_in_dyn.weight", 2 * r * n_ + ang, dim, sd=1.0)
            for c in "bc":
                t(f"{p}.ssm_{c}_bias", h, r, n_, one=True)
                t(f"{p}.ssm_{c}_norm.weight", n_, one=True)
            for c in "xzo":
                t(f"{p}.ssm_mimo_{c}", h, r, p_, one=True)
            t(f"{p}.ssm_d", h, sd=1.0)
            t(f"{p}.ssm_dt_bias", h, sd=1.0)
            t(f"{p}.attn_output.weight", dim, h * p_)
        else:
            t(f"{p}.attn_q.weight", nh * hd, dim, sd=1.0)
            t(f"{p}.attn_gate.weight", (nh - nkv) * hd, dim, sd=2.0)
            for n in ("lambda", "shift_k", "shift_v"):
                t(f"{p}.attn_{n}.weight", nkv, dim, sd=2.0)
            for c in "kv":
                t(f"{p}.attn_wa_{c}.weight", nkv * rk, dim, sd=2.0)
                t(f"{p}.attn_wb_{c}.weight", rk * hd, dim, sd=2.0)
            for c in "qk":
                t(f"{p}.attn_{c}_norm.weight", hd, one=True)
            t(f"{p}.attn_softmax_scaler", nh, one=True)
            t(f"{p}.attn_output.weight", dim, (nh - nkv) * hd)
        t(f"{p}.exp_probs_b", ne, sd=0.1)
        t(f"{p}.ffn_gate_inp.weight", ne, dim, sd=4.0)
        t(f"{p}.ffn_latent_down.weight", lat, dim, sd=4.0)
        t(f"{p}.ffn_latent_up.weight", dim, lat)
        t(f"{p}.ffn_up_exps.weight", ne, fe, lat, sd=0.5)
        t(f"{p}.ffn_down_exps.weight", ne, lat, fe)
        t(f"{p}.ffn_up_shexp.weight", 96, dim, sd=4.0)
        t(f"{p}.ffn_down_shexp.weight", dim, 96)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def maxwell(out, vocab_from, seed):
    """Maxwell V1's tensors, tiny: blocks of 4 positions, one first, two last and two picked. An odd seed is
    sparse from the first token on, an even one from the 25th and with an MTP layer at the end."""
    rng, src = np.random.default_rng(seed), gguf.GGUFReader(vocab_from)
    vocab = len(src.fields["tokenizer.ggml.tokens"].data)
    arch, dim, nh, nkv, hd, hc, n = "maxwell-moe", 64, 8, 4, 32, 4, 4
    ne, fe, mtp = 12, 32, 1 - seed % 2
    w = gguf.GGUFWriter(out, arch)
    for name, x in [("context_length", 4096), ("embedding_length", dim), ("block_count", n + mtp),
                    ("feed_forward_length", 96), ("attention.head_count", nh), ("attention.head_count_kv", nkv),
                    ("rope.freq_base", 20000000.0), ("attention.layer_norm_rms_epsilon", 1e-6),
                    ("expert_count", ne), ("expert_used_count", 3), ("expert_gating_func", 2),
                    ("attention.key_length", hd), ("attention.value_length", hd), ("rope.dimension_count", hd),
                    ("leading_dense_block_count", 1), ("expert_feed_forward_length", fe),
                    ("expert_shared_feed_forward_length", 2 * fe), ("expert_shared_count", 1),
                    ("expert_weights_norm", True), ("expert_weights_scale", 1.0), ("hyper_connection.count", hc),
                    ("hyper_connection.sinkhorn_iterations", 20), ("hyper_connection.epsilon", 1e-6),
                    ("attention.indexer.head_count", nkv), ("attention.indexer.key_length", hd),
                    ("attention.indexer.top_k", 2), ("attention.indexer.block_size", 4),
                    ("attention.indexer.local_blocks", 2), ("attention.indexer.prefix_blocks", 1),
                    ("attention.indexer.dense_prefix_tokens", 24 * mtp), ("nextn_predict_layers", mtp)]:
        w.add_key_value(f"{arch}.{name}", x, kind(x))
    if mtp:
        w.add_array(f"{arch}.attention.indexer.types", [True] * n)
    else:
        w.add_array(f"{arch}.attention.indexer.types", [1] * n)
    for name, f in src.fields.items():
        if name.startswith("tokenizer."):
            x = f.contents()
            if f.types[0] == gguf.GGUFValueType.ARRAY:
                w.add_key_value(name, x, gguf.GGUFValueType.ARRAY, sub_type=f.types[-1])
            else:
                w.add_key_value(name, x, f.types[0])

    def t(name, *shape, sd=None, one=False):
        a = 1.0 + 0.3 * rng.standard_normal(shape) if one else rng.standard_normal(shape) * (
            sd if sd is not None else 1.0 / np.sqrt(shape[-1]))
        w.add_tensor(name, a.astype(np.float32))

    def streams(p, k):
        t(f"{p}_fn.weight", k, hc * dim)
        t(f"{p}_base.weight", k, sd=1.0)
        t(f"{p}_scale.weight", 1 if k == hc else 3, one=True)

    t("token_embd.weight", vocab, dim, sd=1.0)
    t("output.weight", vocab, dim, sd=0.5)
    t("output_norm.weight", dim, one=True)
    streams("output_hc", hc)
    for i in range(n + mtp):
        p = f"blk.{i}"
        for s in ("attn", "ffn"):
            t(f"{p}.{s}_norm.weight", dim, one=True)
            streams(f"{p}.hc_{s}", hc * (2 + hc))
        t(f"{p}.attn_q.weight", nh * hd, dim)
        t(f"{p}.attn_k.weight", nkv * hd, dim)
        t(f"{p}.attn_v.weight", nkv * hd, dim)
        t(f"{p}.attn_output.weight", dim, nh * hd)
        t(f"{p}.attn_q_norm.weight", hd, one=True)
        t(f"{p}.attn_k_norm.weight", hd, one=True)
        if i < n:
            t(f"{p}.indexer.q_proj.weight", nkv * hd, dim)
            t(f"{p}.indexer.k_proj.weight", hd, dim)
            t(f"{p}.indexer.q_norm.weight", hd, one=True)
            t(f"{p}.indexer.k_norm.weight", hd, one=True)
        else:
            t(f"{p}.nextn.eh_proj.weight", dim, 2 * dim)
            for s in ("nextn.enorm", "nextn.hnorm", "layer_output_norm"):
                t(f"{p}.{s}.weight", dim, one=True)
            streams(f"{p}.nextn.hc_head", hc)
        if i < 1:
            t(f"{p}.ffn_gate.weight", 96, dim)
            t(f"{p}.ffn_up.weight", 96, dim)
            t(f"{p}.ffn_down.weight", dim, 96)
            continue
        t(f"{p}.ffn_gate_inp.weight", ne, dim, sd=0.3)
        t(f"{p}.exp_probs_b.bias", ne, sd=0.1)
        for s, x, m in (("exps", fe, (ne,)), ("shexp", 2 * fe, ())):
            t(f"{p}.ffn_gate_{s}.weight", *m, x, dim)
            t(f"{p}.ffn_up_{s}.weight", *m, x, dim)
            t(f"{p}.ffn_down_{s}.weight", *m, dim, x)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def ernie5(out, vocab_from, seed):
    """ERNIE 5.5: 5 layers of 64 on 4 streams, 8 heads; layers 1 and 4 latent attention (nope 16, rope 8, value
    24, latent 24) with an indexer that picks 5 (3 for an even seed), the others compressed attention (heads of
    32, a window of 6, blocks of 8, 5 for an even seed); a dense layer, then 12 experts of 32 (3 used) in a
    latent width of 64 behind two routers."""
    rng = np.random.default_rng(seed)
    src = gguf.GGUFReader(vocab_from)
    vocab = len(src.fields["tokenizer.ggml.tokens"].data)
    arch, dim, nh, hc, n = "ernie5_5", 64, 8, 4, 5
    r = 8 if seed % 2 else 5
    ratios = [r, 0, r, r, 0]
    hd, qr, rank, nope, rope, vd, groups, orank = 32, 64, 24, 16, 8, 24, 4, 16
    nih, ihd, ne, fe, lat = 4, 32, 12, 32, 64
    w = gguf.GGUFWriter(out, arch)
    for name, x in [("context_length", 4096), ("embedding_length", dim), ("block_count", n),
                    ("feed_forward_length", 96), ("attention.head_count", nh), ("attention.head_count_kv", 1),
                    ("rope.scaling.type", "yarn"), ("rope.scaling.factor", 16.0),
                    ("rope.scaling.original_context_length", 256), ("rope.scaling.yarn_beta_fast", 32.0),
                    ("rope.scaling.yarn_beta_slow", 1.0), ("rope.freq_base", 8000000.0),
                    ("attention.layer_norm_rms_epsilon", 1e-6), ("expert_count", ne), ("expert_used_count", 3),
                    ("expert_group_count", 1), ("expert_group_used_count", 1), ("expert_gating_func", 2),
                    ("attention.key_length", rank + rope), ("attention.value_length", hd),
                    ("attention.key_length_swa", hd), ("attention.value_length_swa", hd),
                    ("rope.dimension_count", rope), ("attention.kv_lora_rank", rank),
                    ("attention.key_length_mla", nope + rope), ("attention.value_length_mla", vd),
                    ("attention.q_lora_rank", qr), ("attention.sliding_window", 6),
                    ("attention.output_group_count", groups), ("attention.output_lora_rank", orank),
                    ("attention.compress_rope_freq_base", 160000.0), ("attention.indexer.head_count", nih),
                    ("attention.indexer.key_length", ihd), ("attention.indexer.top_k", 5 if seed % 2 else 3),
                    ("hyper_connection.count", hc), ("hyper_connection.sinkhorn_iterations", 20),
                    ("hyper_connection.epsilon", 1e-6), ("leading_dense_block_count", 1),
                    ("expert_feed_forward_length", fe), ("expert_shared_count", 1), ("expert_weights_norm", True),
                    ("expert_latent_length", lat), ("activation.situ_beta", 4.0),
                    ("activation.situ_linear_beta", 25.0)]:
        w.add_key_value(f"{arch}.{name}", x, kind(x))
    w.add_array(f"{arch}.attention.compress_ratios", ratios)
    # Ranges that random logits (about 4 wide) cross.
    w.add_array(f"{arch}.logit_multimax", [-2.0, 3.0, -5.0, 6.0, 0.25, -0.125, -0.03125, 0.0625])
    for name, f in src.fields.items():
        if name.startswith("tokenizer."):
            x = f.contents()
            if f.types[0] == gguf.GGUFValueType.ARRAY:
                w.add_key_value(name, x, gguf.GGUFValueType.ARRAY, sub_type=f.types[-1])
            else:
                w.add_key_value(name, x, f.types[0])

    def t(name, *shape, sd=None, one=False):
        a = 1.0 + 0.3 * rng.standard_normal(shape) if one else rng.standard_normal(shape) * (
            sd if sd is not None else 1.0 / np.sqrt(shape[-1]))
        w.add_tensor(name, a.astype(np.float32))

    t("token_embd.weight", vocab, dim, sd=1.0)
    t("output.weight", vocab, dim, sd=0.5)
    t("output_norm.weight", dim, one=True)
    t("output_hc_fn.weight", hc, hc * dim)
    t("output_hc_base.weight", hc, sd=1.0)
    t("output_hc_scale.weight", 1, one=True)
    for i in range(n):
        p = f"blk.{i}"
        for s in ("attn", "ffn"):
            t(f"{p}.{s}_norm.weight", dim, one=True)
            t(f"{p}.hc_{s}_fn.weight", hc * (2 + hc), hc * dim)
            t(f"{p}.hc_{s}_base.weight", hc * (2 + hc), sd=1.0)
            t(f"{p}.hc_{s}_scale.weight", 3, one=True)
        t(f"{p}.attn_q_a.weight", qr, dim)
        t(f"{p}.attn_q_a_norm.weight", qr, one=True)
        t(f"{p}.attn_sinks.weight", nh, sd=1.0)
        w.add_tensor(f"{p}.attn_vha.weight", (np.eye(nh) + 0.2 * rng.standard_normal((nh, nh))).astype(np.float32))
        if ratios[i]:
            t(f"{p}.attn_q_b.weight", nh * hd, qr)
            t(f"{p}.attn_kv.weight", hd, dim)
            t(f"{p}.attn_kv_a_norm.weight", hd, sd=2.0)
            t(f"{p}.attn_gate.weight", groups * orank, qr, sd=0.3)
            t(f"{p}.attn_output_a.weight", groups * orank, nh * hd // groups)
            t(f"{p}.attn_output_b.weight", dim, groups * orank)
            t(f"{p}.attn_compressor_kv.weight", hd, dim)
            t(f"{p}.attn_compressor_gate.weight", hd, dim)
            t(f"{p}.attn_compressor_ape.weight", r, hd, sd=1.0)
            t(f"{p}.attn_compressor_norm.weight", hd, sd=2.0)
        else:
            t(f"{p}.attn_q_b.weight", nh * (nope + rope), qr)
            t(f"{p}.attn_kv_a_mqa.weight", rank + rope, dim)
            t(f"{p}.attn_kv_a_norm.weight", rank, one=True)
            t(f"{p}.attn_k_b.weight", nh, rank, nope)
            t(f"{p}.attn_v_b.weight", nh, vd, rank)
            t(f"{p}.attn_gate.weight", nh * vd, qr, sd=0.3)
            t(f"{p}.attn_output.weight", dim, nh * vd)
            t(f"{p}.indexer.attn_q_b.weight", nih * ihd, qr)
            t(f"{p}.indexer.attn_k.weight", ihd, dim)
            t(f"{p}.indexer.k_norm.weight", ihd, one=True)
            t(f"{p}.indexer.k_norm.bias", ihd, sd=0.2)
            t(f"{p}.indexer.proj.weight", nih, dim)
        if i == 0:
            t(f"{p}.ffn_gate.weight", 96, dim)
            t(f"{p}.ffn_up.weight", 96, dim)
            t(f"{p}.ffn_down.weight", dim, 96)
            continue
        t(f"{p}.ffn_gate_inp.weight", 2 * ne, dim)
        t(f"{p}.exp_probs_b.bias", ne, sd=0.1)
        t(f"{p}.exp_scale.weight", ne, one=True)
        t(f"{p}.ffn_routed_down.weight", lat, dim)
        t(f"{p}.ffn_routed_up.weight", dim, lat)
        t(f"{p}.ffn_routed_norm.weight", lat, one=True)
        for s, shape in (("gate", (fe, lat)), ("up", (fe, lat)), ("down", (lat, fe))):
            t(f"{p}.ffn_{s}_exps.weight", ne, *shape)
        for s, shape in (("gate", (fe, dim)), ("up", (fe, dim)), ("down", (dim, fe))):
            t(f"{p}.ffn_{s}_shexp.weight", *shape)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def kind(v):
    if isinstance(v, bool):
        return gguf.GGUFValueType.BOOL
    if isinstance(v, int):
        return gguf.GGUFValueType.UINT32
    if isinstance(v, float):
        return gguf.GGUFValueType.FLOAT32
    return gguf.GGUFValueType.STRING


if __name__ == "__main__":
    main()
