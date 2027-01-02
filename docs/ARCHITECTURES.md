# Architectures

What `ail-llm` runs from GGUF files, against the 187 architectures llama.cpp names
(`src/llama-arch.cpp`, master of 2026-12-11). Every supported one is driven by the
file's metadata, with no per-model code, and checked with `tools/check.py`: token for
token against `tools/ref/gguf_ref.py`, and the ids against `llama-tokenize`.

`--gpu-layers exact` runs every architecture below in its generic form
(`src/llm/gprod.ail`, [USAGE.md](USAGE.md); RWKV's layers through `src/llm/grwkv.ail`): each
matrix product of a token on the GPU through AIL's integer kernels, or for F32, F16 and BF16
matrices a float kernel in software binary64, the rest of the layer on the CPU, the same bits as
the CPU; Q4_1, Q5_1 and MXFP4 matrices stay on the CPU, and a mixture's experts too unless
`--gpu-moe exact` puts them on the GPU (below, "Mixtures of experts on the GPU"), with the same
bits as the CPU. `--gpu-head exact` takes the same product for any head of a kernel format.
`--gpu-token stdf` and `stdh` run the dense families and many mixtures of experts of a GGUF
file as a whole token on the GPU (see [On the GPU](#on-the-gpu)). The recurrent and hybrid families' state updates (RWKV's too) also run on the GPU with
`--gpu-layers exact` (below, "On the GPU: the recurrent layers"). Beyond those, the whole-token GPU
and Neural Engine options refuse other architectures with a note. The encoders (`embed`) and
T5 put their Q8_0 and Q4_0 products on the GPU with `--gpu-layers exact`, the CPU's bits
(below, [USAGE.md](USAGE.md#embeddings)). Weights: Q2_K to Q6_K, Q4_0, Q5_0,
Q8_0 on the integer kernels, TQ2_0 in place (`rows_tq2_0`, TQ1_0 rewritten as TQ2_0 at load), with Q5_0 and IQ4_NL matrices widened to Q8_0 at load, value for value; Q5_0 and MXFP4 experts on AIL's `sums_q5_0` and `sums_mxfp4` (one token at
a time; kksimp/ail#2270); F32, F16, BF16, Q4_1 and Q5_1 experts by dequantized rows (2-D Q4_1
and Q5_1 matrices keep a Q4_0 or Q5_0 copy of their blocks and each block's `d` and `m`: a weight
`d * q + m` is the Q4_0 weight `d * (q - 8)` plus `8 * d + m`, so a row is its Q4_0 or Q5_0
product plus the table dotted with the inputs' block sums, `src/llm/q41.ail`, about 10 times
faster; `AIL_LLM_Q41=rows` takes dequantized rows instead; IQ4_NL
experts widen to Q8_0 within `AIL_LLM_WIDEN_MAX`). The I-quants IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S,
IQ3_XXS and IQ3_S, matrices and experts, run on AIL's `rows_iq1_*`, `rows_iq2_*` and `rows_iq3_*`
kernels, read in place (`src/llm/iqk.ail`; the dequantized rows of `src/llm/iq.ail` are the
reference, its codebooks in `src/llm/iq_grids.ail` generated from ggml's `ggml-common.h` by
`tools/gen_iq_grids.py`). With `--act 8` on fewer than 8 threads IQ3_S matrices, where unpacked prompts are about twice as fast
(`AIL_LLM_WIDEN=0` keeps them in place, the low-memory form; from 8 threads they stay in place, where decode is bound
by memory; `AIL_LLM_WIDEN=iq3s` widens at any count), and with
`AIL_LLM_WIDEN=1` (for the GPU options) all IQ3 and IQ1 ones load as Q6_K instead, value for value, where every super-block's
Q6_K scale is an exact half (experts within `AIL_LLM_WIDEN_MAX`), at 4 to 6 times the memory. An IQ3_S matrix (or experts) that widens
for the CPU becomes Q4_K super-blocks (144 bytes for 256 weights, not Q6_K's 210): its weights are a scale times the odd
numbers -15 to 15, so nibbles with a minimum of 7.5 times the scale, which AIL's `rows_q4_k_odd` takes exactly
(`QLin.q4o`; the same bits as Q6_K's products; `AIL_LLM_IQ3S=q6_k` keeps Q6_K, and so does a run with a `--gpu-` option). IQ4_XS
matrices run in place on AIL's `rows_iq4_xs` (`qmoe_rows`). With `AIL_LLM_IQ2=copy` they and their
experts keep a Q8_0 copy instead (`src/llm/iqq8.ail`): each weight's `q`, the IQ4_NL value of
its nibble, as Q8_0 blocks (about 1.06 bytes a weight beside the file) and `d * (ls - 32)` the
scale of each 32, folded in AIL, experts only
while the file and copies stay within `AIL_LLM_WIDEN_MAX` MiB (4096 by default for these copies, half
of the machine's memory up to 8 GiB for widened experts). Ternary TQ2_0 and TQ1_0 experts with `AIL_LLM_TQ2=widen` within the
same limit become Q2_K (scales 1, `d` and `dmin` the block's scale: exact) and run on its kernels (in place on `rows_tq2_0` otherwise). Mixtures of experts (`src/llm/moe.ail`) follow
llama.cpp's `build_moe_ffn`: softmax, sigmoid or gpt-oss gating, selection bias, group-limited
routing, shared experts, ReLU experts (SmallThinker), weights before the experts (Llama 4) and
GroveMoE's chunk experts (on the experts' input, as llama.cpp since December 2026). On the CPU a pass's tokens are grouped by expert, each picked expert
running once for its tokens, and a prompt of a mixture goes in passes of up to 256 tokens (below,
[USAGE.md](USAGE.md#mixtures-of-experts-on-the-cpu)); DeepSeek 2's latent attention (`src/llm/mla.ail`) runs files with
`attn_kv_b` and the absorbed form with `attn_k_b` and `attn_v_b`. LFM2's short convolutions (`src/llm/lfm.ail`) and Qwen3-Next's gated
delta net and gated attention (`src/llm/gdn.ail`) keep their state beside the KV cache and
rewind with it, so prompt reuse, drafts and prefix files work on them.
The vision-language decoders (`qwen2vl`, `qwen3vl`, `hunyuan_vl`) run as text decoders from
their GGUF without the mmproj file: llama.cpp gives a text token the M-RoPE positions
[p, p, p, 0], so the frequency pairs of the fourth section stay put and the others turn as plain
rotation does (`mrope_rotates` in `src/llm/gguf_model.ail`). Qwen 3.5 (`qwen35`) is Qwen3-Next's
hybrid with a dense MLP (`src/llm/gdn.ail`; its MLX directories too, `src/llm/mlxg.ail`,
[USAGE.md](USAGE.md)): fused `attn_qkv_gate`, `ssm_beta_alpha` (or `ssm_beta` and
`ssm_alpha` apart, as unsloth's files keep them: `Gdn.alpha`), and value
head h reading key head h mod the key heads, as ggml's `gated_delta_net` broadcasts. Qwen 3.5
MoE (`qwen35moe`) is the same hybrid with Qwen3-Next's experts (softmax routing, always
normalized) and its shared expert behind a sigmoid gate; Qwen3-VL MoE (`qwen3vlmoe`) is Qwen3-VL's
text model with Qwen3's experts, normalized whatever the file says. Clover MoE (`clover_moe`) is
Qwen 3.5 MoE's hybrid with plain rotation (no M-RoPE sections); llama.cpp runs it left to right
like any decoder, and so does ail-llm, though the model was trained for block diffusion. Gemma 3n
(`src/llm/gemma3n.ail`) runs its AltUp streams, LAuReL, per-layer inputs, activation sparsity
and shared keys and values one token at a time; Gemma 4 (`src/llm/gemma4.ail`) runs
in passes (`g4_steps`, each token's bits those of a step) with
their heads of two widths, per-layer inputs and shared keys and values, with its tokenizer
(`tokenizer.ggml.model` `gemma4`: BPE over raw UTF-8 with U+2581 for spaces). Its mixture of experts
(26B A4B; `G4Mix`) adds the experts' normed output to the dense MLP's; the router reads the attention's
output normed on its own, and `ffn_down_exps.scale` weighs each expert (CPU only). The global layers of
the 26B and 31B have fewer key and value heads and no `attn_v` (the keys' product is the values'). Granite SWA
(`granite_swa`) is Granite with the per-layer window pattern and attention sinks. Kimi Linear
(`kimi-linear`) runs its delta-attention layers (KDA) as the gated delta net with a decay per key
feature (ggml's `kda` form of `gated_delta_net`; `src/llm/gdn.ail`, `Kda`), q, k and v each
convolved, `softplus(f_b(f_a(x)) + dt) * A` gates, `sigmoid(ssm_beta)` rates and a sigmoid output
gate; its attention layers are DeepSeek 2's absorbed latent attention without rotation, and its
experts weigh by the sigmoid with selection bias, normalized. RWKV6Qwen2 (`rwkv6qwen2`, QRWKV 6,
`src/llm/rwkv.ail`) is RWKV 6's time mix in a Qwen 2 model: ggml's `gated_linear_attn` in place
of the wkv (keys times `1 - w`, scale `head_size^-0.5`, no group norm), a sigmoid gate, grouped
key and value heads, RMSNorm and the SwiGLU MLP.
An LFM2 file with
`attention.sliding_window` windows every attention layer. LFM3 (`lfm3`) is LFM2 with sandwich norms on every layer (`post_attention_norm` after the
short convolutions too), a window on the layers its `sliding_window_pattern` array marks and a
sigmoid output gate of one value a head (`attn_gate` with a row a head, `src/llm/att_gate.ail`);
Spark-X 2.5 (`spark2_5`) is a decoder with the same per-head gate, a window array and the exact GELU (erf), as in llama.cpp since Dec 2026 (`ACT_GELU_ERF`).
Maincoder (`maincoder`) norms q and k after the NORM-order rotation, so the norm weights are
reordered with the features. PaddleOCR-VL (`paddleocr`) runs as a text decoder with the M-RoPE text
positions, as Qwen2-VL. K2-Horizon (`k2-horizon`) is a dense decoder whose RMSNorms work on equal
groups of the features (`attention.group_norm_groups`); in its files with output gates
(`log2(1 + 2^x)` of `attn_gate`), routed values (a mixture of `attn_v_exps`, SiLU outputs summed by
the router `attn_v_gate`) or experts, `src/llm/k2h.ail` runs the layers. PLaMo 3 (`plamo3`) has window layers (7 of every 8) that
rotate with their own base and no YaRN, and its post norms are named without `.weight`; its
tokenizer (`tokenizer.ggml.model` `plamo3`, also `plamo2`; `src/llm/tok_plamo.ail`) is a
Viterbi over the vocabulary's scores with byte tokens as the fallback, after llama.cpp's cuts
around `<|plamo:...|>` markers and runs of repeated characters and spaces.
Domyn-Edge (`domynedge`) runs through Gemma 4's path for heads of two widths
(`attention.key_length_swa`, here 64 on the window layers and 256 on the others) with its own
SwiGLU, `1 / sqrt` of each layer's width, values without a norm and the rotation only on the
layers `attention.rope_pattern` marks (read for every architecture whose file has it). Limite
(`limite`, `src/llm/limite.ail`) has RMSNorms without weights, values plus a gated row of
`value_embd`, exclusive self attention (each head less its projection on the token's own value,
times `attn_xsa_alpha`), a sigmoid gate a head, learned residual scales, dense cross-layer
connections (MUDD: `mudd.tap_indices`, the mixes weighed by a GELU MLP of the layer's input) and
the sigmoid cap of the logits (`final_logit_sigmoid_capping`).
HRM-Text (`hrm_text`, `src/llm/hrm.ail`) runs its low stack `hrm.l_cycles` times and its high
stack once in each of `hrm.h_cycles` cycles, on the embedding plus the low state (from
`hrm.z_l_init`), each pass with keys and values of its own (`block_count` cache slots), the
plain layers' sigmoid gate on every attention feature, norms without weights and no final norm.
DeepSeek-OCR's text decoder (`deepseek2-ocr`) is DeepSeek 2 without latent attention: plain
heads rotated whole in NeoX order (its file says `rope.dimension_count` 0) and the DeepSeek MoE.
ZAYA1 (`zaya1`, `src/llm/zaya.ail`) runs convolved attention: the raw queries and keys through a
depthwise convolution of two taps over time and a grouped one of two taps a head, plus the mean
of the raw heads, L2-normed to `sqrt(head_dim)`, the keys times `cca_temp`; of its two value heads
the second is the previous token's. Learned residual scales wrap the attention and the MLP, and
one expert a token is picked by an MLP router whose input carries from layer to layer, with a
class that skips the expert. Each layer's raw queries, keys and delayed values stay in the
cache's history (1,408 numbers a position a layer for the 8B), so it rewinds like LFM2's.
Mellum 2 (`mellum`) is the plain decoder with query and key norms and a softmax mixture of
experts whose weights are normalized unless the file says not to. Its sliding-window layers
(`attention.sliding_window_pattern`, every fourth layer full where the file has no pattern) rotate
with plain RoPE at `rope.freq_base_swa`, without the YaRN of its full layers.
Maple (`maple`) is a mixture of experts with query and key norms whose sliding-window layers
(the file's per-layer pattern) are the only ones that rotate; its experts' SwiGLU is limited by
`swiglu_clamp_exp` (llama.cpp's `ggml_swiglu_clamp`: the gate capped before the SiLU, the up
clamped both ways), which any architecture's file may carry (after the SiLU for the others).
Ling 3 (`bailingmoe3`, Moon-Beam 2) is Kimi Linear's layout with three changes, each read from the
file: the delta attention's decay is the safe gate `gate_lower_bound * sigmoid((f + dt) * A)`
(`kda.safe_gate`) and its decay and output gates are full matrices (`ssm_f_a`, `ssm_g_a`, no `_b`);
the latent attention layers rotate (NORM order; a vision file's text, with M-RoPE sections, NeoX) and gate each head's output by a sigmoid
(`attn_gate`); the MoE is sigmoid-gated by groups with a shared expert after a dense first layer.
Kimi K3 and K3.1 (`kimi-k3`, `kimi-k31`, `src/llm/kimik3.ail`) are Kimi Linear's layers with the
decay `gate_lower_bound * sigmoid(-(f + dt) * A)`, one full-rank output gate (`ssm_g`), latent
attention without rotation gated by `attn_gate`, and their own residual: attention over depth
(the raw input of every `attn_res.block_size`-th layer banked, that layer's stream restarted from
its attention output, and each attention, MLP and the output reading a softmax mix of the banked
states and the current one, scored by each RMS-normed state's dot with `*_res_score`). Their MLPs
use SiTU, and the experts run in a latent width (`ffn_routed_down`, then `ffn_routed_norm` and
`ffn_routed_up` after the weighted sum) while the router and shared experts read the full width.
K3.1's indexer is DeepSeek's sparse attention (below), unrotated. Tokens run one at a time.
DeepSeek 3.2 (`deepseek32`) and GLM 5 (`glm-dsa`) are DeepSeek 2's graph with DeepSeek's sparse
attention (`src/llm/dsa.ail`): past `attention.indexer.top_k` positions a lightning indexer picks
the positions each attention layer reads. Position `s` scores `sum_h relu(iq_h . ik_s) iw_h`, with
`iq` from the normed query latent (`indexer.attn_q_b`), `ik` the LayerNorm of `indexer.attn_k`
kept a position in the cache's precision, and `iw` from `indexer.proj`; the indexer's queries and
keys rotate on their first `rope.dimension_count` features (halves for DeepSeek 3.2, pairs for
GLM 5) and turn by a Walsh-Hadamard transform, which changes no product but what a half-precision
key keeps. Layers whose `attention.indexer.types` entry is false reuse the earlier layer's pick
(GLM 5.2's files without the key use llama.cpp's default list). Attention reads the picked
positions alone, copied out of the cache (full, half precision or `q8_0`). DeepSeek 3.2's YaRN
attention factor is llama.cpp's generic one (as Mistral 4's); GLM 5's loader reads no log
multiplier, and its indexer LayerNorm has epsilon 0 (DeepSeek 3.2's 1e-6). Tokens run one at a
time.
Mistral Large 4 (`mistral-large4`) is the same sparse attention over the absorbed latent attention
with queries from `attn_q`. Layers whose `attention.rope_pattern` entry is false rotate nothing and
keep zeros in place of the rotated features; a layer whose `attention.kv_source_map` entry names
another reads that layer's cache and keeps none (no `attn_kv_a_mqa`). Its queries are multiplied
per head by SSMax, `attn_ssmax.weight * ln(pos + 1) + attn_ssmax.bias`. The indexer's queries come
from `indexer.attn_q_b` of a LayerNorm of the layer's normed input (`indexer.q_norm`), times their
own SSMax (`indexer.ssmax`); the indexer rotates (pairs, with the learned `rope_freqs`) only on
rotating layers. Scores are scaled by `1 / sqrt(key_length_mla)` alone, while the rotation keeps
llama.cpp's generic YaRN factor, and the logits are capped (`final_logit_softcapping`). Sparse
attention reads the 8-bit cache (`--kv i8`) only in its `q8_0` form, which heads of a multiple of
32 get by default; other forms are refused at load.
dots.llm3 (`dots3note`) mixes window layers (`attention.sliding_window_pattern`, their own
`rope.freq_base_swa`) with full DSA layers. Window layers have their own head count
(`head_count` per layer) and latent widths (`attention.kv_lora_rank_swa`, `key_length_swa`,
`key_length_mla_swa`, `value_length_mla_swa`) and scale (`1 / sqrt(key_length_mla_swa)`), read
no indexer pick, and are padded with zeros to the widest layer's cache width. The latent's
rotated part is RMS-normed (`attn_k_norm`), heads are gated by a sigmoid (`attn_gate`), the
experts route by sigmoid with a bias and a shared expert, and the indexer's norm epsilon is 1e-6.
Byte-level vocabularies now print nothing for an unused token (GGUF type 5), as llama.cpp's
`token_to_piece` does (the tiny file with dots.llm3's tokenizer drew one).
GLM-5.3-Flash (`glm5-next`, `src/llm/g5n.ail`) is Kimi Linear's layers (KDA where
`head_count_kv` is 0, its decay `gate_lower_bound * sigmoid(-(f + dt) * A)`, queries and keys
L2-normed with 1e-6; latent attention without rotation elsewhere) with DeepSeek's experts and two
parts of its own. The hidden state is `hyper_connection.count` streams (mHC): before the attention
and the MLP, `hc_*_fn` of the streams' RMS norm gives each stream a read weight, a write weight and
a stream-to-stream mix normalised by `sinkhorn_iterations` rounds of Sinkhorn; the sublayer reads
the weighted sum, each stream becomes its write weight times the output plus its mix of the old
streams, and the output norm reads their mean. The indexer scores pools of
`attention.indexer.kpool` positions: a pool's key is, feature by feature, the softmax over its
members of `indexer_compressor_gate` plus `indexer_compressor_ape` times their indexer keys
(kept, with the gates and pooled keys, in the cache's precision as llama.cpp's indexer cache);
attention reads the `top_k / kpool` best complete pools and the pool still filling
(`kpool_select_tail`; files without it are refused). Every SwiGLU limit clamps the gate before
the SiLU, the shared expert's and the dense layers' too. Tokens run one at a time.
Xing 4.0 (`xing4_0`, also `src/llm/g5n.ail`) is DeepSeek 2's absorbed latent attention (YaRN
read as Mistral 4's) and experts in the same streams, as llama.cpp's default fused stream kernels
run them: the read weights have no epsilon, and stream d mixes the old streams by the Sinkhorn
result's entries the other way round (`mix[src + dst * hc]`; `G5.xt`). llama.cpp's unfused path
would clamp the mix logits to 30 and add no epsilon after the softmax; its default does neither.
MTP layers are not read.
Raon-1 (`raon1`, also `src/llm/g5n.ail`, `G5.ra`) is GLM-5.3-Flash's layers in streams that mix by
a chart, not a Sinkhorn: the mix is `I + sigmoid(eta) (B + E / rho - I)` with `E = H Z H^T` of the
`(hc - 1)^2` coordinates (H the Helmert basis, `B = I / 2 + 1 / (2 hc)`, `rho = 1 + max(0,
max(-E / B))`), the read weights `sigmoid`, the write weights `magnitude * sigmoid`. Its delta
attention scales each head's values after the convolution by `exp(softplus(-b) - softplus(-(b +
d)))` (`ssm_rda`; gdn.ail `Kda.rda`), its decay without a lower bound is `-softplus(-(f + dt) a)`,
its latent norms use `attention.latent_norm_rms_epsilon` (mla.ail `Mla.leps`), and the MLPs and
experts are SiTU with a SiTU shared expert. MTP layers are not read.
Raon-1 nano (`raon1nano`, `src/llm/rnano.ail`) keeps Raon-1's streams and delta attention with the
write gate, and has a plain SwiGLU, no experts, and Gemma 3n's per-layer inputs: after a layer's
MLP every stream gets `post_norm(proj (gelu(inp_gate sum) * p))`, `sum` the streams' sum and `p`
the token's 256 numbers for that layer (a row of `per_layer_token_embd` times 16 plus the normed
projection of its embedding, over the root of 2). llama.cpp has no graph for it. Its files are
folded, and nothing in them says so: `attn_qkv` ends with the output gate's rows, `ssm_f_a` with the
rates' rows and then those of the rates plus the write gate, `ssm_f_b` and `ssm_dt` have the heads'
decay scales in them, `inp_gate` the mean's 1/4, and `hc_*_chart` is the mix's table (weights of `E`,
`-1 / (gamma B)`, the mix where `E` is 0). `gamma` is read back from the table, and a file whose
table is not that of Raon-1's mix is refused. The draft layer of the `_MTP` files is not read.
Hy4 (`hy_v4`, also `src/llm/g5n.ail`) keeps the streams apart (iHC): `hc_*_fn` gives only the
read and write weights (the write `hyper_connection.magnitude * sigmoid + eps`), each stream adds
its write weight times the output, and the output norm reads the streams weighted by
`output_hc_fn`, `_base` and `_scale`. Its layers are DeepSeek 2's absorbed latent attention (the
rotated features last, turned in pairs) with a sink logit a head and the output times
`sigmoid(attn_gate x)`, then DeepSeek's sparse attention (`dsa.ail`) where the file has
`attention.indexer.top_k`: the indexer turns the last `rope.dimension_count` features of each
head, has no Walsh-Hadamard transform and norms its keys with the RMS epsilon. The routed experts'
limit clamps the gate first; the dense and shared MLPs have none. The preview's own files, made
before llama.cpp had the model, say `hyv4` (`src/llm/hyv4.ail`): the same tensors under another key
prefix, `attention.indexer.is_full` for `attention.indexer.types`, and the pre-tokenizer `hyv4`.
Hy4-Flash (`hy_v4_flash`, `src/llm/hy4f.ail`) is Hy4 with window layers
(`attention.sliding_window_pattern`, turned by `rope.freq_base_swa`), a pool indexer on the full
layers, n-gram memory (Engram) and experts in a latent width. The indexer keeps a value and a gate
a position (`indexer_compressor_value`, `_gate` of the RMS-normed indexer key, in the cache's
precision); a complete pool's key is the softmax over its members of gate plus
`indexer_compressor_ape` times their values, RMS-normed and turned at the pool's first position;
past `top_k` positions attention reads the `top_k / kpool - 1` best pools and the pool still
filling. Engram (`ple.layers`) hashes the token and the two before it (`engram.token_map`,
64-bit `ple.layer_multipliers`) to rows of `per_layer_token_embd`, whose projection gives each
stream a gated addition before the attention. The experts run between `ffn_routed_down` and
`_up`; the router and the shared expert read the full width. Both sublayers' outputs are
RMS-normed (`post_attention_norm`, `post_ffw_norm`).
MiniMax-Text-01 and MiniMax-M1 (`minimax-01`, `src/llm/mm01.ail`) add each layer's normed input
times `residual_scale` in place of the input itself, and route softmax experts whose weights sum to
one. Most layers are lightning attention (`attention.recurrent_layers`, else all but every
`full_attention_interval`-th): `silu(attn_qkv x)` gives each head's query, key and value, a head's
state of key by value features decays by `exp(-slope * scale)` a position and adds key times value,
and the output is the query times it, RMS-normed over all heads by `attn_norm_2` and times
`sigmoid(attn_gate x)`. Head h's slope is `start^(h + 1)` with `start = 2^-(2^-(log2 heads - 3))`,
layer l's scale `1 - l / (layers - 1) + 1e-5`. The lightning layers keep every position's keys and
values in the cache and their state beside them; a state behind them (a cut, a prefix file) is
rebuilt from them. The other layers are softmax attention. Tokens run one at a time. The file's
`tokenizer.ggml.suppress_tokens` (added tokens with zero embeddings) are banned, as in any file
that has the key (llama.cpp's common sampler bans them too).
MiniMax-M3 (`minimax-m3`, `src/llm/mm3.ail`) is MiniMax-M2's attention (each head's query and key
RMS-normed with one weight) with DeepSeek's experts (sigmoid router with a bias, a shared expert,
dense lead layers), every SwiGLU gpt-oss's clamped form, and MiniMax Sparse Attention on the layers
`attention.indexer.types` marks: an indexer key `rms(indexer.k_proj x)` is kept a position (in the
cache's precision), one indexer query a key head scores every position, a block of
`attention.indexer.block_size` positions scores its best, and once there are more blocks than
`attention.indexer.top_k` each key head's query heads attend over its own top blocks, the last
`local_blocks` always among them. Tokens run one at a time.
DeepSeek V4 (`deepseek4`, `src/llm/ds4.ail`) keeps `hyper_connection.count` streams mixed as
GLM-5.3-Flash's, the output norm reading them weighted by `output_hc_*`. Its attention has one key
head that is also the value (the query from a latent, RMS-normed a head without a weight; the key
`rms(attn_kv x)`; both turned in pairs on their last `rope.dimension_count` features); every head
attends with its sink over the last `sliding_window` keys and, on a layer whose
`attention.compress_ratios` entry is not 0, over compressed keys: each block of r positions is,
feature by feature, a softmax over its members of `attn_compressor_gate x + ape` times their
`attn_compressor_kv x`, normed and turned at the block's first position (r = 4 blocks also read the
block before). Ratio-128 layers read every complete block, ratio-4 layers the `attention.indexer.top_k`
blocks a lightning indexer (its own compressor, Walsh-Hadamard rotated as llama.cpp keeps it) scores
best. The output is turned back, split into `output_group_count` groups each through its rows of
`attn_output_a`, then `attn_output_b`. Experts take `sqrt(softplus)` probabilities; the first
`hash_layer_count` layers take each token's experts from `ffn_gate_tid2eid`. The cache keeps the compressed
keys, and of the last positions the key and the compressor rows (keys in its precision, `--kv i8` too where they and
the indexer's are a multiple of 32 numbers; compressor rows in full, as llama.cpp's float state; `src/llm/dshist.ail`).
DeepSeek V4.1 (`deepseek41`, `src/llm/ds41.ail`) is DeepSeek V4 where each sublayer reads the
streams with the read weights of the sublayer before it (the attention with the last MLP's, the MLP
with its attention's, the output norm with the last MLP's; no `output_hc_*`) and the query has no
norm a head. Compression ratios are 1 or 2, and a layer reads the compressed rows of the latest
`attention.kv_source_layers` layer (no position bias; ratio 1 has no gate), picked by the latest
`attention.indexer.source_layers` layer's indexer, whose keys come from each compressed row. The
`candidate_source_layer` also keeps its `candidate_top_k_blocks` best blocks of
`candidate_block_size` rows (the newest always), and later index sources score only rows inside
them. Engram layers (`ple.layers`) add, before the layer, a hashed n-gram lookup in
`per_layer_token_embd` (the pad id from the first missing or unmapped token on): `engram_kv` gives
each stream a key and all of them a value, added times a gate from each stream's normed product with
its key. The cache is DeepSeek V4's, in the same forms.
Qwen4-Exp (`qwen4exp`, `src/llm/q4x.ail`) keeps `hyper_connection.count` streams read and
written through a low-rank map: each stream RMS-normed with its own row, `hc_*_down` over the
stream count, SiLU and `hc_*_up` gate every feature of every stream, the sublayer reads the mean of
the gated streams, and each stream adds the output times twice the sigmoid of its `hc_*_inject`
(`output_hc_*` is the output norm). Its layers are Qwen 3.5's gated delta nets, the output gated by
the sigmoid of z, not its SiLU (`Gdn.sig`), and its gated attention, with Qwen 3.5's experts.
Attention layers whose `attention.compress_ratios` entry is not 0 read only some positions (QSA):
each block of r positions has a pooled indexer key (the mean of its raw keys, normed, turned at its
first position), the heads of the indexer query score the complete blocks, and attention reads the
`top_k / r` best and the positions after the last complete block. The `ple.layers` layer first
adds a hashed n-gram lookup (EOS from the first EOS or missing token on): a gated value a stream,
and SiLU of a causal depthwise convolution `ngram_size` positions apart over its normed rows. Raw
and pooled keys stay in the cache (in its precision), and the PLE rows in lists after the layers'.
Tokens run one at a time; `--kv i8` needs its q8_0 form; MTP layers are not read.
SenseNova Loop (`sensenova_loop`, `src/llm/snloop.ail`) is Qwen 3.5 with some layers run more than
once: the file's layers `loop.start` to `loop.end` run `loop.count` times over, each run with its own
cache and the weights shared (`block_count` counts the runs). From layer `hyper_connection.start` to
`hyper_connection.end` the state is `hyper_connection.count` streams, equal on entering and averaged on
leaving; each half of a layer reads them by the sigmoids of a router over all of them (`hc_attn_fn`,
`hc_ffn_fn`) and mixes them through a Sinkhorn matrix of the same router as it adds its output. On the
CPU only; the vision file is not read yet.
Matilda Quokka (`quokka`, `src/llm/relay.ail`) is Qwen 3.5 with one affine map: the state after layer
`relay_after_layer` becomes `relay.weight x + relay.bias`. Its own draft layer works with
`--helper mtp`.
Obit Mallard (`mallard`, `src/llm/mallard.ail`) is Qwen 3.5 whose attention layers make the keys and
values from a latent of each token (`attn_kv_a_mqa`, `attn_k_b`, `attn_v_b`; the rotated key features
apart, the key norm's divisor from `attn_k`). The model's own cache holds the latent and the rotated
features in Q4_1; here they are rounded the same way once and the keys and values kept, so the numbers
are the model's but the cache is as large as Qwen 3.5's. Past `attention.indexer.top_k` positions a
token reads only that many, the best by its indexer (index keys in FP8 E4M3). The separate `mtp-*`
draft file is not read for it.
Olala (`olala`, `src/llm/olala.ail`) mixes Mamba-3 layers (heads of several inputs whose states are
turned by angles learned per head) with attention over a window, every layer followed by a mixture of
squared-ReLU experts in a latent width beside one shared expert. The attention's queries, keys and
values are products of small factors (`tpa_rank`), it subtracts a second softmax, and has no rotary
embedding. The state keeps its length: each half of a layer turns it towards its output by an angle.
The token's embedding is scaled to length 1 first, which the file does not say. Its scan state is
kept in single precision, also with `--kv f64`. CPU only.
ERNIE 5.5 Flash (`ernie5_5`, `src/llm/ernie5.ail`) is DeepSeek V4's residual streams and compressed
attention (a window of 128 tokens plus one key for each earlier 128) on most layers, and DeepSeek
3.2's latent attention with an indexer on every seventh. Both mix their heads by a learned matrix
(`attn_vha`) and gate their output by the query's latent (`attn_gate`). Its experts are Kimi K3's, in
a latent width, chosen by the sum of two routers and scaled one by one (`exp_scale`);
`logit_multimax` bends the logits past four limits. The layout read is that of the files named
`ernie5_5` with `attn_vha`; files with separate `attn_vha_u` and `attn_vha_v` are refused, as are those
of the other names (`ernie55`, `ernie55_vq`). The compressed layers keep their history in double
precision, about 1.1 MB a token for the whole model. CPU only.
Maxwell V1 Flash (`maxwell-moe`, `src/llm/maxwell.ail`) is MiniMax-M3's attention in DeepSeek V4's
residual streams, with DeepSeek's experts and plain SwiGLUs. A query reads its first 8 blocks of 128
tokens (`attention.indexer.prefix_blocks`), its last 8 and the 16 best between them. The queries before
`attention.indexer.dense_prefix_tokens` read every token; a file without that key gets 16,384, the
model card's number (the model's own code reads blocks from the 4,097th token on). The MTP layer of
the files that have one is not used. CPU only.
Granite Switch (`graniteswitch`, `src/llm/gsw.ail`) is Granite with LoRA adapters on all seven
matrices of every layer (`NAME.lora_a`, `NAME.lora_b`, one slice a slot, slot 0 included), switched
by control tokens (`adapter_token_ids`): each token's slot is the router's rounded softmax mean
over the tokens so far, in f32 as llama.cpp, and a control token reads the embedding of its
substitute. Tokens run one at a time; the tokens are kept in the cache.
Talkie (`talkie`) is the plain decoder with weightless RMSNorms (the embedding normed too),
the query normed after the rotation with one gain a head and the key without one; each layer adds
the normed embedding times its `layer_output_scale`, and the logits are times `logit_scale`. Its
attention output and down matrices carry llama.cpp's weight scales (`NAME.scale` beside
`NAME.weight`, the product times the number), which only Talkie's loader reads so far; other
files with them are refused.
Metis 1.6 (`metis16`, `src/llm/metis.ail`) runs its file's layers (Mamba-2 mixers and attention
without positions) `metis.pass_count` times, each pass with its own caches and states; its
fused qkv gains a low-rank term times a gate of the pass. The hidden state is
`hyper_connection.count` streams, read into each sublayer by the pass's mix and read vectors and
written back by its write vector. A depth memory made fresh for each token gains an entry after
each attention layer and at the end of each pass, is read before each later layer and blends
into the streams by a gate a stream; the MLP is a mixture of experts in a latent width whose
router also reads routing features, and the end of a pass scores a continuation that the next
pass's entries carry.
Bienenelfe (`bienenelfe1`, and `kolibri1`, its older name) is a mixture of experts with query and
key norms, post norms after the attention and the MLP, and rotation on its sliding-window layers
only (the file's per-layer pattern); its sigmoid router adds the selection bias to the logits
rather than to the probabilities (`Moe.sel_logits`), and a shared expert is added to the routed
ones.
Maion-Coder (`maion-coder`) has Bienenelfe's norms and rotation, and on every
`interleave_moe_layer_step`-th layer a mixture of experts in a latent width
(`moe_latent_size`): `ffn_latent_down` narrows the normed input for the experts, the router reads
it whole, and `ffn_latent_up` widens their weighted sum (`Moe.lat`).
Flint (`flint`) is a mixture of experts after leading dense layers, with query and key norms,
attention sinks, windows and rotation from the file's per-layer patterns, and a shared expert;
its window layers rotate with the global base whatever `rope.freq_base_swa` says.
Ricursive (`ricursive`, `src/llm/ricursive.ail`) is dense, with query and key norms, an output gate,
post norms, and rotation on its window layers only (four of five by default); its values may read
the scaled embedding plus sigmoid(`attn_vres_lambda`) times the normed input's difference from it,
and each layer's SwiGLU may be clamped (`swiglu_clamp`). A prompt runs in passes, each token with its step's numbers.
Ergo (`ergo`, `src/llm/ergo.ail`) has query and key norms, rotation on its window layers only
(three of four by default), and post norms whose residuals are scaled per feature (the output plus
the input times `attn_resid_scale` or `ffn_resid_scale`). Its leading dense layers and its experts
are ReLU squared with no gate; each picked expert's output is RMS-normed and times its own row of
`ffn_post_exp_norm` before the router's weight, and the shared expert has its own post norm.
A prompt runs in passes, each token with its step's numbers.
Muse Glimmer (`muse-glimmer`, `src/llm/glimmer.ail`) norms its embedding with an RMSNorm without a
weight, has query and key norms, an output gate, rotation on its window layers only (three of four
by default), and post norms at an epsilon of their own (1e-8); its logits are times `logit_scale`,
then capped. A prompt runs in passes, each token with its step's numbers.
SenseNova U1 (`sensenova_u1`) is Qwen 3's layout with two differences for a text token: the query
and key norms are over each head's two halves apart (`Config.qk_parts`), and only the first half
turns (its spatial quarters turn by position 0), so the rotation covers half the head whatever the
file says.
Beam (`beam`, Beam 1.0, `src/llm/beam.ail`) has query and key norms, post norms, rotation on its
window layers only (the file's per-layer pattern), the full layers' queries times
`(1 + (pos + 1) / attention.temperature_length) ^ attention.temperature_scale`, an output gate
with a bias a head, leading dense layers then the generic experts, and residual sums that weigh
branch `i` (counted from 2) by `1 / sqrt(i)` and the stream by `sqrt((i - 1) / i)`. A token runs
alone.
Chameleon (`chameleon`) is Llama's layout with LayerNorms (weight and bias, one a head) on the
queries and keys at epsilon 1e-5 (`Config.qk_ln_eps`), and the logits of its image tokens, ids
4 to 8195, held at the lowest float (`Config.ban_from`, `ban_to`) so text alone comes out, as
llama.cpp's graph does. Files with `chameleon.swin_norm` set (norms after the attention and the
MLP, the 30B) are refused.
GPT-NeoX (`gptneox`) takes its activation from the file's `hidden_activation`, and without one the
exact GELU, but the 20B's tanh form (`neox_act`), as llama.cpp's loader does. EXAONE 4 (`exaone4`)
with no window layer rotates every layer.
NemoChonk (`nemochonk`, `src/llm/nemo.ail`) keeps three residual streams: each sublayer reads a
weighted sum of them, normed, and its output goes back to each by a weight of its own, after the
streams are mixed (`hc_*_read`, `hc_*_write`, `hc_*_mix`). Its recurrent layers are gated delta nets
of 128-wide keys that learn three keys and values a token, decay before the first and read after
the last. Its attention layers have one KV head, no rotation, and past `attention.indexer.top_k`
positions read those a lightning indexer picks. The MLPs are the square of `relu(16 tanh(u / 16))`,
dense, absent, or experts in a latent width whose router and input read the streams before the
attention. The multi-token prediction block is left out. The 8-bit mode keeps the recurrent state
in doubles; `--kv i8` needs heads of a multiple of 32 numbers.
Dory 2.0 (`dory2`, `src/llm/dory2.ail`) has layers of one sublayer each, named by the file's
`layer_pattern`: a Gated DeltaProduct, attention without a rotation, or a squared-ReLU MLP. The first
`input_layer_count` layers run once, the next `recurrent_layer_count` run `num_loops` times and the
rest once. A state goes from loop to loop at a learned rate a feature. Each loop has a condition made
of its number and the count of loops: it scales and shifts the layers' inputs, weighs a low-rank
adapter and scales the outputs, all worked out once at load. Every loop's run of a layer has its own
recurrent state and cache; with `recurrent_kv_cache_mode` `last_loop` the loops share the attention
caches. A request may name its own count of loops (USAGE.md, "Loop counts"). The DeltaProduct is the delta net of
`src/llm/gdn.ail` with `ssm.householder_count` keys and values a token, its outputs gated before
their norm; the 8-bit mode keeps its state in singles.
NemoChonk files under the name `mistral5` load as the same model (`src/llm/mistral5.ail` renames the
header). Two writers made them before llama.cpp had it. One keeps the layers (`*_wide_res_*`); the
other names the delta net's parts `gdp_*`, counts a dense MLP as a block of its own
(`hybrid_layer_pattern`) and has neither merges nor token types: its merges are made from the order
of the tokens, which gives the converter's list. In both the streams' weights are logits, a
stream's `retain` is the diagonal of the mix, and the keys, values and rates go head by head. The
draft block (`mtp.*`) is left out.
Ergo (`ergo`) files also come in a layout made for another runner (`src/llm/ergo_logits.ail`): the
same layers under other names, each residual kept as the logits `r` it was learned as. With
`g = sigmoid(r)` llama.cpp's converter writes the scale `sqrt(1 - g^2)` and folds `g` into the post
norm. Its tokenizer `bpe` is llama.cpp's SentencePiece one with the scores left out: they follow
the order of the tokens.
DeepSeek V4.1 (`deepseek41`) files come in such a layout too (`src/llm/ds41_config.ail`): llama.cpp's
tensors with the keys of DeepSeek's config.json. Engram's gate is the product of two norms there, and
its table one tensor a layer in DeepSeek's own bytes: 256 E4M3 numbers and 8 powers of two a row.
DeepSeek's marks, typed as normal tokens there, get llama.cpp's types. The file has no chat template.
Quark (`quark`, `src/llm/quark.ail`) norms its embedding, then runs two kinds of layer by
`attention.sliding_window_pattern` (every fourth full where the file has none). A window layer's
attention has a sink a head and rotates plainly; its output is blended by learned weights
(`local_mix`) with LFM2's gated short convolution of the same input. A full layer has its own
number of KV heads and rotates by `rope_freqs` and `rope.scaling.attn_factor`. From the second layer
on the values are gated a head and take in layer 0's (`attn_value_res_z`, `attn_value_res_lambda`).
The MLP is gated by ReLU squared, and branch `n` joins the stream as `x sqrt((n - 1) / n) + y / sqrt(n)`.
Aion (`aion`) is the plain decoder whose window layers (`attention.sliding_window_pattern`)
rotate with plain RoPE, without the YaRN of its full layers, like Mellum's. Its chat and tool tokens
take the white space after them (`AION_RSTRIP` in `tok_table.ail`; the file does not say so).
Muse Spark (`muse-spark`, `src/llm/spark.ail`) is Muse Glimmer's attention with each head of its
output RMS-normed without a weight before the gate, the projection RMS-normed without a weight at
the file's `post_norm_epsilon`, and residual sums that scale the stream and the branch per
feature (`attn_resid_alpha`, `attn_resid_beta` and the `ffn_` pair). Every layer is experts in a
latent width: the latent input RMS-normed with a weight, the router on the full normed input,
each picked expert's output times a weight and then RMS-normed before the router's weight, the
widened output times `post_ffw_norm` and then RMS-normed. A prompt runs in passes, each token with its step's numbers.
CogVLM (`cogvlm`) runs text as Llama with one fused q/k/v of full width and NEOX rotation; its
image expert's weights (`vis_*`, for image embeddings only) are left unread.
Laguna (`laguna`) is AFMoE's layout with its own query head count a layer (48 on the full layers,
64 on the window ones in XS.2, vheads.ail), the window on three of every four layers from the
second, q and k norms, and the attention output times the softplus of a gate a head
(`Config.gate_softplus`); the full layers rotate 64 features by YaRN, the window layers all 128
by their own base without YaRN. One dense layer, then sigmoid-routed experts with a selection bias
and a shared expert.
MiMo-V2 (`mimo2`) has KV heads a layer (4 on the full layers, 8 on the window ones in the Flash
model) and values narrower than its keys (128 against 192): both run through the per-layer heads
of vheads.ail, each value head padded with zeros to the key's width in the cache and cut back
after the attention (`Layer.vd`). The attention's output is times `attention.value_scale`
(`Config.v_scale`); sinks, the file's window pattern with its own base, 64 of 192 features rotated,
one dense layer, then experts weighed by the sigmoid and normalized whatever the file says.
Step 3.5 (`step35`) has query heads a layer (64 on the full layers, 96 on the window ones), the
file's window pattern, q and k norms and a sigmoid gate a head. Its full layers turn half the
head's rotation with the first factors of the shared `rope_freqs` table (llama.cpp's
`n_rot_full / 2`); its window layers turn all of it by their own base, with no factors. Three
dense layers, then sigmoid-routed experts with a selection bias and a shared expert. The last
layers limit their SwiGLUs after the SiLU, `min(silu(g), L) * clamp(u, -L, L)`, by
`swiglu_clamp_exp` for the experts and `swiglu_clamp_shexp` for the shared one (`Moe.sh_clamp`).
Hy3 (`hy_v3`) is a plain mixture of experts: q and k norms, one dense layer (its file has no
`leading_dense_block_count`; the layers without a router are dense), sigmoid routing with a
selection bias, which its files name `exp_probs_b` without `.bias`, and a shared expert.
MiniMax-M2 (`minimax-m2`) norms its queries and keys over all heads together, rotates part of
each head and weighs its experts by the file's gating with a selection bias, always normalized.
Cohere 2 MoE (`cohere2moe`) is Cohere 2's parallel layer (attention and MLP from the same normed
input) with experts: LayerNorms where its file gives no RMS epsilon, the window on three of four
layers from the second, rotation on the window layers and the leading dense ones, sigmoid
routing by default, and the routed experts' sum and the shared expert's output averaged
(`Moe.sh_scale`, 0.5).
Grok (`grok`) scales its scores by `attention.output_scale` and caps them at 30, norms the
attention's and the MLP's outputs (`attn_output_norm`, `layer_output_norm`), runs GeGLU experts
(softmax, normalized) and, in Grok 2, a dense MLP beside them, their sum times sqrt(2) / 2; the
embeddings and logits take llama.cpp's defaults for old files (times 78.38 and 1 / sqrt(3)).
Arctic (`arctic`) adds a dense SwiGLU of the MLP's normed input to experts (softmax, normalized)
that read the layer's input, before the attention, through their own norm (`ffn_norm_exps`).
Mistral 4 (`mistral4`) is DeepSeek 2's graph; its YaRN attention factor is llama.cpp's generic
one (`(1 + 0.1 ln s) / (1 + 0.1 m ln s)` for factor s and log multiplier m, the file's key over
0.1 as DeepSeek 2's loader reads it), where DeepSeek 2's is 1. For both, the latent attention's
scores are scaled by the square of the rotation's magnitude times `1 + 0.1 m ln s`, as llama.cpp's
deepseek2 graph does (other latent attention keeps the attention factor in its place) (this also changes DeepSeek 2 files with YaRN and no log multiplier, which
before missed the `1 + 0.1 ln s`).
Inkling 2 (`inkling2`, `src/llm/inkling.ail`) has no rotation: each head adds a learned bias by
distance (a table against a clipped product of its input, zero past `relative_extent` or the
window) less a sink, with a zero logit in the softmax; queries and keys are clipped to an L2 norm
of `qk_clip`, values RMS-normed a head, and the full layers' queries and biases scaled by
`1 + log_scale_alpha * ln(max(1, (pos + 1) / log_scale_floor))`. Keys, values and the outputs of
the attention and the MLP go through causal short convolutions (the full layers' keys and values
with taps a head from the input too). The residual is attention over depth: the input of every
`attn_res.block_size`-th layer is kept, and the attention, the MLP and the output each read a
softmax mix of those and the current state. The experts route by sigmoid and run SiTU. The
looped form (`inkling2_loop`) runs layers `loop.start` to `loop.end` `loop.count` times, each
pass after the first mixing messages from the one before into its q, k, v and MLP inputs through
low-rank gates, a cache slot for each layer of each pass. The history kept is a row a position
and slot (the four convolution inputs, keys and values: `4 kv + 2 dim` numbers); logits past
`vocab_size_unpadded` are banned. Files of varying loop length (`loop.varying`) are refused. A
prompt runs in passes, each token with its step's numbers.

## On the GPU

`--gpu-token stdf` and `stdh` (std.gpu.token, the whole token on the device) run a GGUF file
whose matrices are in a format std.gpu.53 has (Q2_K to Q6_K, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0,
MXFP4, F16, BF16, F32), with every width a multiple of its block, for the dense and
mixture-of-experts decoders whose graph std.gpu.token's options carry (`src/llm/gstd_dense.ail`, [USAGE.md](USAGE.md)):
`llama` (with `rope_freqs`), `qwen2`, `qwen3`, `qwen2vl`, `qwen3vl`, `gemma2`, `gemma3`, `phi3`
(with LongRoPE), `mistral3` (YaRN), `smollm3` (layers without positions), `chatglm`,
`exaone` and `ernie4_5` (checked below); other architectures whose layers are of the same
kind pass the same plan, unchecked; a file with a matrix in any other format stays on the CPU,
and the message names the format. `granite`,
`minicpm` (a residual scale), `olmo2` and `exaone4` (no norm before the attention and the
MLP) run through AIL's std.gpu.63; `stablelm`, `phi2`, `gptneox` and the other LayerNorm,
parallel-block and plain-MLP decoders through std.gpu.64; `bloom` and the other ALiBi decoders
through std.gpu.65. Learned positions (`gpt2`) are added to the embedding row on the CPU.
Experts (`TokenLayer.moe`, `std_moe`) take softmax, sigmoid or picked-softmax routing, a
selection bias, a scale and a shared expert; latent experts, group-limited routing, clamped or
ungated experts and those weighed before the product stay on the CPU (`std_moe_why` says which).
Latent attention and the recurrent families have their own plan (`hyb`, below).

Checked 2026-12-22 on the device path itself, on Mesa's CPU Vulkan driver (`AIL_GPU_VK_SPLIT=1`,
which runs the 32-lane kernels there): 10 greedy tokens of a short and a long prompt with `stdf`
and `stdh` equal the CPU's for Qwen3 0.6B, SmolLM2 360M, Llama 3.2 1B, Gemma 2 2B, Gemma 3 1B,
OLMo 2 1B, StableLM 2 1.6B, Granite 3.3 2B, GPT-2 124M, BLOOM 560M, Pythia 160M and the experts
model Granite 3.1 1B A400M. The long prompts went a token at a time (`AIL_LLM_GPU_PREFILL=0`).
No GPU hardware was used.

First speeds of the wider set on a real GPU: the M2, 2026-12-26, main 9bac30f2, quiet, a prompt of 438 tokens (Granite 506) then
128 generated, medians of three rounds in turn, prompt / decode tok/s:

| file | `--gpu-token stdh` | our CPU, exact mode | llama.cpp on the GPU |
|---|---|---|---|
| Pythia 1.4B Q4_K_M | 412 / 45.2 | 50 / 30.7 | **888 / 78.9** |
| Pythia 1.4B Q8_0 | 445 / 25.1 | 58 / 32.0 | **1,019 / 57.9** |
| Granite 3.1 1B A400M (experts) Q4_K_M | 192 / 40.8 | 188 / 92.3 | **2,347 / 163.3** |

So the GPU pays for Pythia's long prompts, but the CPU generates faster on the Q8_0 file and more than twice as fast on the experts
model. Where the GPU's tokens part from the CPU's, the two best tokens were nearly tied (0.004 to 0.020 apart in
log-probability). Stage times: [#820](https://github.com/kksimp/Ail-LLM/issues/820).

Checked 2026-12-07 in the cloud (x86-64, no GPU; lavapipe's subgroups are 8 or 16 lanes, too
few for std.gpu.token's kernels without that split): `AIL_LLM_TOKEN_CPU=1 --gpu-token stdf` runs the device's plan
(the same rows, tables, scale and window `std_open` uploads) on the CPU, and its greedy tokens
equal the CPU exact path's, 24 tokens of "The capital of France is" and "def fibonacci(n):"
(16 for the 3B and 4B files). The device's own numbers are to be checked on the Mac and the PC.

| model | architecture | weights | what the plan does | stand-in tokens equal the CPU's |
|---|---|---|---|---|
| Qwen3 0.6B | `qwen3` | Q4_K_M | q and k norms | yes |
| Qwen2.5 1.5B Instruct | `qwen2` | Q4_K_M | plain, qkv bias | yes |
| Llama 3.2 1B Instruct | `llama` | Q4_K_M | llama.cpp's order, `rope_freqs` | yes |
| ERNIE 4.5 0.3B PT | `ernie4_5` | Q4_K_M | plain | yes |
| SmolLM3 3B | `smollm3` | Q4_K_M | every fourth layer without positions (zeros) | yes |
| Qwen3-VL 2B Instruct | `qwen3vl` | Q4_K_M | M-RoPE's still pairs at frequency 0, q and k norms | yes |
| GLM-Edge 1.5B chat | `chatglm` | Q4_K_M | plain, qkv bias | yes |
| EXAONE 3.5 2.4B Instruct | `exaone` | Q4_K_M | plain | yes |
| Gemma 2 2B it | `gemma2` | Q4_K_M | GeGLU, post norms, caps, window | yes |
| Gemma 3 4B it | `gemma3` | Q4_K_M | q and k norms, post norms, window layers' own base | yes |
| Ministral 3 3B Instruct 2512 | `mistral3` | Q4_K_M | YaRN, its magnitude in the scale | yes |
| Phi-3.5 mini Instruct | `phi3` | Q4_K_M made pure Q4_K | LongRoPE, its factor in the scale | yes (the file's Q5_K matrices refused) |
| tiny random, 3 layers | `phi3` | Q4_K | rotation of 64 of 128 features | yes |
| OLMo 2 0425 1B Instruct | `olmo2` | Q4_K_M | no pre-norms, norms over all heads (std.gpu.63) | yes |
| EXAONE 4.0 1.2B | `exaone4` | Q4_K_M | no pre-norms, window layers, global layers without positions (std.gpu.63) | yes (and on a chat prompt) |
| Granite 3.3 2B Instruct | `granite` | Q4_K_M | residual scale (std.gpu.63) | yes |
| Pythia 410M | `gptneox` | Q4_K_M made pure Q4_K | LayerNorm with biases, parallel blocks, plain GELU MLP (then run in its tanh form), rotation of 16 of 64 (std.gpu.64) | yes in that form; the exact GELU it runs now was checked with Pythia 160M (above) |
| StableLM 2 Zephyr 1.6B | `stablelm` | Q4_K_M | LayerNorm with biases, qkv bias, rotation of 16 of 64 (std.gpu.64) | yes |
| Phi-2 | `phi2` | Q4_K_M made pure Q4_K | LayerNorm with biases, parallel blocks, plain GELU MLP with biases, rotation of 32 of 80 (std.gpu.64) | yes |
| GPT-2 124M | `gpt2` | Q4_K_M made pure Q4_K | learned positions, LayerNorm with biases, plain GELU MLP (std.gpu.64) | yes |
| BLOOM 560M | `bloom` | Q4_K_M made pure Q4_K | ALiBi, a LayerNorm after the embedding, LayerNorm with biases, plain GELU MLP (std.gpu.64, std.gpu.65) | yes |

The prompts are shorter than the windows, so the window itself is not exercised here. A
negative control: the stand-in with SmolLM3's layers without positions rotated parts from the
CPU's tokens at the fifth token of "def fibonacci(n):".

The trellis formats of agentionai's Gyro files (TQ2_T, TQK6, TQK7, TQP5, TQP6 and TQP7, GGUF types
144 to 149, 1.6 to 3.6 bits a weight) are read too (`src/llm/trellis.ail`). llama.cpp itself does not
have them: the layouts and the codebook (`src/llm/trellis_table.ail`, written by
`tools/gen_trellis.py`) are those of its fork at https://gitlab.com/agentionai-group/llama.cpp (MIT,
Copyright (c) 2023-2026 The ggml authors), and the tests hold the fork's own test vectors. The exact
mode's products are dequantized rows; `--act 8` has its own (`src/llm/trellis_k.ail`): the weights as
16-bit numbers, as in the fork's CPU product, and a row read once for all the tokens of a run. Files made
for states of another width than 15 bits (`agention.trellis.state_bits`, or none named) are refused, as the fork refuses them. In Gyro files the experts alone have these types,
and are folded.

PTQ1_S, the ternary type of the experts in the Pack of Pups and Ternberry files, is read too
(`src/llm/ptq1s.ail`, written from the llama.cpp patch beside the files, Apache 2.0): a PTQ1_0 block of 128
weights and a step of 2 bits for each four of them, 36 bytes. Its number is 146, the same as TQK7's.
The products are the trellis formats': dequantized rows, and 16-bit weights with `--act 8`. These
files fold their experts with the signs after the transform (`sign_mode` `explicit-post`). A PTQ1_0
`per_layer_token_embd` table stays as it is in the file and is read a row at a time. The Gyro files of NemoChonk fold their experts
too, the only layers `nemochonk` may have folded.

FQ4_G256, the 4-bit type of Betelgeuse's Muse Glimmer file, is read too (`src/llm/fq4.ail`): 256 weights
`d (q + z)` with `d` and `z` halves, 132 bytes. Its number is 44, the same as STQ1_0's.

Numbers that llama.cpp has not given out mean different types in different forks' files. `fork_types`
(`src/llm/forktypes.ail`) gives such a number the type whose size fits the room that its largest tensor has
in the file, and where none does (the Ingot files' 146, AitherCore's 145) the file is refused with the number.

STQ1_0, the ternary type of AngelSlim's Hy4 files, is read too (`src/llm/stq.ail`; llama.cpp itself
does not have it): 42 bytes for 256 weights, a slot of 4 bits and a flip of one for each four of them,
one always 0. The matrices stay mapped, and each product rewrites a few rows at a time as TQ2_0
blocks for `rows_tq2_0`, so the numbers are those of the same weights in TQ2_0. The type is 44 in Hy4's
files and 43 in the preview's, a number llama.cpp has since given to F8_E4M3: a type 43 tensor with too
little room for a byte a weight is STQ1_0.

I2_S, the ternary type of Microsoft's bitnet.cpp (GGUF type 36, a number llama.cpp has retired), is read
too (`src/llm/i2s.ail`): 64 bytes for 256 weights and one f32 scale for the whole matrix. At load it
becomes TQ2_0, whose scale is a half, up to 0.05% off: exact mode does so only where the difference
can go into the norms around the matrix (Microsoft's BitNet: the inner norms take out or carry every
factor) and otherwise runs the matrices where they are, with the f32 scale. `--act 8` always
turns them into TQ2_0, two to three times as fast; `AIL_LLM_WIDEN=0` never does. The layout is that of
files made on x86 machines, as all those tried are (Microsoft's own file, whose weights equal the
packed checkpoint's, and Falcon 3's).

Files with Hadamard-folded weights (`prism.hadamard.*`, `src/llm/folded.ail`; usually PTQ1_0 or
another ternary format) hold `W D H` for each matrix `W`, with `D` a sign a column and `H` the
normalized Walsh-Hadamard matrix of each block of columns: every product's input is turned by the
same signs and matrix first, and a turned embedding row is turned back. They run on the CPU, for
the architectures llama.cpp reads them of: `llama`, `lfm3`, `qwen3`, `qwen3moe`, `qwen35`,
`qwen35moe`, `qwen3next` and `qwen4exp`. In a file that folds matrices of whole layers, a matrix
left as it is that reads the same input (a delta net's small gates, a router, or any other) is
folded at load, in `F32`, so one turned input serves the layer. In a file that folds only the
experts, only their inputs are turned and the rest of the file stays as it is. A draft block
(`--helper mtp`) that is not folded takes its inputs plain.

PQ2_0 (GGUF type 142), in the Ternary Bonsai files made for PrismML's fork of llama.cpp
(https://github.com/PrismML-Eng/llama.cpp, MIT), is read as well: Q2_0's 2-bit weights with one scale
for 128 of them. Other tensor types past llama.cpp's own belong to forks and are refused by number.

## Runs (166)

`llama`, `falcon`, `gpt2`, `gptneox`, `gptj`, `mpt`, `baichuan`, `starcoder`, `refact`, `bloom`, `stablelm`, `qwen`, `qwen2`, `qwen3`, `phi2`, `phi3`, `plamo`, `codeshell`, `orion`, `internlm2`, `minicpm`, `gemma`, `gemma2`, `gemma3`, `starcoder2`, `xverse`, `command-r`, `cohere2`, `olmo`, `olmo2`, `glm4`, `jais`, `nemotron`, `exaone`, `exaone4`, `granite`, `arcee`, `hunyuan-dense`, `smollm3`, `seed_oss`, `mistral3`, `qwen2moe`, `qwen3moe`, `olmoe`, `granitemoe`, `gpt-oss`, `deepseek2`, `ernie4_5`, `rwkv6`, `rwkv7`, `arwkv7`, `t5`, `lfm2`, `lfm2moe`, `qwen3next`, `smallthinker`, `afmoe`, `minicpm5_moe`, `bailingmoe`, `bailingmoe2`, `deepseek`, `ernie4_5-moe`, `dots1`, `hunyuan-moe`, `exaone-moe`, `glm4moe`, `phimoe`, `dbrx`, `llama4`, `grovemoe`, `openelm`, `chatglm`, `plm`, `minicpm3`, `bitnet`, `deci`, `jais2`, `nanbeige`, `apertus`, `mamba`, `mamba2`, `granitehybrid`, `falcon-h1`, `jamba`, `qwen2vl`, `qwen3vl`, `hunyuan_vl`, `gemma3n`, `qwen35`, `gemma4`, `granite_swa`, `rwkv6qwen2`, `kimi-linear`, `lfm3`, `spark2_5`, `maincoder`, `paddleocr`, `k2-horizon`, `plamo3`, `domynedge`, `limite`, `hrm_text`, `deepseek2-ocr`, `zaya1`, `mellum`, `bailingmoe3`, `maple`, `talkie`, `metis16`, `bienenelfe1`, `kolibri1`, `maion-coder`, `flint`, `ricursive`, `ergo`, `muse-glimmer`, `sensenova_u1`, `beam`, `chameleon`, `muse-spark`, `cogvlm`, `inkling2`, `inkling2_loop`, `sensenova_loop`, `raon1nano`, `quokka`, `mallard`, `olala`, `ernie5_5`, `maxwell-moe`, `laguna`, `mimo2`, `step35`, `hy_v3`, `qwen35moe`, `qwen3vlmoe`, `minimax-m2`, `cohere2moe`, `grok`, `clover_moe`, `kimi-k3`, `kimi-k31`, `arctic`, `mistral4`, `deepseek32`, `glm-dsa`, `mistral-large4`, `dots3note`, `glm5-next`, `hy_v4`, `hy_v4_flash`, `minimax-01`, `minimax-m3`, `deepseek4`, `deepseek41`, `qwen4exp`, `xing4_0`, `graniteswitch`, `raon1`, `nemotron_h`, `nemotron_h_moe`, `plamo2`, `pangu-embedded`, `aion`, `quark`, `nemochonk`, `dory2`

`t5` is an encoder-decoder (`src/llm/t5.ail`): the prompt goes through the encoder once,
then the decoder makes the tokens from `decoder_start_token_id`, with cross-attention
and relative position buckets; on the CPU, greedy or sampled, not the server yet.

Layers of their own sizes (`src/llm/vheads.ail`): OpenELM's and DeciLM's per-layer
`head_count` and `head_count_kv` arrays and per-layer `feed_forward_length`, every layer run
with the most query heads any has (the KV heads repeated, the missing heads zeros, cut
before the output projection). BitNet's ternary TQ2_0 matrices run in place on AIL's
`rows_tq2_0`; TQ1_0 ones (`src/llm/bitnet.ail`) become TQ2_0 at load, value for value, and run there too; PTQ1_0 ones (28 bytes for 128 weights) become Q4_0; its `attn_sub_norm` and
`ffn_sub_norm` come before the output and down projections. Nanbeige's
`num_loops` (`src/llm/nanbeige.ail`) runs the layers again, the final norm between loops;
Apertus's xIELU (`src/llm/apertus.ail`) takes its four numbers per layer from the file.
`gptj` (GPT-J) has no graph in llama.cpp and no class in its converter, only the name and
the tensor names: `tools/gptj_gguf.py HF_DIR --outfile OUT.gguf` adds the class to
llama.cpp's converter, and the decoder runs it as metadata says (LayerNorm with biases,
attention and MLP from the same norm, rotation of `rotary_dim` features in adjacent pairs,
llama.cpp's normal rotation, a biased head). Checked against transformers' GPTJForCausalLM
in float64 on two random checkpoints (64 wide, 4 layers, rotation of 8 of 16, GPT-J's
tokenizer; cloud x86-64): the prompt ids equal, 32 greedy tokens equal on two prompts (down
to a reference margin of 0.0009), first logits within 0.0016 (F32) and 0.0035 (F16), within
0.0001 with `--kv f64`.

`nemotron_h` (Nemotron-H) puts one part in each layer, read through the layer's one RMS norm
into the residual: a Mamba 2 mixer, attention without positions, or an MLP of squared ReLU
with no gate (llama.cpp's `src/models/nemotron-h.cpp`; the file's `head_count_kv` and
`feed_forward_length` per layer say which). The mixers run as Mamba 2's (`src/llm/ssm.ail`),
the other two as lone layers (`src/llm/lone.ail`). Checked on two random checkpoints from
transformers' NemotronHForCausalLM (64 wide, pattern `M*-M-*`, 8 mixer heads in 2 groups,
written by llama.cpp's `convert_hf_to_gguf.py`; cloud x86-64): against transformers in
float64, the prompt ids equal, 32 greedy tokens equal on two prompts (down to a reference
margin of 0.0011) in passes and with `--stepwise`, first logits within 0.0006 (F32) and 0.0052
(F16), within 0.0000013 with `--kv f64`; 32 tokens equal llama.cpp's on both prompts.

`nemotron_h_moe` (Nemotron-H MoE, Nemotron 3) has experts in place of the MLPs: the router's
sigmoid with `exp_probs_b` picks them, their weights normalized and scaled as the file says;
experts and the shared expert have no gate (`relu(up)^2`, `MOE_RELU_SQR` in
`src/llm/moe.ail`, which reads each expert's up matrix as its gate), and a file with
`moe_latent_size` runs the experts in the latent (`ffn_latent_down`, `ffn_latent_up`), the
router and shared expert on the full width. Checked the same way on three random checkpoints
(pattern `ME*EME`, 8 experts, 2 used, one shared; one with a latent of 32): against
transformers in float64 (`experts_implementation="eager"`), 32 greedy tokens equal on two
prompts each (passes and `--stepwise`, reference margin down to 0.0006), first logits within
0.00036 (F32) and 0.0032 (F16), within 0.0000016 with `--kv f64`; 32 tokens equal
llama.cpp's. On a Q8_0 copy the tokens part from llama.cpp's at near ties (the random
checkpoints' margins are a few hundredths).

## Embeddings (6)

`bert`, `nomic-bert`, `jina-bert-v2`, `modern-bert`, `t5encoder`, `gemma-embedding`

`ail-llm embed FILE.gguf TEXT` (`src/llm/enc.ail`, `src/llm/embed.ail`; the WordPiece
tokenizer in `src/llm/tok_wpm.ail`) prints the pooled, normalized vector as
`llama-embedding` does, pooling and dense projections from the metadata
([USAGE.md](USAGE.md#embeddings)).

## Encoders and embedding models, not yet (7)

`clip`, `nomic-bert-moe`, `neo-bert`, `jina-bert-v3`, `eurobert`, `gemma-embedding2`, `llama-embed`

## Mixture of experts, not yet (1)

`llada-moe`

## Speech and audio models (8)

`wavtokenizer-dec`, `qwen3tts`, `pockettts`, `moshi`, `zonos3`, `kokoro`, `cohere_asr_v2`, `tiny-voca`

`tiny-voca` is the phoneme encoder of a speech model (attention both ways, no text out).

## Diffusion language models (4)

`dream`, `llada`, `llada-moe`, `rnd1`

These run through `ail-llm diffuse` (`src/llm/diffuse.ail`, [USAGE.md](USAGE.md#diffusion-models-diffuse)),
as llama.cpp's `llama-diffusion-cli`: the file's `attention.causal` false makes every token of
a pass attend to every position (`Config.noncausal`), the plain run refuses such a file, and
`diffuse` refuses a causal one. Their layers are those of the decoders they come from, told
apart by llama.cpp's lists: Dream Qwen 2's, LLaDA Llama's (normal rotation), LLaDA-MoE a
mixture with a query and key norm a head and softmax weights left as they are, RND1 Qwen 3
MoE's (weights normalized).

Checked (cloud x86-64) on random checkpoints of each (3 layers, 64 wide, 131k tokens; LLaDA-MoE
157k, 8 experts, 2 used), converted by llama.cpp's converter (`conversion/dream.py`,
`llada.py`, `qwen.py`) to F32: one step with `--top-k 1` (every masked position's top
token) equals transformers' in double precision over the same prompt and masks, with an
all-zero attention mask (27 of 27 positions each; the same pass causal differs by 14 to 15
in the logits). Against `llama-diffusion-cli` with a seed, the text is the same in 91 of 94
runs: the four models, both schedules (`--diffusion-eps 0.001`, `--diffusion-block-length
16`), the five algorithms, two seeds and two prompts at the default sampler (80 runs, 77 the
same), and 14 more with Gumbel noise, `--temp 0`, other top-k, top-p and temperatures and
longer texts (all the same). The three others part at near ties: the draw falls between
two candidates of nearly equal probability, or two candidates of nearly equal logits swap
places in the top-k order (logits within 9e-4 of llama.cpp's, whose attention without a cache
takes the keys and values in half precision, as the cache here does by default). On Q8_0
copies the text parts from llama.cpp's after a few steps, as the plain text path's tokens do on
these random checkpoints.

Before 2027-01-02, release 0.1.0 included, a text of 32 positions or more ran as if the attention were
causal: its passes took the tiles of a prompt's pass. `a_text_pass_sees_every_position` checks it now.

On the GPU (`diffuse --gpu-token hyb`, `src/llm/ghyb_diff.ail`) two random files of each of the four kinds (`tools/gpu_kinds.sh`)
gave the CPU's ids on a short and a long prompt: 320 positions, 8 steps, the default sampler (software Vulkan; no real file yet).

## Draft heads (3)

`eagle3`, `dflash` and `gemma4-assistant` are not models on their own: they draft for
their main model through `--helper` ([USAGE](USAGE.md), "A helper model drafts").
`dflash` runs the plain DFlash graph only; its DSpark, DFlash2 and LiliCorr variants are
refused.

## Decision models (4)

`clef` answers the questions of a request in one pass and writes no text
(`ail-llm decide`, or `serve` answering `POST /v1/systemone`, [USAGE](USAGE.md#decision-models-decide)): its Qwen 3.5 backbone runs as
`qwen35`, and its joint head (`src/llm/decide.ail`) scores each option. A plain run of a
decision file is refused. Checked against llama-server's `/v1/systemone` with
ggml-org's Clef-Flash Q4_K_M (cloud x86-64): the same prompt tokens (381 and 253) and every
probability within 0.0008 of llama.cpp's, the same choices.

`vllm-decision2` (vLLM Semantic Router's Decision 2.0) runs its Qwen 3 backbone as `qwen3`,
a prompt a question, and scores each option from its last token and the question's. Checked
against llama-server with Decision-2.0-Kai-0.6B converted by llama.cpp's
`convert_hf_to_gguf.py` (Q8_0; the published GGUFs are an older layout llama.cpp does not
load): the model's nine valid validation cases give the same answers, choices and token
counts, probabilities within 0.008 and expected scores within 0.023; llama.cpp's own
f16 and f32 caches differ by a third of that, ail-llm's f64 sits beyond its f32 one.
The tenth case is refused with llama.cpp's message.

`clef-omni` (Cloudflare's Clef Omni, 30B with 3B active) puts the same head on a Qwen 3 VL
mixture of experts, run as `qwen3vlmoe`; text requests only, its audio, image and video
input (llama.cpp's mmproj) not yet. No published GGUF fits the machine, so
`tools/tiny_clef.py` puts a random Clef head on a `tools/tiny_gguf.py qwen3vlmoe` backbone
with Clef-Flash's tokenizer and template: two seeds, both requests, the same tokens and
answers as llama-server, every probability and score within 0.0003.

`clef2` (Cloudflare's Clef 2, 256 experts using 8) puts it on Qwen4-Exp, run as `qwen4exp`
(`src/llm/q4x.ail`); text requests only. The block picker's keys stay whole here, where text
generation rounds them to half precision with the rest of the cache: a decision pass keeps
none, and llama.cpp's graph for it has no memory. The published files start at 33 GB, so the
check is the tiny random Qwen4-Exp checkpoint of the table below with new random weights
(PLE rows of 8, `ple_key` 64 by 32) and Clef 2's own tokenizer and template (read from the
first 30 MB of ggml-org's file), with a random head from `tools/tiny_clef.py`: two seeds, both
requests, the same tokens (329 and 247) and answers as llama-server, every probability and
score within 0.000001 (0.00002 with `--kv f64`), the same with `--act 8`.

Nine more kinds are text models whose answer is one label (`src/llm/decide_lab.ail`): OpenJev,
Granite Switch, Nimble, pplx-decider, vLLM D3, Lev, H2O Lightning, LFM2 D1 and Kev. Checked
against llama-server with ggml-org's tiny random test file of each kind, three requests a
file: the same prompt tokens and answers for the unquantized copies, every probability and
score within 0.00002 by default and with `--kv f64`. The Q4_0 files as published are
within 0.052, and in four of the 27 requests one question names another option than llama.cpp's where
the random weights leave two within that distance (8-bit rounding differs between the two
programs). No real weights of these kinds were run. `serve` gives the answers of `decide`.

## Checked on the PC

| model | architecture | weights | result |
|---|---|---|---|
| Llama 3.2 1B Instruct | `llama` | Q4_K_M | all match |
| SmolLM2 1.7B Instruct | `llama` | Q4_K_M | all match |
| Falcon3 1B Instruct | `llama` | Q4_K_M | all match |
| DeepSeek-R1-Distill-Qwen 1.5B | `qwen2` | Q4_K_M | all match |
| Qwen2.5-Coder 1.5B Instruct | `qwen2` | Q4_K_M | all match |
| Qwen3 1.7B | `qwen3` | Q4_K_M | all match |
| Qwen 1.8B Chat | `qwen` | Q4_K_M | all match |
| Gemma 2 2B it | `gemma2` | Q4_K_M | all match |
| Gemma 3 1B it | `gemma3` | Q4_K_M with Q5_0 | all match |
| GPT-2 124M | `gpt2` | F16, Q8_0 | all match |
| Pythia 160M, 410M | `gptneox` | F16, Q8_0 | all match |
| StableLM 2 1.6B | `stablelm` | Q4_K_M | all match |
| BLOOM 560M | `bloom` | Q8_0 | all match |
| OLMo 1B 0724 | `olmo` | Q4_K_M | all match |
| InternLM 2.5 1.8B Chat | `internlm2` | Q4_K_M | all match |
| MiniCPM 2B dpo | `minicpm` | Q4_K_M | all match |
| Phi-4-mini Instruct | `phi3` | Q4_K_M | all match |
| ERNIE 4.5 0.3B PT | `ernie4_5` | Q8_0 | all match |
| Hunyuan 0.5B Instruct | `hunyuan-dense` | Q4_K_M | all match |
| Jais family 590M chat | `jais` | Q4_K_M | all match |
| Gemma 1.1 2B it | `gemma` | Q4_K_M | all match |
| EXAONE 3.5 2.4B Instruct | `exaone` | Q4_K_M | all match |
| Phi-2 | `phi2` | Q4_K_M | all match (one near tie) |
| StarCoder2 3B | `starcoder2` | Q4_K_M | all match |
| Granite 3.1 1B A400M Instruct | `granitemoe` | Q4_K_M | all match |
| TinyMixtral 4x248M MoE | `llama` with experts | Q8_0 | all match |
| OLMoE 1B-7B 0924 Instruct | `olmoe` | Q4_K_M | all match |
| Qwen1.5-MoE A2.7B Chat | `qwen2moe` | Q4_K_M with Q5_0 experts | all match |
| gpt-oss 20B | `gpt-oss` | MXFP4 experts, Q8_0 | all match |
| DeepSeek-V2-Lite Chat | `deepseek2` | Q4_K_M with Q5_0 experts | all match |
| Qwen3 30B A3B | `qwen3moe` | Q4_K_M | text equals llama.cpp's (no reference: too big) |

Pythia (`gptneox`) matches exactly with `--kv f64`; with the default cache it leaves the
reference only at near ties (`F16_REL` in `tools/check.py`), where llama.cpp's own f32-cache
run picks the other token too.

## Checked in the cloud (x86-64)

`./run.sh check` for `t5`: the ids against `llama-tokenize` and greedy tokens against
`tools/ref/t5_ref.py`, and the greedy tokens against llama.cpp's `llama-simple` on three
prompts. `./run.sh embedcheck` for the encoders, three texts each: the ids against
`llama-tokenize`, and the vectors against `llama-embedding` twice: on the file itself
(`embed` rounding the products' inputs as llama.cpp does), and with `--exact` against
llama.cpp on the same weights written out as F32 (`llama-quantize --allow-requantize`),
which checks the graph without the rounding (USAGE.md, Embeddings). For `rwkv6`, `rwkv7`,
`arwkv7` and `rwkv6qwen2`, `tools/check.py` with `LLAMA_TOKENIZE`: the ids against `llama-tokenize` and
greedy tokens against `tools/ref/rwkv_ref.py`, and 32 greedy tokens against llama.cpp's.

| model | architecture | weights | result |
|---|---|---|---|
| Flan-T5 small | `t5` | Q8_0 | all match; greedy tokens equal llama.cpp's on 3 prompts |
| all-MiniLM-L6-v2 | `bert` | F16 | cos 0.9999998 or more |
| all-MiniLM-L6-v2 | `bert` | Q8_0 | F32 weights: cos 0.9999999 or more; on the file 0.99980 to 0.99993 |
| bge-small-en-v1.5 | `bert` | Q8_0 | F32 weights: cos 1.0000000; on the file 0.99986 to 0.99991 |
| jina-embeddings-v2-small-en | `jina-bert-v2` | Q8_0 | F32 weights: cos 1.0000000; on the file 0.99998 or more |
| nomic-embed-text-v1.5 | `nomic-bert` | Q8_0 | F32 weights: cos 1.0000000; on the file 0.99973 to 0.99980 |
| gte-modernbert-base | `modern-bert` | Q8_0 | F32 weights: cos 1.0000000; on the file 0.99981 to 0.99990 |
| embeddinggemma-300m | `gemma-embedding` | Q8_0 | F32 weights: cos 1.0000000; on the file 0.99955 to 0.99967 |
| T5 base encoder | `t5encoder` | Q8_0 | equals `tools/ref/t5_ref.py`'s encoder (cos 0.99999998 or more a token, `--exact`); llama-embedding differs (below) |
| RWKV7 G1 0.1B | `rwkv7` | Q8_0 | all match; 32 greedy tokens and the ids equal llama.cpp's |
| RWKV-v7 0.1B World v3 | `rwkv7` | F16 | all match; 32 greedy tokens equal llama.cpp's |
| RWKV-v6 World v2.1 1.6B | `rwkv6` | Q8_0 | all match; the ids equal llama-tokenize's; 32 greedy tokens equal llama.cpp's on 2 of 4 prompts, and on the other 2 llama.cpp leaves the reference at a near tie (margins 0.071, 0.009) where ail follows it |
| ARWKV-R1 1B5 | `arwkv7` | Q4_K_M | all match; the ids equal llama-tokenize's; 32 greedy tokens equal llama.cpp's |
| QRWKV6 7B Instruct (Q2_K, mradermacher) | `rwkv6qwen2` | Q2_K | cloud x86-64: `tools/check.py` all match; 32 greedy tokens equal llama.cpp's on "The capital of France is"; on "def fibonacci(n):" they part at line 4, and with `--act 8` (8-bit inputs, as llama.cpp rounds them) all 32 equal |
| tiny random QRWKV (64 wide, 4 to 2 key heads, written by a script from llama.cpp's tensor names) | `rwkv6qwen2` | F32, Q8_0 | cloud x86-64: all match; 32 greedy tokens equal llama.cpp's on 2 prompts (F32) |

On a Q8_0 file the products' rounded inputs flip at block boundaries with any difference
in the last bit of single precision, which `embed` (double precision) cannot follow, so
the file's own vectors land within about 5e-4 of llama-embedding's in cosine; its own
vectors move by as much between its flash-attention settings. llama-embedding runs a
`t5encoder` file through the decoder path, where the attention is causal unless the file
says `attention.causal = false`, so its token vectors are those of a causal encoder;
`embed` attends both ways, as T5's encoder does (and as llama.cpp's `t5` encoder does).

### Encoders and T5 on the GPU (`--gpu-layers exact`)

`src/llm/genc.ail`: every Q8_0 and Q4_0 product of the encoder layers, the dense projections
after the pooling, T5's cross keys and values, and T5's decoder steps (self- and
cross-attention projections, MLP) go to the device as AIL's integer block kernels and its
binary64 `fold`, every token of a layer (every text of a call) in one `run_all`; norms,
attention and activations stay on the CPU. Checked on Mesa's software Vulkan device
(lavapipe, llvmpipe 25.2.8) in the cloud container with AIL 13ea0082: the printed vectors
(`--raw`, three texts in one call, `--pooling none` too) are byte for byte those of the CPU,
in llama.cpp's rounding and with `--exact`, and the CPU's are those of the branch before it
(the texts now share each product); T5's `CHECK_EXTRA="--gpu-layers exact" ./run.sh check` is
"all match". So `embedcheck` gives the CPU's numbers (table above). lavapipe runs the kernels
on the CPU, so its times say nothing; Metal (Mac) and CUDA or Vulkan (PC) are not checked yet.

| model | architecture | weights | on the device | GPU equals CPU |
|---|---|---|---|---|
| Flan-T5 small | `t5` | Q8_0, F16 head | 144 of 145 matrices (the F16 head on the CPU) | yes, tokens and every product |
| all-MiniLM-L6-v2 | `bert` | Q8_0 | 36 of 36 | yes, same bits |
| all-MiniLM-L6-v2 | `bert` | F16 | none (no exact F16 product in std.gpu) | yes (the CPU's path) |
| bge-small-en-v1.5 | `bert` | Q8_0 | 72 of 72 | yes, same bits |
| jina-embeddings-v2-small-en | `jina-bert-v2` | Q8_0 | 28 of 28 | yes, same bits |
| nomic-embed-text-v1.5 | `nomic-bert` | Q8_0 | 84 of 84 | yes, same bits |
| gte-modernbert-base | `modern-bert` | Q8_0 | 132 of 132 | yes, same bits |
| embeddinggemma-300m | `gemma-embedding` | Q8_0 | 170 of 170 (with `dense_2`, `dense_3`) | yes, same bits |
| T5 base encoder | `t5encoder` | Q8_0 | 72 of 72 | yes, same bits |

### State-space models (Mamba and its hybrids)

`tools/check.py` against `tools/ref/gguf_ref.py` with `tools/ref/ssm_ref.py` ("all match"
with `--kv f64` and the default cache, the ids against `llama-tokenize`), then the first
32 greedy tokens of the check prompts and one more against llama.cpp. On a Q8_0 file
llama.cpp rounds the products' inputs to 8 bits, and where its top two tokens are close
(Granite 4.0 H's first token after `fn main()`, margin 0.09) it picks the other one; on the
same weights written out as F32 (`llama-quantize --allow-requantize`) every token is equal.

| model | architecture | weights | where | result |
|---|---|---|---|---|
| Mamba 130M (mradermacher/mamba-130m-hf-GGUF) | `mamba` | F16 | cloud x86-64 | all match; 32 tokens equal llama.cpp's on 4 prompts; `trace` all match |
| Mamba 2 130M (rpatel622/mamba2-130m-hf-Q8_0-GGUF) | `mamba2` | Q8_0 | cloud x86-64 | all match; 32 tokens equal llama.cpp's on the F32 copy (4 prompts), near ties on the file |
| Granite 4.0 H 350M (ibm-granite/granite-4.0-h-350m-GGUF) | `granitehybrid` | Q8_0 | cloud x86-64 | all match; 32 tokens equal llama.cpp's on the F32 copy (4 prompts), near ties on the file |
| Falcon-H1 0.5B Instruct (ggml-org/Falcon-H1-0.5B-Instruct-Q8_0-GGUF) | `falcon-h1` | Q8_0 | cloud x86-64 | all match; 32 tokens equal llama.cpp's on 4 prompts |
| Jamba 900M v0.13 (bartowski/pszemraj_jamba-900M-v0.13-KIx2-GGUF) | `jamba` | Q8_0 | cloud x86-64 | all match; 32 tokens equal llama.cpp's on the F32 copy (4 prompts), near ties on the file |
| PLaMo 2 1B (mmnga/plamo-2-1b-gguf) | `plamo2` | Q8_0 | cloud x86-64 | 32 tokens equal llama.cpp's on the F32 copy (4 prompts, English, code and Japanese, also `--stepwise`), prompt ids equal `llama-tokenize`'s; llama.cpp prints only `&` on the Q8_0 file (and on a Q8_0 it makes from the F32 copy), where this runs it to the same text as the F32 copy |
| openPangu-Embedded 1B V1.1 (noctrex/openPangu-Embedded-1B-V1.1-GGUF) | `pangu-embedded` | Q4_K_M | cloud x86-64 | all match (3 prompts), prompt ids equal `llama-tokenize`'s |

PLaMo 2's mixer (`Ssm.heads` in `src/llm/ssm.ail`) is Mamba's projections around Mamba-2's
scan: each head's gate and input from the input projection, the convolution of the inputs
(no bias), B, C and the time step's input from `ssm_x` each through its RMSNorm, one time step
a head from `ssm_dt`, the scan with one decay and `D` a head and one group, then each head's
gate. Its layers norm the mixer's and the MLP's outputs again (`post_attention_norm`,
`post_ffw_norm`); its attention layers are plain ones (fused QKV, a query norm a head). The
GPU's recurrent layers (`--gpu-layers exact`) refuse it.

openPangu-Embedded is a llama-style decoder for devices (biases on the query, key, value and
output projections, NEOX RoPE, a SentencePiece tokenizer), not an embedding model; it runs on the
plain decoder path.

### On the GPU: the recurrent layers

`--gpu-token hyb` ([USAGE.md](USAGE.md#recurrent-and-hybrid-models-on-the-gpu)) runs these models whole on the GPU in single
precision, prompts in passes of up to 256 tokens. Checked on a cloud x86-64 box with Mesa's lavapipe (`AIL_GPU_VK_SPLIT=1`,
correctness only), greedy tokens against the CPU's exact mode after a prompt of about 10 tokens (24 written) and one of 200 to
300 (16 written):

| model | architecture | weights | tokens equal the CPU's |
|---|---|---|---|
| Granite 4.0 H 350M | `granitehybrid` | Q4_K_M | yes, both |
| Falcon-H1 0.5B Instruct | `falcon-h1` | Q4_K_M | yes, both |
| LFM2 350M | `lfm2` | Q4_K_M | yes, both |
| Mamba 130M | `mamba` | Q4_K_M | yes, both |
| RWKV-v7 World 191M | `rwkv7` | Q4_K_M | yes, both |
| Granite 4.0 H Tiny (64 experts) | `granitehybrid` | Q4_K_M | yes, both |
| ZAYA1 8B (16 experts) | `zaya1` | Q4_K_M | yes, both (16 tokens) |
| RWKV 6 World 1.6B | `rwkv6` | Q4_K_M | yes, both |
| ARWKV R1 1.5B | `arwkv7` | Q4_K_M | yes, both |
| Mamba-2 130M | `mamba2` | Q8_0 | yes, both |
| MiniCPM3 4B (latent attention) | `minicpm3` | Q4_K_M | yes, both |
| LFM3 1.7B | `lfm3` | Q4_K_M | yes, both |
| Spark-X 2.5 4B | `spark2_5` | Q4_K_M | yes, both |
| K2-Horizon 3.7B | `k2-horizon` | Q4_K_M | yes, both |
| Nanbeige 4.3 3B | `nanbeige` | Q4_K_M | yes, both |
| Qwen 3.5 0.8B | `qwen35` | Q4_K_M | yes, both |
| GigaChat 3.1 10B-A1.8B (latent attention, 64 experts) | `deepseek2` | Q4_K_M | yes, both |
| made by `tools/tiny_gguf.py`, random weights, latent attention and experts in groups | `deepseek2` | F32 | yes, both |
| Hunyuan 0.5B Instruct | `hunyuan-dense` | Q4_K_M | yes, both |
| OpenELM 270M Instruct (head counts a layer) | `openelm` | Q4_K_M | yes, both |
| made by `tools/tiny_gguf.py`, random weights, 16 tokens each | `hunyuan-dense`, `hunyuan_vl`, `maincoder`, `mpt`, `olmo`, `openelm`, `deci`, `chameleon`, `sensenova_u1`, `muse-glimmer`, with experts `dbrx`, `bailingmoe2`, `hunyuan-moe`, `flint`, `laguna`, `mimo2` | F32 | yes, both |
| the same, experts of their own kinds | `grok`, `arctic`, `llama4`, `cohere2moe`, `phimoe`, `grovemoe`, `maion-coder`, `step35`, `nemotron_h_moe` | F32 | yes, both |
| made by `tools/tiny_gguf.py`, random weights, 8 experts with a gated shared one | `qwen35moe`, `qwen3next` | F32 | yes, both |
| made by `tools/tiny_gguf.py`, random weights, with the n-gram products in one matrix and apart (`--apart`) | `qwen4exp` | F32 | yes, both |
| made by `tools/tiny_gguf.py`, random weights, 8 experts | `inkling2` | F32 | yes, both, five files |
| the same, two layers run three times, its keys and values in single precision | `inkling2_loop` | F32 | yes, both, five files |
| PLaMo 2 1B (Mamba mixers with heads), PLaMo 3 Translate 0.8B | `plamo2`, `plamo3` | Q4_K_M | yes, both |
| Jamba 0.9B (H1024 L12) | `jamba` | Q4_K_M | yes, both |
| BitNet b1.58 Large; BitNet b1.58 2B-4T (ternary weights) | `bitnet` | Q4_K_M; TQ2_0 | yes, both |
| Quark 150M | `quark` | Q4_K_M | yes, both |
| made by `tools/gpu_kinds.sh`, random weights, two files and two prompts each | `bailingmoe3`, `beam`, `bienenelfe1`, `aion`, `deepseek4`, `deepseek41`, `dots3note`, `ergo`, `ernie5_5`, `glm5-next`, `graniteswitch`, `hrm_text`, `hy_v4_flash`, `kimi-linear`, `maple`, `maxwell-moe`, `minimax-01`, `mistral-large4`, `muse-spark`, `nemochonk`, `quokka`, `raon1`, `raon1nano`, `ricursive`, `sensenova_loop`, `talkie`, `xing4_0` | F32 | yes, both |
| Metis 1.6 Praxis (128 experts, 2 passes of 12 layers) | `metis16` | Q4_K_M | yes, both |
| made by `tools/gpu_kinds.sh -s "1 2 3"`, random weights, three files and two prompts each | `metis16`, `olala` | F32 | yes, all |
| two files and two prompts each, as above | `deepseek32`, `kimi-k3`, `glm-dsa`, `hy_v4`, `kimi-k31`, `mallard`, `minimax-m3` | F32 | 1 and 2 of 4 texts, the others 3 of 4; why: below |
| made by `tools/tiny_gguf.py`, random weights | `nemotron_h`, `rwkv6`, Falcon Mamba (`mamba`), `granitehybrid` and `lfm2moe` with 8 experts | F32, the experts also Q8_0 and Q4_0 | yes, both |

Where a text of the last kinds parts, two tokens were within about 0.02 of each other, or a pick of the indexer or the router was. The cause
is half precision: the GPU keeps keys, values and the matrices that latent attention makes them with in it. The same files with all of
these in single precision (a trial, 25 positions of a long prompt's text each) gave logits within 0.00003 of the CPU's for `deepseek32`,
`glm-dsa`, `hy_v4` and `minimax-m3` and within 0.002 for `kimi-k31`, and every token was the CPU's. Not proven that way: `kimi-k3`, whose
trial did not run (its largest difference in half precision was 0.12), and `mallard`, which rounds its keys to 8 bits itself, where the
last bit of a sum decides a step (3.1 at most, one token of 50).

On an Apple M2 (2027-01-01, a quiet machine, medians of three rounds, 128 tokens written, Q4_K_M, the CPU's ids in every row), tokens
a second, prompt and writing, before a token's attention was spread over more threadgroups (`src/llm/ghyb_attp.ail`):

| model | prompt | GPU | our CPU | llama.cpp (Metal) |
|---|---|---|---|---|
| LFM2 1.2B | 73 | 676, 98.3 | 272, 55.4 | 850, 109.2 |
| LFM2 1.2B | 866 | 967, 91.7 | 307, 54.0 | 1,125, 105.1 |
| Qwen 3.5 0.8B | 70 | 864, 99.0 | 310, 81.7 | 1,148, 103.4 |
| Qwen 3.5 0.8B | 856 | 1,446, 88.4 | 370, 68.5 | 1,671, 102.2 |
| Falcon-H1 0.5B | 79 | 767, 96.7 | 441, 109.9 | 958, 85.3 |
| Falcon-H1 0.5B | 937 | 1,265, 67.7 | 404, 90.0 | 1,212, 83.7 |

`tools/hybcheck.py` compares a model with the CPU on a short prompt, one longer than a pass, four follow-up requests to
`serve`, and (`--long`) a prompt past the first 4,096 positions.

The rest of this section is about `--gpu-layers exact`.

`--gpu-layers exact` on these models runs each recurrent layer's state update on the GPU
(`src/llm/grec.ail`, [USAGE.md](USAGE.md)): Mamba's and Mamba 2's convolution, selective scan,
gate and grouped norm (`mamba`, `mamba2`, `granitehybrid`, `falcon-h1`, `jamba`), LFM2's short
convolution (`lfm2`, `lfm2moe`), the gated delta net's convolution, L2 norms, delta rule and
gated norm (`qwen3next`, `qwen35`; `kimi-linear`'s with a decay per key feature and a sigmoid gate)
and RWKV's wkv (`rwkv6`, `rwkv7`, `arwkv7`; `rwkv6qwen2`'s gated linear attention), each layer's
state kept on the device between tokens, in software binary64 with the CPU's bits. The
products go through the generic GPU products (`gprod.ail`); RWKV's (every matrix of the time mix,
its LoRAs, and the channel mix or ARWKV 7's MLP) in stages of one `run_all` each a token
(`grwkv.ail`).
Checked on the cloud x86-64 box with Mesa's lavapipe (Vulkan on the CPU, `AIL_GPU=vulkan`):
32 greedy tokens of two prompts ("The capital of France is", "def fibonacci(n):") with and
without the option, drafts on (passes of up to 4 tokens and their rewinds); `tools/check.py`
with `CHECK_EXTRA="--gpu-layers exact"` against the NumPy reference; `tools/trace.py` with
`--serve-arg --gpu-layers --serve-arg exact` (the engine's prefix reuse against fresh CPU runs).

| model | architecture | weights | GPU tokens equal the CPU's | `check.py` with the option |
|---|---|---|---|---|
| Mamba 130M | `mamba` | F16 | yes, 2 prompts | - |
| Mamba 2 130M | `mamba2` | Q8_0 | yes, 2 prompts | all match; `trace` all match |
| Granite 4.0 H 350M | `granitehybrid` | Q8_0 | yes, 2 prompts | all match |
| Falcon-H1 0.5B Instruct | `falcon-h1` | Q8_0 | yes, 2 prompts | - |
| Jamba 900M v0.13 | `jamba` | Q8_0 | yes, 2 prompts | - |
| RWKV 7 G1 0.1B | `rwkv7` | Q8_0 | yes, 2 prompts; with the products, 168 of 168 matrices | all match; `trace` all match |
| RWKV-v7 0.1B World v3 | `rwkv7` | F16 | yes, 2 prompts; with the products, 168 of 168 matrices (float kernel) | all match; `trace` all match |
| RWKV 6 World 1.6B | `rwkv6` | Q8_0 | yes, 2 prompts; with the products, 384 of 384 matrices | `trace` all match (`check.py` all match on the CPU) |
| ARWKV R1 1.5B | `arwkv7` | Q4_K_M | yes, 2 prompts (16 tokens); with the products, 364 of 364 matrices | - (`check.py` all match on the CPU) |
| LFM2 350M | `lfm2` | Q8_0 | yes, 2 prompts | all match; `trace` all match |
| Qwen 3.5 0.8B | `qwen35` | Q8_0 | yes, 2 prompts | all match |
| Qwen3-Next 70M TinyStories (converted) | `qwen3next` | F16, Q8_0, Q4_K_M | yes, 2 prompts each (F16: the 6 recurrent layers only; F16 products stay on the CPU) | Q8_0, Q4_K_M: all match, also with `--gpu-moe exact` |
| LFM2-8B-A1B | `lfm2moe` | Q4_K_M | yes, 2 prompts (18 short convolutions, 66 products) | - (the box's 15 GB; `--gpu-moe exact` alone also equal; both options together run out of memory on lavapipe, which keeps the device copy in RAM) |
| QRWKV6 7B Instruct | `rwkv6qwen2` | Q2_K | yes, 2 prompts (28 layers' gated linear attention); with the products (448 of 448 matrices), 1 prompt | - (`check.py` all match on the CPU) |
| tiny random QRWKV | `rwkv6qwen2` | F32, Q8_0 | yes, 2 prompts; with the products, 48 of 48 matrices | all match |
| tiny random Kimi Linear (64 wide, written by `convert_hf_to_gguf.py` from a random checkpoint) | `kimi-linear` | Q8_0, Q4_K_M | yes, 2 prompts each, also with `--gpu-moe exact` | Q8_0: all match with `--gpu-layers exact --gpu-moe exact` |

The Qwen3-Next 70M checkpoint converts with this llama.cpp's `convert_hf_to_gguf.py --no-mtp`
(without the flag the conversion fails on its multi-token-prediction layer).
RWKV's products on the GPU (`grwkv.ail`, 2026-12-08) were checked on cloud x86-64 with lavapipe
on the rows above that name the matrices: 32 greedy tokens (16 for ARWKV) of both prompts with and
without the option, and the same with `check.py` and `trace` where the row says so. RWKV plans
no drafts (`spec.ail`), so its passes are the prompt's and `serve`'s reuse.

### On the GPU: Gemma 4

`--gpu-token gem` ([USAGE.md](USAGE.md#gemma-4-on-the-gpu)) runs Gemma 4's decoders whole on the GPU in single
precision. Checked as the recurrent layers above (lavapipe, `AIL_GPU_VK_SPLIT=1`, `tools/hybcheck.py --form gem`), greedy tokens
against the CPU's exact mode:

| model | weights | tokens equal the CPU's |
|---|---|---|
| Gemma 4 E2B it | Q4_K_M | short prompt, one longer than a pass, four requests to `serve` |
| Gemma 3n E2B it | Q4_K_M | short prompt (16 tokens), one of 900 characters (16 tokens) |
| made by `tools/tiny_gguf.py gemma4`, random weights, a window of 24 | F32 | short prompt, one longer than a pass, one past the first 4,096 positions, four requests to `serve` |
| the same with 8 experts (`--moe`) | F32 | short prompt, one of 900 characters (16 tokens) |

The small model's logits after 20 to 300 tokens are within 0.00002 of the CPU's, as a share of the largest.

### Hybrids (LFM2, Qwen3-Next, Kimi Linear)

Each against `tools/ref/gguf_ref.py` (`tools/check.py`: "all match" with `--kv f64` and the
default cache), the ids against `llama-tokenize` (`tools/tokcheck.py`, 60 texts), and the
first 32 greedy tokens of a short prompt against llama.cpp's `llama-simple` (master of
2026-12-06). The models marked converted have no small official GGUF: converted from Hugging Face
with llama.cpp's `convert_hf_to_gguf.py`.

| model | architecture | weights | where | result |
|---|---|---|---|---|
| LFM2 350M (LiquidAI/LFM2-350M-GGUF) | `lfm2` | Q8_0 | cloud x86-64 | all match; ids and 32 tokens equal llama.cpp's; `trace` all match |
| LFM2 700M (LiquidAI/LFM2-700M-GGUF) | `lfm2` | Q4_K_M | cloud x86-64 | all match; 32 tokens equal llama.cpp's |
| LFM2.5 230M (LiquidAI/LFM2.5-230M-GGUF) | `lfm2` | Q4_K_M | cloud x86-64 | all match; ids equal llama.cpp's; 32 tokens equal on one prompt, on another llama.cpp leaves the reference at a near tie (margin 0.089) where ail-llm keeps to it |
| Qwen3-Next 70M TinyStories (theo77186, converted) | `qwen3next` | F16 | cloud x86-64 | all match; ids and 32 tokens equal llama.cpp's; `trace` all match |
| tiny-random/lfm2-moe (random weights, converted) | `lfm2moe` | F16 | cloud x86-64 | all match; ids and 32 tokens equal llama.cpp's |
| LFM2-8B-A1B (LiquidAI/LFM2-8B-A1B-GGUF) | `lfm2moe` | Q4_K_M | cloud x86-64 | all match (the third prompt's reference run by hand, `check.py`'s ran out of memory); 32 tokens equal llama.cpp's on "The capital of France is"; on "def fibonacci(n):" llama.cpp leaves the reference at a near tie (margin 0.18) where ail-llm keeps to it |
| Qwen3-Next 70M TinyStories (converted, then `llama-quantize`) | `qwen3next` | Q8_0, Q4_K_M | cloud x86-64 | all match; Q8_0: 32 tokens equal llama.cpp's on 2 prompts |
| tiny-random Kimi Linear (yujiepan, hidden 8, converted) | `kimi-linear` | F32 | cloud x86-64 | all match; ids and 32 tokens equal llama.cpp's on 4 prompts |
| random Kimi Linear, 64 wide (6 layers, 2 of them latent attention, 8 experts; converted) | `kimi-linear` | F32, Q8_0 | cloud x86-64 | all match; F32: 32 tokens equal llama.cpp's on 2 prompts; llama.cpp (56354d9) aborts on the Q8_0 file (`GGML_ASSERT(*cur_backend_id != -1)`) |
| Kimi-Linear REAP 35B-A3B Instruct (mradermacher, real weights) | `kimi-linear` | Q2_K (Q3_K, Q6_K head, 47 small IQ4_NL matrices read in place) | cloud x86-64, 2026-12-12 | no NumPy reference (13 GB); the ids equal llama-tokenize's on both prompts; "def fibonacci(n):": 30 tokens equal llama.cpp 1f48d0c's (through its 0.005 tie at the first), then a near tie (0.40); "The capital of France is": 5 equal, then a near tie (0.091), where llama.cpp with its product rounding taken out (the patch of the decoders' section) gives ail-llm's 16 tokens |

### Mixtures of experts

Each with `python3 tools/check.py FILE.gguf` with `LLAMA_TOKENIZE` set (all match),
then the first 32 greedy tokens against `llama-completion --temp 0` on the same file. Where no
real checkpoint fits the machine, `tools/tiny_gguf.py ARCH` writes a tiny random F32 file
(64 wide, 4 layers, 8 experts, the tokenizer of another GGUF file) that checks the graph and
the metadata, not real weights. `REF_CACHE=0 REF_MOE_CACHE=3e8` keeps the reference within a
few GB.

| model | architecture | weights | result |
|---|---|---|---|
| SmallThinker 4B-A0.6B Instruct | `smallthinker` | Q4_K_M | all match; 32 tokens equal llama.cpp's on one prompt, on another its third token is a near tie (0.054) |
| Trinity Nano Preview | `afmoe` | Q4_K_M | all match; on two prompts llama.cpp's first 20 and 13 tokens equal, then they part at near ties (0.084 and 0.19 apart); on the first, `--act 8` (8-bit inputs, as llama.cpp rounds them) takes llama.cpp's token there too |
| GigaChat 3.1 10B-A1.8B | `deepseek2` (absorbed `attn_k_b`) | Q2_K | all match; llama.cpp (56354d9) aborts on this file before the first token (`GGML_ASSERT(*cur_backend_id != -1)` in the scheduler), so no token comparison |
| tiny random | `deepseek`, `ernie4_5-moe`, `bailingmoe`, `bailingmoe2`, `dots1`, `hunyuan-moe`, `exaone-moe`, `glm4moe`, `minicpm5_moe`, `phimoe`, `dbrx`, `llama4`, `grovemoe`, `deepseek2` (absorbed) | F32 | all match; 32 tokens equal llama.cpp's |

No real checkpoint of these fits the cloud box (15 GB of memory, a few GB of disk), so they
stay checked on tiny random files only: `llama4` (the smallest is 109B), `glm4moe` (GLM-4.5-Air,
106B), `hunyuan-moe` (Hunyuan-A13B, 80B), `grovemoe` (33B; Q2_K is 12 GB), `ernie4_5-moe`
(ERNIE-4.5-21B-A3B; Q2_K is 8 GB). `kimi-linear` has real weights checked on the pruned 35B
(Q2_K, 13 GB, mapped; the hybrids' table).

`arctic` is left out: a tiny random file matches the reference, but llama.cpp picks other
experts at some positions, and the difference was not found.

### Mixtures of experts on the GPU

`--gpu-moe exact` (`src/llm/gmoe.ail`, [USAGE.md](USAGE.md)) runs the picked experts', the
shared expert's and GroveMoE's chunk experts' products on AIL's block kernels
(std.gpu.quant) for every mixture architecture above: the router, every gating form,
selection bias, group-limited routing and Llama 4's weights before the experts stay the CPU's
code, and the products are the CPU's bit for bit (the integer block sums from the device, the
fold on the device through std.gpu.decode's `fold` or on the CPU in its order). Expert tensors
in Q4_0, Q8_0 and Q2_K to Q6_K run there; Q5_0, MXFP4, IQ4_NL, IQ4_XS and float experts
(Qwen1.5-MoE's and DeepSeek-V2-Lite's Q5_0, gpt-oss's MXFP4) stay on the CPU, as do the
attention and the dense layers. Checked in the cloud (x86-64) on Vulkan through Mesa's
lavapipe (llvmpipe, a software device), the greedy tokens of `--gpu-moe exact` against the
CPU's on a prompt of 8 tokens, 16 generated, in the exact mode and with `--act 8` (`tools/check.py`
with `CHECK_EXTRA="--gpu-moe exact"` against the NumPy reference where noted); also with
`AIL_LLM_SOFT_F64=1` (the fold in software binary64, Metal's arithmetic) on two tiny files.
Not yet run on Metal or CUDA.

| model | architecture | expert weights | GPU tokens equal the CPU's |
|---|---|---|---|
| Granite 3.1 1B A400M Instruct | `granitemoe` | Q4_K, Q6_K | yes, both modes; `tools/check.py` with `--gpu-moe exact`: all match |
| the same, requantized (`llama-quantize --allow-requantize Q2_K`) | `granitemoe` | Q2_K, Q3_K | yes, both modes |
| the same, requantized (`Q5_K_M`) | `granitemoe` | Q5_K, Q6_K | yes, both modes |
| SmallThinker 4B-A0.6B Instruct | `smallthinker` (router on the layer input, ReLU experts) | Q4_K, Q6_K | yes, both modes |
| LFM2-8B-A1B | `lfm2moe` | Q4_K, Q6_K (66 tensors, 4446 MiB) | yes, 2 prompts of 32 tokens |
| Qwen3-Next 70M TinyStories, quantized | `qwen3next` | Q8_0, Q4_K | yes; `tools/check.py` with `--gpu-moe exact`: all match |
| random Kimi Linear, 64 wide, quantized | `kimi-linear` | Q8_0; Q4_K_M (its 7 Q5_0 tensors stay on the CPU) | yes; Q8_0: `tools/check.py` with `--gpu-moe exact`: all match |
| tiny random, quantized to Q4_0 and to Q8_0 (`llama-quantize`; `tools/check.py` on the CPU: all match on `llama4`, `grovemoe`, `bailingmoe2`) | `deepseek`, `ernie4_5-moe`, `bailingmoe`, `bailingmoe2`, `dots1`, `hunyuan-moe`, `exaone-moe`, `glm4moe`, `minicpm5_moe`, `phimoe`, `dbrx`, `llama4`, `grovemoe`, `deepseek2` (absorbed) | Q4_0, Q8_0 (GroveMoE's chunk experts of 16 columns stay F32 on the CPU) | yes, both modes |

### Decoders (the architecture sweep)

Real GGUF files from Hugging Face, the ids against `llama-tokenize` (`tools/tokcheck.py`, 60
texts each, all equal), the first greedy tokens of two prompts ("The capital of France
is", "def fibonacci(n):") against llama.cpp's `llama-simple` (master of 2026-12-06), and
`--chat` against llama.cpp's template (`tools/chat/check.py`). `tools/check.sh` against
the NumPy reference only where the box had the memory. Where the tokens part, the
"margin" is llama.cpp's own gap between its first and second token there: llama.cpp
rounds the products' inputs to 8 bits, so a gap that small is a near tie (ail-llm's
`--act 8` moves the logits of the Q2_K 7B files by as much as they differ from
llama.cpp's). The tiny files are random F32 decoders of the architecture written with
gguf-py, run against llama.cpp the same way.

| model | architecture | weights | result |
|---|---|---|---|
| OLMo 2 0425 1B Instruct | `olmo2` | Q5_0, Q6_K | 32 tokens equal on one prompt, 11 then a near tie (0.015); chat equal |
| OLMo 3 7B Instruct | `olmo2` (window layers, YaRN) | Q2_K, Q3_K, Q6_K | 12 tokens equal on both prompts (before the fix: apart at the second token) |
| tiny_starcoder_py | `starcoder` | F16 | all match; 32 tokens equal on both |
| Refact 1.6B fim | `refact` | Q5_1, Q6_K | 32 equal; 7 then a near tie (0.0003) |
| EXAONE 4.0 1.2B | `exaone4` | Q8_0 | 32 equal on both; chat: see below |
| EXAONE 4.0 1.2B | `exaone4` | IQ4_XS | equal |
| Granite 3.3 2B Instruct | `granite` | Q4_1, Q6_K | 16 equal on both; chat equal |
| Granite 3.1 3B A800M Instruct | `granitemoe` | Q3_K_M | 16 equal; 2 then a near tie (0.17 at 28); chat equal |
| Granite 3.1 3B A800M Instruct | `granitemoe` | IQ4_NL (experts too) | 16 equal; 5 then a near tie (0.011) |
| Command R7B 12-2024 | `cohere2` | Q2_K, Q3_K, Q4_K, Q6_K | 10 equal on both; chat equal to the Jinja template |
| Aya 23 8B | `command-r` | Q2_K, Q3_K, Q4_K, Q6_K | 10 equal on both; chat equal |
| Gemma 3 270M it | `gemma3` | IQ4_NL, Q5_1, Q8_0 | all match; 32 equal on both; chat equal |
| Gemma 3 270M it | `gemma3` | F16 | all match; equal |
| Gemma 3 270M it | `gemma3` | UD-IQ2_XXS, UD-IQ2_M, UD-IQ3_XXS (IQ2_XXS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS) | all match |
| Qwen2.5 1.5B Instruct | `qwen2` | IQ2_M (IQ2_S, IQ3_S), IQ3_XS (IQ3_XXS, IQ3_S), IQ3_M | all match |
| Qwen2.5 1.5B Instruct | `qwen2` | IQ3_S, IQ2_XXS, IQ1_M, each alone (`--pure`, imatrix), and llama.cpp's IQ1_M mix | all match (one near tie with the default cache) |
| Qwen2.5 1.5B Instruct | `qwen2` | IQ1_S, IQ2_XS, IQ3_XXS each alone, and llama.cpp's IQ1_S mix | all match with `--kv f64`; the f16 cache parts on 1 to 3 prompts (these files are near noise: llama.cpp's own greedy tokens leave the reference at the first token) |
| SmolLM3 3B | `smollm3` | Q4_K_M | 16 equal; 3 then a near tie (0.035); chat equal |
| Ministral 3 3B Instruct 2512 | `mistral3` | Q4_K_M | 16 equal on both; chat equal |
| AFM 4.5B | `arcee` | Q2_K mix | 2 equal, then a near tie (0.096); apart at once on the other (0.05, flat logits); a tiny YaRN x20 `arcee` file equals llama.cpp; chat equal |
| replit-code v1.5 3B | `mpt` | Q4_0, Q6_K | 16 equal on both |
| Llama 3.2 1B Instruct | `llama` | IQ4_XS, Q5_K, Q6_K | 13 and 8 then near ties (0.041; 0.12 at 24); chat equal |
| Nemotron Mini 4B Instruct | `nemotron` | Q3_K_L | equal on both (one stops at end of text); chat equal |
| Qwen2.5 0.5B Instruct | `qwen2` | Q5_0, Q8_0 | all match; 32 equal on both; chat equal |
| Phi-2 | `phi2` | Q5_0, Q6_K | equal on both |
| XVERSE 7B Chat | `xverse` | Q2_K, Q3_K, Q6_K | equal on one; 8 then apart on the other (1.8, a degenerate repeat); llama.cpp's 8-bit rounding, shown below; `--act llama`: 28 equal, then a near tie (0.052) |
| Baichuan 2 7B Chat | `baichuan` | Q2_K, Q3_K, Q6_K | 7 then apart (0.72 at 35); apart at once on the other (0.20 at 66), where llama.cpp without repacked weights gives ail-llm's 16 tokens; llama.cpp's 8-bit rounding, shown below; `--act llama`: 23 and 8 equal, then near ties (0.078, 0.039) |
| CodeShell 7B | `codeshell` | Q2_K, Q3_K, Q6_K | 10 equal on both |
| tiny, 3 layers | `glm4` | F32, IQ4_NL, IQ4_XS | 24 equal (before the fix: apart at once); IQ4_NL, IQ4_XS: all match |
| tiny, 3 layers | `orion`, `plamo`, `seed_oss` | F32 | logits equal; 24 tokens equal on both |
| tiny, 32 layers | `baichuan`, `xverse` | F32 | logits within 3e-4; 24 tokens equal on both |

Chat: EXAONE 4's template drops the system turn in llama.cpp (its `continue`); ail-llm
renders what Jinja renders. XVERSE and Baichuan 2 files carry no template: `--chat`
refuses them by name, where llama.cpp falls back to ChatML.

Baichuan 2 and XVERSE 7B Q2_K: the tokens part through llama.cpp's rounding of the
products' inputs, not a difference in the graph (2026-12-08, AIL 13ea0082). A batched
float64 forward of the same file (the reference's dequantization, `gguf_ref.py`) was run at
each first diverging step, once exact and once with every product's input rounded as ggml
does on the CPU (Q8_K blocks of 256 for the K-quant weights, f16 queries, keys and values).
Logit differences below are after removing the common shift (rms over the vocabulary).

| step (llama.cpp's top two) | ail-llm | exact reference | rounded reference | llama.cpp | llama.cpp, no repack |
|---|---|---|---|---|---|
| Baichuan, France, token 7 (12577 over 2110) | -0.83 | -0.83 | +0.96 | +0.78 | +0.82 |
| Baichuan, fibonacci, token 0 (3732 over 3027) | -0.93 | -0.93 | -0.53 | +0.21 | -0.50 |
| XVERSE, fibonacci, token 8 (64 over 9044) | (9044) | -0.05 | +1.72 | +1.28 | +1.32 |

ail-llm's logits (`--kv f64`) equal the exact reference's (max difference under 5e-4) at both Baichuan
steps. At the France step llama.cpp's logits are 0.73 to 0.80 rms from the exact reference
and 0.09 to 0.16 from the rounded one; the last token's hidden state is 23% (relative
norm) from the exact one after layer 7 and 0.5% from the rounded one. The cause is the
model's massive activations: the newline token's residual reaches 99 in layers 2 to 6 and
layer 7's MLP (inputs up to 40 in a Q8_K block) cancels it, so 8-bit rounding of large
terms leaves errors as large as what remains. llama.cpp is as sensitive itself: its
repacked Q2_K kernels (`q2_K_8x8`, for `attn_q` and `attn_k`) sum in another order, the
last-bit differences flip roundings downstream, and with repacking off
(`use_extra_bufts = false`) llama.cpp picks 3027 at the fibonacci step and gives ail-llm's
16 tokens; on the France prompt its two paths part at token 4 (gaps 0.16 and 0.03). On
XVERSE the exact reference picks ail-llm's token at a near tie (0.05) and the rounded one
llama.cpp's. ail-llm keeps its exact products; `--act 8` is not llama.cpp's rounding and
does not reproduce it; `--act llama` does (below).

Checked again on 2026-12-12 (AIL 418e40c5, llama.cpp 1f48d0c built on the box, CPU,
SinpxAI's Baichuan 2 and xverse's own Q2_K files, 32 greedy tokens from the prompt's ids)
from both sides. llama.cpp with only its rounding taken out (a local patch, not committed:
`GGML_EXACT_ACT=1` makes every quantized CPU product the dequantized weights times the
unrounded f32 inputs, summed in double; no repacked weights; with it, batches of 8 tokens
or more go wrong in llama.cpp, so longer prompts are fed a token at a time) gives ail-llm's tokens: 16 of 16 on
Baichuan's France prompt, where stock llama.cpp, repacked or not, takes 12577 at token 7
and the patched one ail-llm's 7227 (its own margin 0.066), and 16 of 16 on XVERSE's
fibonacci prompt, through ail-llm's token 8 (margin 0.046). And ail-llm with llama.cpp's
rounding put in (`--act llama`: each product's input rounded to the weights' `vec_dot_type`,
Q8_K blocks of 256 here, the products exact) gives stock llama.cpp's tokens:

| prompt | ail-llm | ail-llm `--act llama` against llama.cpp |
|---|---|---|
| Baichuan, "The capital of France is" | apart at token 7 | 23 equal, then a near tie (0.078) |
| Baichuan, "def fibonacci(n):" | apart at token 1 (llama.cpp's margin 0.155) | 8 equal, then a near tie (0.039) |
| XVERSE, "def fibonacci(n):" | apart at token 8 | 28 equal, then a near tie (0.052) |
| XVERSE, "The capital of France is" | equal to the end token (3) | equal |

So these splits are llama.cpp's rounding, which the models' massive activations amplify,
and not ail-llm's Q2_K dequantization or order of sums: the exact mode stays on the
reference, and `--act llama` follows llama.cpp up to its own near ties.

### Decoders (the dense lane)

Decoders checked the same way (2026-12-07, cloud x86-64, a 4-core box shared with other
jobs): `tools/check.py` against `tools/ref/gguf_ref.py` where the reference fits, the ids
against `llama-tokenize` (`tools/tokcheck.py`, 60 texts), and 32 greedy tokens against
`llama-simple` (one thread) on "The first ten prime numbers are".

| model | architecture | weights | result |
|---|---|---|---|
| OpenELM 270M Instruct | `openelm` | Q8_0 | all match; 32 tokens equal llama.cpp's |
| GLM-Edge 1.5B chat | `chatglm` | Q4_K_M | all match; 32 tokens equal llama.cpp's |
| PLM 1.8B Instruct | `plm` | Q4_K_M | all match; 32 tokens equal llama.cpp's (prompt fed one token at a time: llama.cpp's PLM graph fails on batches) |
| BitNet b1.58 2B 4T | `bitnet` | TQ2_0 | all match; 32 tokens equal llama.cpp's |
| MiniCPM3 4B | `minicpm3` | Q4_K_M | reference's first 8 tokens equal (a full check is too slow here); 32 tokens equal llama.cpp's |
| Nanbeige 4.2 3B | `nanbeige` | Q4_K_M | no reference (too slow here); tokens equal llama.cpp's up to near ties (top two 0.05 apart in llama.cpp) |
| DeciLM 7B Instruct | `deci` | Q2_K | no reference (too big); 32 tokens equal llama.cpp's, and on a story prompt up to a near tie (0.07) |
| Jais-2 8B fine-tune | `jais2` | Q2_K | no reference (too big); 32 tokens equal llama.cpp's |
| Apertus 8B Instruct | `apertus` | Q2_K | no full check (too big); 2 tokens equal llama.cpp's, then a near tie of the exact run (0.31) that llama.cpp's 8-bit activations flip; with only that rounding taken out of llama.cpp, its logits equal ail-llm's to 0.02 and its 32 tokens equal (see below); llama.cpp 1f48d0c unrounded: 32 tokens equal |
| Apertus v1.1 0.5B Instruct (mradermacher GGUF) | `apertus` | F16, Q8_0, Q2_K | all match (Q8_0, Q2_K); F16, Q8_0: 16 tokens equal llama.cpp's; Q2_K: 1, then apart, and 16 equal (logits within 0.004) with llama.cpp's activation rounding taken out; llama.cpp 1f48d0c unrounded: 32 equal on both prompts |

llama.cpp's `bitnet` graph gates its MLP with SiLU, which this file's model (trained with
ReLU squared) did not use, so both programs write the same poor text; `ail-llm` follows
llama.cpp. Microsoft's own file (`microsoft/bitnet-b1.58-2B-4T-gguf`, I2_S) names itself
`bitnet-b1.58`, and later bitnet.cpp files `bitnet-25`; llama.cpp knows neither. `ail-llm` runs both with
ReLU squared: logits within 0.002 of `transformers`' BitNet on the file's weights (its rounding of
activations to 8 bits left out), same top ten, and the same ids as `tokenizer.json` on 5,142 texts. With
`--act 8` the inputs are rounded by blocks of 256, where the model's own code rounds each whole input.

Apertus leaves llama.cpp only through llama.cpp's rounding of each CPU product's input to 8
bits (`Q8_K`: blocks of 256 by their largest magnitude, for K-quant weights). Proven with a
local llama.cpp (not committed) whose products multiply the dequantized weights by the
unrounded f32 activations: on the 8B Q2_K file its logits then equal ail-llm's to 0.02 (largest
difference; 14.4 stock; correlation 1.0000 against 0.974) and its 32 tokens equal ail-llm's;
with the f32 cache too, to 0.0005. The 0.5B files agree (Q2_K: 0.004 against 10 stock), and the 0.5B F16 file, whose
products round to half precision only, is within 0.016 stock. So the graph (xIELU and its
softplus transforms, the per-head q and k norms, `rope_freqs`, NEOX rotation, scale
1/sqrt(head size)) is llama.cpp's. Llama 3.1 8B and 3.2 1B, Qwen2.5 0.5B Q2_K files on the same
prompt: correlation 0.999 and 16 tokens equal. Why Apertus suffers more: its RMS-normed
inputs carry outlier channels (largest over rms: median 46 at q/k/v and 33 at up, Llama 8B 15
and 7), so the step a block's outlier sets rounds the rest coarsely: 3.2 % and 2.5 % relative
error on the q/k/v and up inputs (Llama 8B: 1.7 % and 0.9 %), and in the first half of the
layers the MLP's output takes 2 to 5 times Llama's error from its rounded input, relative to
the residual (xIELU's square doubles the relative error it passes on). The xIELU
output is not the cause: llama.cpp (no repacked weights) with only `ffn_down` unrounded stays
as far (correlation 0.9711 against 0.9712), with only the attention products unrounded 0.991, only `ffn_up` 0.985.
Q8_0 files round in blocks of 32, which keeps an outlier's reach short (0.5B Q8_0: 0.9993).
`--act 8` rounds in its own groups of 64, so it moves the logits as far, not to llama.cpp's.

Checked again on 2026-12-12 (llama.cpp 1f48d0c, the `GGML_EXACT_ACT` patch of the Baichuan 2
check above, 32 greedy tokens): llama.cpp with unrounded product inputs gives ail-llm's
tokens, 32 of 32 on the 8B Q2_K file's France prompt (through a step whose margin is 0.001)
and on both prompts of the 0.5B Q2_K file, whose logits after the prompt are 0.006 rms
from ail-llm's (stock: 3.1). `--act llama` does not follow llama.cpp here: on the 8B file it
takes stock llama.cpp's first token where the exact run is 1.45 behind, then parts at a near
tie (0.046), and on its fibonacci prompt all three runs part at the second token (stock
margin 0.24); on the 0.5B file the rounded runs are as far from each other as from the exact
one (logits after the prompt, rms: ail-llm `--act llama` 2.8 from stock llama.cpp, llama.cpp
repacked 3.0 from llama.cpp not repacked, each with another top token), so on Apertus the
rounding's outcome turns on the last bits of the arithmetic, which only llama.cpp's own code
reproduces.

### Vision-language text decoders, Qwen 3.5, Gemma 3n and 4, Granite SWA

Each against `tools/ref/gguf_ref.py` (`tools/check.py`: "all match" with `--kv f64` and the
default cache), the ids against `llama-tokenize` (`tools/tokcheck.py`, 60 texts), and the first
32 greedy tokens of "The capital of France is" and "def fibonacci(n):" against llama.cpp's
`llama-simple` (master of 2026-12-04, one thread, `use_extra_bufts` off: its repacked CPU path
gives Gemma 3n token 0 throughout). Decode speed: the better of two 32-token runs of
"def fibonacci(n):" on the 4-core container while it was quiet (load about 3.5), ail-llm with
its defaults against `llama-simple` on 4 threads (repacked weights, but for Gemma 3n). Granite SWASH 2B has no GGUF of its own:
converted from Hugging Face with llama.cpp's `convert_hf_to_gguf.py --outtype q8_0`.

| model | architecture | weights | where | result | decode tok/s (ail-llm / llama.cpp) |
|---|---|---|---|---|---|
| Qwen2-VL 2B Instruct (ggml-org/Qwen2-VL-2B-Instruct-GGUF) | `qwen2vl` | Q4_K_M | cloud x86-64 | all match; ids equal llama.cpp's; tokens leave llama.cpp's at near ties of the reference (margin 0.157 at token 2, 0.0023 on a chat prompt), where llama.cpp's M-RoPE path rounds differently: the same weights as `qwen2` in llama.cpp give ail-llm's tokens | 10.8 / 17.2 |
| Qwen3-VL 2B Instruct (Qwen/Qwen3-VL-2B-Instruct-GGUF) | `qwen3vl` | Q4_K_M | cloud x86-64 | all match; ids and 32 tokens equal llama.cpp's | 8.6 / 16.0 |
| HunyuanOCR (ggml-org/HunyuanOCR-GGUF) | `hunyuan_vl` | Q8_0 | cloud x86-64 | all match; ids equal llama.cpp's (after dropping bytes with no token, `\r`); 32 tokens equal llama.cpp's (an OCR model: plain text ends at once or repeats) | 13.6 / 30.1 |
| Qwen3.5 0.8B (ggml-org/Qwen3.5-0.8B-GGUF) | `qwen35` | Q8_0 | cloud x86-64 | all match; ids and 32 tokens equal llama.cpp's on both prompts | 10.8 / 22.0 |
| Gemma 3n E2B it (unsloth/gemma-3n-E2B-it-GGUF) | `gemma3n` | Q4_K_M | cloud x86-64 | all match; ids equal llama.cpp's; tokens equal llama.cpp's to its end token (15) | 7.4 / 9.8 |
| Gemma 4 E2B it (unsloth/gemma-4-E2B-it-GGUF) | `gemma4` | Q4_K_M | cloud x86-64 | all match; ids equal llama.cpp's; 32 tokens equal on "def fibonacci(n):" and to the end token on the other; on a chat prompt the reference's top two are 0.0014 apart and llama.cpp's own CPU paths pick differently | 3.9 / 11.1 |
| Granite SWASH 2B (ibm-granite/granite-swash-2b, converted) | `granite_swa` | Q8_0 | cloud x86-64 | all match; 32 tokens equal llama.cpp's on both prompts and 24 on a 250-token prompt (past the 128 window) | 4.2 / 9.0 |

### LFM3, Spark-X 2.5, Maincoder, PaddleOCR-VL, K2-Horizon, PLaMo 3, Domyn-Edge, Limite, HRM-Text, DeepSeek-OCR, ZAYA1, Mellum 2, Ling 3, Maple, Talkie, Metis 1.6, Bienenelfe, Maion-Coder, Flint, Ricursive, Ergo, Muse Glimmer, SenseNova U1, Beam

Each against `tools/ref/gguf_ref.py` (`tools/check.py`, "all match" with `--kv f64` and the
default cache, the ids equal llama.cpp's), and the first 32 greedy tokens of "The capital of
France is" and "def fibonacci(n):" against `llama-simple` of llama.cpp master of 2026-12-11
(one thread), on the 4-core cloud x86-64 container. Every file is the publisher's own GGUF but
Maion-Coder's, Flint's, Ricursive's, Ergo's, Muse Glimmer's, SenseNova U1's and Beam's, tiny random ones (Maion-Coder has no published file; the others' smallest are 11 GB and more). The windows of LFM3 (256) and Spark-X 2.5 (512) are past these short prompts.

| model | architecture | weights | result |
|---|---|---|---|
| LFM3 1.7B (LiquidAI) | `lfm3` | Q4_K_M | all match; 32 tokens equal llama.cpp's on both prompts |
| Spark-X 2.5 1.7B (XHToken) | `spark2_5` | Q4_K_M | all match; 32 tokens equal on both prompts |
| Maincoder 1B | `maincoder` | Q4_K_M | all match; tokens leave llama.cpp's only at near ties of the reference (margin 0.0019 at token 4, 0.0246 at token 7), where ail-llm's equal the reference's |
| PaddleOCR-VL 1.6 | `paddleocr` | BF16 | all match; 32 tokens equal on both prompts |
| K2-Horizon 3.7B (IFM) | `k2-horizon` | Q4_K_M | all match; 32 tokens equal on both prompts |
| PLaMo 3 Translate 0.8B (pfnet) | `plamo3` | Q4_K_M | all match; tokenizer 60 of 60 texts equal `llama-tokenize`; English to Japanese and Japanese to English translations equal llama.cpp's to the end token; on "def fibonacci(n):" (which it only repeats) llama.cpp leaves the reference at token 5 (margin 0.50), ail-llm equals the reference |
| Domyn-Edge SFT 3.9B | `domynedge` | Q4_K_M | all match; tokenizer 60 of 60 texts equal; 32 tokens equal on both prompts (which it only repeats) and 40 on a chat prompt |
| Limite 1B base (paradigma-inc) | `limite` | Q4_K_M | all match; tokenizer 60 of 60 texts equal; 32 tokens equal on both prompts |
| Qwen3.5 0.8B (unsloth, `ssm_beta` and `ssm_alpha` apart) | `qwen35` | Q8_0 | all match; 32 tokens equal on both prompts (it failed to load before: `attn_qkv` of 6144 rows) |
| HRM-Text 1B (sinimiini's GGUF, its `hrm_text.*` keys renamed to llama.cpp's `hrm_text.hrm.*`, the weights as they are) | `hrm_text` | Q5_K_M | all match; tokenizer 60 of 60 texts equal; 32 tokens equal on both prompts (it only repeats them) and 40 on "Once upon a time"; on a photosynthesis prompt llama.cpp leaves the reference at token 2 (margin 0.0126), ail-llm equals the reference |
| DeepSeek-OCR (ggml-org) | `deepseek2-ocr` | Q8_0 | all match; tokenizer 60 of 60 texts equal; 32 tokens equal on "The capital of France is", "Once upon a time" and a photosynthesis prompt; on "def fibonacci(n):" each line break is `\r` `\n` in ail-llm and in the reference (margin 0.15 at the first) and one `\n` token in llama.cpp, the code otherwise the same |
| ZAYA1.5 8B Diffusion (Zyphra's own GGUF, run as the plain decoder llama.cpp makes of it) | `zaya1` | Q4_K_M | all match; tokenizer 60 of 60 texts equal; 32 tokens equal llama.cpp's on "def fibonacci(n):"; elsewhere llama.cpp leaves the reference within the first tokens ("The capital of France is" at a margin of 0.09), and ail-llm equals the reference: the model swings on llama.cpp's 8-bit rounding of the activations, and `--act 8` gives llama.cpp's first tokens on "Once upon a time, in a small village" (", there was a") where both float paths go elsewhere |
| Moon-Beam 2 8B-A1B Preview (its publisher's Q4_K_M) | `bailingmoe3` | Q4_K_M | all match; tokenizer 60 of 60 texts equal; 32 tokens equal llama.cpp's on both prompts with llama.cpp's CPU weight repacking and graph reuse off (`use_extra_bufts = false`, `LLAMA_GRAPH_REUSE_DISABLE=1`): with repacking its CPU build aborts (no product of a repacked `attn_v_b` with the permuted latent), with graph reuse its text leaves its own batch result after 5 tokens |
| Mellum 2 12B-A2.5B Instruct (JetBrains' own GGUF) | `mellum` | Q4_K_M | all match; tokenizer 60 of 60 texts equal; 32 tokens equal llama.cpp's on both prompts; on a 1,312-token prompt (past the 1,024 window) the first token equals llama.cpp's, then llama.cpp says " appears" where the reference's float path says " is" (margin 1.69, 0.15 with `--act 8`), and `--act llama` gives llama.cpp's " appears": its rounding of the activations, not the window |
| Maple preview (deepgrove's ternary GGUF, TQ2_0 with a Q4_K head) | `maple` | TQ2_0 | all match (one near tie with the default cache, margin 0.0235); tokenizer 60 of 60 texts equal; 32 tokens equal llama.cpp's on "def fibonacci(n):"; on "The capital of France is" llama.cpp's flash attention leaves its own batch result at token 3 (" Paris" where its batch and its decode without flash attention say "  \n", as ail-llm does), and without flash attention llama.cpp leaves the reference at token 18 (margin 0.35), where `--act llama` gives llama.cpp's token; its 256 experts run in place on `rows_tq2_0` (`--act 8` decode 24 tokens/s on the cloud box); with `AIL_LLM_TQ2=widen` they widen to Q2_K only with `AIL_LLM_WIDEN_MAX=8000` (about 16 GB at load, a 32 GB machine) or `AIL_LLM_WIDEN_CACHE=DIR` (a 7.3 GB file, [USAGE.md](USAGE.md#mixtures-of-experts-on-the-cpu); `--act 8` decode 13.3 tokens/s), else they run as dequantized rows at 0.27 tokens/s on the busy cloud box |
| Talkie 1930 13B it (niklassheth's Q3_K_M, its Q5_0 `ffn_down` matrices rewritten as Q8_0 value for value: widening Q5_0 at load does not fit the 15 GB cloud box) | `talkie` | Q3_K_M | tokenizer 60 of 60 texts equal; 32 tokens equal llama.cpp's on both prompts; the float64 reference's first tokens equal ail-llm's (a 13B reference runs about 3 minutes a token here, `REF_CACHE=lazy`) |
| Metis 1.6 Praxis (Lernex, 128 experts in a latent width, 2 passes of 12 layers) | `metis16` | Q4_K_M | all match; tokenizer 60 of 60 texts equal; 32 tokens equal llama.cpp's on both prompts and on a 50-token photosynthesis prompt |
| Bienenelfe Mini (Aleph Alpha's Q4_K_M, 384 experts, 6 used) | `bienenelfe1` | Q4_K_M | all match (two near ties with the default cache, margins 0.0029 and 0.0145); tokenizer 60 of 60 texts equal; tokens equal llama.cpp's for the first 26 of "The capital of France is", where the float64 reference's top two are 0.0599 apart and llama.cpp takes the other; ail-llm's 28 tokens equal the reference's; on "def fibonacci(n):" the tokens equal llama.cpp's through the function and leave them on the line after it, where the reference's top two are 0.17 apart, and ail-llm's 30 tokens equal the reference's; `--act llama` takes the same turns as ail-llm |
| tiny random (no Maion-Coder file is published; `tools/tiny_gguf.py maion-coder`: 4 layers of 64, window 8 on three of four, experts in a latent of 32 on every second layer, Qwen2.5's tokenizer) | `maion-coder` | F32 | all match; 32 tokens equal llama.cpp's on both prompts (past the window) |
| tiny random (Flint's smallest published file is 11 GB; `tools/tiny_gguf.py flint`: 4 layers of 64, one dense then experts with a shared one, window 8 and rotation on three of four, sinks, Qwen2.5's tokenizer) | `flint` | F32 | all match with `--kv f64`; the default cache leaves it at token 1 of "# Sum the even numbers" (reference margin 0.38), where llama.cpp's f16 cache gives the same tokens as ours and its f32 cache those of `--kv f64`; 32 tokens equal llama.cpp's on both prompts |
| tiny random (Ricursive is a 65B model; `tools/tiny_gguf.py ricursive`: 5 dense layers of 64, window 8 and rotation on four, output gate, value mix, SwiGLU limits 0.8, 0, 1.5, 0.8, 0, Qwen2.5's tokenizer) | `ricursive` | F32 | all match; 32 tokens equal llama.cpp's on both prompts (past the window) |
| tiny random (Ergo's published files are hundreds of GB; `tools/tiny_gguf.py ergo`: 4 layers of 64, one dense then 8 experts with a shared one, window 8 and rotation on three of four, Qwen2.5's tokenizer) | `ergo` | F32 | all match; 32 tokens equal llama.cpp's on both prompts (past the window) |
| a tiny random Ergo in the layout with the residuals' logits (`tools/ergo_layout.py`) | `ergo` | F32 | logits within 6.4e-5 (range 46) of the converter's layout, 2.3e-6 with `--kv f64`, 5e-4 with `--act 8`; the published file's scales and post norms, computed from its logits, are the converter's within 1.5e-6 in 13 of its 64 layers; 5,142 texts give the same ids |
| a tiny random DeepSeek V4.1 with the keys of config.json (`tools/ds41_layout.py`) | `deepseek41` | F32 | logits within 1.3e-9 (range 1.3) of llama.cpp's layout, also with `--kv f64`, 2.3e-7 with `--act 8`; of the published file, 84 tensors of three layers match the BF16 file's, Engram's gates and six rows of its table exactly; its header loads, 5,142 texts give the same ids |
| tiny random (Muse Glimmer's smallest published file is 11 GB; `tools/tiny_gguf.py muse-glimmer`: 4 dense layers of 64, window 8 and rotation on three of four, output gate, logit scale 0.5 and cap 15, Qwen2.5's tokenizer) | `muse-glimmer` | F32 | all match; 32 tokens equal llama.cpp's on both prompts (past the window) |
| tiny random (SenseNova U1's published files carry its image weights too, 12 GB and more; `tools/tiny_gguf.py sensenova_u1`: 4 dense layers of 64, Qwen2.5's tokenizer) | `sensenova_u1` | F32 | all match; 32 tokens equal llama.cpp's on both prompts |
| tiny random (Beam 1.0 is 501B; `tools/tiny_gguf.py beam`: 4 layers of 64, one dense then 8 experts, window 8 and rotation on three of four, temperature length 4, Qwen2.5's tokenizer) | `beam` | F32 | all match; 32 tokens equal llama.cpp's on both prompts (past the window) |
| Chameleon 7B (mradermacher's Q4_K_M) | `chameleon` | Q4_K_M | tokenizer 60 of 60 texts equal; 32 tokens equal llama.cpp's on both prompts; a tiny random file (`tools/tiny_gguf.py chameleon`, 4 dense layers of 64 with q and k LayerNorms) all match and equal llama.cpp's |
| tiny random (Muse Spark is 816B, its smallest published file 176 GB; `tools/tiny_gguf.py muse-spark`: 4 layers of 64, 8 experts in a latent of 32 on every layer, window 8 and rotation on three of four, logit scale 0.5 and cap 15, Qwen2.5's tokenizer) | `muse-spark` | F32 | all match; 32 tokens equal llama.cpp's on both prompts (past the window) |
| tiny random (CogVLM's only GGUF is a 26 GB F16; `tools/tiny_gguf.py cogvlm`: 4 dense layers of 64, fused q/k/v, image expert weights beside, Qwen2.5's tokenizer) | `cogvlm` | F32 | all match; the logits of a 5-token prompt equal `llama-eval-callback`'s; 32 tokens equal llama-simple's from one-token prompts. With a longer prompt llama-simple takes the first prompt token's logits: llama.cpp's `cogvlm` graph keeps every row (no `inp_out_ids`) while only the last is asked for |
| Inkling 2 Mini (bartowski's IQ2_XXS, 10 GB; the looped form, 24 layers with layers 6 to 17 run 3 times, 128 experts) | `inkling2_loop` | IQ2_XXS | tokenizer 60 of 60 texts equal; 32 tokens equal llama.cpp's on both prompts |
| tiny random (`tools/tiny_gguf.py inkling2` and `inkling2_loop`: 4 layers of 64, or 6 with layers 2 to 3 run 3 times, window 8 on two of three, 8 experts, Qwen2.5's tokenizer with the vocabulary padded) | `inkling2`, `inkling2_loop` | F32 | all match; 32 tokens equal llama.cpp's on both prompts (past the window); the float64 reference (`tools/ref/inkling_ref.py`) equals llama.cpp's too |
| tiny random (Laguna's smallest file is 16 GB; `tools/tiny_gguf.py laguna`: 6 layers of 64, 6 query heads on the full layers and 4 on the window ones, window 8 on three of four from the second, one dense layer then 8 experts with a shared one, YaRN on the full layers; Laguna's own tokenizer, its keys read from the head of the real file) | `laguna` | F32 | all match; tokenizer 60 of 60 texts equal; 32 tokens equal llama.cpp's on both prompts (past the window) |
| tiny random (MiMo-V2 Flash's IQ2_XXS file is 109 GB; `tools/tiny_gguf.py mimo2`: 6 layers of 64, 4 query heads with 1 KV head on the full layers and 2 on the window ones, keys of 24 (8 rotating) and values of 16, sinks, value scale 0.707, window 8 by its own base on four of six, one dense layer then 8 experts, Qwen2.5's tokenizer) | `mimo2` | F32 | all match; 32 tokens equal llama.cpp's on both prompts (past the window) |
| tiny random (Step-3.5-Flash's files are 119 GB and up, a pruned IQ1_S 23 GB; `tools/tiny_gguf.py step35`: 6 layers of 64, 4 query heads on the full layers and 6 on the window ones, 2 KV heads of 16, window 8 by the file's pattern, the full layers turning 8 features with `rope_freqs` factors and the window ones 16 by their own base, q and k norms, a sigmoid gate a head, one dense layer then 8 experts and a shared one, SwiGLU limits 0.5 and 0.4 on the last layers, Qwen2.5's tokenizer) | `step35` | F32 | all match; 32 tokens equal llama.cpp's on both prompts (past the window); without the limits the tokens change |
| tiny random (Hy3's files are 64 GB and up; `tools/tiny_gguf.py hy_v3`: 4 layers of 64, q and k norms, one dense layer found by the missing router, then 8 sigmoid-routed experts with a bare `exp_probs_b` and a shared one, Hy3's tokenizer from its file's header) | `hy_v3` | F32 | all match; 32 tokens equal llama.cpp's on both prompts; tokenizer 60 of 60 |
| Qwen3.5 MoE 0.87B (Flexan/kshitijthakkar-qwen3.5-moe-0.87B-d0.8B-GGUF, 8 experts, 2 used) | `qwen35moe` | Q4_K_M | all match; tokenizer 60 of 60 texts equal; 32 tokens equal llama.cpp's on both prompts |
| Qwen3.5 2B-MoE-A1.3B (bayliner1980/Qwen3.5-2B-MoE-A1.3B-GGUF) | `qwen35moe` | Q4_K_M | 32 tokens equal llama.cpp's on both prompts |
| tiny random (the smallest Qwen3-VL MoE is 30B-A3B; `tools/tiny_gguf.py qwen3vlmoe`: 4 layers of 64, q and k norms, interleaved M-RoPE sections 3, 3, 2, 8 softmax-routed experts, Qwen2.5's tokenizer) | `qwen3vlmoe` | F32 | all match; 32 tokens equal llama.cpp's on both prompts |
| tiny random (MiniMax-M2 is 230B; `tools/tiny_gguf.py minimax-m2`: 4 layers of 64, q and k norms over all heads, 8 of 16 features rotated, 8 sigmoid-routed experts with a selection bias, Qwen2.5's tokenizer) | `minimax-m2` | F32 | all match; 32 tokens equal llama.cpp's on both prompts |
| tiny random (Cohere 2 MoE is 30B-A3B; `tools/tiny_gguf.py cohere2moe`: 4 layers of 64, LayerNorms, parallel attention and MLP, window 8 on three of four from the second, one dense layer then 8 experts averaged with a shared one, logit scale 2, Qwen2.5's tokenizer) | `cohere2moe` | F32 | all match; 32 tokens equal llama.cpp's on both prompts |
| tiny random (Grok 1 and 2 are 270B and up; `tools/tiny_gguf.py grok`: 4 layers of 64, post norms on both branches, output scale 0.25 and cap 30, 8 GeGLU experts with a dense MLP beside them, default embedding and logit scales, Qwen2.5's tokenizer) | `grok` | F32 | all match; 32 tokens equal llama.cpp's on both prompts |
| tiny random (the one Clover MoE file is 35B-A3B, 19.6 GB at Q4_0; `tools/tiny_gguf.py clover_moe`: 4 layers of 64, three gated delta nets of 2 key and 4 value heads, one gated-query attention layer, 8 experts with a gated shared expert, Clover's tokenizer) | `clover_moe` | F32 | all match; 32 tokens equal llama.cpp's on both prompts |
| tiny random Kimi K3.1 (akopytko/tiny-kimi-k3.1-pro-GGUF, 8 wide, 17 layers, MXFP4 experts; its logits are within 0.01 of each other) | `kimi-k31` | BF16 | 32 tokens equal llama.cpp's on both prompts |
| that file's shapes with new random F32 weights (`tools/reinit_gguf.py`; as `kimi-k3` with `--arch kimi-k3 --drop indexer --drop attention.indexer`) | `kimi-k3`, `kimi-k31` | F32 | all match; 32 tokens equal llama.cpp's on both prompts |
| the same with `--set attention.indexer.top_k=4` (and `=80`), also with layers 7 and 15 sharing the pick (`--set attention.indexer.types=[...]`, `--drop-tensor blk.7.indexer`) | `kimi-k31` | F32 | all match; 32 tokens equal llama.cpp's on both prompts and, top_k 80, after a 280-token prompt |
| tiny random (Arctic is 480B; `tools/tiny_gguf.py arctic`: 4 layers of 64, 8 experts of 32 on the layer's input beside a 64-wide dense SwiGLU, Qwen2.5's tokenizer) | `arctic` | F32 | all match; 32 tokens equal llama.cpp's on both prompts |
| tiny random (DeepSeek 3.2 is 685B; `tools/tiny_gguf.py deepseek32`: DeepSeek 2's absorbed latent attention with an indexer of 32 heads of 64 on every layer keeping 4 positions, YaRN factor 4 with log multiplier 0.0707); also with `top_k` 40 after a 280-token prompt (`tools/reinit_gguf.py --keep --set attention.indexer.top_k=40`) | `deepseek32` | F32 | all match; 32 tokens equal llama.cpp's on both prompts and after the long prompt |
| tiny random (GLM 5 is 744B; `tools/tiny_gguf.py glm-dsa`: the same with layers 1 and 3 reusing the earlier pick); also new weights and `top_k` 40 as above | `glm-dsa` | F32 | all match; 32 tokens equal llama.cpp's on both prompts and after the long prompt |
| tiny random (Mistral Large 4 is 1T; `tools/tiny_gguf.py mistral-large4`: queries from `attn_q`, layers 1 and 2 not rotating, layer 2 reading layer 1's cache and pick, SSMax on the queries and the indexer's, learned frequencies, YaRN factor 4, logits capped at 30), with Mistral Small 4's tokenizer and with Mistral Large 4's (its file's first 30 MB, `tools/vocab_head.py`); also with `top_k` 40 after a 305-token prompt | `mistral-large4` | F32 | all match; 32 tokens equal llama.cpp's on both prompts and after the long prompt |
| tiny random (dots.llm3 is 288B; `tools/tiny_gguf.py dots3note`: 4, 2, 2, 4 heads, window layers 1 and 2 with their own latent widths and window 3, indexer on layers 0 and 3, head gate, sigmoid experts), with dots.llm3's tokenizer (its file's first 30 MB, `tools/vocab_head.py`); also with `top_k` 40 after a 305-token prompt | `dots3note` | F32 | all match; 32 tokens equal llama.cpp's on both prompts and after the long prompt; `--kv f64` equals the reference |
| a published tiny GLM-5.3-Flash checkpoint (malaiwah/glm5-next-tiny-random-bf16, 5 layers of 64: KDA on four, latent attention and a 4-position pool indexer on one, 2 dense then sigmoid experts, 4 streams) converted with llama.cpp's converter and given new random F32 weights, GLM-5.3-Flash's tokenizer (its file's first shard) and 32 indexer heads (`tools/reinit_gguf.py --vocab --set --shape`); also with pools of 2 keeping 2, and without the gate's lower bound (softplus decay) | `glm5-next` | F32 | all match; 24 to 32 tokens equal llama.cpp's on both prompts and after the long prompt; `--kv f64` equals the reference |
| a published tiny Hy4 checkpoint (tiny-random/hy4, 10 layers of 8: latent attention with sinks and a gate, an indexer of 32 heads on layers 0, 1, 5 and 9, 1 dense then sigmoid experts, 4 streams) converted with llama.cpp's converter (its draft and vision tensors left out) and given new random F32 weights; also with `top_k` 4 (picks from the fifth position), and without the indexer | `hy_v4` | F32 | all match; 32 tokens equal llama.cpp's on both prompts and after the long prompt; `--kv f64` equals the reference |
| a published tiny Hy4-Flash checkpoint (tiny-random/hy4-flash, 10 layers of 16: window 8 on six layers, a pool indexer of 16 heads, pools of 4, on the other four, Engram on layers 1 and 5, 1 dense then 8 sigmoid experts in a latent width of 128 and a shared one, 4 streams) converted with llama.cpp's converter (its draft and vision tensors left out, its layer type renamed to `sparse_attention`) and given new random F32 weights with `top_k` 12 | `hy_v4_flash` | F32 | all match (one near tie with the default cache, margin 0.0022, where the tokens equal llama.cpp's); 24 tokens equal llama.cpp's on the three check prompts, 16 on "The capital of France is", 12 after a 199-token prompt (picks from position 12), with the default and the f32 cache; after a 992-token prompt the first token equals llama.cpp's with either cache, and later ones drift as llama.cpp's two caches do from each other; `--kv f64` equals the reference (tools/ref/hy4f_ref.py) on all of them; prefix files same |
| a published tiny MiniMax-M1 checkpoint (hyper-accel/tiny-random-minimax-m1, 8 layers of 512: 7 lightning, 1 softmax with 2 key heads, 4 experts using 2, MiniMax's tokenizer) converted with llama.cpp's converter and given new random F32 weights (embedding and output Q8_0) | `minimax-01` | F32, Q8_0 | all match; 32 tokens equal llama.cpp's on both prompts and after the long prompt; `--kv f64` equals the reference; prefix files and edits back (`tools/prefixcheck.py`) same |
| a published tiny MiniMax-M3 checkpoint (hf-tiny-v2/tiny-random-MiniMaxM3VLForCausalLM, 2 layers of 32: a dense one, then sparse attention with 2 indexer heads, blocks of 8, top 4, 1 local, sigmoid experts and a shared one; MiniMax's tokenizer) renamed to the original tensor names, converted with llama.cpp's converter and given new random F32 weights (shared expert as wide as the routed ones, as llama.cpp expects) | `minimax-m3` | F32 | all match; 32 tokens equal llama.cpp's (flash attention, which MSA needs) on both prompts and after the long prompt (25 blocks, the sparse pick changes its text); `--kv f64` equals the reference; prefix files same |
| a published tiny DeepSeek V4 checkpoint (hf-tiny-v2/tiny-random-DeepseekV4ForCausalLM, 2 layers of 64: compression ratios 128 and 4, window 8, 4 heads of 32, an indexer of 8 heads of 64 keeping 2 blocks, 4 experts using 2 and a shared one, 4 streams; DeepSeek's tokenizer) renamed to the original tensor names, converted with llama.cpp's converter (experts F32) and given new random F32 weights (4 streams and indexer keys of 64, which llama.cpp needs); also with layer 0 a hash layer (`hash_layer_count` 1, a random `ffn_gate_tid2eid`) | `deepseek4` | F32 | all match (both files); 24 tokens equal llama.cpp's on the three check prompts, 16 on "The capital of France is", 12 after a 3,899-token prompt (30 ratio-128 blocks, 974 ratio-4 blocks for the indexer), with the default and the f32 cache; `--kv f64` equals the reference (tools/ref/ds4_ref.py) on both; prefix files same; 1.7 s for the long prompt (cloud x86) |
| a published tiny DeepSeek V4.1 checkpoint (tiny-random/deepseek-v4.1-flash-1017, 6 layers of 128: compression ratios 0, 2, 2, 1, 1, 0 with kv and index sources 1 and 3, candidate source 3 keeping 2 blocks of 2, window 128, 4 heads of 512, 32 experts using 6 and a shared one, Engram on layers 1 and 2, 4 streams; DeepSeek's tokenizer) converted with llama.cpp's converter (experts MXFP4), and the same given new random F32 weights with window 8, `top_k` 6 and 32 indexer heads; also that with `top_k` 8 and 100, and with ratios 1 on layers 1 to 4, candidate source 1 and `top_k` 3 (the candidate blocks change every token from the first) | `deepseek41` | MXFP4, F32 | all match; 16 tokens equal llama.cpp's on "The capital of France is" on all five files with the default cache (and with `--kv f64` against llama.cpp's f32 cache without flash attention), 12 on the three check prompts but one; 8 after a 281-token prompt and 6 after a 1,469-token prompt, both caches. Where they differ the scores are near ties: the 16-token check prompt's first token (margin 0.0018, the f16-cache reference agrees with ail-llm), and after 281 tokens on the candidate file two candidate blocks llama.cpp's f32 ranks the other way (2.361784 against 2.361497); `--kv f64` equals the reference (tools/ref/ds41_ref.py) on all of them; prefix files same |
| a tiny random Qwen4-Exp checkpoint (hf-tiny-v2/tiny-random-Qwen4ExpForCausalLM, converted with `--no-mtp`) given new random F32 weights: 2 layers of 32 (a gated delta net with PLE, then QSA attention with blocks of 2, `top_k` 4, 16 indexer heads of 32), 2 streams of low rank 8, 2 heads of 24 (6 features turned), 4 experts using 2 and a shared one, PLE 3-grams of 2 heads a gram and 2 taps; also that with compression ratios 0 (full attention) | `qwen4exp` | F32 | all match; 16 tokens on "The capital of France is", 40 after a 38-token prompt and 12 after a 418-token prompt equal llama.cpp's with the default cache and with `--kv f64` against llama.cpp's f32 cache without flash attention, and the reference (tools/ref/q4x_ref.py); 20 on the full-attention file; prefix files same |
| a tiny random file (`tools/tiny_gguf.py xing4_0` with Xing 4.0's tokenizer, read from the first bytes of XingChen-AGI's GGUF): 4 layers of 64, DeepSeek 2's latent attention with YaRN (factor 64, log multiplier 0.1, as the real file), 4 streams of 20 Sinkhorn rounds, 8 experts using 2 (sigmoid, a bias) and a shared one, the first layer dense | `xing4_0` | F32 | all match; 16 tokens on "The capital of France is" and 10 after a 474-token prompt equal llama.cpp's with the default cache and with `--kv f64` against llama.cpp's f32 cache without flash attention, and the reference (tools/ref/xing_ref.py); prefix files same |
| ibm-granite's tiny Granite Switch test file (tiny-granite-switch-4.1-8b-for-testing, Q4_0) given new random F32 weights (embedding scale 0.3, residual scale 1): 2 layers of 256, 2 heads and 1 KV head of 128, two adapters of rank 16 with gain 15 | `graniteswitch` | F32 | all match; 12 tokens equal llama.cpp's and the reference (tools/ref/gsw_ref.py) with no adapter token, one at the start, and two (switching mid-prompt), with the default cache and `--kv f64`; 10 after a 401-token prompt with an adapter token at 300; prefix files same |
| a tiny random Raon-1 mini checkpoint (tiny-random/raon-1-mini, converted) given new random F32 weights: 8 layers of 32 (delta attention, latent attention on layers 3 and 7), 4 streams, 64 experts using 6 and a shared one, the first layer dense; also that with 3 streams and no decay lower bound | `raon1` | F32 | all match; 16 tokens equal llama.cpp's and the reference (tools/ref/raon_ref.py) on both files, and 10 after a 420-token prompt, with the default cache and with `--kv f64` against llama.cpp's f32 cache without flash attention; prefix files same |
| tiny random (Mistral Small 4 is 119B; `tools/tiny_gguf.py mistral4`: absorbed latent attention, YaRN factor 32 over 64 positions with log multiplier 0.0707, softmax experts with a shared expert, Mistral Small 4's tokenizer) | `mistral4` | F32 | all match; 32 tokens equal llama.cpp's on both prompts |
| Quark 150M 1M RL | `quark` | F32, Q8_0, Q4_K_M | F32 and Q4_K_M: all match; on 7 texts, one of 2,149 tokens (past the window of 256), the F32 file's next-token log probabilities are within 0.002 of llama.cpp's; Q8_0 and Q4_K_M pick llama.cpp's token on all 6 short texts |
| Tritfold 0.6B (folded weights) | `qwen3` | PTQ1_0 | all match; on 6 short texts the next token is llama.cpp's and the log probabilities of its four likeliest are within 0.051; 40 greedy tokens equal llama.cpp's |
| Ternary Bonsai 2 2B (folded weights) | `qwen35` | PTQ1_0 | on 6 short texts the next token is llama.cpp's and the log probabilities of its four likeliest are within 0.080; exact, `--act 8` and `--stepwise` write the same 24 tokens |
| SenseNova Loop 9B (llama.cpp has no graph for it: compared with PyTorch, the file's weights in transformers' Qwen 3.5 modules and the model's own streams); tiny random (`tools/tiny_gguf.py sensenova_loop`, also with `--fixed`) | `sensenova_loop` | Q4_K_M, F32 | all match; the 9B file's logits after 7 prompts of 1 to 40 tokens are within 0.003 of PyTorch's (their range is 40), the same top token on all; three more random files are within 0.011 of PyTorch's, and the reference (tools/ref/snloop_ref.py) picks the same tokens |
| Raon-1 nano (llama.cpp has no graph for it: compared with tools/ref/rnano_ref.py, the model's own code in NumPy); tiny random (`tools/tiny_gguf.py raon1nano`) | `raon1nano` | Q4_K_M, F32 | real file: logits within 0.002 (range 33) of the reference after 7 prompts of 1 to 40 tokens, the same top token on all, also with `--act 8` and `--kv i8`; two random files: within 0.006 (range 84), the same top token on all; prefix files same |
| Obit Mallard 1.0 9B (llama.cpp has no graph for it: compared with PyTorch, the file's weights in transformers' Qwen 3.5 modules and the attention from the model's code); tiny random (`tools/tiny_gguf.py mallard`, a pick of 6 positions) | `mallard` | UD-Q3_K_XL, F32 | real file: the same top token after 7 prompts of 1 to 40 tokens, logits within 0.31 (range 26); PyTorch differs from itself by 0.28 between single and double precision, as a last digit can move a number a whole 4-bit step in the model's cache. Random files: with `--kv f64` within 1e-13 of tools/ref/q35ext_ref.py, with the default cache within 0.04 (range 42); prefix files same |
| tiny random (Matilda Quokka 1 is 40B and was not run; `tools/tiny_gguf.py quokka`) | `quokka` | F32 | with `--kv f64` within 1e-13 of tools/ref/q35ext_ref.py after 7 prompts of 1 to 40 tokens, with the default cache within 0.006 (range 46); prefix files same |
| Olala 1.0 mini 7A1B (llama.cpp has no graph for it: compared with tools/ref/olala_ref.py, written from the model's code in NumPy); two tiny random (`tools/tiny_gguf.py olala`, a window of 24) | `olala` | Q5_K_M, F32 | real file: logits after 1, 2, 3 and 6 tokens within 0.008 (range 21) of the reference, 4e-4 with `--kv f64`, the same top token on all, also with `--act 8`; every tensor equals the original weights. Random files: within 0.01 (range 37) after 7 prompts of 1 to 40 tokens, 1e-5 with `--kv f64`, the same top token on all, also with `--act 8` and `--kv i8`; prefix files same |
| ERNIE 5.5 Flash 512x10B (llama.cpp has no graph for it: compared with tools/ref/ernie5_ref.py, written in NumPy from SGLang's Apache-2.0 model); two tiny random (`tools/tiny_gguf.py ernie5_5`) with every tensor name of the real file | `ernie5_5` | F32, Q8_0, Q4_0 | random files: after 7 prompts within 0.026 (range 46) of the reference, 1e-13 with `--kv f64`, the same top token on all, also with `--act 8` on F32 and Q8_0; prefix files same. Tokenizer: ids equal to Hugging Face's on 3,105 texts. ail-llm itself was not run on the real file (its smallest is 73 GB); the reference on the real IQ2_XXS weights continues a sentence sensibly ("France": " is" 0.96, "The capital of France is": " Paris" the top token) |
| Maxwell V1 Flash 35B-A3B (llama.cpp has no graph for it: compared with tools/ref/maxwell_ref.py, written in NumPy from the model's own Apache-2.0 code); two tiny random (`tools/tiny_gguf.py maxwell-moe`: blocks of 4, sparse from the first token or from the 25th, one with an MTP layer) | `maxwell-moe` | F32, Q8_0, Q4_0 | random files: after 8 prompts of 1 to 90 tokens within 0.0082 (range 44) of the reference, 3e-14 with `--kv f64`, the same top token on all, also with `--kv i8`; Q8_0 and Q4_0 alike, with `--act 8` the same top token on 6 of 8; prefix files same. Tokenizer: ids equal to Hugging Face's on 3,105 texts, with both names the files use (`maxwell`, `maxwell-moe`). The reference on the published Q4_K and IQ4_XS weights (all 45 layers, read a part at a time) continues "The capital of France is" with " Paris" (0.98) and "the capital of Germany is" with " Berlin" (1.00); the whole file did not fit the checking machine, so ail-llm itself has not run it |
| tiny random (the published files are 44 GB and more; `tools/tiny_gguf.py nemochonk`, also with `--logit-bias`): 5 layers of 64, recurrent layers of 2 heads and two attention layers of 4 heads that pick 8 positions, a dense MLP, none, then 8 experts of 32 (3 used) in a latent width of 32 | `nemochonk` | F32 | all match (both files); 40 tokens after a 20-token and a 420-token prompt equal llama.cpp's on both; next-token log probabilities within 0.013 of llama.cpp's on 7 texts; prefix files same |
| Nemotron Labs Dory 2.0 4B (llama.cpp's side is its pull request 32766): NVIDIA's BF16 and NVFP4 files and a community Q6_K one; tiny random (`tools/tiny_gguf.py dory2`, `--loops 1`, `3`, `4` and `--last-loop`) | `dory2` | BF16, NVFP4, Q6_K, F32 | real files: the same top token as llama.cpp after 6 texts, next-token log probabilities of its top 4 within 0.03 (BF16, 2 loops), 0.18 (NVFP4, 2 loops) and 0.41 (Q6_K, at 1, 2, 3 and 4 loops, both cache modes); 8 texts give the same ids. Random files: within 0.0015 of llama.cpp's at every count and mode; all logits within 1.7e-13 of the reference (tools/ref/dory_ref.py) with `--kv f64`, 0.015 (range 40) by default, with `--act 8` and `--stepwise`, 0.65 with `--kv i8`, the same top token on 7 of 7 prompts (the reference feeds a token at a time, so the `last_loop` file is compared with `--stepwise`). A server answers mixed counts, in turn and at once, with the tokens each gives alone |
| the same two files in the two `mistral5` layouts (`tools/nemo_layouts.py`) | `mistral5` | F32 | logits within 1.3e-6 of the `nemochonk` file's (range 42), default and `--kv f64`; the published files (antirez Nano and Flash, mrfakename, danil-van, Contour C1) were loaded with their headers and empty data, and 5,100 texts give the ids of the converter's file |
| Aion 1.0 Instruct 2.3B | `aion` | Q8_0 | all match; the prompt ids equal llama.cpp's; on a 2,424-token prompt (past the window of 2,048) the tokens up to the end equal llama.cpp's with `--act llama`; on short prompts the texts part at near ties (0.08 between the two log probabilities) |

### CPU decode of the newer architectures

The newer families decoded 2 to 5 times slower than llama.cpp on the CPU while the
Llama-style decoder was close. The cause was serial work between the pooled regions: the
Mamba-2 scan and the Gated DeltaNet heads ran on the main thread, the GDN convolution,
the MoE router, Gemma's GELU and soft cap too, and the scan's and MoE's results were
copied and joined. All of it now runs in parts on the pool, each number computed the
same way as before (same bits: `./run.sh samebits`, and logits and tokens hashed in four
modes, `--kv f64`, `--stepwise`, `--kv f16`, `--act 8`, equal to the old build's).

- `ssm`: the scan's state rows are made by the tasks (`ref SsmPart`) and read through
  the state's `ref`, with no copy or join.
- `gdn`: one task a value head (`gdn_heads`); the short convolution in 8 parts.
- `moe`: the router in 8 parts; each down-product task makes and packs the activations
  of the experts its rows reach (whole experts a task), then runs their rows.
- `gq`: F32, F16 and BF16 rows by the bulk reads (`f32s_le`, `f16s_le`, `bf16s_le`).
- Gemma 3n and 4: the MLP's GELU and the final soft cap in parts.

Measured on a shared cloud box (load about 10), so only ratios: the serial share is the
main thread's samples outside pooled regions over all samples (2 threads, perf), the
CPU cost is single-thread task-clock a decode token, llama.cpp is `llama-bench -t 1`
tg32. Real timings are to be taken on the Mac and the PC.

| model | architecture | weights | checked | result | serial share before / after | CPU ms a token before / after | llama.cpp tok/s (1 thread) |
|---|---|---|---|---|---|---|---|
| Granite 4.0 H 350M | `granitehybrid` | Q4_K_M | cloud x86-64 | all match; same bits | 0.240 / 0.085 | 93 / 72 | 23.6 |
| Qwen3.5 0.8B | `qwen35` | Q8_0 | cloud x86-64 | all match; same bits | 0.137 / 0.042 | 176 / 181 (noise) | 11.8 |
| Granite 3.1 1B A400M Instruct | `granitemoe` | Q4_K_M | cloud x86-64 | all match; same bits | 0.121 / 0.072 | 63 / 62 | 25.3 |
| LFM2 350M | `lfm2` | Q4_K_M | cloud x86-64 | all match; same bits | 0.057 / 0.050 | 45 / 47 (noise) | 24.0 |
| Gemma 4 E2B it | `gemma4` | Q4_K_M | cloud x86-64 | same bits | 0.044 / 0.034 | 374 / 316 | 4.65 |
| Qwen2.5 0.5B Instruct (control) | `qwen2` | Q4_K_M | cloud x86-64 | same bits (paths untouched) | 0.045 / 0.049 | 99 / 108 (noise) | 14.0 |
| StableLM 2 Zephyr 1.6B | `stablelm` | Q4_K_M | cloud x86-64 | same bits (paths untouched) | | | 6.44 |
| OLMo 2 1B Instruct | `olmo2` | Q4_K_M | cloud x86-64 | same bits (paths untouched) | | | 6.94 |

Left: Qwen3.5 0.8B files with `ssm_alpha` and `ssm_beta` as two tensors (not the fused
`ssm_beta_alpha`, for example lmstudio-community's Q4_K_M) do not load ("attn_qkv: 6144
rows, expected 3072"); the GDN layer is only detected by the fused tensor. Gemma 4's F32
and BF16 per-layer products still widen each row to a list; a `dot_f32_le` and
`dot_bf16_le` kernel in AIL (like `dot_f16_le`) would remove that.

## `--gpu-layers exact` and `--gpu-head exact` checked in the cloud (x86-64, lavapipe)

Under Mesa's lavapipe (Vulkan on the CPU, `AIL_GPU=vulkan`): the greedy tokens of a prompt fed a
token at a time (`--stepwise`, 12 tokens) and the logits after it, written by `--logits`, with
`--gpu-layers exact --gpu-head exact` against the CPU alone. Equal means byte for byte, so the
same bits.

| model | architecture | weights | GPU products | tokens and logits |
|---|---|---|---|---|
| GPT-2 124M | `gpt2` | Q4_K_M | 72 of 72 | equal (also `--act 8`, `--kv i8`) |
| Pythia 160M | `gptneox` | Q4_K_M | 72 of 72 | equal |
| SmolLM2 135M Instruct | `llama` | Q3_K_M | 208 of 210 (2 Q5_1) | equal (also `--act 8`) |
| SmolLM2 135M Instruct | `llama` | Q4_K_M | 210 of 210 | equal (also `--act 8`) |
| Qwen2.5 0.5B Instruct | `qwen2` | Q4_K_M | 168 of 168 | equal (also `--act 8`) |
| Qwen3 0.6B | `qwen3` | Q8_0 | 196 of 196 | equal |
| Gemma 3 270M it | `gemma3` | Q8_0 | 126 of 126 | equal (also `--act 8`, `--kv f64`) |
| OLMo 2 0425 1B Instruct | `olmo2` | Q4_K_M | 112 of 112 | equal |
| EXAONE 4.0 1.2B | `exaone4` | Q4_K_M | 210 of 210 | equal |
| Granite 4.0 350M | `granite` | Q4_K_M | 196 of 196 | equal |
| OpenELM 270M Instruct | `openelm` | Q4_K_M | 112 of 112 | equal |
| BitNet b1.58 large | `bitnet` | Q4_K_M | 168 of 168 | equal |
| BLOOM 560M | `bloom` | Q4_K_M | 144 of 144 | equal (6 tokens) |
| Jais family 590M | `jais` | Q4_K_M | 168 of 168 | equal |
| tiny_starcoder_py | `starcoder` | Q8_0 | 120 of 120 | equal |
| Mamba 130M | `mamba` | Q4_K_M | 72 of 96 (24 F16) | equal |
| StableLM 2 1.6B | `stablelm` | Q4_K_M | 168 of 168 | equal (8 tokens) |
| Phi-2 | `phi2` | Q4_K_M | 192 of 192 | equal (6 tokens) |
| Gemma 2 2B it | `gemma2` | Q4_K_M | 182 of 182 | equal (4 tokens) |
| tiny random `deepseek2` (latent attention, absorbed), `dbrx`, `llama4`, `glm4moe`, `minicpm5_moe` | as named | Q8_0 of `tools/tiny_gguf.py` | every attention and dense product (16 to 23) | equal |
| LFM2 350M | `lfm2` | Q4_K_M | 92 of 92 | equal |

The tiny MLX model of `./run.sh samebits` keeps the plain decoder's whole-layer form:
`SAMEBITS_EXTRA="--gpu-layers exact --gpu-head exact" ./run.sh samebits` gives the same bits;
with `--kv i8` it takes the generic form, and its tokens and logits are equal too (both
activation modes). `CHECK_EXTRA="--gpu-layers exact --gpu-head exact" tools/check.py` gives
all match for GPT-2 and Gemma 3 270M, as without it.

