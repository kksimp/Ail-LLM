# Architectures

What `ail-llm` runs from GGUF files, against the 185 architectures llama.cpp names
(`src/llama-arch.cpp`, master of 2026-12-04). Every supported one is driven by the
file's metadata, with no per-model code, and checked with `tools/check.py`: token for
token against `tools/ref/gguf_ref.py`, and the ids against `llama-tokenize`.

Architectures beyond the plain decoder (Qwen 2) run on the CPU only for now, and the GPU
and Neural Engine options refuse them with a note, with one exception: `--gpu-token stdf`
and `stdh` run a GGUF file of Q4_K and Q6_K matrices in llama.cpp's rotation order (Llama,
Mistral, SmolLM2, Falcon 3) or with an embedding scale, the q and k rows put in Hugging
Face's order at upload. Files that scale their rotation frequencies (Llama 3's
`rope_freqs`, YaRN) stay on the CPU until std.gpu.token takes them (kksimp/ail#2293). Weights: Q2_K to Q6_K, Q4_0, Q5_0,
Q8_0 on the integer kernels; F32, F16, BF16, Q4_1, Q5_1, MXFP4 and Q5_0 experts by dequantized
rows (kernels asked for in kksimp/ail#2270). Mixtures of experts (`src/llm/moe.ail`) follow
llama.cpp's `build_moe_ffn`: softmax, sigmoid or gpt-oss gating, selection bias, shared experts;
DeepSeek 2's latent attention (`src/llm/mla.ail`) runs files with `attn_kv_b`, not the absorbed
`attn_k_b` form yet. LFM2's short convolutions (`src/llm/lfm.ail`) and Qwen3-Next's gated
delta net and gated attention (`src/llm/gdn.ail`) keep their state beside the KV cache and
rewind with it, so prompt reuse and drafts work on them; prefix files refuse them for now.

## Runs (50)

`llama`, `falcon`, `gpt2`, `gptneox`, `mpt`, `baichuan`, `starcoder`, `refact`, `bloom`, `stablelm`, `qwen`, `qwen2`, `qwen3`, `phi2`, `phi3`, `plamo`, `codeshell`, `orion`, `internlm2`, `minicpm`, `gemma`, `gemma2`, `gemma3`, `starcoder2`, `xverse`, `command-r`, `cohere2`, `olmo`, `olmo2`, `glm4`, `jais`, `nemotron`, `exaone`, `exaone4`, `granite`, `arcee`, `hunyuan-dense`, `smollm3`, `seed_oss`, `mistral3`, `qwen2moe`, `qwen3moe`, `olmoe`, `granitemoe`, `gpt-oss`, `deepseek2`, `ernie4_5`, `lfm2`, `lfm2moe`, `qwen3next`

## Encoders and embedding models, no text generation (15)

`clip`, `bert`, `modern-bert`, `nomic-bert`, `nomic-bert-moe`, `neo-bert`, `jina-bert-v2`, `jina-bert-v3`, `eurobert`, `gemma-embedding`, `gemma-embedding2`, `t5`, `t5encoder`, `pangu-embedded`, `llama-embed`

## State-space, recurrent and hybrid models (13)

`plamo2`, `mamba`, `mamba2`, `jamba`, `falcon-h1`, `nemotron_h`, `nemotron_h_moe`, `rwkv6`, `rwkv6qwen2`, `rwkv7`, `arwkv7`, `granitehybrid`, `kimi-linear`

## Mixture of experts, not yet (33)

`llama4`, `grok`, `clover_moe`, `qwen3vlmoe`, `qwen35moe`, `phimoe`, `cohere2moe`, `dbrx`, `arctic`, `deepseek`, `deepseek32`, `deepseek4`, `deepseek41`, `glm4moe`, `exaone-moe`, `bailingmoe`, `bailingmoe2`, `bailingmoe3`, `dots1`, `afmoe`, `minicpm5_moe`, `ernie4_5-moe`, `hunyuan-moe`, `smallthinker`, `llada-moe`, `grovemoe`, `minimax-01`, `minimax-m2`, `minimax-m3`, `mistral4`, `mistral-large4`, `kimi-k3`, `kimi-k31`

## Speech and audio models (6)

`wavtokenizer-dec`, `qwen3tts`, `pockettts`, `moshi`, `zonos3`, `kokoro`

## Diffusion language models (4)

`dream`, `llada`, `llada-moe`, `rnd1`

## Other decoders, not yet (65)

`deci`, `gptj`, `qwen2vl`, `sensenova_u1`, `flint`, `qwen3vl`, `qwen35`, `clef`, `clef-omni`, `vllm-decision2`, `qwen4exp`, `plamo3`, `minicpm3`, `gemma3n`, `gemma4`, `gemma4-assistant`, `maple`, `muse-glimmer`, `muse-spark`, `openelm`, `deepseek2-ocr`, `xing4_0`, `chatglm`, `glm-dsa`, `bitnet`, `jais2`, `metis16`, `graniteswitch`, `granite_swa`, `chameleon`, `plm`, `dots3note`, `laguna`, `hunyuan_vl`, `hy_v3`, `hy_v4`, `hy_v4_flash`, `lfm3`, `zaya1`, `apertus`, `hrm_text`, `limite`, `cogvlm`, `eagle3`, `dflash`, `paddleocr`, `mimo2`, `step35`, `spark2_5`, `maincoder`, `maion-coder`, `raon1`, `glm5-next`, `talkie`, `mellum`, `nanbeige`, `tiny-voca`, `k2-horizon`, `beam`, `ergo`, `kolibri1`, `ricursive`, `inkling2`, `inkling2_loop`, `domynedge`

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

## Checked in the cloud

Each against `tools/ref/gguf_ref.py` (`tools/check.py`: "all match" with `--kv f64` and the
default cache), the ids against `llama-tokenize` (`tools/tokcheck.py`, 60 texts), and the
first 32 greedy tokens of a short prompt against llama.cpp's `llama-simple` (master of
2026-12-06). The last two models have no small official GGUF: converted from Hugging Face
with llama.cpp's `convert_hf_to_gguf.py` (F16).

| model | architecture | weights | where | result |
|---|---|---|---|---|
| LFM2 350M (LiquidAI/LFM2-350M-GGUF) | `lfm2` | Q8_0 | cloud x86-64 | all match; ids and 32 tokens equal llama.cpp's |
| Qwen3-Next 70M TinyStories (theo77186, converted) | `qwen3next` | F16 | cloud x86-64 | all match; ids and 32 tokens equal llama.cpp's; `trace` all match |
| tiny-random/lfm2-moe (random weights, converted) | `lfm2moe` | F16 | cloud x86-64 | all match; ids and 32 tokens equal llama.cpp's |
