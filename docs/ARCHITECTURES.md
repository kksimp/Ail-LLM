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
llama.cpp's `build_moe_ffn`: softmax, sigmoid or gpt-oss gating, selection bias, group-limited
routing, shared experts, ReLU experts (SmallThinker), weights before the experts (Llama 4) and
GroveMoE's chunk experts; DeepSeek 2's latent attention (`src/llm/mla.ail`) runs files with
`attn_kv_b` and the absorbed form with `attn_k_b` and `attn_v_b`.

## Runs (63)

`llama`, `falcon`, `gpt2`, `gptneox`, `mpt`, `baichuan`, `starcoder`, `refact`, `bloom`, `stablelm`, `qwen`, `qwen2`, `qwen3`, `phi2`, `phi3`, `plamo`, `codeshell`, `orion`, `internlm2`, `minicpm`, `gemma`, `gemma2`, `gemma3`, `starcoder2`, `xverse`, `command-r`, `cohere2`, `olmo`, `olmo2`, `glm4`, `jais`, `nemotron`, `exaone`, `exaone4`, `granite`, `arcee`, `hunyuan-dense`, `smollm3`, `seed_oss`, `mistral3`, `qwen2moe`, `qwen3moe`, `olmoe`, `granitemoe`, `gpt-oss`, `deepseek2`, `ernie4_5`, `t5`, `smallthinker`, `afmoe`, `minicpm5_moe`, `bailingmoe`, `bailingmoe2`, `deepseek`, `ernie4_5-moe`, `dots1`, `hunyuan-moe`, `exaone-moe`, `glm4moe`, `phimoe`, `dbrx`, `llama4`, `grovemoe`

`t5` is an encoder-decoder (`src/llm/t5.ail`): the prompt goes through the encoder once,
then the decoder makes the tokens from `decoder_start_token_id`, with cross-attention
and relative position buckets; on the CPU, greedy or sampled, not the server yet.

## Embeddings (6)

`bert`, `nomic-bert`, `jina-bert-v2`, `modern-bert`, `t5encoder`, `gemma-embedding`

`ail-llm embed FILE.gguf TEXT` (`src/llm/enc.ail`, `src/llm/embed.ail`; the WordPiece
tokenizer in `src/llm/tok_wpm.ail`) prints the pooled, normalized vector as
`llama-embedding` does, pooling and dense projections from the metadata
([USAGE.md](USAGE.md#embeddings)).

## Encoders and embedding models, not yet (8)

`clip`, `nomic-bert-moe`, `neo-bert`, `jina-bert-v3`, `eurobert`, `gemma-embedding2`, `pangu-embedded`, `llama-embed`

## State-space, recurrent and hybrid models (16)

`qwen3next`, `plamo2`, `mamba`, `mamba2`, `jamba`, `falcon-h1`, `nemotron_h`, `nemotron_h_moe`, `rwkv6`, `rwkv6qwen2`, `rwkv7`, `arwkv7`, `granitehybrid`, `lfm2`, `lfm2moe`, `kimi-linear`

## Mixture of experts, not yet (18)

`grok`, `clover_moe`, `qwen3vlmoe`, `qwen35moe`, `cohere2moe`, `arctic`, `deepseek32`, `deepseek4`, `deepseek41`, `bailingmoe3`, `llada-moe`, `minimax-01`, `minimax-m2`, `minimax-m3`, `mistral4`, `mistral-large4`, `kimi-k3`, `kimi-k31`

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

## Checked in the cloud (x86-64)

`./run.sh check` for `t5`: the ids against `llama-tokenize` and greedy tokens against
`tools/ref/t5_ref.py`, and the greedy tokens against llama.cpp's `llama-simple` on three
prompts. `./run.sh embedcheck` for the encoders, three texts each: the ids against
`llama-tokenize`, and the vectors against `llama-embedding` twice: on the file itself
(`embed` rounding the products' inputs as llama.cpp does), and with `--exact` against
llama.cpp on the same weights written out as F32 (`llama-quantize --allow-requantize`),
which checks the graph without the rounding (USAGE.md, Embeddings).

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

Mixtures of experts, `python3 tools/check.py FILE.gguf` with `LLAMA_TOKENIZE` set (all match),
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

`arctic` is left out: a tiny random file matches the reference, but llama.cpp picks other
experts at some positions, and the difference was not found.
| T5 base encoder | `t5encoder` | Q8_0 | equals `tools/ref/t5_ref.py`'s encoder (cos 0.99999998 or more a token, `--exact`); llama-embedding differs (below) |

On a Q8_0 file the products' rounded inputs flip at block boundaries with any difference
in the last bit of single precision, which `embed` (double precision) cannot follow, so
the file's own vectors land within about 5e-4 of llama-embedding's in cosine; its own
vectors move by as much between its flash-attention settings. llama-embedding runs a
`t5encoder` file through the decoder path, where the attention is causal unless the file
says `attention.causal = false`, so its token vectors are those of a causal encoder;
`embed` attends both ways, as T5's encoder does (and as llama.cpp's `t5` encoder does).
