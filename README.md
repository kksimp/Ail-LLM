# ail-llm

A local language-model runner written in [AIL](https://github.com/kksimp/ail): it runs GGUF
files and MLX models on your own computer, with no Python and no ML framework. It is a proof of concept for AIL as a systems language and a race
against the usual Python-fronted stacks on start-up time, first-token latency, memory and
tokens per second.

**Fast, efficient, and the runner is written entirely in AIL.** No C and no Python. The GPU runs on
AIL's own kernels, and for some models on Metal kernels kept in the AIL source.

## What it does

- **Chat window.** Chat with a model on your own computer, on Windows, Linux and macOS
  ([docs/CHAT.md](docs/CHAT.md)).
- **Server and command line.** In the same app: a switch in the window, or `serve` in a terminal, answers `/v1/chat/completions` and `/v1/completions`, so programs that speak the
  OpenAI API can use it, with tools and JSON answers.
- **Models.** GGUF files and MLX model directories, for most of the model families llama.cpp runs
  ([the list](docs/ARCHITECTURES.md)).
- **More than chat.** Embeddings and reranking, and experimental speech, music, voice and picture commands
  ([docs/USAGE.md](docs/USAGE.md)).

![The chat window on a Mac, in a demo conversation](docs/chat-shots/mac-chat.png)

## Quick start

**Download** ail-llm for Windows x64, Linux x64 or macOS arm64 from the
[releases page](https://github.com/kksimp/Ail-LLM/releases). [docs/INSTALL.md](docs/INSTALL.md) has the first steps and
a small model to begin with.

**Or build it** from a checkout. `run.sh` fetches the AIL version pinned in `.ail-version` and builds on first use:

```sh
./run.sh chat                                                  # the chat window
./run.sh model.gguf "Write a haiku about rain" --chat          # one answer
./run.sh serve model.gguf --http 127.0.0.1:8080                # a server for other programs
```

An MLX model directory can stand in place of `model.gguf`. On Windows use `.\run.ps1` from PowerShell with the same arguments.

With no other options it picks the fastest settings whose answers are as good: the GPU on a Mac for most models, the CPU
elsewhere ([what runs when](docs/USAGE.md#what-runs-when-you-name-no-mode)). The GPU on Windows and Linux is experimental
and has to be asked for.

## Speed

Tokens per second on the GPU of an Apple M2 (8 GB). Each engine runs the same model file. The 1.5B ranges go over
prompts of 75, 425 and 800 tokens for mlx-lm and of 75 to 2,350 for llama.cpp, both engines in one session.

Against [mlx-lm](https://github.com/ml-explore/mlx-lm), MLX 4-bit files:

| model | measure | ail-llm | mlx-lm |
|---|---|---|---|
| Qwen2.5-Coder-1.5B | decode | **85.0 to 90.1** | 80.6 to 85.8 |
| Qwen2.5-Coder-1.5B | prompt | **517 to 771** | 454 to 713 |
| Qwen2.5-Coder-7B | decode | **21.7 to 22.4** | 18.5 to 21.5 |
| Qwen2.5-Coder-7B | prompt | 77 to 82 | **88 to 90** |

Against [llama.cpp](https://github.com/ggml-org/llama.cpp), GGUF files, Q4_K_M where nothing else is named:

| model | measure | ail-llm | llama.cpp |
|---|---|---|---|
| Qwen2.5-Coder-0.5B (Q8_0) | decode | **125 to 154** | 93 to 123 |
| Qwen2.5-Coder-0.5B (Q8_0) | prompt | 1,442 to 2,729 | **2,270 to 3,191** |
| Qwen2.5-Coder-1.5B | decode | 66.4 to 79.2 | 68.8 to 74.5 |
| Qwen2.5-Coder-1.5B | prompt | 449 to 755 | **643 to 880** |
| Qwen2.5-Coder-7B | decode | 19.9 to 20.1 | 19.8 to 19.9 |
| Qwen2.5-Coder-7B | prompt | 82 to 85 | 52 to 117 |
| Dory 2.0 4B (Q6_K), 1 to 4 loops | decode | **11.0 to 25.8** | 10.7 to 24.7 |
| Dory 2.0 4B (Q6_K), 1 to 4 loops | prompt | 106 to 242 | **107 to 252** |

On the CPU alone, the same Q4_K_M file, 4 threads:

| model | measure | ail-llm | llama.cpp |
|---|---|---|---|
| Qwen2.5-Coder-1.5B | decode | 44.2 to 51.1 | 47.0 to 48.5 |
| Qwen2.5-Coder-1.5B | prompt | **218** | 96 |

Peak memory on the GPU:

| model | file | ail-llm | other engine |
|---|---|---|---|
| Qwen2.5-Coder-1.5B | MLX 4-bit | **1.34 to 1.35 GB** owned | mlx-lm 1.31 to 1.73 GB owned |
| Qwen2.5-Coder-1.5B | Q4_K_M GGUF | 0.15 to 0.25 GB owned | **llama.cpp 0.12 to 0.25 GB** owned |
| Qwen2.5-Coder-7B | MLX 4-bit | **3.05 GB** owned (0.64 GB in the memory mode) | mlx-lm 4.77 GB owned |
| Qwen2.5-Coder-7B | Q4_K_M GGUF | **0.27 GB** owned | llama.cpp 0.33 GB owned |

Music, speech and voice models on the same M2, on the GPU (seconds, lower is better):

| task | ail-llm | other engine |
|---|---|---|
| song of 30 s, draft quality | **15.0 to 15.6** | acestep.cpp 48.2 to 48.8 |
| song of 180 s, draft quality | **44.9 to 47.6** | acestep.cpp 170.9 to 171.2 |
| song of 30 s, final quality | **69.5 to 70.0** | acestep.cpp 121.4 |
| song of 180 s, final quality | **301.2 to 301.6** | acestep.cpp 484.9 to 497.8 |
| plan a 30 s song | **4.2 to 4.3** | acestep.cpp 7.3 to 7.4 |
| plan a 180 s song | **14.1 to 14.4** | acestep.cpp 17.8 |
| split 180 s into stems | **6.7 to 7.1** | demucs-mlx 10.9 to 11.4 |
| transcribe a 10.4 s clip | **2.8 to 3.9** | mlx-whisper 8.2 to 8.3 |
| transcribe a 90 s song | **10.2 to 11.3** | mlx-whisper 28.1 to 28.6 |
| align words, 180 s of speech | **2.2 to 2.3** | PyTorch (CPU) 4.9 to 5.2 |
| convert a voice, 10 s clip | **19.0 to 19.3** | PyTorch 71 to 75 |
| remove echo, 20 s of voice | **9.8 to 9.9** | onnxruntime (CPU) 32.8 to 33.7 |
| upscale a picture, 1024 to 4096 px | **15.9 to 17.0** | Real-ESRGAN (ncnn) 29.7 to 30.6 |
| lyric assistant (Qwen3.5 4B), load and read 198 tokens | **3.2** | mlx-lm 3.5 |

More rows and memory:
[docs/BENCHMARKS.md](docs/BENCHMARKS.md#music-speech-and-voice-models).

The 7B MLX row is with the directory passed once through `./run.sh align` (see
[docs/USAGE.md](docs/USAGE.md)). The MLX models carry the AIL LoRA of [ail-train](https://github.com/kksimp/ail-train), as
does the 7B GGUF file; the 1.5B GGUF file is the public base model. Exact files, commands,
CPU numbers and how to reproduce: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Where it is behind

- **GGUF prompts on the GPU:** 449 to 755 tok/s on the 1.5B Q4_K_M file against 643 to 880 in llama.cpp, 70 to 92%
  of its speed; short prompts are furthest behind.
- **GGUF decode on the GPU after long prompts:** 66.4 tok/s on the 1.5B Q4_K_M file after 2,350 tokens against 68.8 in llama.cpp.
- **Starting a 7B model:** 26 to 28 s on the GGUF file and 42 to 47 s on the MLX file after
  `./run.sh align`, against 5 to 17 s.
- **The exact CPU mode on GGUF files** (`--act exact`, not the default): a little over half llama.cpp's decode speed.
- **Breadth on the GPU:** most of llama.cpp's architectures run from GGUF files on the CPU
  ([docs/ARCHITECTURES.md](docs/ARCHITECTURES.md)); the fast whole-token GPU path covers fewer. Windows runs
  with the same bits as macOS and Linux, on the CPU and on CUDA or Vulkan (`--gpu-token stdh`), at about a
  fifth of llama.cpp's GPU speed so far ([kksimp/ail#2166](https://github.com/kksimp/ail/issues/2166)).

## How it works

- **Weights stay quantized.** The model file is memory-mapped, and most formats are read in place.
- **CPU:** AIL's integer kernels over the performance cores. GGUF files start with 8-bit activations, which round slightly;
  the exact mode (`--act exact`) gives the tokens of a NumPy reference. Either way the bits are the same on every machine.
- **GPU:** a whole token (every layer, head and pick) runs on the device as one plan, with
  only the chosen token read back. Its numbers are close to the CPU's, not equal.
- **Decode is a memory read:** each token streams every weight once, so speed tracks
  memory bandwidth.
- **Exact shortcuts on the CPU:** greedy decoding skips head rows that cannot win, and repeated text is
  drafted and checked several tokens at once, with the same output.

## Docs

| doc | what is in it |
|---|---|
| [docs/INSTALL.md](docs/INSTALL.md) | the downloads: what they need, first steps |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | full tables, models, machine, reproduce |
| [docs/QUALITY.md](docs/QUALITY.md) | what each file type and CPU mode loses against the full-precision model, beside llama.cpp |
| [docs/USAGE.md](docs/USAGE.md) | every command and option, GGUF, drafts, serve, source layout |
| [docs/CHAT.md](docs/CHAT.md) | the chat window: models, Simple and Advanced modes, code checks |
| [docs/ARCHITECTURES.md](docs/ARCHITECTURES.md) | which of llama.cpp's architectures run, and which models were checked |
| [docs/GATE.md](docs/GATE.md) | checking AIL code with the compiler while a model writes it |
| [docs/REFERENCE.md](docs/REFERENCE.md) | log of every timed run |
| [docs/RESEARCH.md](docs/RESEARCH.md), [docs/EDGE.md](docs/EDGE.md), [docs/PLAN.md](docs/PLAN.md) | the research, ideas and first plan of November 2026 |

## Licence

AGPL-3.0, see [LICENSE](LICENSE). [THIRD-PARTY.md](THIRD-PARTY.md) names the work of others in it.
