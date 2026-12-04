# ail-llm

A local language-model runner written in [AIL](https://github.com/kksimp/ail): it loads an
MLX-quantized model, tokenizes, runs the transformer and generates text, with no Python
and no ML framework. It is a proof of concept for AIL as a systems language and a race
against the usual Python-fronted stacks on start-up time, first-token latency, memory and
tokens per second.

**Fast, efficient, and the runner is written entirely in AIL.** No C, no Python, no hand-written GPU shaders.

## Speed

Tokens per second on the GPU of an Apple M2 (8 GB). Each engine runs the same model file.

Against [mlx-lm](https://github.com/ml-explore/mlx-lm), MLX 4-bit files:

| model | measure | ail-llm | mlx-lm |
|---|---|---|---|
| Qwen2.5-Coder-1.5B | decode | **96.0 to 96.8** | 83.0 |
| Qwen2.5-Coder-1.5B | prompt | 409 to 489 | **621** |
| Qwen2.5-Coder-7B | decode | **21.7 to 22.4** | 18.5 to 21.5 |
| Qwen2.5-Coder-7B | prompt | 77 to 82 | **88 to 90** |

Against [llama.cpp](https://github.com/ggml-org/llama.cpp), Q4_K_M GGUF files:

| model | measure | ail-llm | llama.cpp |
|---|---|---|---|
| Qwen2.5-Coder-1.5B | decode | **77.5 to 79.1** | 74.6 |
| Qwen2.5-Coder-1.5B | prompt | 316 to 460 | **701** |
| Qwen2.5-Coder-7B | decode | 18.8 | **19.8 to 19.9** |
| Qwen2.5-Coder-7B | prompt | 80 to 84 | 52 to 117 |

Peak memory on the GPU:

| model | file | ail-llm | other engine |
|---|---|---|---|
| Qwen2.5-Coder-1.5B | MLX 4-bit | 1.9 GB resident | **mlx-lm 1.2 GB** resident |
| Qwen2.5-Coder-1.5B | Q4_K_M GGUF | **1.04 GB** resident | llama.cpp 2.1 GB resident |
| Qwen2.5-Coder-7B | MLX 4-bit | **3.05 GB** owned (0.64 GB in the memory mode) | mlx-lm 4.77 GB owned |
| Qwen2.5-Coder-7B | Q4_K_M GGUF | **0.27 GB** owned | llama.cpp 0.33 GB owned |

The 7B MLX row is with the directory passed once through `./run.sh align` (see
[docs/USAGE.md](docs/USAGE.md)). The MLX models carry the AIL LoRA of [ail-train](https://github.com/kksimp/ail-train), as
does the 7B GGUF file; the 1.5B GGUF file is the public base model. Exact files, commands,
CPU numbers and how to reproduce: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Where it is behind

- **Prompts on the GPU:** 409 to 489 tok/s on the 1.5B MLX file and 316 to 460 on the GGUF
  file, against 621 and 701 for the other engines; short prompts are slowest
  ([kksimp/ail#2144](https://github.com/kksimp/ail/issues/2144)).
- **Starting a 7B model:** 26 to 28 s on the GGUF file and 42 to 47 s on the MLX file after
  `./run.sh align`, against 5 to 17 s ([kksimp/ail#2145](https://github.com/kksimp/ail/issues/2145)).
- **7B decode on the GGUF file:** 5% behind llama.cpp
  ([kksimp/ail#2171](https://github.com/kksimp/ail/issues/2171)).
- **CPU decode on GGUF files:** about half llama.cpp's speed in the exact mode.
- **Breadth:** one architecture (Qwen2). Windows runs the CPU path with the same bits as macOS and
  Linux, but its threads are slow to wake ([kksimp/ail#2196](https://github.com/kksimp/ail/issues/2196))
  and it has no GPU path yet ([kksimp/ail#2166](https://github.com/kksimp/ail/issues/2166)).

## Quick start

```sh
./run.sh MODEL_DIR "Write hello world in AIL" --chat                    # CPU
./run.sh MODEL_DIR "Write hello world in AIL" --chat --gpu-token stdh   # GPU (Metal)
./run.sh model.gguf "Write hello world in AIL" --chat                   # a GGUF file
./run.sh serve MODEL_DIR --http 127.0.0.1:8080                          # HTTP server
./run.sh chat                                                           # chat window (docs/CHAT.md)
```

On Windows, the same commands go through `run.ps1` from PowerShell: `.\run.ps1 model.gguf "Write hello world in AIL" --chat`.

`run.sh` (and `run.ps1`) builds ail-llm with the AIL version pinned in `.ail-version` on first use.
`MODEL_DIR` is an MLX model directory. Every command and option: [docs/USAGE.md](docs/USAGE.md).

## How it works

- **Weights stay quantized.** The model file is memory-mapped and read in place, never unpacked.
- **CPU:** AIL's integer kernels over the performance cores. Token for token the same as a
  NumPy reference, and the same bits on every machine.
- **GPU:** a whole token (every layer, head and pick) runs on the device as one plan, with
  only the chosen token read back.
- **Decode is a memory read:** each token streams every weight once, so speed tracks
  memory bandwidth.
- **Exact shortcuts:** greedy decoding skips head rows that cannot win, and repeated text is
  drafted and checked several tokens at once, with the same output.

## Docs

| doc | what is in it |
|---|---|
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | full tables, models, machine, reproduce |
| [docs/USAGE.md](docs/USAGE.md) | every command and option, GGUF, drafts, serve, source layout |
| [docs/CHAT.md](docs/CHAT.md) | the chat window: models, Simple and Advanced modes, code checks |
| [docs/ARCHITECTURES.md](docs/ARCHITECTURES.md) | which of llama.cpp's architectures run, and which models were checked |
| [docs/REFERENCE.md](docs/REFERENCE.md) | log of every timed run |
| [docs/RESEARCH.md](docs/RESEARCH.md), [docs/EDGE.md](docs/EDGE.md), [docs/PLAN.md](docs/PLAN.md) | research, ideas, plan |

## Licence

AGPL-3.0, see [LICENSE](LICENSE).
