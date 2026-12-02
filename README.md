# ail-llm

A local language-model runner written in [AIL](https://github.com/kksimp/ail): it loads an
MLX-quantized model, tokenizes, runs the transformer and generates text, with no Python
and no ML framework. It is a proof of concept for AIL as a systems language and a race
against the usual Python-fronted stacks on start-up time, first-token latency, memory and
tokens per second.

**Fast, efficient, and the runner is written entirely in AIL.** No C, no Python, no hand-written GPU shaders.

## Speed

GPU decode on an Apple M2 (8 GB), same model files for every engine:

| model | ail-llm | mlx-lm | llama.cpp |
|---|---|---|---|
| Qwen2.5-Coder-1.5B (AIL-tuned), MLX 4-bit | **89.7 to 96.8 tok/s** | 83.0 tok/s | |
| Qwen2.5-Coder-1.5B, Q4_K_M GGUF | **74.8 to 77.3 tok/s** | | 74.6 tok/s |
| Qwen2.5-Coder-7B (AIL-tuned), MLX 4-bit | **21.9 to 22.0 tok/s** | 18.6 to 21.6 tok/s | |
| Qwen2.5-Coder-7B (AIL-tuned), Q4_K_M GGUF | **19.3 to 19.4 tok/s** | | 17.3 to 19.0 tok/s |

| | ail-llm | mlx-lm | llama.cpp |
|---|---|---|---|
| Memory, Q4_K_M on the GPU (peak resident) | **1,477 MB** | | 2,101 MB |
| Memory, MLX 4-bit on the GPU (peak resident) | 2,045 MB | **1,209 MB** | |

Exact models, commands, CPU numbers and how to reproduce: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Where it is behind

- **Prompt processing on the GPU:** one token a step, about 96 tok/s against llama.cpp's 701.
  Waits on [kksimp/ail#2091](https://github.com/kksimp/ail/issues/2091).
- **7B start-up and memory:** 75 to 99 s to load against a few seconds, and the GPU path
  holds its own copy of the weights (4.6 to 4.9 GB) where llama.cpp maps the file.
- **CPU decode on GGUF files:** about half llama.cpp's speed.
- **Breadth:** one architecture (Qwen2), macOS and Linux only for now.

## Quick start

```sh
./run.sh MODEL_DIR "Write hello world in AIL" --chat                    # CPU
./run.sh MODEL_DIR "Write hello world in AIL" --chat --gpu-token stdh   # GPU (Metal)
./run.sh model.gguf "Write hello world in AIL" --chat                   # a GGUF file
./run.sh serve MODEL_DIR --http 127.0.0.1:8080                          # HTTP server
```

`run.sh` builds ail-llm with the AIL version pinned in `.ail-version` on first use.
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

| | |
|---|---|
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | full tables, models, machine, reproduce |
| [docs/USAGE.md](docs/USAGE.md) | every command and option, GGUF, drafts, serve, source layout |
| [docs/REFERENCE.md](docs/REFERENCE.md) | log of every timed run |
| [docs/RESEARCH.md](docs/RESEARCH.md), [docs/EDGE.md](docs/EDGE.md), [docs/PLAN.md](docs/PLAN.md) | research, ideas, plan |

## Licence

AGPL-3.0, see [LICENSE](LICENSE).
