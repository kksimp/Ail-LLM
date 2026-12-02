# Benchmarks

The measured numbers behind the [README](../README.md): machine, models, commands, and where
ail-llm is behind. Every run, with its commit and the machine's state, is logged in
[REFERENCE.md](REFERENCE.md).

## Setup

**Machine:** Apple M2, 8 GB unified memory, macOS, nothing else running (no other job
beside the timed runs; busy-machine readings are never reported). **ail-llm** commit
9daf04f (the 1.5B GPU readings of 96.6 to 96.8 and 74.8 to 74.9 tok/s: a948117), built with AIL b40e6f8b1 (the code of seed `seed-2026.12.02b`, pinned in
[.ail-version](../.ail-version)). Greedy decoding, a 74-token chat prompt, 96 new tokens, the
model on the internal disk. Each ail-llm number is one of three runs; the range is given.

**Models:**

| name below | model | file |
|---|---|---|
| 1.5B MLX 4-bit | [Qwen2.5-Coder-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct) with the AIL LoRA of [ail-train](https://github.com/kksimp/ail-train) (PC run 1) merged, converted with `mlx_lm.convert` to 4 bits, group size 64, bf16 scales | an MLX model directory (not published) |
| 1.5B Q4_K_M | [Qwen2.5-Coder-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF), the public base model, no training | `qwen2.5-coder-1.5b-instruct-q4_k_m.gguf` from Qwen's GGUF repository, 1,117,320,768 bytes |

The other engines: [mlx-lm](https://github.com/ml-explore/mlx-lm) 0.32.2 on the same MLX
directory; [llama.cpp](https://github.com/ggml-org/llama.cpp) 1.0.0 (Homebrew, build 12359,
commit b1b770d90) on the same Q4_K_M file, `-ngl 99` for the GPU and `-ngl 0` for the CPU.
They were timed on the same Mac with `./run.sh bench` (2026-11-29, median of three cold
runs, a 161-token prompt, so their decode runs a little further into the context).

## GPU decode (`--gpu-token stdh`)

| engine | model | decode | prompt |
|---|---|---|---|
| **ail-llm** | 1.5B MLX 4-bit | **89.7 to 96.8 tok/s** | 94.9 to 95.6 tok/s |
| mlx-lm | 1.5B MLX 4-bit | 83.0 tok/s | 621 tok/s |
| **ail-llm** | 1.5B Q4_K_M | **74.8 to 77.3 tok/s** | 70.4 tok/s |
| llama.cpp | 1.5B Q4_K_M | 74.6 tok/s | 701 tok/s |

`stdh` keeps the weights quantized on the device, dequantizes them in registers and
multiplies with half-precision activations. It is not bit exact: its logits differ from the
CPU exact path's by at most 0.021 (MLX) and 0.011 (GGUF), and it chose the same token as the
exact path at 58 of 58 measured positions and gave the same tokens on every timed prompt.
A decode token is 11.0 ms at position 64, 11.0 at 255 and 12.0 at 1023 (MLX).

## CPU (no GPU)

| engine | model | decode | prompt |
|---|---|---|---|
| ail-llm, exact | 1.5B MLX 4-bit | 44.9 tok/s | 74 tok/s |
| ail-llm, `--act 8` | 1.5B MLX 4-bit | 50.2 tok/s | 144 to 149 tok/s |
| ail-llm, exact | 1.5B Q4_K_M | 24.3 tok/s | 37.7 tok/s |
| ail-llm, `--act 8` | 1.5B Q4_K_M | 33.9 tok/s | 57 tok/s |
| llama.cpp | 1.5B Q4_K_M | 47.2 tok/s | 100 tok/s |

"Exact" is the default path: the same tokens as the NumPy reference. `--act 8` is an
opt-in mode with 8-bit activations (a rounding correction keeps the logits within about
0.3 to 0.6 of the exact ones; not the same tokens on every prompt).

## Memory

| engine | model | peak resident size | peak footprint |
|---|---|---|---|
| ail-llm `stdh` (GPU) | 1.5B MLX 4-bit | 2,045 MB | 1,163 MB |
| mlx-lm (GPU) | 1.5B MLX 4-bit | 1,209 MB | |
| ail-llm `stdh` (GPU) | 1.5B Q4_K_M | 1,477 MB | 1,211 MB |
| llama.cpp (GPU) | 1.5B Q4_K_M | 2,101 MB | |
| llama.cpp (CPU) | 1.5B Q4_K_M | 2,836 MB | |

Peak resident size counts the mapped model file; the footprint is the memory the process
owns (`/usr/bin/time -l`). On the CPU ail-llm reads the weights in place from the mapped
file, so its own footprint stays under 100 MB on this model (see
[docs/REFERENCE.md](REFERENCE.md)).

## Where it is behind

- **Prompts on the GPU.** `stdh` feeds the prompt one token a step, so a prompt runs at
  decode speed (70 to 96 tok/s) where llama.cpp reads 701 tok/s and mlx-lm 621. A batched
  float prompt pass waits on AIL ([kksimp/ail#2091](https://github.com/kksimp/ail/issues/2091)).
  The exact GPU forms (`std`, `std1`) batch prompts but decode slower.
- **CPU decode.** On the Q4_K_M file the exact path runs at half llama.cpp's speed, and
  the 8-bit mode at 72%. On the MLX file the exact path is 5% under llama.cpp's Q4_K_M
  number (different files, so not a strict comparison).
- **Memory on the MLX file with `stdh`**: more resident memory than mlx-lm.
- **Breadth.** One architecture, no Windows build yet.

## 7B

Same M2, 2026-12-02 (1:09 to 2:11 PM ET): no other job, load average under 3, the model
copied to the internal disk. The 8 GB machine already had 5 to 6.5 GB of swap in use before
every run, since a 7B model at 4 bits fills most of its memory. ail-llm a948117 (the
load-check limit of pull request 86; ef98c71 decodes the same) on AIL b40e6f8b1. A 74-token
chat prompt (53 tokens with llama.cpp's own template), 48 new tokens, greedy, two runs each.

| name | model | file |
|---|---|---|
| 7B MLX 4-bit | [Qwen2.5-Coder-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct) with ail-train's AIL LoRA (PC run 1, final) merged, 4 bits, group size 64 | MLX directory, 4,284,346,792 bytes (not published) |
| 7B Q4_K_M | Qwen2.5-Coder-7B-Instruct with ail-train's AIL LoRA (PC run 3, final) merged | `model-Q4_K_M.gguf`, 4,683,073,536 bytes (not published) |

| engine | model | decode | prompt | load | peak footprint |
|---|---|---|---|---|---|
| **ail-llm** `stdh` (GPU) | 7B MLX 4-bit | **21.9 to 22.0 tok/s** | 21.2 to 21.5 tok/s | 75 to 99 s | 4,634 MB |
| mlx-lm 0.32.2 (GPU) | 7B MLX 4-bit | 18.6 (cold), 21.6 (warm) tok/s | 76.2 (cold), 10.0 (warm) tok/s | whole run 10.5 to 18 s | 4,660 to 4,743 MB |
| **ail-llm** `stdh` (GPU) | 7B Q4_K_M | **19.3 to 19.4 tok/s** | 18.6 to 19.1 tok/s | 76 to 84 s | 4,893 MB |
| llama.cpp 1.0.0 (GPU, `-ngl 99`) | 7B Q4_K_M | 17.3, 19.0 tok/s | 14.4 (cold), 33.8 (warm) tok/s | 1.8 to 4.1 s | 325 to 337 MB (weights mapped; resident 2.2 to 2.5 GB) |
| ail-llm, exact (CPU) | 7B MLX 4-bit | 10.2 tok/s | 5.0 tok/s | 0.2 s | 166 MB |

Behind on the 7B today:

- **Load time.** ail-llm uploads the weights and compiles its GPU plan at start (28 to 39 s of
  the load), then checks the device against the CPU; on this machine that is 75 to 99 s
  against a few seconds for the other two (kksimp/ail issue 2119).
- **Memory on the GPU.** ail-llm's GPU forms hold their own copy of the weights, so the
  footprint is the model's size; llama.cpp maps the file and owns about 330 MB.
- **Prompts on the GPU** go one token a step, as on the 1.5B.
- `--act 8` on the CPU does not fit: it thrashes (1.7 tok/s) on this 8 GB machine.

The full per-run table (load ms, wall time, resident size, the ids) is in the run log the
numbers come from; the earlier 7B readings from a busy machine and the USB disk are not used.

## Reproduce

The prompt of every table here is [tools/bench/chat-prompt.txt](../tools/bench/chat-prompt.txt)
(224 bytes, no final newline; 74 tokens with `--chat`). The 1.5B rows generate 96 tokens,
the 7B rows 48. Each run was wrapped in `/usr/bin/time -l` for the memory columns
("maximum resident set size" and "peak memory footprint").

```sh
./run.sh build
P="$(cat tools/bench/chat-prompt.txt)"
./build/ail-llm MODEL_DIR "$P" -n 96 --chat --no-lookup --gpu-token stdh   # GPU, MLX directory
./build/ail-llm MODEL.gguf "$P" -n 96 --chat --no-lookup --gpu-token stdh  # GPU, GGUF file
./build/ail-llm MODEL_DIR "$P" -n 96 --chat --no-lookup                    # CPU, exact
./build/ail-llm MODEL_DIR "$P" -n 96 --chat --no-lookup --act 8            # CPU, 8-bit activations
mlx_lm.generate --model MODEL_DIR --prompt "$P" --max-tokens 96 --temp 0   # mlx-lm 0.32.2
llama-completion -m MODEL.gguf -p "$P" -n 96 --temp 0 -ngl 99 --no-warmup  # llama.cpp 1.0.0 (-ngl 0: CPU)
./run.sh kernels MODEL_DIR --gpu-token stdh   # ms a token at positions 64, 255, 1023
```

`./run.sh bench MODEL_DIR 96` is the script that timed the other engines' rows (2026-11-29,
its own 161-token prompt, ail-llm without `--chat`); set `MLX_PY=...`,
`LLAMA_CLI=.../llama-completion` and `GGUF=...` for those engines.

Timings go to standard error (load, prompt tok/s, first token, generated tok/s). Every run
behind these tables, with its commit, AIL commit, prompt and the machine's state, is in
[docs/REFERENCE.md](REFERENCE.md), next to the frozen reference column of 2026-11-29.

