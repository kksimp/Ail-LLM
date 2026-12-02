# Benchmarks

The measured numbers behind the [README](../README.md): machine, models, commands, and where
ail-llm is behind. Every run, with its commit and the machine's state, is logged in
[REFERENCE.md](REFERENCE.md).

## Setup

**Machine:** Apple M2, 8 GB unified memory, macOS, nothing else running (no other job
beside the timed runs; busy-machine readings are never reported). **ail-llm** commit
9daf04f, built with AIL b40e6f8b1 (the code of seed `seed-2026.12.02b`, pinned in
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
| **ail-llm** | 1.5B MLX 4-bit | **89.7 to 95.2 tok/s** | 95.6 tok/s |
| mlx-lm | 1.5B MLX 4-bit | 83.0 tok/s | 621 tok/s |
| **ail-llm** | 1.5B Q4_K_M | **75.3 to 77.3 tok/s** | 70.4 tok/s |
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

The 7B timings on a quiet Mac are being run now and will be added here.

## Reproduce

```sh
./run.sh build
./build/ail-llm MODEL_DIR "PROMPT" -n 96 --chat --gpu-token stdh   # GPU, MLX directory
./build/ail-llm MODEL.gguf "PROMPT" -n 96 --chat --gpu-token stdh  # GPU, GGUF file
./build/ail-llm MODEL_DIR "PROMPT" -n 96 --chat                    # CPU, exact
./build/ail-llm MODEL_DIR "PROMPT" -n 96 --chat --act 8            # CPU, 8-bit activations
./run.sh bench MODEL_DIR 96          # ail-llm against mlx-lm and llama.cpp (LLAMA_CLI=..., GGUF=...)
./run.sh kernels MODEL_DIR --gpu-token stdh   # ms a token at positions 64, 255, 1023
```

Timings go to standard error (load, prompt tok/s, first token, generated tok/s). Every run
behind these tables, with its commit, AIL commit, prompt and the machine's state, is in
[docs/REFERENCE.md](REFERENCE.md), next to the frozen reference column of 2026-11-29.

