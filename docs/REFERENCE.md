# Reference numbers

The fixed baseline every speed report is given against: "current vs reference". The
reference column is frozen (2026-11-29, commit 505ff6b, AIL c19a10d0) and changes only
when Kaleb says so; the current column is updated by the pull request that changes a
number, with the commit it was measured at. All runs are greedy, 8 threads on the Mac and
4 in the cloud box, the default half-precision KV cache, the 1.5B coder model.

How to measure: `./build/ail-llm MODEL "PROMPT" -n 96 --chat` prints prompt and generated
tokens a second (twice, the better one); `./run.sh bench MODEL_DIR 96` adds mlx-lm and
peak memory; `ail-llm kernels MODEL` gives the products of one token.

## Mac (M2, 8 GB), MLX 4-bit directory

| | reference | current | change |
|---|---|---|---|
| decode, exact | 11.1 tok/s | 11.1 tok/s (083a9cd) | |
| decode, `--act 8` | 18.8 tok/s | 18.8 tok/s (083a9cd) | |
| prompt of 47 tokens, exact | 27.0 tok/s | 27.0 tok/s (083a9cd) | |
| prompt of 47 tokens, `--act 8` | 34.4 tok/s | 34.4 tok/s (083a9cd) | |
| prompt of 750 tokens, exact | 29.9 tok/s | 29.9 tok/s (5474d81) | |
| prompt of 750 tokens, `--act 8` | 37.7 tok/s | 37.7 tok/s (5474d81) | |
| products of one token, exact | 72 ms | 72 ms (083a9cd) | |
| products of one token, `--act 8` | 36 ms | 36 ms (083a9cd) | |
| peak memory footprint, exact | 56 MiB | 56 MiB (c144c55) | |
| peak memory footprint, `--act 8` | 57 MiB | 57 MiB (c144c55) | |
| peak resident size, with the mapped model file | 887 MiB | 887 MiB (c144c55) | |
| mlx-lm, decode and prompt | to measure (mlx-lm is not installed on the Mac) | | |
| llama.cpp, decode and prompt | to measure (no llama.cpp and no GGUF file on the Mac) | | |

Earlier points, for the trend: exact decode was 5.2 tok/s before `block_u4i8`
(2026-11-28) and 10.9 with it; `--act 8` was 10.6 before its kernel path.

## Cloud box (4-core x86, noisy by about 10%)

| | reference | current | change |
|---|---|---|---|
| MLX 4-bit directory, decode exact | 6.5 tok/s | 6.5 tok/s | |
| MLX 4-bit directory, decode `--act 8` | 7.5 tok/s | 7.5 tok/s | |
| MLX 4-bit directory, prompt exact | 19 tok/s | 19 tok/s | |
| Q4_0 file, decode exact | 5.9 tok/s | 5.9 tok/s | |
| Q4_0 file, decode `--act 8` | 7.9 tok/s | 7.9 tok/s | |
| Q4_0 file, prompt exact | 7.2 tok/s | 14.4 tok/s | +100% |
| Q4_0 file, prompt `--act 8` | 9.4 tok/s | 15.6 tok/s | +66% |
| Q4_K_M file, decode exact | 5.3 tok/s | 5.3 tok/s | |
| Q4_K_M file, decode `--act 8` | 7.7 tok/s | 7.7 tok/s | |
| Q4_K_M file, prompt exact | 6.8 tok/s | 12.5 tok/s | +84% |
| Q4_K_M file, prompt `--act 8` | 8.9 tok/s | 21 tok/s | +136% |
| Q8_0 file, decode exact | 5.8 tok/s | 5.8 tok/s | |
| Q8_0 file, decode `--act 8` | 7.4 tok/s | 7.4 tok/s | |
| Q8_0 file, prompt exact | 5.6 tok/s | 11.6 tok/s | +107% |
| Q8_0 file, prompt `--act 8` | 7.7 tok/s | 12.6 tok/s | +64% |
| heap after load and one generation, MLX directory | 265 MB | 265 MB | |

GGUF prompts are measured on 172 tokens, the MLX prompt on 750.

The box's speed moves between sessions, so a current number is the last one scaled by an
A/B in one session. Q6_K matrices in blocks: the build before gave 13.8 and 19.7 tok/s
(exact, `--act 8`) and the build with it 15.1 and 22.6, on 166 tokens of a Q4_K_M file.
