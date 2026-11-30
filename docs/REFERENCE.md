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
| decode, exact | 11.1 tok/s | 19.6 tok/s (chain 42) | +77% |
| decode, `--act 8` | 18.8 tok/s | 27.7 tok/s (chain 42) | +47% |
| prompt of 38 to 47 tokens, exact | 27.0 tok/s | 23.0 tok/s (chain 42) | -15% |
| prompt of 38 to 47 tokens, `--act 8` | 34.4 tok/s | 32.4 tok/s (chain 42) | -6% |
| prompt of 750 to 820 tokens, exact | 29.9 tok/s | 27.5 tok/s (chain 42) | -8% |
| prompt of 750 to 820 tokens, `--act 8` | 37.7 tok/s | 38.4 tok/s (chain 42) | +2% |
| products of one token, exact | 72 ms | 43 ms (chain 42) | -40% |
| products of one token, `--act 8` | 36 ms | 29 ms (chain 42) | -19% |
| peak memory footprint, exact | 56 MiB | 56 MiB (c144c55) | |
| peak memory footprint, `--act 8` | 57 MiB | 57 MiB (c144c55) | |
| peak resident size, with the mapped model file | 887 MiB | 887 MiB (c144c55) | |

"chain 42" is the Mac run of 2026-11-29 on AIL 48ec4a51 (one-token `sdot` kernels, the
default pool of 4 P-core workers). A whole token is 47 ms exact and 33 ms with `--act 8`.
Prompts fell against the run on AIL 555977a9 (seed 29b: 27.4, 34.5, 33.6 and 41.7 tok/s in
the four prompt rows), first seen on seed 29d. A decoded token at `AIL_THREADS=8` is 45.4
ms exact and 35.5 ms with `--act 8`, level with the default. Reported on kksimp/ail issue
1698.

## Mac (M2, 8 GB), Q4_K_M file

The public 1.5B coder model as a Q4_K_M GGUF file (no GGUF of the trained model exists).
First measured 2026-11-29 at 48e3c0d, which is its reference.

| | reference | current | change |
|---|---|---|---|
| decode, exact | 11.9 tok/s | 12.7 tok/s (chain 42) | +7% |
| decode, `--act 8` | 19.0 tok/s | 21.8 tok/s (chain 42) | +15% |
| prompt of 161 tokens, exact | 29.1 tok/s | 24.9 tok/s (chain 42) | -14% |
| prompt of 161 tokens, `--act 8` | 46.0 tok/s | 42.5 tok/s (chain 42) | -8% |
| prompt of 821 tokens, exact | 29.2 tok/s | 29.2 tok/s (48e3c0d) | |
| prompt of 821 tokens, `--act 8` | 47.3 tok/s | 47.3 tok/s (48e3c0d) | |
| peak memory footprint, exact | 613 MiB | 153 MiB (chain 42) | -75% |
| peak memory footprint, `--act 8` | 719 MiB | 194 MiB (chain 42) | -73% |

The reference footprint was the Q6_K matrices unpacked at load; they are now read in place
with `sums_q6_k` (AIL 48ec4a51). The 821-token rows were not re-run.

## Mac (M2, 8 GB), the other engines

`./run.sh bench MODEL_DIR 96`, 161-token prompt, median of 3 cold runs, 2026-11-29.
mlx-lm 0.32.2 runs the same MLX 4-bit directory; llama.cpp 1.0.0 (Homebrew) runs the
Q4_K_M file.

| | prompt | decode | peak resident size |
|---|---|---|---|
| ail-llm, exact (CPU) | 27.5 tok/s | 19.6 tok/s | 916 MB |
| ail-llm, `--act 8` (CPU) | 38.4 tok/s | 27.7 tok/s | |
| llama.cpp, CPU | 100 tok/s | 47.2 tok/s | 2,836 MB |
| llama.cpp, GPU | 701 tok/s | 74.6 tok/s | 2,101 MB |
| mlx-lm, GPU | 621 tok/s | 83.0 tok/s | 1,209 MB |

The ail-llm rows are the chain 42 generation runs above (821-token prompt), not the bench
script; the other engines were not re-run.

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
| MLX 4-bit directory, decode exact, drafts (default), edit prompt | 5.1 tok/s (no drafts) | 9.4 tok/s | +84% |
| MLX 4-bit directory, decode `--act 8`, drafts, edit prompt | 8.0 tok/s (no drafts) | 13.5 tok/s | +69% |
| Q4_K_M file, decode exact, drafts, edit prompt | 5.3 tok/s (no drafts) | 8.8 tok/s | +66% |
| heap after load and one generation, MLX directory | 265 MB | 265 MB | |

GGUF prompts are measured on 172 tokens, the MLX prompt on 750.

The `--lookup` rows (2026-11-29) are 120 tokens after a 225-token prompt that asks for an
edited copy of a 40-line file; the reference is the same run without `--lookup` in the
same session, and the tokens are identical. Drafts from repeats ride in the kernel's
lanes (`steps_hidden`): 60 of 64 drafted tokens were chosen. Two other prompts: a bug fix
that returns the function 4.41 to 6.72 tok/s (93 of 100 chosen), a class written from
nothing 4.62 to 4.45 (2 of 24). `ail-llm blocks MODEL` times it: 5 tokens in one pass
cost 2.7 to 3.0 single steps, where a block of 5 costs 10.

Later the same day (pinned AIL 48ec4a51, drafts on by default, 100 tokens): the plain run
in the same session gave 6.6 to 7.3 tok/s exact and 9.1 with `--act 8` on the edit prompt,
so the kernels moved the plain number and drafts add 1.3 to 1.5 times on top; 60 of 64
drafted tokens were chosen. Bug fix 7.5 plain, 8.9 with drafts; a class from nothing 7.8
plain, 7.7 with drafts (the policy feeds a draft only when its expected gain is above one
step and caps a generation's loss at 2% plus two steps). Q4_K_M file, 80 tokens: 4.9 plain,
8.8 with drafts (60 of 60). A pass of 2 / 3 / 5 exact tokens costs 1.6 / 2.2 / 3.0 steps.
Five requests in one pass (`ail-llm batch`): 4.9 tok/s alone, 9.8 together.

The box's speed moves between sessions, so a current number is the last one scaled by an
A/B in one session. Q6_K matrices in blocks: the build before gave 13.8 and 19.7 tok/s
(exact, `--act 8`) and the build with it 15.1 and 22.6, on 166 tokens of a Q4_K_M file.
