# Reference numbers

The fixed baseline every speed report is given against: "current vs reference". The
reference column is frozen (2026-11-29, commit 505ff6b, AIL c19a10d0) and changes only
when Kaleb says so; the current column is updated by the pull request that changes a
number, with the commit it was measured at. All runs are greedy, AIL's own thread choice on the Mac (8 in the
reference column) and 4 in the cloud box, the default half-precision KV cache, the 1.5B coder model.

How to measure: `./build/ail-llm MODEL "PROMPT" -n 96 --chat` prints prompt and generated
tokens a second (twice, the better one); `./run.sh bench MODEL_DIR 96` adds mlx-lm and
peak memory; `ail-llm kernels MODEL` gives the products of one token.

## Mac (M2, 8 GB), MLX 4-bit directory

| | reference | current | change |
|---|---|---|---|
| decode, exact | 11.1 tok/s | 43.5 tok/s (cd55092) | +292% |
| decode, `--act 8` | 18.8 tok/s | 49.2 tok/s (1c3c906) | +162% |
| prompt of 38 to 47 tokens, exact | 27.0 tok/s | 72.3 tok/s (cd55092, 74 tokens) | +168% |
| prompt of 38 to 47 tokens, `--act 8` | 34.4 tok/s | 137.6 tok/s (cd55092, 74 tokens) | +300% |
| prompt of 750 to 820 tokens, exact | 29.9 tok/s | 67.0 tok/s (1c3c906) | +124% |
| prompt of 750 to 820 tokens, `--act 8` | 37.7 tok/s | 124.9 tok/s (1c3c906) | +231% |
| products of one token, exact | 72 ms | 39 ms (485852b) | -46% |
| products of one token, `--act 8` | 36 ms | 29 ms (485852b) | -19% |
| peak memory footprint, exact | 56 MiB | 56 MiB (c144c55) | - |
| peak memory footprint, `--act 8` | 57 MiB | 57 MiB (c144c55) | - |
| peak resident size, with the mapped model file | 887 MiB | 887 MiB (c144c55) | - |

708f24d (`align MODEL_DIR OUT_DIR`) on the 7B is the Mac run of 2026-12-03 (2:56 to 3:12 PM ET),
quiet, internal disk, 5 to 7 GB of swap in use. The 7B MLX directory aligned (header padded by
8 bytes): `stdh` upload 16.1 and 10.6 s (31 to 33 unaligned), load 46.6 and 42.1 s (101 to
122), peak footprint 3,046 MB (4,626), decode 22.4 and 21.7 (21.0 to 21.6), prompt 81.6 and
77.1, the same ids; the stacked matrices are still copied (kksimp/ail issue 2145). The 7B
Q4_K_M file, `kernels --gpu-token stdh`: the step 54.2, 63.1 and 58.7 ms at positions 64, 255
and 1023; a layer's jobs 2,054 µs, of which gate_up 986 and down 673; the head 5.7 ms; the
weight jobs read at 77 to 83 GB/s (kksimp/ail issue 2171); a pass of 2, 4 and 8 tokens 109,
222 and 445 ms (a step a token); prompts 17 to 18 tok/s.

20d2152 (main 7358b25 with opt-in float drafts and `ail-llm align`, AIL eae20bf9b) is the Mac
run of 2026-12-03 (1:48 to 1:52 PM ET), load under 3 before each run, MLX 1.5B, `--chat -n
100`, lookup on, the same ids with and without drafts on every prompt. `stdh` decode without
and with `AIL_LLM_GPU_FLOAT_DRAFT=1`: edit prompt 94.3 and 94.3 against 98.2 and 91.3 (26 of
35 and 14 of 26 drafted tokens chosen); 74-token prompt 94.5 and 94.8 against 87.6 and 89.9
(1 of 12, 1 of 8); a 696-token prompt (the start of docs/USAGE.md, 23 tokens out) 87.8 and
85.8 against 92.4 and 91.3 (12 of 17). Fixed lengths cost: `AIL_LLM_GPU_DRAFT=8` 76.9 and
77.2, `=15` 72.4. `stdf` on the edit prompt 60.7 against 63.8. `align` on a copy of the
1.5B directory: header padded by 6 bytes (data from byte 81,498 to 81,504), data bytes
identical by md5, mlx-lm loads it; `stdh` upload 82 ms (187 to 363 unaligned), load 1.8 s
(1.5 to 1.8), resident 1.53 GB (1.92), peak footprint 1,159 MB (1,158), decode 93.2 to 95.1
(95.1 to 95.4), the same ids.

288ddae (the same code as a33f871, AIL eae20bf9b) on the 7B is the Mac run of 2026-12-03
(1:14 to 1:34 PM ET): models copied to the internal disk, no gate, load 2.3 to 2.9 before each
run, 4.9 to 6.9 GB of swap in use, `--gpu-token stdh`, 74-token prompt, 48 new tokens, the ids
of the 2026-12-02 runs on every row. MLX 4-bit: decode 21.56 and 20.98 tok/s (21.96 with
`AIL_LLM_GPU_MAP=0`), prompt 79.1 and 45.8 (75.3), upload 33.1 and 31.1 s (31.9), load 121.9
and 101.2 s (101.2), peak footprint 4,626 MB (4,634): the mapped path changes nothing on this
file (kksimp/ail issue 2145). mlx-lm 0.32.2 beside it: decode 21.5 and 18.5, prompt 90.2 and
87.6, 10.2 and 12.1 s for the whole run, footprint 4,773 and 4,764 MB. Q4_K_M GGUF: decode
18.85 and 18.82 (17.19 copied), prompt 18.6 and 18.2 (a step a token), upload 43 and 47 ms
(32.5 s copied), load 19.0 and 21.5 s (103.6), whole run 25.7 and 28.3 s (110.8), peak
footprint 266 and 267 MB (4,893). llama.cpp 1.0.0 `-ngl 99` beside it: decode 19.79 and 19.93,
prompt 51.7 and 117.0 (53 tokens), load 1.03 and 0.45 s, whole run 17.2 and 4.5 s, footprint
329 and 337 MB.

c89e9ce (AIL d38fadc3, the code of seed `seed-2026.12.04a`: Q4_K kernel picks for the 7B
shapes, kksimp/ail#2207, and the decode attention split from position 640, #2211) is the Mac
run of 2026-12-04 (10:42 to 10:52 AM ET), no gate or AIL build, load under 3, a warm-up run
first, two runs each beside 1c1ec60 on AIL 39acac4c; the same tokens on every path. `stdh`:
7B Q4_K_M GGUF, 74 tokens, -n 48: decode 19.86 and 20.07 (19.21 and 19.35), prompt 85.0 and
82.0 (82.4 and 78.4), peak footprint about 0.30 GB on both; 1,222-token prompt: decode 19.18
(18.46), prompt 102.1 (102.2). The 1.5B files are unchanged: GGUF 696 tokens 459 to 462 and
72.5 to 72.9 on both; MLX 404 to 411 and 93.4 to 95.7 (397.9 to 413.4 and 85.7 to 95.0).

1afdea7 (AIL 39acac4c, kksimp/ail main with PRs 2161, 2162 and 2168: small GPU prompt
batches, GGUF K-quant blocks in the GPU Prefiller, stacked MLX matrices as mapped parts) is
the Mac run of 2026-12-04 (1:23 to 1:27 AM ET), no gate or AIL build, load under 3, two runs
each beside main 3464a56 on AIL eae20bf9b; the same tokens on every path. `stdh`, -n 128:
Q4_K_M GGUF 1.5B prompt 316.2 and 334.8 tok/s at 74 tokens (73.9 and 75.1, a step a token),
441.9 and 460.0 at 696 (73.8 and 74.6), decode level (70.5 to 74.6 against 72.0 to 75.1).
MLX 1.5B (aligned) prompt 408.8 and 413.4 at 74 (355.8 twice), 487.7 and 489.5 at 696 (472.2
and 474.8), decode level (93.6 to 94.8 at 74). `AIL_LLM_GPU_PARTS=1` on the MLX 1.5B: upload
16 ms, decode 91.9 (94.8 without). 7B with the same AIL code (AIL PR 2168's tree, 2026-12-03,
quiet Mac): GGUF prompt 80 to 84 (18); MLX aligned with `AIL_LLM_GPU_PARTS=1` load 16 to 17 s,
footprint 0.64 GB (3.05), decode 19.9 to 22.2 (22.3 to 22.8 without).

a33f871 (AIL eae20bf9b, the code of seed `seed-2026.12.03a`: the float batched product of
std.gpu.55 in the float forms' prompt, the matrices from the mapped file, std.gpu.54; main
e3c5a3b's CPU code) is the Mac run of 2026-12-03 (11:28 to 11:50 AM ET), no gate, load under
3 before each run, two runs each, beside 372308e's build on AIL ee765bab5; the same tokens on
every path. MLX 1.5B, 74-token prompt: `stdh` prompt 327 to 356 tok/s (114.2 before), decode
96.0 to 96.8, load 1.5 s (2.8 s), upload and compile 148 to 190 ms (1,450); `stdf` prompt 303
to 320, decode 62.8; `std` 73 and 25.0; CPU exact 61.5 to 73.6 and 45.4 to 46.1, `--act 8`
152.6 and 51.6 to 51.9. 792-token prompt: `stdh` prompt 468.1 (95.6 to 95.8), decode 88.6 to
89.7; `stdf` 237; CPU exact 66.2 to 67.4 and 39.3, `--act 8` 129.5 to 133.2 and 44.0 to 44.3.
Peak footprint of `stdh` 1,154 to 1,163 MB (1,292), resident 1.9 GB (2.05).
`kernels` in `stdh`: the step 10.42, 10.66 and 11.56 ms at positions 64, 255 and 1023; prompt
batches of 16, 64 and 128 tokens at 193, 476 and 492 tok/s; a checked pass of 2, 4 and 8
tokens 33.1, 33.6 and 34.5 ms; the batched prompt's last logits 2.4e-4 of the largest from
the exact path (5.7e-3 with the integer batches). Q4_K_M GGUF file: `stdh` 76.7 to 78.3
prompt (a step a token) and 77.5 to 79.1 decode at 74 tokens, 74.1 to 75.4 and 73.2 to 74.3
at 792; with the file mapped the upload is 13 to 37 ms (1,550), resident 1.04 GB (2.2), peak
footprint 1,129 MB (1,210). CPU on the GGUF file: exact 38.6 to 39.2 and 24.4 to 24.7,
`--act 8` 96.9 to 100.0 and 35.1 to 35.3 at 74 tokens; 36.8 to 38.7 and 21.8 to 22.7, 87.8
to 94.9 and 31.3 to 31.4 at 792.

62449b9 (AIL ee765bab5, the code of seed `seed-2026.12.02d`; the float forms' prompts in
batches) is the Mac run of 2026-12-02 (8:01 to 8:27 PM ET), no gate, load under 3.5, two runs
each, beside main baad325 built on AIL b40e6f8b1, the same tokens on every path of both. MLX
1.5B, 74-token prompt: `stdh` prompt 113.9 to 114.0 tok/s (94.4 to 95.4 a step a token),
decode 95.4 to 96.2; `stdf` prompt 112.8 to 113.3 (61.7), decode 62.4 to 62.7; `std` 73.3
and 25.0; CPU exact 72.4 to 72.8 and 44.5 to 44.8, `--act 8` 147.7 to 148.0 and 49.3 to
50.5. 792-token prompt: `stdh` prompt 95.7 to 95.9 (90.0 to 91.0), decode 88.6; `stdf` 95.7
(57.5); CPU exact 63.8 to 65.9 and 37.7 to 38.2, `--act 8` 131.1 to 131.9 and 42.8 to 43.1.
`kernels`: the `stdh` step 10.47, 10.67 and 11.56 ms at positions 64, 255 and 1023; prompt
batches of 16, 64 and 128 tokens at 134.7, 109.7 and 112.7 tok/s (77 to 78 a step a token
before); the batched prompt's last logits 5.7e-3 of the largest from the exact path (2.7e-4
a step a token), the same top token. Q4_K_M GGUF file (internal disk), 74 tokens: CPU exact
37.7 and 23.5 to 24.3, `--act 8` 69.6 to 69.9 and 32.9 to 34.0, `stdh` 73.1 to 77.4 and 75.4
to 78.8 (its prompt a step a token); 792 tokens: 37.1 to 37.3 and 22.2, 63.7 to 68.1 and 30.1
to 30.6, 74.1 to 74.6 and 71.4 to 73.5. The new AIL changes no speed on a path the old one
had.

a948117 (pull request 86, the float forms' load check limited to 5 s of CPU time) is the Mac
run of 2026-12-02 (about 1 PM ET), no gate, load under 3: `--gpu-token stdh` 96.6 to 96.8
tok/s decode and 94.9 to 95.0 prompt on the MLX 1.5B, 74.8 to 74.9 decode on the Q4_K_M GGUF
file, the same tokens. The 7B on the same machine (1:09 to 2:11 PM ET, internal disk, 5 to 6.5
GB of swap in use before each run; 74-token prompt, 48 tokens, two runs each): MLX 4-bit
`stdh` 21.9 to 22.0 tok/s decode, 21.2 to 21.5 prompt, load 75 to 99 s (381 to 445 s at
ef98c71), peak footprint 4,634 MB; mlx-lm 0.32.2 18.6 cold and 21.6 warm, footprint 4,660 to
4,743 MB; CPU exact 10.2 and 5.0 tok/s, footprint 166 MB. Q4_K_M: `stdh` 19.3 to 19.4 decode,
18.6 to 19.1 prompt, load 76 to 84 s, footprint 4,893 MB; llama.cpp `-ngl 99` 17.3 and 19.0
decode, load 1.8 to 4.1 s, footprint 325 to 337 MB (resident 2.2 to 2.5 GB). Summary in
[BENCHMARKS.md](BENCHMARKS.md).

9daf04f is the Mac run of 2026-12-02 (10:30 to 11:15 AM ET) on AIL b40e6f8b1 (the code of
seed-2026.12.02b: the next GPU token encoded while this one runs). On a quiet machine
`--gpu-token stdh` decodes the MLX model at 95.2, 93.4 and 89.7 tok/s (prompt, a step a token,
95.6) and the Q4_K_M GGUF file at 75.3, 76.9 and 77.3 (prompt 70.4); beside another project's
gate jobs the same binary read 75 to 81 and 62 to 66. A step is 10.99 ms at position 64, 11.04
at 255 and 12.00 at 1023 on the MLX model (12.44, 12.81, 14.82 on the pin before) and 12.81,
13.14 and 13.97 on the GGUF file, whose Q6_K head is 2.28 ms against 1.58. With
`AIL_GPU_TOKEN_TIMING=1` the device's run is all of a decode token (median 10.65 to 10.99 ms
and 12.91 to 12.97 ms; inputs 0.08, read 0.01, nothing measurable outside the step). The ids
are those of the pin before in every form. Largest logit difference from the exact path 0.021
(MLX) and 0.011 (GGUF), the same top token at 58 of 58 positions. Peak resident size 2,045 MB
(MLX; 1,039 on the pin before in one reading) and 1,477 MB (GGUF), peak footprint 1,163 and
1,211 MB. CPU, the same binary: MLX exact 44.9 tok/s decode and 74 prompt, `--act 8` 50.2 and
144 to 149; GGUF exact 24.3 and 37.7, `--act 8` 33.9 and 57.

cf645d7 is the Mac run of 2026-12-02 (about 1:10 AM ET) on AIL 9c51d9df9, other projects' jobs
beside it (load 3 to 5; the MLX model's `stdh` read 74 to 76 tok/s in the same minutes, not
80): the Q4_K_M GGUF file on the GPU through std.gpu.53, `--gpu-token stdh` 68.5 tok/s decode
and 68.7 prompt in the quietest of three runs (62.3 and 63.0 in the others), `stdf` 59.6 and
58.7, the CPU exact path's ids in every run; the CPU on the same file 18 to 20 tok/s. Peak
resident size 2,209 MB, peak footprint 1,210 MB. llama.cpp's GPU rows below are this file.

838fd1c is the Mac run of 2026-12-02 (about 2:30 AM ET) on AIL 9c51d9df9 (one GPU job an
attention head), 1-minute load under 3: `--gpu-token stdh` decode 80.1, 80.1 and 80.3 tok/s on
the 74-token prompt against 77.4, 77.5 and 77.5 with the binary before it by turns, the same
ids; `stdf` 61.8, `std1` 46.8; after the 792-token prompt `stdh` 75.1 tok/s prompt and 69.5
decode. A `stdh` step is 12.44 ms at position 64 (80.3 tok/s), 12.81 at 255 and 14.82 at
1023; largest logit difference from the exact path 0.016, the same top token at 58 of 58
positions. The CPU on the same binary: exact 44.9 and `--act 8` 48.7 tok/s decode. A pure read
probe on this machine (a Metal XOR reduce, checked against the CPU) reads 98.5 GB/s on the
GPU alone, 66.7 on the CPU alone and 100 to 105 with both; the decoder's large products read
at 71 to 79 GB/s (kksimp/ail 2099).

f74fa36 and 4701fb3 (pull request 77) are the Mac runs of 2026-12-01 (6:20 to 8:00 PM ET) on
AIL f6e376622, load average 2.5 to 4, other jobs beside them at times. `--gpu-token stdh` and
`stdf` are std.gpu.token's float modes: on 10 of 10 prompts (64 to 96 tokens each) both gave
the CPU exact path's ids, and `kernels` reads a largest logit difference of 0.015 and 0.011
against the exact path with the same top token at 58 of 58 positions. Decode on the 74-token
prompt, 96 tokens, three runs each, old binary (4701fb3) and new (f74fa36) by turns: `stdh`
69.4, 69.9, 69.2 then 72.3, 73.5, 74.9; `stdf` 56.6, 56.9, 56.9 then 59.4, 58.9, 59.9; `std1`
43.9, 44.7, 44.4 then 44.9, 45.7, 45.9; the same ids old and new. The gain of f74fa36 is the
greedy step taking the device's pick with no list of the vocabulary's size a token. A `stdh`
kernel step is 12.89 ms at position 64 (77.5 tok/s), 13.18 at 255 and 14.81 at 1023; `stdf`
16.22, 16.70, 19.32; `std1` 21.90, 22.02, 23.15; `std` about 41. After the 792-token prompt
(4701fb3): `stdh` 69.8 tok/s prompt and 63.3 decode, `stdf` 55.8 and 50.1, `std1` 95.9 and
40.5, `std` 63.8 and 22.9. The float forms run a prompt a step a token (kksimp/ail 2091).
Drafts on the edit prompt (160 tokens, `std1`, f74fa36): 51.5 and 49.3 tok/s against 43.7 and
44.7 with `--no-lookup`, the same ids; `std` at 4701fb3 28.2 against 24.0. Peak resident size
and peak footprint: `stdh` 1,039 MB (1,448 at 4701fb3) and 1,161; `stdf` 2,045 and 1,162;
`std1` 1,798 and 1,412. On the Q4_K_M GGUF file pull request 78 (the fused `rows_q4_k` and
`rows_q6_k` kernels) lifts decode from 11.7 to 18.7 tok/s exact and from 16.6 to 26.3 with
`--act 8`, the same ids, the prompt as before (32 and 49 tok/s).

5ffa1f2 (pull request 75) is the Mac run of 2026-12-01 (about 2:30 PM ET) on AIL a0f9fae0f,
load average 3 to 5: drafts on the GPU (`--gpu-token std`, `std1`: repeats checked in one
batch behind the chosen token). An edit prompt (four short functions, "add a docstring to
each"), 160 tokens, the same ids in every run and both forms: `std1` 38.1 tok/s with
`--no-lookup`, 39.4 with drafts (42 of 50 drafted tokens chosen), 41.5 with
`AIL_LLM_GPU_DRAFT=4` (63 of 91); `std` 21.4, 22.3 and 21.9. A drafted token adds about 14.5
ms to a 26 ms step at one digit, so a batch pays little until AIL's batches get cheaper (AIL
pull request 2056). Fresh text (the 74-token prompt): 38.7 without drafts, 37.2 with (two
passes of 5 tried, 1 of 8 drafted tokens chosen). Memory of this run (`/usr/bin/time -l`,
74-token prompt, 64 tokens): `std1` peak resident 2,045 MB and peak footprint 1,405 MB,
`std` 2,048 and 1,627 MB; the CPU path 963 MB resident and 88 MB footprint exact, 920 and 44
MB with `--act 8`. Beside a `std1` decode loop a CPU step takes 30.5 ms against 22.4 alone
and a block of 16 tokens 354 against 275 ms (`blocks MODEL 3`); the GPU loop read 33.6 tok/s.

1c3c906 is the Mac run of 2026-12-01 (about 12:10 PM ET) on AIL a0f9fae0f (the attention
kernels `mix_f16` and `scores_f16`), against the cd55092 binary run in turn with it: best of
3, drafts off, threads unset, load average 3 to 4. After the 792-token prompt the decode is
37.9 tok/s exact (cd55092: 35.7) and 41.9 with `--act 8` (39.8), the prompt itself 67.0
(65.7) and 124.9 (119.0). The 74-token prompt is level: exact 73.1 tok/s prompt and 42.4
decode (73.0 and 42.3), `--act 8` 139.1 and 49.2 (137.3 and 48.0). The same ids in every
pair. `--gpu-token std` 37.2 and 21.9, `std1` 74.5 and 38.8 (this AIL changes no GPU code).

cd55092 is the Mac run of 2026-12-01 (about 10 AM ET) on AIL d0b28465e (the tree of seed
12.01c), the tree of pull request 70: best of 3 (the 792-token rows the better of 2), drafts
off, the 74-token chat prompt and 96 generated tokens, load average 3 to 5. `AIL_THREADS`
unset is the best setting now: exact decode 43.5 tok/s unset, 43.5 at 4 and 32.0 at 8; `--act 8`
48.2, 48.5 and 37.9; the exact prompt 72.3 tok/s unset, 62.9 at 4 and 78.2 at 8; the `--act 8`
prompt 137.6, 137.6 and 131.9. So all 8 threads cost a quarter of the decode speed and give
the exact prompt 8 %. The 792-token prompt: exact 63.8 tok/s unset, 55.5 at 4, 69.5 at 8;
`--act 8` 117.1, 113.3, 113.0. `--gpu-token` on Metal, the same prompt and 64 tokens, every
form the same bits as its CPU twin: `std` 37.1 tok/s prompt and 22.5 decode, `std1` 74.2 and
38.6, `f32-fused` 36.4 and 20.5, `f32` 72.1 and 34.2 (at 61d60d92a: 17.2, 24.9, 16.7, 24.8
decode); the std forms feed a prompt through `token.Prefiller` in batches of 64 (a step a
token before: 17 tok/s). A 792-token prompt reads 34.7 and 21.0 with `std`, 63.0 and 36.2
with `std1`. A `std` token is 44.7 ms at position 64 and 46.4 at 1023, 43 ms of it the GPU
run; `std1` 25.0 and 26.6 ms, the same top token as the exact path at 57 of 58 positions
(`std`: 58 of 58). On this machine llama.cpp's GPU decode is 74.6 tok/s and mlx-lm's 83.0.

65041d8 is the Mac run of 2026-12-01 (about 4:30 AM ET) on AIL 61d60d92a, the tree of pull
request 68 (ail-llm's products on AIL's fused kernels, the three-plane exact form included):
best of 3, drafts off, 96 generated tokens, load average 4 to 6. The prompt of this run and
of e4d58b5 is a 74-token chat prompt (a request for a short Python function), not the
45-token one of the earlier runs. The model loads in 16 to 20 ms (e4d58b5: 105 to 114 ms).
On this machine llama.cpp's CPU decode is 47.2 tok/s and its prompt 100 tok/s. With drafts
(`tools/draftbench`, 120 tokens, 14 prompts): edit prompts decode at 55.5 to 57.9 tok/s
exact and 82.5 to 86.0 with `--act 8` (1.37 to 1.38 and 1.78 to 1.80 times plain), fix
prompts 1.12 to 1.35 times, fresh text 0.95 to 1.09; the geometric mean is 1.08 exact and
1.17 with `--act 8`. A pass of 2, 3, 4, 5 exact tokens costs about 1.9, 2.7, 2.7, 3.7 steps;
with `--act 8` a pass of 2, 4, 8 costs about 1.8, 2.4, 3.9.

e4d58b5 is the Mac run of 2026-12-01 (about 3:30 AM ET) on AIL 61d60d92a (main after chain 64),
best of 3, drafts off, the 45-token chat prompt and 96 generated tokens, load average 2 to 4.
No ail-llm kernel code changed against 7d2fb91: AIL's own `rows_u4i8` paths are the fused
kernels now, which moves `--act 8` (a whole token 23.1 ms, 4.5 ms of it outside the products;
exact 56.9 ms and 5.2 ms) and the short prompts; exact decode waited on ail-llm calling the
fused three-plane form (65041d8). Its prompt is the 74-token one. `--gpu-token` on Metal, 45-token prompt and 64 tokens: `f32-fused`
35.5 tok/s prompt and 16.7 decode, `f32` 70.8 and 24.8, `std` 17.2 and 17.2, `std1` 25.3 and
24.9 (the std forms feed a prompt a step a token); all four the same bits as the CPU twin.

7d2fb91 is the Mac run of 2026-12-01 (about 1 AM ET) on AIL 2b130fc39: best of 3 (the 792-token
rows the better of 2), drafts off, the 45-token chat prompt and 96 generated tokens, load
average 4 to 6 (the machine was not fully quiet). The new AIL keeps the pool on the fast
cores by itself: `AIL_THREADS` unset and `AIL_THREADS=4` read the same (exact 21.0 to 22.0
tok/s both; `--act 8` 25.5 to 29.2 both), and the same tree on AIL 33eb3bfa7 read the same
too. The 792-token prompt of this run is a new text (the start of `tools/trace-prompt.txt`
cut to 792 ids with `--chat`); the earlier one was not kept. `--gpu-token` on Metal, same
bits as its CPU twin in all three forms, 45-token prompt and 64 tokens: `f32-fused` 34.3
tok/s prompt and 17.1 decode, `f32` (one digit) 76.1 and 26.1, `f32-plain` 33.7 and 15.4;
a token is 57.9 ms fused and 37.9 ms one digit at position 64 (339 dispatches), the upload
10 to 14 s. Seed 30a read 21.5 and 38.0 tok/s decode for the first two, so the tree sums
of AIL 33eb3bfa7 cost the GPU token about a quarter to a third of its speed.

9f9e2da is the Mac run of the evening of 2026-11-30 (prompt blocks on the integer kernels,
fold of the sums chosen per product at load), built with AIL 4a94d01a8 (seed 29h, see
below) with the `--gpu-token` file of 485852b: best of 3 on a quiet machine, drafts off,
the 45-token chat prompt and 96 generated tokens; the 792-token rows are the better of 2.
That session read about 4 % slower than the afternoon one (`--act 8 --bf16-fold ail`
27.9 tok/s against 29.0). At 305f8b1 passes of several tokens are cheaper: with `--act 8`,
16 tokens take 192 ms (232 ms before), 12.0 ms a token; 5 exact tokens 148 ms (159 ms).
Not on main yet: ARM64 forms of the fused kernels (a patched AIL) give a whole token of
24.5 ms with `--act 8` and 27.6 ms exact at 4 threads, against 35.3 and 47.6 ms; the M2 is
fastest at 4 threads (its performance cores), and all 8 cost 2 to 7 ms a token.

485852b is the Mac run of 2026-11-30, built with AIL 4a94d01a8 (seed 29h) because seed
30a breaks the CPU task paths on macOS (kksimp/ail 1914): best of 3 on a quiet machine,
drafts off (`--no-lookup`), a 45-token chat prompt and 96 generated tokens (drafts on:
20.2 tok/s; `--full-head`: 19.4). It has the certified head pick (39 % of a full head) and
the fold of the sums in the kernel. On this chip the kernel fold costs the one-token step
(a whole token 50.9 ms against 46.9 ms with `--bf16-fold ail`; with `--act 8` 39.5 against
33.1 ms, so decode 24.2 against 29.0 tok/s) and pays in passes of several tokens (exact
steps of 5 cost 3.22 steps against 4.00; `--act 8` steps of 8 cost 3.23 against 5.19),
which is where the 45-token `--act 8` prompt gains. The 792-token rows are the better of 2.

29cc04d is the Mac run of 2026-11-30 on AIL 0982d9d15 (seed 29g), best of 3 on a quiet
machine, drafts off (`--no-lookup`), a 45-token chat prompt and 96 generated tokens; with
drafts on (the default) the same prompt decodes at 19.7 tok/s. Seed 29g did not move the
M2: a whole token is 46.9 ms exact (47.7 on seed 29e in the same session's check) and
30.7 ms with `--act 8`. The 45-token prompt is slower with `--act 8` than the run before
it (38.5 tok/s); a 35-token prompt in the same session gave 27.6 exact and 46.5 with
`--act 8`, so short prompts depend on how the tokens fall into runs of 16.

6731e26 is the Mac run of 2026-11-29 evening on AIL 81e998991 (seed 29e): attention on the
f16 kernels, prefill attention as tasks of one KV head and token. A whole token is 47.7 ms
exact and 32.1 ms with `--act 8`. The run before it ("chain 42", AIL 48ec4a51) had decode
19.6 and 27.7 tok/s, prompts 23.0, 32.4, 27.5 and 38.4. Exact prompts are still under the
seed 29b run (27.4 and 33.6 tok/s), reported on kksimp/ail issue 1698.

GPU, longer prompts, 2026-12-10 (AIL ca3ce57e3, ail-llm da93911, `--gpu-token stdh --gpu-ctx 8192`, load 2.2 to 2.7): about
800 tokens 737.3 and 738.0 tok/s, decode 90.8 and 90.8, footprint 1,433 MB; about 4,000 tokens 692.6 and 692.8, decode
68.3 and 68.3. The day's earlier build 7ef290342 in one window with mlx-lm 0.32.2: 736.7 and 738.0 against 678.9 and 695.3
at 800 tokens, 666.9 and 691.1 against 660.3 and 664.2 at 4,000, where mlx-lm's decode was 68.6 and 68.5 over 21 tokens;
657.6 and 657.5 at 6,000 (mlx-lm not run).

GPU, 2026-12-24, main 922d0eb3, 1.5B, quiet Mac, `--gpu-token stdh --no-lookup --temp 0`, batch 512, cache 4,096, 128 tokens, a fresh process
a run, medians of three rounds in turn with the other engine:

| file, prompt | prompt tok/s | first token, ms | decode tok/s | footprint | other engine: the same four |
|---|---|---|---|---|---|
| MLX 4-bit, 75 | 517.2 | 149 | 90.08 | 1,342 MB | mlx-lm 0.32.2 (mlx 0.33.0), warm: 453.8, 167, 85.82, 1,308 MB |
| MLX 4-bit, 425 | 710.7 | 608 | 87.67 | 1,337 MB | 666.1, 639, 83.22, 1,700 MB |
| MLX 4-bit, 800 | 770.7 | 1,042 | 84.99 | 1,346 MB | 712.6, 1,123, 80.59, 1,731 MB |
| Q4_K_M, 75 | 367.6 | 213 | 77.02 | 1,360 MB | llama.cpp 12359 (Metal, flash attention): 643.7, 117 derived, 74.71, 105 MB |
| Q4_K_M, 425 | 538.0 | 795 | 72.77 | 1,361 MB | 845.6, 503 derived, 73.87, 135 MB |
| Q4_K_M, 800 | 559.0 | 1,445 | 71.43 | 1,365 MB | 879.9, 909 derived, 72.45, 155 MB |

llama-bench reports no first-token time, so those are the prompt's tokens over its speed. Resident memory on the Q4_K_M file is
level: 1,258 to 1,261 MB against 1,210 to 1,261.

GPU, 2026-12-26, dc27afc5 (the files of main 9bac30f2, #813; AIL 294800a0 with the GGUF prompt kernels of kksimp/ail#3385), the same Q4_K_M file and
settings, quiet Mac, medians of two runs in turn after a warm-up; llama.cpp 12359, `llama-bench -ngl 99 -fa 1`, batch 2,048/512:

| prompt | prompt tok/s | first token, ms | decode tok/s | resident | second request to `serve`: prompt, decode | llama.cpp: prompt, decode, resident |
|---|---|---|---|---|---|---|
| 75 | 423.7 | 182 | 77.4 | 1,263 MB | 429.8, 76.9 | 641.0, 74.5, 1,211 MB |
| 800 | 663.9 | 1,218 | 73.1 | 1,269 MB | 666.7, 73.0 | 879.9, 73.2, 1,263 MB |
| 2,000 | 659.3 | 3,042 | 64.4 | 1,270 MB | 660.2, 64.9 | 833.2, 70.5, 1,332 MB |

Our footprint in these runs is 1,323 to 1,328 MB.

GPU, model file mapped shared on macOS, 2026-12-31, cf69220d (the files of main fcfbc340, #830) against 58231d75 (#829), the same file
and settings, quiet Mac, in turn; prompt and decode speeds and resident memory (1,269 MB) are the same:

| 1.5B Q4_K_M | before | after | runs |
|---|---|---|---|
| footprint, 75 tokens | 1,326 MB | 391 MB | 3 |
| footprint, 2,000 tokens | 1,330 MB | 397 MB | 3 |
| second start, load | 490 ms | 375 ms | 5 |
| second start, first token | 670 ms | 555 ms | 5 |

| Dory 2.0 4B Q6_K, 467 tokens | before | after | runs |
|---|---|---|---|
| prompt, 1 loop | 2,854 ms | 1,848 ms | 5 |
| prompt, 4 loops | 5,882 ms | 4,329 ms | 5 |
| 64 tokens, 1 loop | 2,512 ms | 2,537 ms | 5 |
| 64 tokens, 4 loops | 5,550 ms | 5,701 ms | 5 |
| footprint, 1 loop | 1,224 MB | 335 MB | 5 |
| footprint, 4 loops | 1,397 MB | 511 MB | 5 |

What a run without flags picks on a Mac since #836, fc590efc, 2026-12-31, quiet M2. The 1.5B's prompt tok/s with AIL's own tile for the
prompt's products and with `AIL_GPU_GEMM_MX="64 64 32 hmma nopf"`, which the pick sets:

| file, prompt | AIL's tile | `64 64 32 hmma nopf` | runs |
|---|---|---|---|
| Q4_K_M, 75 | 424 | 403 | 7 |
| Q4_K_M, 800 | 665 | 763 | 7 |
| Q4_K_M, 2,000 | 659 | 754 | 7 |
| MLX 4-bit, 75 | 532 | 449 | 5 |
| MLX 4-bit, 800 | 798 | 803 | 5 |

The same build, `--gpu-token stdh` against `--act 8` on the CPU, medians of 5, 64 tokens generated:

| file, prompt | GPU: prompt, decode | first token | CPU: prompt, decode | first token |
|---|---|---|---|---|
| Qwen2.5-Coder 1.5B Q8_0, 75 | 419, 27.4 | 805 ms | 175, 32.5 | 566 ms |

Llama 3.1 8B Q4_K_M (4.9 GB) on the same Mac with 8 GB, a prompt of 300 tokens and 32 generated, one full run each:

| engine | prompt tok/s | decode tok/s | whole run | footprint |
|---|---|---|---|---|
| ail-llm, no flags (`stdh`) | 90.6 | 17.75 | 27.0 s, 21.6 s of it loading | 1,544 MB |
| ail-llm, CPU, `--act 8` | first token after 16.4 s | 1.39 | 40.0 s | 252 MB |
| llama.cpp, GPU | 155.8 | 17.7 | 8.4 s | 268 MB |

An earlier ail-llm GPU run and llama.cpp's CPU run were stopped by the job's guard, because swap grew by more than 1 GB.

CPU, long prompt with the 8-bit cache, 2026-12-26, the same file on the M2, quiet, 6 threads, 8,000 tokens then 64 generated,
`--no-lookup --kv i8 --act 8`, medians of three runs, the same text in all:

| build | footprint | resident | prompt tok/s | decode tok/s |
|---|---|---|---|---|
| 5010dac5 (before #780) | 295.1 MB | 1,381 MB | 140.1 | 20.9 |
| 9bac30f2 | 231.2 MB | 1,322 MB | 140.8 | 22.6 |

MB here is 1,048,576 bytes. Between the two builds lie #780 and the move from AIL 12.24a to 12.26a, so the saving is not #780's alone.

## Mac (M2, 8 GB), Q4_K_M file

The public 1.5B coder model as a Q4_K_M GGUF file (no GGUF of the trained model exists).
First measured 2026-11-29 at 48e3c0d, which is its reference.

| | reference | current | change |
|---|---|---|---|
| decode, exact | 11.9 tok/s | 12.0 tok/s (29cc04d) | +1% |
| decode, `--act 8` | 19.0 tok/s | 19.1 tok/s (29cc04d) | +1% |
| prompt of 161 tokens, exact | 29.1 tok/s | 24.9 tok/s (chain 42) | -14% |
| prompt of 161 tokens, `--act 8` | 46.0 tok/s | 42.5 tok/s (chain 42) | -8% |
| prompt of 821 tokens, exact | 29.2 tok/s | 29.2 tok/s (48e3c0d) | - |
| prompt of 821 tokens, `--act 8` | 47.3 tok/s | 47.3 tok/s (48e3c0d) | - |
| peak memory footprint, exact | 613 MiB | 58 MiB (29cc04d) | -91% |
| peak memory footprint, `--act 8` | 719 MiB | 93 MiB (29cc04d) | -87% |

The reference footprint was the Q6_K matrices unpacked at load; they are now read in place
with `sums_q6_k` (AIL 48ec4a51). The 821-token rows were not re-run. The 29cc04d rows
are a 45-token prompt and 96 tokens, drafts off; that prompt ran at 27.1 tok/s exact and
39.4 with `--act 8` (not the 161-token prompt of the table, so those rows are kept). The
Q4_0 file in the same run: decode 12.4 and 18.6 tok/s, prompt 18.7 and 28.4.

CPU, 2026-12-26, main 9bac30f2, the same test as the next paragraph's, medians of three rounds in turn: prompt 217.7 tok/s against
95.5, decode 47.2 (44.2 to 51.1) against 47.7 (47.0 to 48.5), footprint 140 against 1,099 MB. Level with the run before it.

CPU, 2026-12-23, main 922d0eb3, `--act 8`, 4 threads, a prompt of 425 tokens then 128 generated, three rounds in turn
with Homebrew's llama.cpp (build 12359, b1b770d90, `-ngl 0 -dev none`, with Accelerate): prompt 216.1, 219.5, 218.7 tok/s
against 95.4, 96.1, 86.7; decode 51.5, 49.5, 47.9 against 49.4, 47.4, 47.6. Load 3.1 at the start. In batches of 31
(too small for its BLAS path) llama.cpp gave 84.0 and 46.6 in one run. Before, on 2026-12-04 (9f60205, AIL 39acac4c):
prompt of 74 tokens 97.9, decode 43.0 to 44.0, and with `--q6 fast` 101.8 to 106.8 and 44.8 to 48.0; llama.cpp 75.0 to
80.9 (53 tokens) and 48.2 to 48.6.

The round of 2027-01-01 (#838 to #850 with #840, #849, #855 and AIL ba703637; quiet, 5 rounds in turn, medians; llama.cpp build
12359; before is #838), tok/s:

| file | prompt tokens | prompt: before, now, llama.cpp | writing: before, now, llama.cpp |
|---|---|---|---|
| 1.5B Q4_K_M | 75 | 370, 449, 643 | 78.1, 77.5, 74.5 |
| 1.5B Q4_K_M | 130 | 496, 539, 719 | 82.5, 81.2, 74.3 |
| 1.5B Q4_K_M | 200 | 594, 619, 791 | 79.6, 79.2, 74.4 |
| 1.5B Q4_K_M | 800 | 760, 750, 880 | 71.5, 71.4, 72.4 |
| 1.5B Q4_K_M | 2,350 | 755, 755, 817 | 65.3, 66.4, 68.8 |
| 0.5B Q8_0 | 75 | 1,172, 1,442, 2,270 | 61.2, 149.5, 122.8 |
| 0.5B Q8_0 | 800 | 2,388, 2,685, 3,191 | 58.9, 129.6, 115.1 |
| 0.5B Q8_0 | 2,350 | 2,605, 2,729, 2,809 | 58.8, 125.0, 92.7 |

## Mac (M2, 8 GB), the other engines

`./run.sh bench MODEL_DIR 96`, 161-token prompt, median of 3 cold runs, 2026-11-29.
mlx-lm 0.32.2 runs the same MLX 4-bit directory; llama.cpp 1.0.0 (Homebrew, build 12359, commit
b1b770d90) runs the Q4_K_M file of the public base model (1,117,320,768 bytes; no GGUF of the
trained model exists): `llama-cli -m FILE -p PROMPT -n 96 --temp 0 -ngl 0` and `-ngl 99`, with
`-no-cnv --no-warmup`, no `-t` (its default threads), a fresh process each run, decode at
context positions 161 to 257. The raw GPU run: 1.43 ms a prompt token, 13.40 ms a decode token.

AIL 33eb3bfa7 changed the f32 profile's sums to trees (ADR 1417, 1419); `--gpu-token` follows them since b1c7197. The
`--gpu-token` rows below give the seed 30a readings and, after them, those of 7d2fb91 on AIL 2b130fc39 (2026-12-01).

| | prompt | decode | peak resident size |
|---|---|---|---|
| ail-llm, exact (CPU) | 29.1 tok/s | 19.8 tok/s | 929 MB |
| ail-llm, `--act 8` (CPU) | 40.7 tok/s | 28.6 tok/s | 932 MB |
| ail-llm, `--gpu-token f32-fused` (GPU, f32 profile, the exact path's tokens on the test prompt; seed 30a, then 7d2fb91) | 34.5, 34.3 tok/s | 21.5, 17.1 tok/s | - |
| ail-llm, `--gpu-token f32` (GPU, one digit an activation; seed 30a, then 7d2fb91) | 79.9, 76.1 tok/s (45 tokens) | 38.0, 26.1 tok/s | - |
| llama.cpp, CPU | 100 tok/s | 47.2 tok/s | 2,836 MB |
| llama.cpp, GPU | 701 tok/s | 74.6 tok/s | 2,101 MB |
| mlx-lm, GPU | 621 tok/s | 83.0 tok/s | 1,209 MB |
| ail-llm, `--gpu-token stdh` (9daf04f on AIL b40e6f8b1, 74-token prompt; float, half activations) | 95.6 tok/s | 92.8 tok/s (89.7 to 95.2) | 2,045 MB |
| ail-llm, `--gpu-token stdh` on the Q4_K_M GGUF file (9daf04f on AIL b40e6f8b1) | 70.4 tok/s | 76.5 tok/s (75.3 to 77.3) | 1,477 MB |
| ail-llm, `--gpu-token stdh` on the Q4_K_M GGUF file (cf645d7, busy machine) | 68.7 tok/s | 68.5 tok/s | 2,209 MB |
| ail-llm, `--gpu-token stdh` (838fd1c on AIL 9c51d9df9, 74-token prompt; float, half activations) | 80.7 tok/s | 80.2 tok/s | - |
| ail-llm, `--gpu-token stdh` (f74fa36 on AIL f6e376622, 74-token prompt; float, half activations) | 72.5 tok/s | 73.6 tok/s | 1,039 MB |
| ail-llm, `--gpu-token stdf` (f74fa36; float) | 58.5 tok/s | 59.4 tok/s | 2,045 MB |
| ail-llm, `--gpu-token std1` (f74fa36; one digit) | 115.0 tok/s | 45.5 tok/s | 1,798 MB |
| ail-llm, `--gpu-token std` (4701fb3 on AIL f6e376622; three digits) | 70.8 tok/s | 23.7 tok/s | - |
| ail-llm, `--gpu-token std1` (5ffa1f2, 74-token prompt) | 74.5 tok/s | 38.7 tok/s | 2,045 MB |
| ail-llm, `--gpu-token std` (5ffa1f2, 74-token prompt) | 37.2 tok/s | 21.9 tok/s | 2,048 MB |

The ail-llm rows are the 29cc04d generation runs above (792-token prompt), not the bench
script; the other engines were not re-run.

Earlier points, for the trend: exact decode was 5.2 tok/s before `block_u4i8`
(2026-11-28) and 10.9 with it; `--act 8` was 10.6 before its kernel path.

## Music, speech and voice models (M2, 2026-12-22)

Quiet Mac (M2, 8 GB), models on the internal disk, ail-llm on the GPU. "When" says whether the
other engine ran in the same session.

| task | ail-llm | commit, runs | other engine | when |
|---|---|---|---|---|
| song of 30 s, turbo Q8_0, 8 steps, encoders on the CPU (#792) | 15.6, 15.0 s (DiT 5.76, 5.80; decode 2.76, 2.51); footprint 830 and 845 MB | 111ffad7 | acestep.cpp (Metal) 48.8, 48.2 s (DiT 6.38, 6.36; decode 27.57, 27.52); 1,724 MB | 2026-12-24, same session, in turn; 721 text tokens |
| song of 180 s, the same | 44.9, 47.6 s (DiT 25.92, 26.04; decode 10.77, 11.16); 1,004 and 1,005 MB | 111ffad7 | acestep.cpp 170.9, 171.2 s (DiT 27.51; decode 126.70, 126.93); 1,750 MB | same session |
| song of 30 s, turbo Q8_0, 8 steps | 12.96 s | 0596ca46, median of 5 | acestep.cpp (Metal) 37.2 s, best of 2 | earlier the same day |
| the same | 13.53, 13.44 s | a69483f4 | as above | as above |
| the same, before the files are read ahead | 15.39 s | 0596ca46, `AIL_ACE_GPU_WARM=off`, median of 5 | as above | as above |
| song of 180 s | 63.20 s (DiT 24.8, VAE 32.2) | 0596ca46, one run | acestep.cpp 168.0 s, best of 2 | earlier the same day |
| song of 30 s, SFT Q8_0, 50 steps, guidance 7 | 57.27, 56.31 s (DiT 47.0, 46.8; decode 6.1) | f7e737e9, two runs | acestep.cpp 5212e209: 84.71, 83.70, 85.76 s (DiT 50.5; decode 20.1 to 20.2) | same session, alternating |
| song of 180 s, the same | 334.23 s (DiT 294.1, decode 33.2) | f7e737e9, one run | acestep.cpp 461.71 s (DiT 317.7, decode 127.9), one run | same session |
| final songs with less memory in the decode (#587), 30 s and 180 s | 55.33, 56.02 s (DiT 46.3, 46.5; decode 5.8, 5.5) and 331.09 s (DiT 292.1, decode 32.5) | 3e6b654, two runs and one | as above | earlier the same day |
| song of 30 s, SFT Q8_0, 50 steps, guidance 7, tiles 256/32 | 70.0, 69.5 s (DiT 59.59, 59.52; decode 2.96, 2.83); footprint 999 and 970 MB | 204a1523 | acestep.cpp (Metal) 137.6, 121.4 s (DiT 95.05, 79.20; decode 27.70, 27.66); 1,748 and 1,747 MB | 2026-12-24, same session, in turn; 721 text tokens |
| song of 180 s, the same | 301.6, 301.2 s (DiT 280.18, 280.16; decode 11.29, 11.26); 1,143 and 1,158 MB | 204a1523 | acestep.cpp 484.9, 497.8 s (DiT 340.98, 354.55; decode 126.73, 127.33); 1,816 and 1,805 MB | same session |
| song of 30 s, SFT Q8_0, 10 steps, before and after #801 | 13.81, 14.24, 13.87 s (DiT 8.93 s); peak 949 to 957 MB | 204a1523; 111ffad7 in turn: 15.42, 14.64, 14.21 s (DiT 9.45 to 9.58 s), 925 to 952 MB | not timed | 2026-12-24, quiet Mac |
| song of 30 s, SFT Q8_0, 50 steps, `--predict-steps` (opt-in, runs 25 of the 50 and changes the song slightly) | 27.73, 28.02 s (DiT 22.14, 22.24 s); peak 950 MB; every step run, in turn: 49.40, 49.65 s (DiT 44.07, 44.09 s), 905 and 957 MB | 204a1523 | not timed | 2026-12-24, quiet Mac; another song request than the rows against acestep.cpp, so its totals don't compare with theirs |
| plan of a 180 s song, 0.6B Q8_0 planner (#502), each program's own total, `--max-seq 4096`, 2026-12-23 | 17.50, 17.23, 18.72 s; footprint 845 MB | 9154238d | acestep.cpp 17.79, 17.77, 17.76 s; 1,792 MB (program on an external drive, so not wall time) | same session, alternating |
| the same before #502 | 20.27, 19.64, 20.68 s; 996 MB | 2c1b4f00 | as above | same session |
| plan of a 30 s song | 5.33, 5.25, 5.28 s; 721 MB | 9154238d | acestep.cpp 7.31, 7.30, 7.39 s; 1,792 MB | same session, alternating |
| the two plans with #684 | 14.36, 14.25, 14.14 s and 4.30, 4.20, 4.21 s; 846 and 722 MB | de1d1e14, the kernels of #684 | as above | same session, alternating |
| stems of 180 s | 9.77 s | the options 8ff581be makes the default, median of 4 | demucs-mlx 10.6 s, one run | earlier the same day |
| the same | 10.47 s | a69483f4, one run | as above | as above |
| the same | 10.20, 10.22, 10.43, 10.19, 9.99 s | f7e737e9 | demucs-mlx 1.6.1: 10.90, 11.43, 10.97 s | same session, alternating |
| the same, activations placed by lifetime (PR 597) | 10.07 s, median of 3; before 10.25 | 5daddae against 6b32ab9d | footprint 1.53 GB, before 1.93 | 2026-12-23, quiet Mac, alternating |
| the same, packed kernels (PR 787, `tr2 nb2`, now the default) | 6.73, 6.90, 7.12 s; footprint 1.49 GB | d4f6ab10 | its kernels before (`loose`): 9.94, 10.27, 10.21 s; 1.52 GB; stems at most 1 step apart | 2026-12-23, quiet Mac, same binary, alternating |
| words of a 10.4 s clip | 3.89, 2.78 s | 3dfe958a | mlx-whisper 0.4.3: 8.24, 8.31 s | same session |
| words of a 90 s song | 26.5, 26.8 s | a7d24c74 | mlx-whisper 29.2, 26.5 s | same session |
| the same, no fallback | 13.9 s | a7d24c74, one run | mlx-whisper 18.2 s | same session |
| words of the song, decoder on the GPU too (#580), no previous text | 14.49, 14.15, 14.51 s (without loading 14.09, 13.94, 14.17); footprint 620 to 624 MB | cfc6d752 | mlx-whisper 0.4.3, mlx 0.32.4: 28.12, 28.58, 28.48 s (transcribing 23.51, 24.09, 23.85); 3,148 to 3,211 MB | same session, alternating |
| the same song, guesses of repeated words and the GPU ahead of the CPU (#687) | 11.27, 10.31, 10.23 s (without loading 11.02, 9.96, 9.95); footprint 625 to 634 MB | 15702b01; in turn with both off: 15.44, 15.26, 14.73 s | as above | 2026-12-23, quiet Mac |
| a 200 s song, the same way | 31.17, 35.52 s; 691 MB | 15702b01; both off: 42.23, 41.97, 45.00 s | not timed | 2026-12-23; a short download beside the 35.52 s run |
| the same, decoder on the CPU | 21.72, 21.71, 22.16 s; 832 to 856 MB | cfc6d752, `AIL_LLM_WHISPER_GPU_DEC=0` | as above | same session |
| the song at temperature 0 | 10.51 s | cfc6d752, one run | not timed | - |
| align 180 s of speech, 427 words | 2.88 s | 76aa2c80, median of 3 | PyTorch 2.10, CPU: 4.91 s | same session |
| the same | 3.09 s | a69483f4, one run | as above | as above |
| align 139 s of singing, 265 words | 2.20 s | 76aa2c80, median of 3 | PyTorch 4.10 s | same session |
| one request to a loaded aligner, 180 s of speech, packed kernels (#788) | 1.38 s; footprint 0.54 GB | fe34a5f9, median of 5; before 2.19 s, 0.55 GB | not timed | 2026-12-23, in turn |
| the same, 139 s of singing | 1.08 s; 0.49 GB | fe34a5f9, median of 5; before 1.61 s, 0.62 GB | not timed | 2026-12-23, in turn |
| align 180 s of speech on the CPU | 11.74, 10.60 s; 680 MB | 255f11a8, 2026-12-23; in turn ce095770: 12.77, 11.41 s, 1,505 MB; 922d0eb3: 14.65, 13.46 s, 691 MB | PyTorch on the CPU: 4.91 s | 2026-12-22 |
| align 139 s of singing on the CPU | 6.90, 6.89 s; 675 MB | 255f11a8; ce095770: 8.48, 8.66 s, 1,483 MB; 922d0eb3: 9.24, 9.56 s | PyTorch 4.10 s | 2026-12-22 |
| align 180 s of speech, GPU then CPU | 2.22, 2.25, 2.23 s (aligning alone 1.37); 478 MB. CPU 9.83, 10.60, 9.22 s; 680 MB | 111ffad7 | PyTorch 2.10.0 on the CPU, 4 threads: 5.17, 5.06, 4.94 s (3.93); 1,308 MB | 2026-12-24, same session, order changed every round; all 427 word times equal |
| align 139 s of singing, GPU then CPU | 1.77, 1.79, 1.78 s (1.07); 417 MB. CPU 7.16, 7.06, 6.56 s; 675 MB | 111ffad7 | PyTorch as above: 4.10, 4.12, 4.10 s (3.07); 1,593 MB | same session; 264 of 265 word times equal, one word ends 0.4 s later on the GPU |
| vocoder, 10 s, 96-frame pieces | 5.33 s | a69483f4 with 573's tiles, median of 3 | PyTorch, MPS: 9.96 to 10.03 s | earlier the same day |
| vocoder, 10 s, 96-frame pieces, packed convolutions (#762) | 1,587, 1,586, 1,639 ms (whole clip 1,268, 1,268, 1,310); footprint 842 to 911 MB | 9d5ce1fb, 2026-12-23; 28619ab9 in turn: 2,895, 2,884, 2,890 ms (2,236, 2,246, 2,218); 820 to 822 MB | PyTorch as above | 2026-12-22 |
| music VAE, 30 s of latents to audio, loading left out | 1,722, 1,715, 1,725 ms; 655 MB | the same two builds in turn: 3,754, 3,658, 3,609 ms; 1,212 MB | not timed alone | - |
| the same, 180 s | 10.49, 10.55 s; 778 MB | 22.10, 22.16 s; 1,285 MB | not timed alone | - |
| music VAE, 30 s of audio to latents, loading left out | 1,743, 1,750, 1,758 ms; 790 MB | 3,775, 3,739, 3,756 ms; 965 MB | not timed alone | - |
| the same, 180 s | 10.41, 10.46 s; 891 to 928 MB | 22.56, 22.63 s; 1,070 MB | not timed alone | - |
| voice conversion, 10 s clip, 30 steps | 33.0 to 34.3 s | 25c5a20, two runs | loading not timed | - |
| the same, loading left out | 31.2 to 36.8 s (diffusion 21.4 to 25.6 s) | 032b84a (#578), three runs | PyTorch 2.5.1, MPS, half precision: 70.7, 75.2 s (diffusion 51.5, 54.7 s) | same day, same clips and settings |
| the same, loading included | 34.85, 32.79, 32.55 s (35.84, 34.59, 35.03 before #578) | 2c1b4f00 and ce095770, alternating | loading not timed | - |
| the same with #592 | 24.04, 24.09, 23.73 s (diffusion 15.5 s); footprint 1,290 to 1,323 MB | 58beb65, main 923390e in turn: 35.19, 34.18, 33.14 s | PyTorch as above | the day before |
| voice conversion, 180 s vocal in 19 pieces | 414.7, 401.0 s; 1,635 and 1,646 MB | 58beb65; main 923390e 641.7 s, one run | not timed | - |
| voice conversion, 10 s clip, with #614's vocoder too | 20.67, 21.05, 20.97 s (diffusion 15.5 to 15.7, vocoder 2.55 to 2.58 s); footprint 1,293 to 1,321 MB | 922d0eb3; 548c68b2 in turn: 34.85, 34.66, 34.60 s (vocoder 5.34 to 5.37 s) | PyTorch as above | 2026-12-22 |
| the same with the packed vocoder (#776) | 18.98, 19.26 s (diffusion 15.5 to 15.6, vocoder 1.43 to 1.47 s); footprint 1,310 and 1,314 MB | 8e09bdae; 922d0eb3 in turn: 21.44, 21.46 s (vocoder 2.52 to 2.53 s) | PyTorch as above | 2026-12-23, late evening, quiet Mac |
| the same with joined products (#798) | 19.67, 19.49 s (diffusion 14.77, 14.62 s); footprint 1,230 and 1,191 MB | 06db1285; 111ffad7 in turn: 20.27, 20.50 s (diffusion 15.88, 15.98 s), 1,309 and 1,260 MB | PyTorch as above | 2026-12-24, quiet Mac; both builds slower than the evening before, so only the pairs compare |
| voice conversion, 180 s vocal in 19 pieces | 345.46, 345.02, 345.14 s; 1,631 to 1,644 MB | 922d0eb3; 548c68b2 638.69 s, 1,468 MB, one run | not timed | - |
| echo removal, 20 s of voice, `dereverb --gpu` (#806) | 9.92, 9.78, 9.78 s; footprint 895 MB; 26.76 s on the CPU, one run | 4891e03f | onnxruntime 1.32.0 on the CPU, the music app's script: 32.75, 33.68, 33.03 s; 2,236 MB. Against our CPU path ours agrees to 139 dB, theirs to 117 dB | 2026-12-24, same session, in turn |
| picture upscaling, 1024x1024 to 4096x4096, `esrgan --gpu` (#808) | 15.9, 15.9, 17.0 s; footprint 769 MB | be1b1191 | Real-ESRGAN's ncnn tool 29.7, 29.8, 30.6 s; 1,512 MB; the pictures are 55.5 dB apart | 2026-12-24, same session, in turn |
| the same, later that day | 15.96, 15.80, 16.04 s; 789 MB; the same pixels | bf928c43 (main c930fec3); be1b1191 in turn, median 16.0 s | not timed | 2026-12-24, quiet Mac |
| cover picture, 1024x1024, 4 steps, seed 7, `flux --gpu`, model on the internal disk | 58.9 s median of 3 after a warm-up (58.9 to 59.0): text encoder 1.33, weights 1.21, 4 steps 52.8, VAE 2.96 s; footprint 2,641 MB; the three pictures are byte-identical | 9bac30f2 | none: mflux 0.23.0 (mlx 0.32.4, `--low-ram`, the same 4-bit files) was stopped in step 2 of its warm-up, after swap had grown by 1,159 MB; the limit was 1,024 | 2026-12-26 |
| song planner, Draft / Final, 3 min | 19.6 / 85.1 to 85.8 s | 2026-12-20 | acestep.cpp 17.7 to 17.8 / 79.4 to 80.6 s | 2026-12-20 |
| lyric assistant, decode | 35.5 tok/s | a69483f4, two runs | mlx-lm 0.32.2: 32.8 tok/s | earlier the same day |
| lyric assistant, prompt of 198 tokens | 1,249 and 1,211 ms | a69483f4 | mlx-lm 1,010 to 1,024 ms | earlier the same day |
| lyric assistant, prompt of 198 tokens | 834, 828, 825 ms; load 2,345, 2,437, 2,441 ms; 34.4, 34.7, 35.0 tok/s | ce095770 | mlx-lm 0.32.2: 1,021, 1,012, 1,009 ms; 2,345, 2,318, 2,560 ms; 32.9, 32.8, 32.9 tok/s | same session, alternating |
| lyric assistant, prompt of 1,043 tokens | 4,254, 4,249, 4,295 ms; load 2,495, 2,247, 2,595 ms; 33.7, 33.6, 33.1 tok/s | ce095770 | mlx-lm 0.32.2: 4,241, 4,265, 4,227 ms; 2,257, 2,148, 2,565 ms; 32.4, 32.1, 32.1 tok/s | same session, alternating |
| lyric assistant, prompt of 198 tokens | 830, 829, 829 ms; load 2,293, 2,473, 2,381 ms; 35.0, 35.2, 35.0 tok/s; footprint 2,660 MB | 548c68b2, 2026-12-23 | mlx-lm 0.32.2: 1,029, 1,024, 1,007 ms; 2,492, 2,324, 2,568 ms; 32.8, 33.0, 33.0 tok/s; 3,451 MB | same session, alternating |
| lyric assistant, prompt of 1,043 tokens | 4,031, 4,024, 4,025 ms; load 2,399, 2,378, 2,349 ms; 33.7, 33.7, 33.6 tok/s; footprint 2,647 MB | 548c68b2, 2026-12-23 | mlx-lm 0.32.2: 4,345, 4,235, 4,231 ms; 2,278, 2,238, 2,509 ms; 32.0, 32.1, 32.4 tok/s; 4,136 MB | same session, alternating |

acestep.cpp runs with `--vae-chunk 256 --vae-overlap 32` on this machine (its default decode does not fit in 8 GB). Whole
commands are timed, start and load included. Two more demucs-mlx runs were
stopped by the job's guard at the end of the track, after swap had grown by 1.2 and 1.3 GB. Peak footprint 1.8 to 1.9 GB
against 5.2 to 5.3; the stems agree to 67 to 83 dB. A third final song of 30 s was stopped by the job's memory guard after
its DiT (47.0 s): swap had grown by 661 MB, past the 512 MB limit. Peak memory footprint of the final songs
(`/usr/bin/time -l`), ours and theirs: 1.85 and 1.67 GB (30 s), 1.91 and 1.73 GB (180 s); since #587 ours is 1.61 and
1.65 GB, with the same WAVs (GB of 1024^3 bytes). Peak resident memory (30 s): 1.55 to 1.57 and 2.92 to 2.96 GB,
ours 1.57 to 1.60 since #587. With the same codes and seed the two programs' audio agrees to 31.4 dB (30 s)
and 33.8 dB (180 s). With the loops of
[kksimp/ail#2984](https://github.com/kksimp/ail/pull/2984), not pinned yet, a test build read 1,043 tokens in 4,006 to
4,048 ms.

## Speech recognition (RTX 3070, 2026-12-22)

Kaleb's desktop PC (Ryzen 9 5900X, driver 621.47, native Windows), idle at the start. ail-llm 8f354317: main 1724e014 with
opt-in number formats, timed here at main's defaults. openai-whisper 20250625, torch 2.16.0 with CUDA 13.2, half
precision. No fallback. ail-llm's rows are the first of three runs. Seconds.

| clip | engine | whole command | loading | transcribing | encoder | decoder |
|---|---|---|---|---|---|---|
| 60 s of speech | ail-llm CUDA | 9.80 | 0.82 | 8.73 | 6.66 | 1.79 |
| 60 s of speech | ail-llm Vulkan | 9.36 | 0.93 | 8.12 | 6.03 | 1.82 |
| 90 s song | ail-llm CUDA | 12.31 | 0.83 | 11.23 | 8.89 | 2.06 |
| 90 s song | ail-llm Vulkan | 11.66 | 0.93 | 10.42 | 8.02 | 2.09 |

ail-llm on the CPU: 16.09 s (speech) and 20.22 s (song, encoder 17.56), one run each. openai-whisper: 13.28 and 13.78 s, 8.2 s of
each loading. Its first transcription then took 4.48 and 4.99 s; in a
process that had already transcribed, with its fallback on, 2.30 and 2.33 s (speech) and 2.81 s twice (song, encoder
1.04 s). ail-llm's words and word times on the GPU are its CPU path's. Against openai-whisper the words of the speech are
the same, and 113 of the song's 116.

With the decoder on the GPU and the faster attention (#580, timed at 793e9074, same day, PC idle, one run each):

| clip | engine | whole command | loading | transcribing | encoder | decoder |
|---|---|---|---|---|---|---|
| 60 s of speech | ail-llm CUDA | 4.87 | 0.86 | 3.73 | 2.65 | 0.88 |
| 60 s of speech | ail-llm Vulkan | 5.19 | 1.06 | 3.77 | 2.67 | 0.91 |
| 90 s song | ail-llm CUDA | 5.96 | 0.88 | 4.77 | 3.54 | 1.01 |
| 90 s song | ail-llm Vulkan | 6.22 | 1.03 | 4.81 | 3.55 | 1.04 |

openai-whisper in that session: loading 8.03 and 8.15 s, transcribing 5.33 and 5.86 s; in a process that had already
transcribed, 2.34 and 2.85 s. All of ail-llm's words and word times are its CPU path's.

With the encoder's attention on the tensor cores (#626, 2026-12-23, same PC, the song's first of three runs):

| clip | engine | loading | transcribing | encoder | decoder |
|---|---|---|---|---|---|
| 90 s song | ail-llm CUDA | 0.93 | 4.06 | 3.37 | 0.54 |
| 90 s song | ail-llm Vulkan | 1.05 | 3.82 | 3.09 | 0.58 |

openai-whisper in that session, in a process that had already transcribed: 2.83 and 2.78 s. ail-llm's words and word times
are its CPU path's again (22 of 22 and 116 of 116).

## Cold starts (Ryzen 9 5900X, 2026-12-23)

Native Windows, ail-llm 8167af79, medians of 3, the file out of the system's cache. Seconds to the first token, with the file
read ahead (the default for a cold file on Windows and Linux) and without (`AIL_LLM_AHEAD=0`). Same output in every run;
llama.cpp was not timed.

| model | file | read ahead | not |
|---|---|---|---|
| Qwen2.5 1.5B Q4_K_M | 1,066 MB | 15.8 | 30.9 |
| Mistral 7B v0.3 Q2_K | 2,597 MB | 44.3 | 89.2 |

With the file already in memory the two take 3.3 to 3.4 s and 28.7 to 28.9 s either way.

## Windows CPU (Ryzen 9 5900X, December 2026)

Kaleb's desktop PC, native Windows, PC quiet, `--act 8 --no-lookup`, Q4_K_M files, medians of 5 runs taken in turn with
llama.cpp's CPU build. Tok/s. Speed only: the outputs were not compared in these runs.

| what | threads | ail-llm | llama.cpp | ail-llm commit |
|---|---|---|---|---|
| Qwen2.5 1.5B, prompt of 123 | 8, 12 | 480, 618 | 414, 552 | 5376d33, 2026-12-20, llama.cpp b12973 |
| Qwen2.5 1.5B, prompt of 548 | 8, 12 | 492, 663 | 415, 542 | the same |
| Gemma 4 E2B, prompt of ~450 | 1, 8, 12 | 158.9, 860.7, 1063.3 | 118.5, 780.9, 996.0 | d80a1b9b, the branch of #602, 2026-12-22 |
| the same before #602 | 1, 8, 12 | 144.6, 701.2, 828.4 | as above | 92b9dd05, same session |
| BLOOM 560M, prompt of ~430 | 8, 12 | 1388.0, 1739.1 | 1498.4, 1891.0 | 92b9dd05, 2026-12-22 |
| GPT-2, prompt of ~430 | 8, 12 | 3972.2, 5107.1 | 4840.1, 6268.6 | the same |
| BLOOM 560M, 200 tokens generated | 1, 4, 8, 12 | 33.3, 72.1, 75.3, 73.8 | 29.1, 67.9, 78.3, 84.5 | 891f32ee, 2026-12-22 |
| GPT-2, 200 tokens generated | 1, 4, 8, 12 | 155.8, 337.8, 344.8, 328.4 | 111.8, 276.0, 394.8, 429.7 | the same |

For Gemma 4 llama.cpp's faster of two settings (with and without `--repack 0`) is shown.

Decode of 128 tokens after a ~430-token prompt, 2026-12-23, ail-llm ef819816 (the branch of #632) on AIL 9e15c9f5, medians of 3
interleaved runs, small downloads beside them (1 to 2% noise). 4, 8 and 12 threads:

| model (Q4_K_M) | workers held (default since #632) | not held | llama.cpp |
|---|---|---|---|
| BLOOM 560M | 77.9, 80.3, 78.7 | 74.9, 78.2, 77.1 | 70.1, 79.4, 85.5 |
| GPT-2 | 373.2, 369.9, 362.6 | 357.5, 363.6, 343.2 | 294.8, 405.3, 444.1 |
| Llama 3.2 1B | 50.7, 49.8, 49.2 | 50.1, 50.5, 48.1 | 46.6, 49.8, 49.8 |
| Qwen2.5 1.5B | 39.1, 39.4, 38.8 | 39.0, 38.5, 38.0 | 40.1, 40.3, 40.0 |
| Gemma 2 2B | 22.4, 22.3, 22.2 | 22.4, 22.1, 21.9 | 22.3, 23.2, 22.9 |
| Gemma 4 E2B | 23.4, 23.3, 23.0 | 23.4, 23.3, 22.9 | 25.4, 26.1, 26.1 |
| Granite 4.0 H 350M | 119.2, 113.0, 110.1 | 118.6, 113.2, 110.6 | 130.3, 144.1, 139.9 |
| OLMoE 1B-7B | 43.7, 44.5, 43.5 | 43.2, 44.7, 43.3 | 48.8, 49.9, 49.6 |

## Cloud box (4-core x86, noisy by about 10%)

| | reference | current | change |
|---|---|---|---|
| MLX 4-bit directory, decode exact | 6.5 tok/s | 6.5 tok/s | - |
| MLX 4-bit directory, decode `--act 8` | 7.5 tok/s | 7.5 tok/s | - |
| MLX 4-bit directory, prompt exact | 19 tok/s | 19 tok/s | - |
| Q4_0 file, decode exact | 5.9 tok/s | 5.9 tok/s | - |
| Q4_0 file, decode `--act 8` | 7.9 tok/s | 7.9 tok/s | - |
| Q4_0 file, prompt exact | 7.2 tok/s | 14.4 tok/s | +100% |
| Q4_0 file, prompt `--act 8` | 9.4 tok/s | 15.6 tok/s | +66% |
| Q4_K_M file, decode exact | 5.3 tok/s | 5.3 tok/s | - |
| Q4_K_M file, decode `--act 8` | 7.7 tok/s | 7.7 tok/s | - |
| Q4_K_M file, prompt exact | 6.8 tok/s | 12.5 tok/s | +84% |
| Q4_K_M file, prompt `--act 8` | 8.9 tok/s | 21 tok/s | +136% |
| Q8_0 file, decode exact | 5.8 tok/s | 5.8 tok/s | - |
| Q8_0 file, decode `--act 8` | 7.4 tok/s | 7.4 tok/s | - |
| Q8_0 file, prompt exact | 5.6 tok/s | 11.6 tok/s | +107% |
| Q8_0 file, prompt `--act 8` | 7.7 tok/s | 12.6 tok/s | +64% |
| MLX 4-bit directory, decode exact, drafts (default), edit prompt | 5.1 tok/s (no drafts) | 9.4 tok/s | +84% |
| MLX 4-bit directory, decode `--act 8`, drafts, edit prompt | 8.0 tok/s (no drafts) | 13.5 tok/s | +69% |
| Q4_K_M file, decode exact, drafts, edit prompt | 5.3 tok/s (no drafts) | 8.8 tok/s | +66% |
| heap after load and one generation, MLX directory | 265 MB | 265 MB | - |
| `serve --http`, 5 concurrent chat requests, exact, decoding (total) | - | 11.1 tok/s (e2485a4) | - |
| `serve --http`, 16 concurrent chat requests, `--act 8`, decoding (total) | - | 17.4 tok/s (e2485a4) | - |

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
The `serve --http` rows (`tools/share.py`, 60 tokens each, prompts' feeding left out) are
against 7.1 and 9.8 tok/s for the same requests one at a time in the same session; with
the prompts included, 6.1 to 8.8 and 8.8 to 14.4 tok/s (docs/RESEARCH.md, "Several
streams in one pass").

The box's speed moves between sessions, so a current number is the last one scaled by an
A/B in one session. Q6_K matrices in blocks: the build before gave 13.8 and 19.7 tok/s
(exact, `--act 8`) and the build with it 15.1 and 22.6, on 166 tokens of a Q4_K_M file.
