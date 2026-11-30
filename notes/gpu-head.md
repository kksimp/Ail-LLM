# The output head and the layers on the GPU (`--gpu-head`)

Lane gpu2, 2026-11-30, AIL 81e998991 (seed 29e line). Written and tested in the Linux cloud
box, which has no GPU: the kernels and every GPU number below are untested until the Mac
run. Code: [src/llm/ghead.ail](../src/llm/ghead.ail). The first version (lane metal, AIL
48ec4a51) is in this file's history.

## What std.gpu has now (AIL 81e998991)

| rule | what | matters to us |
|---|---|---|
| std.gpu.9 | `dev.u4i8_pipeline_fast(tw, rows)`, `gpu.u4i8_fast_job(...)`: 4 rows a thread, 16-bit products; 130 GMAC/s at 1 token on the M2 (85 for `_1`), 232 at 8 | yes: the `--act 8` sums |
| std.gpu.9 | `u4i8_pipeline_rows/row/rowsw`, `u4i8_rows_job/...` | the variants behind `_fast` |
| std.gpu.14, 15, 16 | `std.gpu.quant`: Q4_0, Q8_0, Q4_K integer kernels, same sums as the CPU | GGUF files later |
| std.gpu.23 | the same with `rpt` rows a thread; `q8_0_rows_f` does Q8_0 products in `float` (exact) | GGUF files later |
| std.gpu.8 | `gpu.Vec` read-back trap on large vectors fixed (4ccf39dff) | no (see below) |

Not changed, and what decides the speed: `Buffer.read_sums`, `read_i32`, `read_f32` and
`Vec.to_list` still go through `copy_out`, which pushes a byte at a time into a `List[u8]`
(measured on the M2: 240 ms for 3.6M sums, 9.2 ms for 152K floats: about 15 ns a byte);
`Device.upload` still assembles 8 bytes a store; a `Job` still binds buffers at offset 0;
no fold over sums on the device or in place; `Buffer.base` is private, so a program cannot
read a buffer by pointer either. None of our five requests of the first version is in.

## The head: three modes

The sums are made by AIL's `u4i8_pipeline_fast` for `--act 8` (one `i8` plane) and by this
file's `u4xr` for the exact activations (32-bit activations, four rows a thread, one pass;
the first version's `u4x`, a thread a group, measured 3.5 to 4 ms on the M2). They equal the
CPU's.

- `exact`: every sum read back (14.6 MB), folded on the CPU by `fold_rows` (`rows4`'s
  expression in its order): the logits bit for bit. Bound by the read back: about 250 ms a
  token on the M2, against 6.3 ms on the CPU. Kept for `samebits` and for when AIL reads at
  memory speed.
- `greedy` (new): the GPU folds in `f32` and bounds the error (`foldb`), finds the largest
  lower bound (`maxlo`, `maxall`), marks the rows whose upper bound reaches it (`cands`, at
  most `KMAX` = 64) and copies their sums (`gather`). The CPU reads about 100 words (one
  candidate in the tests, two when rows tie) and folds those rows exactly: the largest
  logit, its first row, and so the greedy token, are the CPU's. The other logits are
  `-inf`, so the generation command takes it only for greedy decoding with no repeat
  penalty and no `--logits`; otherwise the head stays on the CPU and standard error says
  why. More than 64 candidates, or a number that is not finite, falls back to every sum
  (exact) or to the CPU.
- `f32`: the fold on the GPU, every logit read back (607 KB, 9.2 ms): not the CPU's bits.

The bound (`foldb`, comment `bound_note` in the code): a row's `f32` logit is within
`gamma(gpr + 8) * A` of the true one, `A` the sum of its terms' magnitudes (inputs rounded
once each, at most 6 operations a group, one add a group, two for the bias); the CPU's
`f64` fold is within `2^-29` of that. `foldb` takes `2 (gpr + 8) 2^-24 A + 1e-30`. The
true largest logit is at least the largest lower bound, so every row that could hold the
CPU's largest has an upper bound at least that large. The test emulates the kernels in
`f32` on the CPU (`bounds_cpu`, `greedy_cpu`) and checks, for both activation modes, that
every CPU logit lies inside its bounds, that the candidates folded by `cand_logits` give
`matvec`'s largest logit at its first row (also with two pairs of identical rows), and the
count past `KMAX`.

### Expected on the M2 (estimates from the first version's measurements)

| part | `greedy`, exact activations | `greedy`, `--act 8` |
|---|---|---|
| sums | `u4xr` 2.5 to 4 ms (`u4x` measured 3.5 to 4) | fast kernel 1.8 ms (233M MACs at 130 GMAC/s) |
| `foldb` and the search | 0.4 to 0.7 ms (29 MB read) | the same |
| read back | under 0.1 ms (about 100 words) | the same |
| CPU | 0.2 to 0.3 ms (the `-inf` list and a few rows) | the same |
| **head** | **3.2 to 5 ms against 6.3 on the CPU** | **2.5 to 3 ms against 4.0** |

A token: about 47 to 44-45 ms exact, 33 to 31.5-32 ms with `--act 8`: a 5 to 7% gain.

## The layers' products

Per token: 28 layers, each q, k, v (1536, 256, 256 rows of 1536), o (1536 x 1536), gate and
up (8960 x 1536), down (1536 x 8960): 46.8M weights a layer, 1.31G a token. Between them
sit the norm, rope, attention and SwiGLU, on the CPU; so the products of a layer need four
GPU round trips (q k v; o; gate up; down), 112 a token.

| way, per token | GPU | waits | read back | CPU | total | against 33 / 47 |
|---|---|---|---|---|---|---|
| products on the GPU, every sum back, CPU fold (bit-exact) | 10 to 20 ms | 112 | 20.5M sums: about 1.35 s | 14 ms fold | about 1.4 s | 30x slower |
| products and `f32` folds on the GPU, floats back | 10 to 20 ms | 112 | 645K floats: about 39 ms | 3 ms | 60 to 90 ms | slower |
| the same with a memcpy read back (request 1) | 10 to 20 ms | 112 | under 1 ms | 3 ms | 25 to 55 ms | about even |
| whole layers on the GPU (`f32`), one command buffer a token | 12 to 22 ms | 1 | the head's | | 15 to 25 ms | 1.5 to 3x faster, not the CPU's bits |

(GPU: 1.31G MACs at 65 to 130 GMAC/s; a wait is a commit and a wait on the queue, 0.1 to
0.3 ms on Apple GPUs; read back at the M2's measured 15 ns a byte.) So with today's std.gpu
the layers' products alone cannot beat the CPU in any mode, and I did not wire them into
decoding. Only whole layers on the GPU win, and they are a separate `f32` mode: norm, rope,
the KV cache, attention, SwiGLU and the `i8` quantising of activations as kernels, nothing
coming back but the head's candidates. std.gpu allows writing it today (MSL source and
`run_all` chains with no read back), but no bound makes a whole `f32` decode give the
CPU's token: errors pass through 28 nonlinear layers. Its check would be a margin one (the
greedy token's lead over the second, as `check.sh --accel` does).

`gpu.Vec` and `--accel` do not give this path: the `par` emitter has no calls and no `exp`,
reads `bytes` a `u8` at a time in 64-bit integer math (a thread a row, far from the packed
kernels' 16-byte loads; not measured), keeps a `bytes`
argument by its object (so each matrix must be its own `bytes` object), hashes long `float`
lists on every call, and reads a vector back by the same byte loop.

`ail-llm kernels` times one layer (`bench_gpu_layer`): layer 0's products on the CPU, then
on the GPU with four waits in the two read-back ways (split into GPU, read back, CPU), then
the seven products and their `f32` folds in one command buffer with nothing read back, once
and 28 times over: the floor of the whole-layer mode's products.

## Requests to AIL (std.gpu)

1. **Read a buffer at memory speed.** `copy_out` pushes byte by byte; wanted `read_sums`,
   `read_i32`, `read_f32` and `Vec.to_list` as one `memcpy` and a widening loop, or
   `Buffer.read_sums_into(mut xs List[int], at, n)` with an offset. Repro: `b :=
   dev.buffer(14585856)?` then `b.read_sums(3646464)`: 240 ms on the M2.
2. **Bind a buffer at an offset in a `Job`** (`setBuffer:offset:atIndex:`, e.g.
   `gpu.view(buf, offset)`): one buffer for the KV cache of all layers, sums of several
   matrices, reading back a slice.
3. **Device-side activation quantising and the finished float of a row** (ADR 1349's "not
   done yet" list): `i8` groups and the fold of `type.bytes.32` as dispatches, so a chain of
   products needs no CPU between them.
4. **A recorded pass**: `dev.record(jobs) Pass`, `dev.replay(pass)` (Metal indirect command
   buffers or a cached encoder), so a token's 300 to 400 dispatches are not encoded again
   each token.
5. **The planned `f32` decode profile, the same bits on the CPU and the GPU**: one order of
   adds, no contraction, the same `exp` and `sqrt` code on both. Then a whole-layer GPU
   decode could be checked by `samebits` against the CPU's `f32` profile.
6. **`Device.upload` at memory speed** (one `memcpy` from the `bytes`; 260 ms for the head
   in the x86-64 loop).
7. Still open from the first version: `gpu.open()` under `ail test` traps on
   `fs.exists` (`eff.allow.3`) instead of failing with `GpuError`, so the test needs
   `@needs(fs)`.

## On the Mac

From the repository root on the branch:

```sh
./run.sh build
./run.sh samebits                                   # every line "same bits"/"same tokens"; the greedy line names the GPU
SAMEBITS_EXTRA="--gpu-head exact" ./run.sh samebits
./build/ail-llm kernels MODEL_DIR                   # "head on the GPU, ..." and "layer 0 on the GPU, ..." lines at the end
./build/ail-llm kernels MODEL_DIR --act 8
./build/ail-llm kernels MODEL_DIR --gpu-head greedy           # "a whole token" with the greedy head
./build/ail-llm kernels MODEL_DIR --act 8 --gpu-head greedy
./build/ail-llm MODEL_DIR "Write hello world in AIL" -n 96 --chat
./build/ail-llm MODEL_DIR "Write hello world in AIL" -n 96 --chat --gpu-head greedy   # same ids line
./build/ail-llm MODEL_DIR "Write hello world in AIL" -n 96 --chat --act 8
./build/ail-llm MODEL_DIR "Write hello world in AIL" -n 96 --chat --act 8 --gpu-head greedy
```

Each GPU line of `kernels` gives the total and its split (`GPU`: writing the inputs, the
dispatches and the wait; `read back` with the words read; `CPU`: the fold or the candidates'
fold), the speed against the CPU, and "same bits", "same largest logit and row" or the
largest difference. If `u4xr` is slower than `u4x`, `kern_of` picks `KERN_X1` (one line).
