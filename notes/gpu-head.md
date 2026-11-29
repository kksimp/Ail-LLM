# The output head on the GPU (`--gpu-head`)

Lane metal, 2026-11-29. AIL 48ec4a51 (chain42: `std.gpu.9`, ADR 1349 of AIL). Written and
tested in the Linux cloud box, which has no GPU: everything on the GPU side is untested
until the first Mac run. Code: [src/llm/ghead.ail](../src/llm/ghead.ail).

## Design

The head is the largest product of a token: 151,936 rows of 1,536 4-bit weights (group 64)
for the 1.5B model, 9 ms of the M2's CPU with `--act 8` and 20 ms exact. The GPU computes
only the exact integer group sums. They equal the CPU's (integer math, no rounding), so:

- `--gpu-head exact` reads the sums back and folds them on the CPU with `rows4`'s
  expression in its order (`fold_rows`): the logits are the CPU's bit for bit, in both
  activation modes. `samebits` holds with the flag on.
- `--gpu-head f32` also folds on the GPU in `f32` (kernel `fold`) and reads back only the
  151,936 logits: faster, not the CPU's bits (like `--accel`).

At load (`use_gpu_head`) the weights, scales and biases are uploaded once
(`dev.upload`), the buffers and pipelines are made, and one made-up token is run on both;
`exact` must give the same bits or the head stays on the CPU. Any later GPU failure runs
that token's head on the CPU. Only a 4-bit MLX head with 16 or more bytes a group goes to
the GPU; any other model ignores the flag with a message.

Per token (`gpu_head_timed`), one command buffer (`run_all`), one wait:

| step | `exact` activations | `--act 8` |
|---|---|---|
| CPU | `pack_planes` (unchanged) | `pack_act8` (unchanged) |
| write | 1,536 `i32` activations (`xi`, 6 KiB) | 1,536 `i8` (one plane, 1.5 KiB) |
| GPU | `u4x`: one thread a (row, group), 32-bit activations, one pass | AIL's SIMD-group `block_u4i8` kernel |
| read | 3,646,464 sums (`read_sums`) | the same |
| CPU | `fold_all`: `fold_rows` on the pool, 2,048 rows a step, plus the bias | the same |

`u4x` is this repository's kernel: AIL's kernels take `i8` lanes, so the exact mode would
need three passes over the weights (one a digit plane) and a combining kernel. With the
activations as 32-bit integers one pass does it: `x_lim` keeps every sum and partial sum
below 2^25. `kernels` also times the AIL-kernel ways (three one-lane passes plus `comb3`,
the four-lane kernel plus `comb4`) so the Mac run can choose.

Buffers for 151,936 x 1,536, group 64 (`rb` 768 bytes a row, `g` 32 bytes, 24 groups a row):

| buffer | bytes | when |
|---|---|---|
| weights | 116,686,848 (111.3 MiB) | always |
| scales, biases | 7,292,928 each | always (used by the `f32` fold) |
| sums | 14,585,856 (13.9 MiB) | always |
| one plane's sums | 14,585,856 each | three exact, one (the sums) with `--act 8` |
| four-lane sums | 58,343,424 | exact only (the four-lane way) |
| activations | 6,144 (`xi`), 1,536 a plane, 6,144 four-lane | |
| logits | 607,744 | `f32` fold |

About 240 MiB exact and 140 MiB with `--act 8`, a copy of the weights next to the mapped
file (the zero-copy upload is kksimp/ail#1623).

## Expected latency on the M2 (estimates)

| part | now (std.gpu at 48ec4a51) | with a fast read back | with a fold on the device's sums |
|---|---|---|---|
| GPU, one pass over 111 MiB at 85 to 130 GMAC/s | 1.8 to 2.7 ms | same | same |
| read back 3.6M sums | about 25 to 50 ms | about 1 ms | none |
| fold on the CPU | about 3.5 to 4 ms | same | 1 to 1.5 ms (vector fold) |
| **head, exact or act8 (bit-identical)** | **30 to 55 ms: slower than the CPU's 9 / 20** | **6 to 8 ms** | **3 to 4 ms** |
| head, `f32` fold | 4 to 6 ms (2 to 3 ms reading 152K floats) | 2 to 3 ms | |

Measured in the cloud box (x86-64, 4 cores) with the same loops as std.gpu: reading
3,646,464 sums the way `Buffer.read_sums` does (a byte at a time into a `List[u8]`, then
`i32_le`) takes 48 ms, 14.6M sums 217 ms; reading 151,936 floats 3.2 ms; the upload loop
of `dev.upload` over 111 MiB 260 ms (once, at load). The fold alone (`fold_all`) took 17 to
22 ms against 45 to 52 ms for the whole CPU head, so about 40% of the CPU head is the fold,
which the exact GPU path still pays. The M2 numbers scale these by the CPU head's 9 / 20 ms.

So with std.gpu as it is, `--gpu-head exact` is correct but slower than the CPU; it gains
when AIL reads a buffer back at memory speed (request 1 below), and gains most with
request 2. `--gpu-head f32` should gain now.

## Requests to AIL (std.gpu)

1. **A fast read of a buffer.** `Buffer.read_sums(n)`, `read_i32` and `read_f32` copy a
   byte at a time into a `List[u8]` (`copy_out`) and then decode: 13 ns a sum. Wanted:
   `out.read_sums_into(mut xs List[int], n)` (or `read_sums` itself) as one `memcpy` and a
   widening loop in the runtime, and a `bytes` copy of a buffer (`Buffer.bytes(n)`) in one
   `memcpy`. Repro: `tools/perfbench`-style, `b := dev.buffer(14585856)?` then
   `b.read_sums(3646464)` on the M2; the same loop on x86-64 Linux is 48 ms.
2. **The fold of `type.bytes.32` over sums the program already has.** `ys.rows_u4i8`
   computes and folds in one call; wanted the fold half alone, reading the sums from a
   `gpu.Buffer` in place: `ys.fold_u4i8(sums gpu.Buffer, sc, bi, sx, cx, xs, gpr, r0, r1)`
   with `rows_u4i8`'s order and terms, so the exact GPU head never copies the sums and
   folds them with the vector kernel instead of `fold_rows`.
3. **`Device.upload` at memory speed.** It assembles 8 bytes a store from `data.u8(p)`:
   260 ms for the head's 111 MiB (x86-64 loop). One `memcpy` from the `bytes`.
4. **Offsets into a buffer.** `setBuffer:offset:atIndex:` always gets offset 0, so three
   planes need three buffers and a separate combining kernel. A `Job` buffer with an
   offset (or `gpu.view(buf, offset)`) would let one sums buffer hold all planes.
5. **`gpu.open()` under the test sandbox traps** (`eff.allow.3`, `fs.exists` of
   `/System/Library/CoreServices/SystemVersion.plist`) instead of failing with
   `GpuError`; a test that opens the GPU needs `@needs(fs)`. Repro: a `@test` calling
   `gpu.open() else ...` under `ail test`.
6. **`ail check` accepts what the native build rejects.** `p := if c then
   dev.u4i8_pipeline_simd() else dev.u4i8_pipeline() else err` checks `ok`, then
   `ail test` / `ail build` fail with `native.subset.1: else on a std.gpu.Pipeline, which is
   neither optional nor can fail`. Either the checker should reject it or the native
   build accept it.

## On the Mac

From the repository root, on the branch:

```sh
./run.sh build                                              # builds AIL 48ec4a51 (the new pin) first
SAMEBITS_EXTRA="--gpu-head exact" ./run.sh samebits         # must end "same bits" on every line
./build/ail-llm kernels MODEL_DIR                           # the "head on the GPU" lines at the end
./build/ail-llm kernels MODEL_DIR --act 8
./build/ail-llm kernels MODEL_DIR --gpu-head exact               # "a whole token" with the head on the GPU
./build/ail-llm kernels MODEL_DIR --act 8 --gpu-head f32
./build/ail-llm MODEL_DIR "Write hello world in AIL" -n 96 --chat --gpu-head exact
./build/ail-llm MODEL_DIR "Write hello world in AIL" -n 96 --chat --act 8 --gpu-head exact
./build/ail-llm MODEL_DIR "Write hello world in AIL" -n 96 --chat --gpu-head f32
```

Each `kernels` GPU line gives the total and its split (`GPU` = writing the activations, the
dispatches and the wait; `read back`; `CPU fold`), the speed against the CPU head, and
"same bits as the CPU: yes" or, for `f32`, the largest difference and whether the top row
is the same. The generation runs print `--gpu-head ...: the same bits as the CPU` at load
and their `ids` line must equal the run without the flag.
