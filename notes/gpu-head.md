# The head and the layers on the GPU (`--gpu-head`, `--gpu-layers`)

Lane gpu3, 2026-11-30, AIL f644df96d (seed 29f line). Written in the Linux cloud box, which
now has software Vulkan (Mesa lavapipe, the device `llvmpipe`): the built-in path was RUN
there, so its same-bits verdicts are real, but every time measured there is a CPU emulating a
GPU and says nothing about a GPU. Code: [src/llm/gdev.ail](../src/llm/gdev.ail) (AIL's
kernels, Metal and Vulkan) and [src/llm/ghead.ail](../src/llm/ghead.ail) (our own MSL,
Metal only). The earlier versions are in this file's history. A whole token on the device in
AIL's f32 profile (`--gpu-token`) is [gpu-token.md](gpu-token.md).

## What std.gpu has at f644df96d

| rule | what | used here |
|---|---|---|
| std.gpu.1, 22 | `gpu.open()`: Metal on macOS, Vulkan on Linux (best device with a compute queue); `gpu.open_vulkan()` opens Vulkan on any host with a loader (MoltenVK on a Mac); `dev.vulkan()` | yes |
| std.gpu.3, 9 | `buffer`, `upload`, `write_f32/i32`, `read_f32/i32`, `read_sums` | yes |
| std.gpu.7 | `run_all(jobs)`: one command buffer, one wait; on Vulkan a compute barrier after each job | yes: every segment is one `run_all` |
| std.gpu.9, 22 | `u4i8_pipeline()` (MSL on Metal, in-house SPIR-V on Vulkan; `rb`, `g` multiples of 4 there), `u4i8_job`; `u4i8_pipeline_fast(tw, rows)` + `u4i8_fast_job` (Metal only: MSL); `u4i8_pipeline_1`, `_simd` (the SPIR-V kernel on Vulkan); `u4i8_spirv()` | `_fast` on Metal, `u4i8_pipeline` on Vulkan |
| std.gpu.10 | `std.gpu.decode` ops in binary64 with the CPU's bits: `rms` (mode 0 in order, mode 1 `x.dot(x)`), `rope`, `add`, `swiglu`; `write_f64`, `read_f64`, `f64_halves`; `Device.library` | `rms` mode 0, `add`, `swiglu`, `rope` |
| std.gpu.11 | `ops.fold`: the finished double of each row from any integer kernel's sums, the groups in order, with our `rows4` expressions (modes 0 and 1 are exactly MLX three planes and `--act 8`), bf16 or half scales, `FoldScales` offsets into the scale buffers | yes: every product |
| std.gpu.12 | `kv_append` (half cache, position-major), `attn` (our `head_out` f16 path), `argmax` (first largest) | `argmax` in the greedy head; `kv_append` and `attn` in the evaluation `bench_dattn` |
| std.gpu.22 | the decode ops as SPIR-V: native binary64 where the device has `shaderFloat64` and `shaderInt64`, else soft (also `force_soft_f64()`); `Device.decode_pipeline`, `Device.quant_pipeline` | through `decode.open` |
| std.gpu.14-16, 23 | `std.gpu.quant` Q4_0, Q8_0, Q4_K kernels (SPIR-V on Vulkan) | not yet (GGUF stays on the CPU) |
| std.gpu.8 | `gpu.Vec`, `--accel` | no: Metal only, no calls or `exp` in kernels |

Our earlier asks: **landed**: the device fold of a row (request 3, second half: `ops.fold`),
and more than asked: norm, RoPE, SwiGLU, residual, KV append, attention and argmax with the
CPU's bits, plus a Vulkan host. **Not landed**: memory-speed read back and write (request 1,
6: `take` and `put` still go a byte at a time through a `List[u8]`; measured here 46 to 74 ns a
byte for `read_f64`/`write_f64`, `upload` 13 ns a byte), binding a buffer at an offset
(request 2: descriptors and `setBuffer` are at offset 0), device-side activation packing
(request 3, first half), a recorded pass (request 4), the `f32` decode profile (request 5),
`gpu.open()` under `ail test` without `@needs(fs)` (request 7). `Device.spirv_pipeline`, which
the std.gpu.4 error on Vulkan names, does not exist as a public function, so a program cannot
bring its own kernel to Vulkan: on Vulkan only AIL's kernels run.

## The ways

| flag | kernels | hosts | bits |
|---|---|---|---|
| `--gpu-head exact` | `block_u4i8` sums, `fold`, bias `add`; every logit read back as binary64 | Metal, Vulkan | the CPU's |
| `--gpu-head greedy` | the same plus `argmax`; one row number read back, the CPU makes that row's logit (`rows4` for one row) | Metal, Vulkan | the CPU's largest logit and first row; other logits `-inf` |
| `--gpu-layers exact` | per layer: [q k v sums, fold, bias] -> CPU rope, cache, attention, pack -> [o, fold, `add` residual, `rms`] -> CPU pack -> [gate, up, folds, `swiglu`] -> CPU pack -> [down, fold, `add`, next `rms`] | Metal, Vulkan | the CPU's |
| `--gpu-head exact-msl`, `greedy-msl`, `f32` | our MSL (`u4xr`, `foldb`, ...) | Metal only | exact-msl, greedy-msl: the CPU's; f32: not |

`exact` now reads 8 bytes a logit (1.2 MB for the 151,936-row head) instead of 4 bytes for
each of 24 groups (14.6 MB): about 12 times less to read than `exact-msl`.

Each mode checks itself at load against the CPU (the head on a made-up input; the layers on
two tokens from a fresh cache, every bit of the hidden state) and stays on the CPU if
anything differs. A failed `run_all` during a step cuts the layers it already pushed back
(`cut_layer`) and the step runs on the CPU.

RMSNorm: our `rms` adds the squares in order, which is the decode op's mode 0, so nothing
needed the `x.dot(x)` order and the CPU path's bits and `tools/samebits.expect` are
unchanged. Decision for the thread owner: mode 1 (`x.dot(x)`, 16 lanes) is AIL's
recommended order and would be faster on both sides (the CPU's `dot` kernel; 16 GPU threads
instead of 1), at the price of new hashes once on every target.

## Why a whole token is not one `run_all`

Every product needs its inputs packed (`pack_planes`: the group's sum of `|x|`, a scale,
rounding to three base-256 digit planes in the `block_i8` layout; `pack_act8`: the group's
largest `|x|`, rounding to `i8`, the `Q_MID` correction). std.gpu has no kernel for it, and
Vulkan runs no kernel of ours, so the CPU packs between products: 4 waits a layer, 112 a
token, each reading back one vector (q k v 2,048 numbers, then 1,536, 8,960 and 1,536). With
a device packing op (request below) the rest is already there: `bench_dattn` runs RoPE, the
half cache and `attn` on the device and gets the CPU's bits, so a token would be every
layer's jobs in one `run_all`, reading back 8 bytes (argmax) or the logits.

`kernels` prints the floor of that: a token's products, folds, norms, SwiGLU and residuals
(no attention) in one `run_all` with nothing read back.

## Verdicts on lavapipe (real GPU-path runs; times meaningless)

See the lane report for the run log. All of these ran AIL's SPIR-V kernels on `llvmpipe
(LLVM 20.1.2, 256 bits) (Vulkan)`:

- `$AIL test src`: 35 tests pass; `dev_path_matches_cpu` opened the Vulkan device and
  compared the head's every logit (bits) and the greedy row against `matvec`, both
  activation modes.
- `./run.sh samebits`: every line same bits; the greedy line now runs on the GPU
  (`--gpu-head greedy on llvmpipe ... (Vulkan) (AIL's kernels)`), same tokens.
- `SAMEBITS_EXTRA="--gpu-head exact" ./run.sh samebits`: every line same bits, against
  `tools/samebits.expect` too.
- `--gpu-layers exact --gpu-head exact`, stepwise, 40 prompt ids and 8 generated, on the
  samebits model: logits and tokens equal to the CPU's for `--kv f64`, `--kv f16` and
  `--act 8`. The whole `SAMEBITS_EXTRA="--gpu-layers exact --gpu-head exact"` run is too slow on
  lavapipe (16 `run_all`s a token, and `run_all` there grows from 0.3 to 3-4 ms over a few
  hundred calls); run it on the Mac.
- `kernels MODEL 60` on the samebits model (20 tokens, positions 0 to 19, so past one
  16-position block), exact activations and `--act 8`: head exact same bits yes; greedy same
  largest logit and row yes; layer 0 same bits yes; a whole token's layers same bits yes;
  a whole token with RoPE, the half cache and `attn` on the device too same bits yes.
- The real 1.5B model, once: `"fn main" -n 3 --gpu-head greedy --gpu-layers exact` gave
  the CPU run's ids (`368 341 262`); the greedy head said it ran on the Vulkan device. The
  `--gpu-layers` line was cut off by the log filter, but the run took 24 minutes (load and
  the two check tokens 824 s, 118 s a generated token, against 0.8 s on the CPU), so the
  layers did run there, and they are only kept after the check tokens match bit for bit.
- The decode ops ran on lavapipe's native binary64, and once more with
  `AIL_LLM_SOFT_F64=1` (`Device.force_soft_f64()`: the SPIR-V software binary64 that a
  Vulkan device without `shaderFloat64` runs): `kernels MODEL 9`, exact activations, every
  line same bits yes (3 tokens). Metal's own MSL software binary64 is a different text. Unverified until the Mac run: Metal at all
  (`u4i8_pipeline_fast`, MSL decode ops), and every speed.

## On the Mac

From the repository root on the branch (`AIL` unset: `run.sh` builds the pinned AIL):

```sh
./run.sh build
./run.sh samebits                                                   # all same bits; the greedy line names the GPU (Metal)
SAMEBITS_EXTRA="--gpu-head exact" ./run.sh samebits
SAMEBITS_EXTRA="--gpu-layers exact --gpu-head exact" ./run.sh samebits
./build/ail-llm kernels MODEL_DIR                  # head, layer 0, whole token: total = GPU + read back + CPU, same bits
./build/ail-llm kernels MODEL_DIR --act 8
./build/ail-llm MODEL_DIR "Write hello world in AIL" -n 96 --chat                                   # the ids line to compare
./build/ail-llm MODEL_DIR "Write hello world in AIL" -n 96 --chat --gpu-head greedy
./build/ail-llm MODEL_DIR "Write hello world in AIL" -n 96 --chat --gpu-layers exact --gpu-head greedy
./build/ail-llm MODEL_DIR "Write hello world in AIL" -n 96 --chat --act 8 --gpu-layers exact --gpu-head greedy
```

Expected there: `--gpu-layers exact` slower than the CPU while read back and write cost
about 15 ns a byte (per token about 14,000 numbers back, 112 KB, about 1.7 ms, plus 112
waits and the soft-binary64 folds, which Metal needs because it has no `double`); the head's
`greedy` way is the one with a chance to beat the CPU (one integer read back). The
`kernels` lines say which; MoltenVK (`gpu.open_vulkan()`) is not wired in.

## Requests to AIL (std.gpu)

1. **Read and write a buffer at memory speed** (unchanged). `Buffer.take`/`put` push a byte
   at a time; wanted one `memcpy` into a `bytes` and `f64s_le` for `read_f64`, and the same
   for `write_f64`, `read_i32`, `write_i32`. Repro: `b := dev.buffer(8 * 65536)?`,
   `b.read_f64(65536)`: 39 ms on lavapipe's host memory (74 ns a byte), 15 ns a byte on the M2.
2. **Activation packing ops in `std.gpu.decode`**, with the CPU's bits: `ops.pack_planes(x,
   xt, sx, xs, n, group, lim)` (sum of `|x|` in order, `s = sa / lim` or 1.0, `(x * (1.0 / s)).round()`
   as the CPU rounds, three signed base-256 digit planes, even then odd inputs, in the
   `block_i8` layout of 3 tokens) and `ops.pack_act8(x, xt, sx, cx, n, group)` (largest
   `|x|`, `/ 127`, round, `cx = 7.5 * (sum - s * sum_i)`), plus the group sums `xs`. With
   them a whole decode token is one `run_all`. Reference: `planes_part` and `act8_part` in
   `src/llm/quant.ail`.
3. **A buffer at an offset in a `Job`** (`gpu.view(buf, off, len)`): stacked q/k/v and
   gate/up could share one sums and output buffer and one fold, and the KV caches of all
   layers one buffer.
4. **`run_all` on Vulkan grows**: a loop of one `ops.add` job a call went from 0.3 ms to 3-4
   ms over 200 calls on lavapipe. `vk_run` allocates its records with `vk_rec`
   (`mem.alloc`) and does not seem to free them. Repro: 600 times `dev.run_all([ops.add(a, b,
   c, 1024)])`, timing every 100th.
5. **`u4i8_pipeline_fast` on Vulkan** returns a `GpuError` (it compiles MSL); return the
   SPIR-V kernel there as `_1` and `_simd` do, so a program needs no `dev.vulkan()` branch.
6. **`Device.spirv_pipeline`**, named by the std.gpu.4 error on Vulkan, does not exist: either
   a public way to run a program's own SPIR-V or the message changed.
7. Still open: `gpu.open()` under `ail test` needs `@needs(fs)`.
