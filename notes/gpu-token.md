# A whole decode token on the GPU in AIL's f32 profile (`--gpu-token`)

Lane f32, 2026-11-30, AIL 4a94d01a8 (seed 2026.11.29h). Written in the Linux cloud box, which
has no Metal: the f32 kernels did not run on a GPU here. What was checked, and how, is below.
Code: [src/llm/gtok.ail](../src/llm/gtok.ail).

## What it is

`--gpu-token f32` (generation and `serve`) runs a whole decode token as one plan on the
device, AIL's std.gpu.21 (ADR 1369 of AIL): the CPU makes the embedding row and writes it as
`f32` with the position's cosines and sines; every layer, the final norm, the head and the
argmax run in one `run_all`; only the token (4 bytes, greedy decoding with no penalty) or
every logit (sampling, a repeat penalty, `--logits`) comes back. The keys and values live on
the device as halves (`TOK_CTX`, 4,096 positions). Only AIL's kernels run: `block_u4i8`
(std.gpu.9), `Ops32` (std.gpu.25) and `Kernels32` (std.gpu.20, std.gpu.21).

These are **not the exact path's numbers**. The profile is its order of operations (every
`+ - * /` and `sqrt` one `f32` operation, `exp32`, `dot32`, the other sums in order), and
each product's inputs are packed on the device:

| flag | form | dispatches a layer (and head) | activations |
|---|---|---|---|
| `--gpu-token f32` | `fused1` | 16 (+4) | one digit from -127 to 127 a number, by the group's largest magnitude (the `--act 8` kind of rounding) |
| `--gpu-token f32-fused` | `fused` | 16 (+4) | three base-256 digits, as the exact path's `pack_planes` |
| `--gpu-token f32-plain` | `plain` | 24 (+5) | three digits; the separate ops |

`f32` is `fused1` because it is the fastest in AIL's own measurements (M2, ADR 1369: 73.0 ms
at position 255 against 89.0 plain and 103.5 fused; the seed 29h notes say 48 to 57 ms). It
is also by far the least accurate (below). `plain` and `fused` give the same bits as each
other (the fused jobs are the separate ops' expressions). The fused kernels read
half-precision scales only (`fold_rows_f32` has no bfloat16 form). On a model with bfloat16
scales and biases the fused forms upload each one as the IEEE half of the same value, when
every scale and bias of every matrix the token uploads is exactly a half (bfloat16 has 7
mantissa bits, so only the exponent range can fail; zero, subnormals and infinities are
checked like the rest, NaN never converts). The values are the same, so the numbers are:
the CPU reference gives the same bits through the bfloat16 originals as through the halves,
and `plain` (on the original bfloat16 buffers, `sfmt` 1) still gives the bits of `fused` (on
the halves, `sfmt` 0). The load line then says "bfloat16 scales and biases converted to
halves exactly". If one value is not a half, the fused forms run as `plain` and the load line
gives that reason. The decision reads the dtype and the values only (`tok_halves`).

A prompt is fed one token a run through the same plan, without the head until the last
token: P new prompt tokens cost about P layer passes (no block prefill). The device cache
keeps the ids it holds, so a request that shares a prefix with them (a `serve` request, or
the output of the last one) feeds only the rest. Not used in this mode: drafts, memo files,
prefix files (`--load-cache`, `--save-cache`), and `serve`'s work ahead (`--ahead` is set to
0). A prompt plus output longer than the device cache runs on the CPU's exact path, with a
message; a device failure mid-generation feeds the ids so far to the CPU's exact path and
goes on there.

## The check at load, and the CPU reference

`tok32_cpu` is the profile written in AIL `f32` over the model's own weights, ported from
AIL's `tools/gpu/layer/layer.ail` (`tlayer_cpu`, `pack32p`, `matvec32`, `head_out32`):
`decode.exp32`, `decode.dot32`, the fold term `s * sx * float(v) + b * xs` added in group
order from 0.0, the packing rounded to nearest with halves away from zero, one digit in
`fused1`. At load the mode runs three made-up tokens (positions 0 to 2) on the device and on
the CPU reference: every layer's output, every logit and the argmax must be equal bit for
bit, or the mode is refused and decoding stays on the CPU's exact path with the reason.

`AIL_LLM_TOKEN_CPU=1` runs the CPU reference in the device's place (no device, no check;
about 0.6 s a token for the 1.5B model on one core). It exists to measure the profile's
numbers where there is no Metal; `tools/samebits.py` uses it then.

The plan is data (`TPlan`: buffers by number, dispatches by kernel name), so the plan that
runs on Metal can be written to a file in AIL's `layer.ail dump` format and replayed by AIL's
`tools/gpu/layer/replay.cpp`, which compiles the same kernels (`tools/gpu/msl/*.h`) as C++
with `-ffp-contract=off`: `./run.sh replay [MODEL_DIR]`, or `ail-llm kernels MODEL_DIR
--dump-plan DIR [--at N]`.

## What was verified here (no Metal)

On this box `gpu.open()` gives lavapipe (Vulkan). At this AIL the f32 profile has no SPIR-V:
`decode.open32` and `layer.open32` compile MSL with `Device.library`, and on Vulkan that
traps (`ffi.load.1`, it loads `libobjc`) instead of returning a `GpuError`. So the mode
checks `dev.vulkan()` first and says "Metal only at this AIL". The kernels therefore never ran
on a GPU here. What did run:

- **The plan, through AIL's kernels compiled as C++** (`replay.cpp`), against the AIL `f32`
  CPU reference, every layer's output, the logits and the token compared byte for byte:
  - the samebits model (4 layers, bfloat16 scales), token at position 17 (room for 58
    positions): `plain` on the bfloat16 buffers 101 dispatches, `fused` and `fused1` on the
    converted halves 68, 6 buffers each, 0 differ (AIL's `replay.cpp` as it is);
  - the same model with half-precision scales (`tools/f16_model.py`), `plain`, `fused`,
    `fused1`: 0 differ each (AIL's `replay.cpp` as it is);
  - the real 1.5B model (28 layers, 151,936-row head, half-precision scales), token at
    position 17 after 17 tokens of the CPU reference (room for 58 positions, so the cache
    strides are not the attended length): `plain` 677 dispatches, `fused` and
    `fused1` 452, 30 buffers each, 0 differ. For this one `replay.cpp`'s dispatch was changed
    in a scratch copy (a threadgroup's threads as user-level contexts switched at each barrier,
    in place of an OS thread a GPU thread; the kernels and the comparison as AIL's), since the
    original takes hours at that size. A byte flipped in an expected buffer is reported.
    No bfloat16 copy of it was replayed: 7,598,392 of its 48,236,544 half-precision scales
    and biases are not bfloat16 values, so a copy would be another model.
  - On the samebits model the expected buffers of `plain` (bfloat16 buffers) and `fused`
    (converted halves, and the half-precision copy) are the same bytes.
- `$AIL test src`: 52 tests pass. New: `tok_halves_are_exact` (the conversion table at zero,
  -0, one, infinity, NaN, the least subnormal and the range's ends; a made-up bfloat16 model
  gives the CPU reference's bits through the originals and the halves in every form, its fused
  plans take `sfmt` 0 and `plain` 1, and one scale out of range refuses the fused plan),
  `tok_halves_samebits_model` (the same on the samebits model, when it is built), `tok32_cpu_follows_the_exact_path` (the reference
  stays within 0.2% (three digits) and 5% (one digit) of the exact logits on a made-up model),
  `tok32_cut_matches_fresh`, `tok_plan_shape` (dispatch counts, kernel names, buffer
  numbers), `tok_device_matches_cpu` (every form against the reference where Metal opens; here
  it passes on the reason given).
- `./run.sh samebits`: every line same bits, against `tools/samebits.expect` too (the exact
  paths are untouched); its new f32 lines ran on the CPU reference. With the conversion its
  `f32` line is `fused1` itself (before, it fell back to `plain`): 0 of 80 greedy ids equal to
  the exact path's on that made-up model, whose logits are close together, against 80 of 80
  for `f32-plain` (reported, not required).
- `serve --gpu-token f32-plain` (CPU reference): four requests that share prefixes give the
  ids of fresh runs.

Not verified: the kernels on Metal, the upload, the load check on a real GPU, and every time.
The Mac run decides; the load check is strict.

## Quality against the exact path

The CPU reference's logits (the device's, once the check passes) against the exact path's
(`--kv f16`, the default), each fed the same prompt (`kernels MODEL --gpu-token ...`: a
58-token code prompt on the 1.5B model, 149 bytes on the samebits model):

| model | form | largest logit difference | of the largest logit | same top token |
|---|---|---|---|---|
| 1.5B | `fused1` (`f32`) | 3.597 | 0.26 | 54 of 58 (others at margins 0.07 to 0.52) |
| 1.5B | `fused`, `plain` | 0.0072 | 3.8e-4 | 58 of 58 |
| samebits | `fused1` (half-scale copy) | 0.556 | 0.15 | 131 of 149 |
| samebits | `plain` | 0.0015 | 4.0e-4 | 149 of 149 |

Greedy ids over a generation, `tools/samebits.py` (samebits model, 80 tokens, CPU reference):
`f32` (runs `plain` there) and `f32-plain` both 80 of 80 equal to the exact path's. On the
1.5B model (CPU reference, greedy): a 12-token code prompt and 48 tokens, both `f32` and
`f32-fused` equal to the exact ids; a 32-token chat prompt and 96 tokens, `f32-fused` all 96
equal, `f32` equal for 86, then one other token (95 of 96 positions equal). One digit an
activation is a coarse quantisation of every product's input; three digits are within float
rounding of the exact path. If the Mac's times make `fused` close to `fused1`, `f32` should
probably mean `fused`.

## On the Mac

From the repository root:

```sh
./run.sh kernels MODEL_DIR --gpu-token f32          # the load check, quality, ms a token at 64, 255, 1023
./run.sh kernels MODEL_DIR --gpu-token f32-fused
./run.sh kernels MODEL_DIR --gpu-token f32-plain
./run.sh MODEL_DIR "fn fib(n int) int" -n 96 --gpu-token f32-fused
./run.sh samebits                                   # the f32 lines should say "on the device"
./run.sh replay                                     # the plans through AIL's kernels as C++ (no GPU needed)
```

## Requests to AIL

1. **`decode.open32` and `layer.open32` trap on a Vulkan device.** std.gpu.25 says open32
   "Fails with `GpuError` where there is no Metal"; on Linux with a Vulkan device it traps in
   `std.gpu.compile_options()` (`ffi.load.1`: can't load `/usr/lib/libobjc.A.dylib`). Repro:
   `dev := gpu.open() else return` then `o := decode.open32(dev) else err` on lavapipe.
   Wanted: a `GpuError` that starts `std.gpu.4`, like `Device.pipeline` on Vulkan.
2. **The f32 profile on Vulkan**: SPIR-V for `Ops32`, `Kernels32` and the fused fold kernels,
   as std.gpu.22 has for the exact ops, so the whole token runs on Linux GPUs (and is checked
   on lavapipe in the cloud).
3. **A bfloat16 `fold_rows_f32`**: `Kernels32.fold_rows` reads half-precision scales only
   (`e32_scale(.., 0)`). ail-llm converts bfloat16 scales to halves at upload when every value
   is exactly a half; a model with one that is not (outside the half's range, below 2^-24 or
   above 65504) cannot take the fused forms. Wanted: an `sfmt` constant as `Ops32.fold` has.
4. **Reading back at memory speed** (asked before): `read_f32` of the 151,936 logits goes a
   byte at a time through a `List[u8]`; sampling reads them every token.
