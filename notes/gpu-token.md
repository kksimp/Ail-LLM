# A whole decode token, and prompt blocks, on the GPU in AIL's f32 profile (`--gpu-token`)

Lane f32b, 2026-11-30, AIL fcbfea2cc (seed 2026.11.30a); the first version (lane f32, AIL
4a94d01a8, seed 29h) is in the history of this file and in [RESEARCH.md](../docs/RESEARCH.md).
Written in the Linux cloud box, which has no Metal: no f32 kernel ran on a GPU here. What was
checked, and how, is below. Code: [src/llm/gtok.ail](../src/llm/gtok.ail).

## What it is

`--gpu-token f32` (generation and `serve`) runs a whole decode token as one plan on the
device, AIL's std.gpu.21 (ADR 1369 of AIL): the CPU makes the embedding row and writes it as
`f32` with the position's cosines and sines; every layer, the final norm, the head and the
argmax run in one `run_all`; only the token (4 bytes, greedy decoding with no penalty) or
every logit (sampling, a repeat penalty, `--logits`) comes back. The keys and values live on
the device as halves (`TOK_CTX`, 4,096 positions). A prompt goes in **blocks of tokens**
(`layer.Prefill32`, std.gpu.27 to std.gpu.36, ADR 1370): each block is one `run_all` of every
layer for all its tokens into the same device cache, with the head on the last token of the
last block. Only AIL's kernels run: `Ops32` (std.gpu.25), `Kernels32` (std.gpu.20, 21, with
`Kernels32.product`, std.gpu.37), `Prefill32` and `block_u4i8` (std.gpu.9).

These are **not the exact path's numbers**. The profile is its order of operations (every
`+ - * /` and `sqrt` one `f32` operation, `exp32`, `dot32`, the other sums in order), and
each product's inputs are packed on the device:

| flag | form | dispatches a layer (and head), before → after | activations |
|---|---|---|---|
| `--gpu-token f32` | `fused1` | 16 (+4) → **12 (+3)**: 452 → 339 a token | one digit from -127 to 127 a number, by the group's largest magnitude |
| `--gpu-token f32-fused` | `fused` | 16 (+4) → **12 (+3)**: 452 → 339 | three base-256 digits, as the exact path's `pack_planes` |
| `--gpu-token f32-plain` | `plain` | 24 (+5) → 24 (+5): 677 | three digits; the separate ops |
| a prompt block, any form | | 23 (+5): 649 a block of up to 128 tokens (one digit) or 64 (three) | the form's |

The 30a fused token is AIL's `layer.ail token` plan (ADR 1369, fifteenth and sixteenth runs on
an M2: one digit 24.3 ms at position 255 and 26.0 at 1023, three digits 43.9 and 46.0, against
48 to 57 ms at 29h): the RMSNorm and the packing in one job (`rms_pack`), each product and its
fold in one job with the residual added inside it (`Kernels32.product`, `has_res`), the q, k, v
bias, the rotation and the cache append in one (`rope_qkv`), the softmax's sum in the 16-lane
order (`attn_softmax16`), the value dots four outputs a thread (`attn_blocks`), the block sums
and the packing in one (`attn_sum_pack`), SwiGLU and the packing in one (`swiglu_pack`). The
product's layout is AIL's measured per-shape default (`prod_layout`, ported from `layer.ail`'s
`fproduct`, since std has no function for it): 4 threads a row and 8 rows a threadgroup for a
row of up to 32 groups, 16 threads and 2 rows for a longer one, the rows cut so that a
threadgroup holds at most 512 terms, rounds of 16 groups past 512 groups; the kernel compiled
with the smallest threadgroup memory that holds them (`layer.product_slot`). The fused forms
take two sums in the 16-lane order of `dot32`: the RMSNorm's sum of squares (mode 1) and the
softmax's sum. The one-digit product's term is mode 1 of the fold, `s * (sx * v + 0) + b * xs`
(std.gpu.37, ADR 1396).

`plain` is kept: it is the form for a model whose bfloat16 scales are not all exactly halves
(`Kernels32.product` reads halves, below), and the form whose prompt blocks and decode tokens
have the same numbers. It now takes `attn_blocks` (four outputs a thread, the same bits) where
the head size is a multiple of 4. Its numbers are those of 29h.

`f32` stays `fused1`. On the 1.5B model its quality is much better than at 29h (below), and on
the M2 it is about 1.8 times faster than three digits in AIL's numbers.

**bfloat16 scales.** `Kernels32.product` reads half-precision scales (`std.gpu.layer` passes
`sfmt` 0). On a model with bfloat16 scales and biases the fused forms upload each one as the
IEEE half of the same value, when every scale and bias of every matrix the token uploads is
exactly a half (`tok_halves`; NaN never converts); otherwise they run as `plain` and the load
line says why. The prompt blocks read the same buffers (their fold takes `sfmt` 0 on halves and
1 on the plain form's bfloat16 originals).

## Prompt blocks, and their numbers against decode tokens

A prompt of P new tokens is cut into blocks (`pf_take`): the largest power of two up to the
plan's block and the tokens left, halved while the block's attention scratch would pass 64 MiB.
The plan's block is 128 tokens, halved while the integer sums of its largest product (gate and
up, `planes * rows * groups` a token) would pass 384 MiB: 128 for one digit, 64 for three on
the 1.5B model. Powers of two keep the lanes of `block_u4i8` to a few values, so its fast
pipelines (compiled when first used, by lanes and rows) stay few.

**Bits.** AIL's std.gpu.27 says token `t` of a block gets in every op exactly the bits the
one-token f32 op gives at position `pos0 + t`, and std.gpu.34 that the block's softmax is that
of `Ops32.attn_fast`: its sum in order. So, precisely:

- a token's numbers do not depend on the block it is in, or on the block size: a prompt fed in
  blocks of any sizes gives the same bits;
- in the **plain** form a prompt block **is bit-equal to feeding the same tokens one at a time
  through the decode plan** (every sum in order in both);
- in the **fused forms it is not**: the decode token sums the softmax in the 16-lane order
  (`attn_softmax16`, std.gpu.21), and `Prefill32` has no such softmax. The block takes the
  RMSNorm in the fused forms' mode 1 (`Prefill32.rms` has the mode) and the one-digit fold in
  mode 1 (`fold_tok_f32`), so a prompt token in a block has exactly the numbers of a fused
  decode token whose softmax sums in order, and differs from it by the order of that one sum.

The CPU reference therefore has a prompt profile (`tok32_cpu(.., prompt)`, `tv_sm`) and the
checks are against **the CPU twin of the block form**: prompt tokens with the in-order softmax,
decode tokens with the 16-lane one, each with the same RMSNorm mode and fold. Changing either
side's softmax order, RMSNorm mode or one-digit fold mode makes the replay differ (below).

**Reuse.** The device cache keeps the ids it holds and how many of the first a prompt block
wrote. A request that shares a prefix with them feeds only the rest; in the fused forms only
positions a prompt block wrote are reused, so the positions a decode token wrote (the output of
the last request) are fed again as prompt. Every request then gets the bits of a fresh run
(`tok_feed_reuse_matches_fresh`; without the limit it fails). The plain form reuses every
position. Not used in this mode: drafts, memo files, prefix files (`--load-cache`,
`--save-cache`), and `serve`'s work ahead (`--ahead` is set to 0). A prompt plus output longer
than the device cache runs on the CPU's exact path, with a message; a device failure
mid-generation feeds the ids so far to the CPU's exact path and goes on there.

## The check at load, and the CPU reference

`tok32_cpu` is the profile written in AIL `f32` over the model's own weights, ported from
AIL's `tools/gpu/layer/layer.ail` (`tlayer_cpu`, `pack32p`, `matvec32m`, `rms32m`,
`head_out32`). At load the mode runs `CHECK_RUNS` on the device and on the CPU reference from
an empty cache: a block of two prompt tokens (positions 0 and 1), a decode token reading it,
a block of two after it (a cache written by both), a decode token. Every layer's output (every
token of a block), every logit and the argmax must be equal bit for bit, or the mode is refused
and decoding stays on the CPU's exact path with the reason.

`AIL_LLM_TOKEN_CPU=1` runs the CPU reference in the device's place (no device, no check), prompt
tokens with the prompt profile. It exists to measure the profile's numbers where there is no
Metal; `tools/samebits.py` uses it then, and prints a hash of the f32 ids that a Mac's device
run must match.

The plans are data (`TPlan`: buffers by number, dispatches by kernel name), so the plans that
run on Metal can be written to files in AIL's `layer.ail dump` format and replayed by AIL's
`tools/gpu/layer/replay.cpp`, which compiles the same kernels (`tools/gpu/msl/*.h`) as C++ with
`-ffp-contract=off` (the fused product is written out there, so its layout is not exercised):
`./run.sh replay [MODEL_DIR]`, or `ail-llm kernels MODEL_DIR --dump-plan DIR [--at N]`, which
writes a decode token at position N (`token-FORM.plan`) and a prompt block of 7 tokens at
positions N to N + 6 (`prefill-FORM.plan`) for each form.

## What was verified here (no Metal)

`gpu.open()` gives lavapipe (Vulkan). At 30a the f32 profile and the prefill kernels still have
no SPIR-V: `decode.open32` and `layer.open_prefill` trap on Vulkan (`ffi.load.1` in
`std.gpu.compile_options`, it loads `libobjc`) instead of returning a `GpuError`. The mode
checks `dev.vulkan()` first and says "Metal only at this AIL". So no f32 kernel ran on a GPU.
What did run:

- **Every plan through AIL's kernels compiled as C++**, against the AIL `f32` CPU reference,
  every layer's output (every token of a block), the logits and the token byte for byte:
  - the samebits model (4 layers, bfloat16 scales) and its half-scale copy
    (`tools/f16_model.py`), `./run.sh replay` with AIL's `replay.cpp` as it is: decode token at
    position 17 (`plain` 101 dispatches, `fused` and `fused1` 51) and a block of 7 tokens at
    positions 17 to 23 (97 dispatches), all three forms: 12 plans, 0 differ;
  - the real 1.5B model (28 layers, 151,936-row head, half-precision scales): the six plans,
    decode token at position 17 (`plain` 677 dispatches, `fused` and `fused1` 339) and a block
    of 7 tokens at 17 to 23 (649), 30 buffers each: 0 differ. For this one `replay.cpp`'s
    dispatch was changed in a scratch copy (a threadgroup's threads as user-level contexts
    switched at each barrier; the kernels and the comparison as AIL's): 4 to 48 s a plan.
  - Negative controls on the samebits plans, each caught: the prompt tokens' softmax in the
    16-lane order (both fused prompt plans differ), the decode token's in order (both fused
    token plans), the one-digit term as mode 0 (both one-digit plans), the CPU's RMSNorm in mode
    0 against the plan's 1 (all four fused plans; on the real model too, by accident: a stale
    binary of that control gave 29 or 30 differing buffers in every fused plan, plain 0).
- `$AIL test src`: 56 tests pass. New or changed: `tok_plan_shape` (12 and 3, 24 and 5, a block
  23 and 5; kernel names; buffer numbers), `tok_product_layout`, `tok_prompt_blocks` (powers of
  two, scratch within the plan's, the 1.5B model's 128 and 64), `tok_plain_prompt_is_decode`,
  `tok_feed_reuse_matches_fresh`, `tok_device_matches_cpu` (on Metal also a prompt of 11 tokens
  in blocks; here it passes on the reason given).
- `./run.sh samebits`: every line same bits, against `tools/samebits.expect` too (the exact
  paths are untouched); its f32 lines ran on the CPU reference: `f32` 0 of 80 greedy ids equal
  to the exact path's on that made-up model, `f32-fused` and `f32-plain` 80 of 80 (reported,
  not required).
- On the 1.5B model with the CPU reference, `fn fib(n int) int` and 48 tokens: `f32` and
  `f32-fused` both 48 of 48 ids equal to the exact path's.

Not verified: the kernels on Metal, the upload, the load check on a real GPU, the product's
thread layouts (replay writes the product out), the lazily compiled `block_u4i8` pipelines, and
every time. The Mac run decides; the load check is strict.

## Quality against the exact path

The CPU reference's logits (the device's, once the check passes) against the exact path's
(`--kv f16`, the default), each fed the same 58-token code prompt on the 1.5B model
(`kernels MODEL --gpu-token ...`): one decode token a position, then the prompt in blocks (the
last token's logits).

| form | largest logit difference, decode tokens | of the largest logit | same top token | prompt blocks, last token |
|---|---|---|---|---|
| `fused1` (`f32`) | 2.337 (29h: 3.597) | 0.17 (29h: 0.26) | 57 of 58 (29h: 54); the other at a margin of 0.072 | 0.821, same top token |
| `fused` | 0.00545 (29h: 0.0072) | 2.9e-4 | 58 of 58 | 0.00243, same top token |
| `plain` | 0.00721 (as 29h) | 3.8e-4 | 58 of 58 | 0.00273, same top token |

The one-digit form's numbers changed with the 30a profile (the RMSNorm's and softmax's sums in
the 16-lane order, the one-digit term `s * (sx * v + 0)`) and are closer to the exact path's on
this prompt; which change did it was not measured.

## On the Mac

From the repository root:

```sh
./run.sh kernels MODEL_DIR --gpu-token f32          # load check, quality, ms a token at 64/255/1023, prompts of 16/64/128 tokens
./run.sh kernels MODEL_DIR --gpu-token f32-fused
./run.sh kernels MODEL_DIR --gpu-token f32-plain
./run.sh MODEL_DIR "fn fib(n int) int" -n 96 --gpu-token f32
./run.sh samebits                                   # the f32 lines should say "on the device", with the ids hashes of a CPU-reference run
./run.sh replay                                     # the plans through AIL's kernels as C++ (no GPU needed)
```

## Requests to AIL

1. **`decode.open32`, `layer.open32` and `layer.open_prefill` trap on a Vulkan device** (still
   at fcbfea2cc). std.gpu.25 says open32 "Fails with `GpuError` where there is no Metal"; on
   Linux with a Vulkan device it traps in `std.gpu.compile_options()` (`ffi.load.1`: can't load
   `/usr/lib/libobjc.A.dylib`). Repro: `dev := gpu.open() else return` then
   `pf := layer.open_prefill(dev) else err` on lavapipe. Wanted: a `GpuError` that starts
   `std.gpu.4`, like `Device.pipeline` on Vulkan.
2. **The f32 profile on Vulkan**: SPIR-V for `Ops32`, `Kernels32` (with `product`) and
   `Prefill32`, so the whole token and the prompt blocks run on Linux GPUs (and are checked on
   lavapipe in the cloud).
3. **An `sfmt` for `Kernels32.product`**: the kernel reads one (constant 9, `e32_scale(.., sfmt)`)
   but `std.gpu.layer` passes 0, so a model with bfloat16 scales that are not all halves cannot
   take the fused forms. Wanted: `sfmt` as `quant.fused_u4i8_job` takes it.
4. **A token-batched softmax with its sum in the 16-lane order** (`Prefill32.attn` with the
   `attn_softmax16` order): then a prompt block equals the fused decode token bit for bit, and
   a fused cache could reuse the positions decode tokens wrote.
5. **`layer.ail`'s prefill check for one digit fails at fcbfea2cc**: `tools/gpu/layer/run.sh`
   (the replay) reports `prefill7.plan` to `prefill13.plan` "3 differ". `fold_tok_f32` takes the
   one-digit term as mode 1 (ADR 1396), but `make_prefill` calls `tlayer_cpu(.., tc.planes, 0)`,
   whose `rm` 0 is also the fold mode of `matvec32m` (mode 0). Repro: `c++ -O1 -std=c++17
   -pthread -ffp-contract=off -o /tmp/replay tools/gpu/layer/replay.cpp && ./ail run
   tools/gpu/layer/layer.ail dump /tmp/plans && /tmp/replay /tmp/plans/prefill*.plan`. ail-llm's
   own reference takes mode 1 for one digit everywhere and replays with 0 differences.
6. **The per-shape product layout as a std function** (e.g. `layer.product_layout(groups)`):
   the measured default (4 x 8, 16 x 2, at most 512 terms) lives in `layer.ail`'s `fproduct`, so
   ail-llm ports it.
7. **Reading back at memory speed** (asked before): `read_f32` of the 151,936 logits goes a
   byte at a time through a `List[u8]`; sampling reads them every token.
