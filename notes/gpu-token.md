# A whole decode token, and prompt blocks, on the GPU in AIL's f32 profile (`--gpu-token`)

Lane gtree, 2026-12-01, AIL 33eb3bfa7 (the profile's sums as trees, ADR 1417 and 1419 of AIL);
before it lane f32b, 2026-11-30, AIL fcbfea2cc (seed 2026.11.30a), and the first version (lane
f32, AIL 4a94d01a8, seed 29h), in the history of this file and in
[RESEARCH.md](../docs/RESEARCH.md).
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
`+ - * /` and `sqrt` one `f32` operation, `exp32`, `dot32`, the sums of a row's group terms, of
an RMSNorm's squares in mode 1 and of a head's softmax weights as trees, std.gpu.42 and 43, the
other sums in order), and each product's inputs are packed on the device:

| flag | form | dispatches a layer (and head), before → after | activations |
|---|---|---|---|
| `--gpu-token f32` | `fused1` | 16 (+4) → **12 (+3)**: 452 → 339 a token | one digit from -127 to 127 a number, by the group's largest magnitude |
| `--gpu-token f32-fused` | `fused` | 16 (+4) → **12 (+3)**: 452 → 339 | three base-256 digits, as the exact path's `pack_planes` |
| `--gpu-token f32-plain` | `plain` | 24 (+5) → 24 (+5): 677 | three digits; the separate ops |
| a prompt block, any form | | 23 (+5): 649 a block of up to 128 tokens (one digit) or 64 (three) | the form's |

The tree profile (AIL 33eb3bfa7) changed no plan: the counts above are the same, and std.gpu
at that commit adds no kernel or plan form (only the kernels' bodies changed; `decode.tree32` is
new on the CPU side).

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
take the RMSNorm's sum of squares as a tree (mode 1); the plain form in order (mode 0). Every
form's softmax sums the weights as a tree (`attn_softmax16_f32` and `attn_softmax_f32` are now
the same bits). The one-digit product's term is mode 1 of the fold, `s * (sx * v + 0) + b * xs`
(std.gpu.37, ADR 1396).

`plain` is kept: it is the form for a model whose bfloat16 scales are not all exactly halves
(`Kernels32.product` reads halves, below). It takes `attn_blocks` (four outputs a thread, the same bits) where
the head size is a multiple of 4.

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
one-token f32 op gives at position `pos0 + t`. At 30a the fused decode token summed the softmax
in the 16-lane order and `Prefill32` in order, so the fused forms' prompt tokens were not their
decode tokens. With the trees (std.gpu.43) every softmax kernel, `attn_softmax_f32`,
`attn_softmax16_f32` and the block's `attn_softmax_tok_f32`, sums as the same tree, so now:

- a token's numbers do not depend on the block it is in, or on the block size: a prompt fed in
  blocks of any sizes gives the same bits;
- in **every form a prompt block is bit-equal to feeding the same tokens one at a time through
  the decode plan**: the block takes the form's RMSNorm mode (`Prefill32.rms` has it) and the
  one-digit fold in mode 1 (`fold_tok_f32`), as the decode token does.

The CPU reference (`tok32_cpu`) therefore has one profile a form, with no prompt variant: both
the decode plan and the block plan are checked against it, which is what shows the equality.
Changing the RMSNorm mode or the one-digit fold mode of either side makes the replay differ.

**Reuse.** The device cache keeps the ids it holds. A request that shares a prefix with them
feeds only the rest, in every form reusing every position, the ones decode tokens wrote (the
output of the last request) too: since prompt and decode numbers are the same, every request
gets the bits of a fresh run (`tok_feed_reuse_matches_fresh`). At 30a the fused forms reused
only the positions a prompt block wrote and fed the last output again. Not used in this mode: drafts, memo files, prefix files (`--load-cache`,
`--save-cache`), and `serve`'s work ahead (`--ahead` is set to 0). A prompt plus output longer
than the device cache (4096 positions, or `--gpu-ctx N`) runs on the CPU's exact path, with a message; a device failure
mid-generation feeds the ids so far to the CPU's exact path and goes on there.

## The check at load, and the CPU reference

`tok32_cpu` is the profile written in AIL `f32` over the model's own weights, ported from
AIL's `tools/gpu/layer/layer.ail` (`tlayer_cpu`, `pack32p`, `matvec32m`, `rms32m`,
`head_out32`). Its products are AIL's native `rows_u4i8_f32` (`_bf16` for bfloat16 scales,
type.bytes.50: the integer sums, `fold32_term` and the tree), plus the bias; `rows32_ail` is
the same written out in AIL and `tok_rows32_native_is_ail` holds the two equal. The RMSNorm's
mode 1 and the softmax's sum are `decode.tree32`'s tree (`tree32_in`, in place, is held equal to
it by `tok_tree_is_decode_tree32`). At load the mode runs `CHECK_RUNS` on the device and on the CPU reference from
an empty cache: a block of two prompt tokens (positions 0 and 1), a decode token reading it,
a block of two after it (a cache written by both), a decode token. Every layer's output (every
token of a block), every logit and the argmax must be equal bit for bit, or the mode is refused
and decoding stays on the CPU's exact path with the reason.

`AIL_LLM_TOKEN_CPU=1` runs the CPU reference in the device's place (no device, no check). It exists to measure the profile's numbers where there is no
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

At AIL 33eb3bfa7 (lane gtree). `gpu.open()` gives lavapipe (Vulkan); the f32 and prefill kernels
have no SPIR-V and `decode.open32` and `layer.open_prefill` still trap there (`std/gpu/gpu.ail`
did not change since fcbfea2cc), so the mode checks `dev.vulkan()` first and says "Metal only
at this AIL". No f32 kernel ran on a GPU. What did run:

- **Before the port**, `./run.sh replay` with the 33eb3bfa7 `replay.cpp`: all 12 plans of the
  samebits model and its half-scale copy differ from the 30a twin (5 of 6 buffers each), as on
  the M2 ("layer 0's output of the prompt block at positions 0 to 1 differs").
- **After**: every plan through AIL's kernels as C++ against the twin, every layer's output (every
  token of a block), the logits and the token, byte for byte:
  - the samebits model (4 layers, bfloat16 scales) and its half-scale copy, `./run.sh replay`
    with AIL's `replay.cpp` as it is: decode token at position 17 (`plain` 101 dispatches,
    `fused` and `fused1` 51) and a block of 7 tokens at 17 to 23 (97), three forms: 12 plans, 0
    differ, before and after the twin's products moved to `rows_u4i8_f32`;
  - the real 1.5B model (28 layers, 151,936-row head, half-precision scales): the six plans
    (`plain` 677, `fused` and `fused1` 339, blocks 649 dispatches; 30 buffers each): 0 differ,
    with the twin's products in AIL and again on `rows_u4i8_f32`. For this one `replay.cpp`'s
    dispatch was changed in a scratch copy (a threadgroup's threads as user-level contexts
    switched at each barrier; the kernels and the comparison as AIL's at 33eb3bfa7): 3.3 minutes
    for the six plans. It gives the stock replay's results on the samebits plans.
  - One digit's prompt block is equal too: ail-llm's twin folds it in mode 1 as `fold_tok_f32`
    does (AIL's own `layer.ail` reference uses mode 0 there and still differs, request 5).
- `$AIL test src`: 71 tests pass. New: `tok_tree_is_decode_tree32`, `tok_rows32_native_is_ail`;
  `tok_feed_reuse_matches_fresh` now reuses every position in every form.
- `./run.sh samebits`: every line same bits, against `tools/samebits.expect` too (the exact,
  f16 and act8 hashes unchanged); its f32 lines on the CPU reference: `f32` 0 of 80 greedy ids
  equal to the exact path's on that made-up model (ids `2cb8386edb68b082`), `f32-fused` and
  `f32-plain` 80 of 80 (ids `c88be6f2e7960e99`); reported, not required. A Mac's device run
  should print the same ids hashes.

Not verified: the kernels on Metal, the upload, the load check on a real GPU, the product's
thread layouts and its threadgroup tree (replay writes the product out with `E32Acc`), the
lazily compiled `block_u4i8` pipelines, and every time. The Mac run decides; the load check is
strict.

## Quality against the exact path

The CPU reference's logits (the device's, once the check passes) against the exact path's
(`--kv f16`, the default), each fed the same 58-token code prompt on the 1.5B model
(`kernels MODEL --gpu-token ...`): one decode token a position, then the prompt in blocks (the
last token's logits).

| form | largest logit difference, decode tokens | of the largest logit | same top token | prompt blocks, last token |
|---|---|---|---|---|
| `fused1` (`f32`) and `std1`, with the correction (lane gstd) | 1.038 | 7.5e-2 | 57 of 58; the other at a margin of 0.072 | 0.479, same top token |
| `fused1` (`f32`) before the correction | 2.589 (30a: 2.337, 29h: 3.597) | 0.19 (30a: 0.17) | 56 of 58 (30a: 57); the others at margins of 0.263 and 0.072 | 0.759, same top token |
| `fused` | 0.00575 (30a: 0.00545) | 3.0e-4 | 58 of 58 | 0.00181, same top token |
| `plain` | 0.00622 (30a: 0.00721) | 3.3e-4 | 58 of 58 | 0.00202, same top token |

Measured on the CPU reference (`AIL_LLM_TOKEN_CPU=1`) at 33eb3bfa7; the 30a column is lane
f32b's. The trees move the numbers a little either way. The one-digit form's numbers changed with the 30a profile (the RMSNorm's and softmax's sums in
the 16-lane order, the one-digit term `s * (sx * v + 0)`) and are closer to the exact path's on
this prompt; which change did it was not measured.

## `--gpu-token std` and `std1`: AIL's `std.gpu.token` (lane gstd)

Lane gstd, 2026-12-01, written against AIL pull request 1986 at 6265e2bb0; the module is on AIL
main since 61d60d92a, which `.ail-version` names. On the M2 (Metal) both forms give the CPU twin's
logits bit for bit: a token is 57.6 ms with three digits and 38.8 ms with one (17.4 and 25.8 tok/s),
the speed of the `f32-fused` and `f32` forms (58.4 and 38.7 ms); prompts go a step a token (17 and
26 tok/s against 37 and 82 for the blocks). Code:
[src/llm/gstd.ail](../src/llm/gstd.ail).

**What the forms are.** `std` and `std1` run a decode token through AIL's own decoder,
`std.gpu.token` (std.gpu.45 to std.gpu.49, ADR 1438 of AIL), not through this file's plan.
`std` packs each product's inputs to three digits, `std1` to one digit with the rounding
correction of std.gpu.44. ail-llm opens a `token.Decoder` from the loaded 4-bit MLX model:
`TokenCfg` from the model's config (`sfmt` 1 for bfloat16 scales, 0 for halves; `mid` 7.5; the
vocabulary is the head's rows; 4,096 positions), each matrix a `QPart` sliced from the weights
file as the file holds it (q, k and v stacked with their biases; gate and up stacked; o; down;
the head, which is the embedding when the model ties them), the norms by `upload_f32`. For each
token the CPU makes the embedding row (as `--gpu-token f32` does) and calls `step`: one command
buffer, four bytes back; `read_logits` only when sampling, a penalty or `--logits` needs them.
The module has no prefill pass, so a prompt is one `step` a token (each runs the head too). A
request that shares a prefix with what the device cache holds steps on from the first new
position: `step` writes the cache at `pos` and attends to positions 0 to `pos` (read in
std/gpu/token.ail: `rope_qkv` writes `pos`, the attention takes `n = pos + 1`; std.gpu.46 only
says positions are fed in order). A position past the cache, a `GpuError`, or a model the
module cannot take falls back to the CPU's exact path with a message, as the other forms do.
The module traps on a bad shape or position (`assert`), so ail-llm checks first (`std_fits`:
the fused forms' limits and at most 512 groups a row, std.gpu.47).

**The numbers.** std.gpu.49 gives the fused form of the f32 profile: RMSNorm in mode 1, the
weights of the attention by `attn_softmax16`, the device trees, and with one digit the
correction. That is ail-llm's CPU reference for `f32-fused` and `f32` (`tok32_cpu`), once the
reference has the correction (below). Read job by job, `Decoder.jobs` is this file's fused plan:
12 jobs a layer and 3 for the head, the same kernels, constants and product layouts; it reads
the scales in the file's format (`sfmt`), where this file's fused forms upload bfloat16 scales
as halves. So the twin can and does compare bit for bit, with no exception by design.

**The one-digit correction (AIL a500b1b3f and dff2e1da0, std.gpu.44, ADR 1427).** It changed
the kernels' arguments: `rms_pack_f32`, `swiglu_pack_f32` and `attn_sum_pack_f32` take a `cx`
buffer after `xs` and the middle weight's bits last; `pack_tok_f32` a `cx` after `xs` and `mid`
last; `fold_tok_f32` a `cx` after `xs` and `mid` last. This file's plans name kernels by their
positions, so at any AIL past those commits the old plans bound the wrong buffers. The plans now
pass them, and the CPU reference adds the correction to every one-digit product (`pack32`'s
`cx`, `mid * (xs - sx * float(d))`, each one `f32` operation), so `f32` (`fused1`) now has
the corrected numbers too, equal to `std1`'s. Its earlier numbers (`cx` 0) are gone with the
kernels that gave them.

**The load check.** On open, ids 1 to 6 are stepped from position 0 through the decoder and
through the CPU reference in the decoder's form: at every position the logits must be equal bit
for bit and the token the decoder chose must be the reference's argmax, else the form is refused
with the position and the largest logit difference. The decoder gives no layer's output, so
unlike this file's check (every layer) only the logits and the token are compared; the load line
says so. `AIL_LLM_TOKEN_CPU=1` puts the CPU reference behind the same calls in the decoder's
place (embedding, one step a token, the cache cut back to a reused prefix, the four-byte greedy
token as a list with one finite logit), which is how the cloud exercises the generation path.

**What was verified here (no Metal).** At 6265e2bb0 with `AIL=` that AIL:

- `ail check src/main.ail`, the build, and `$AIL test src`: 78 tests pass, 7 of them new:
  `std_cfg_follows_the_model`, `std_parts_are_the_matrices` (the parts' lengths, and the rows of
  each stack read back as the rows of the matrices it joins, both scale formats),
  `std_embed_is_the_twins`, `std_rope_tables_are_the_twins` (the module's `rope_tables` written
  out, since it is private, against the reference's tables), `std_fits_rows`,
  `std_feed_reuse_matches_fresh` (both forms through the twin standing in: greedy is the argmax
  of the read-back logits, a request extending an earlier one and its output reuses every
  position with the bits of a fresh run, the bits equal `f32-fused`'s and `f32`'s, a position past
  the cache fails), `std_device_matches_cpu` (on lavapipe: "Vulkan device", as expected).
  `tok_rows32_native_is_ail` now holds AIL's native `rows_u4i8_f32` with a real `cx` equal to
  the written-out fold.
- `./run.sh replay` with the PR's `replay.cpp`: 16 plans, 0 differ, every layer's output, the
  logits and the token: the six forms' plans as before (with the new arguments) and, new, the
  `std` and `std1` decode tokens (`token-std.plan`, `token-std1.plan`: this file's fused plan in
  std.gpu.token's configuration, bfloat16 scales read with `sfmt` 1), on the samebits model and
  its half-scale copy. That is the kernels std.gpu.token runs, compiled as C++, against the twin
  the load check uses; it is not the module's own job list, which only a device can build.
- `./run.sh samebits`: every line same bits, and against `tools/samebits.expect`. Its token lines
  on the CPU reference: `std` 80 of 80 ids equal to the exact path's (ids `c88be6f2e7960e99`,
  as `f32-fused`), `std1` 0 of 80 (ids `58802b07216f5291`, as `f32` now; `f32` was
  `2cb8386edb68b082` before the correction).

- Quality on the real 1.5B model, CPU reference (`AIL_LLM_TOKEN_CPU=1 ail-llm kernels MODEL
  --gpu-token std1`, the 58-token prompt of the table below): with the correction one digit's
  largest logit difference from the exact path is 1.038 (7.5e-2 of the largest |logit|; 2.589
  and 0.19 without it), the same top token at 57 of 58 positions (the other at a margin of
  0.072), and 0.479 for the prompt's last token, same top token. `std` is `f32-fused`'s numbers.
- `tools/check.sh` on the 1.5B model: all match (the exact path is unchanged).

Not verified: anything on Metal (the module's upload, `open_decoder`, a `step`, the load check
on a device, the product's thread layouts), and every time.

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

The std forms need an AIL with std.gpu.token (pull request 1986) as `AIL=`, and so do the
others on this branch (the plans take the correction's arguments):

```sh
AIL=PATH/TO/ail ./run.sh samebits                   # std and std1 lines "on the device", ids hashes as above
AIL=PATH/TO/ail ./run.sh kernels MODEL_DIR --gpu-token std    # load check, quality, ms a token at 64/255/1023, prompts one step a token
AIL=PATH/TO/ail ./run.sh kernels MODEL_DIR --gpu-token std1
AIL=PATH/TO/ail ./run.sh kernels MODEL_DIR --gpu-token f32-fused
AIL=PATH/TO/ail ./run.sh kernels MODEL_DIR --gpu-token f32
AIL=PATH/TO/ail ./run.sh MODEL_DIR "fn fib(n int) int" -n 96 --gpu-token std1
```

## Requests to AIL

1. **`decode.open32`, `layer.open32` and `layer.open_prefill` trap on a Vulkan device** (still
   at 33eb3bfa7). std.gpu.25 says open32 "Fails with `GpuError` where there is no Metal"; on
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
4. ~~A token-batched softmax with its sum in the 16-lane order~~: done another way at 33eb3bfa7
   (every softmax sums as the tree, std.gpu.43), and ail-llm now reuses every cached position.
5. **`layer.ail`'s prefill check for one digit fails at fcbfea2cc and still at 33eb3bfa7** (ADR 1419:
   "filed apart"): `tools/gpu/layer/run.sh`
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
8. **A faster `replay.cpp` dispatch**: it runs a GPU thread as an OS thread and waits at each
   barrier, so a 1.5B model's plan takes hours. A scratch copy with a threadgroup's threads as
   user-level contexts (`ucontext`, switched at each barrier; groups in turn, as now) replays the
   six 1.5B plans in about 3.5 minutes with the same results on the samebits plans. Wanted in
   AIL's `tools/gpu/layer/replay.cpp`, so `./run.sh replay MODEL_DIR` is practical.
9. **The fused one-dispatch product with the packing done by the producer** (ADR 1417's next
   step) as a `Kernels32` job: the only change in sight that takes the token below 12 dispatches
   a layer (the packing jobs `rms_pack`, `attn_sum_pack` and `swiglu_pack` would feed the
   product without a separate read of the activations).
10. **A step without the head** (`Decoder.feed(x, pos)`): every prompt token now runs the final
    norm, the head (the largest product, 151,936 rows on the 1.5B model) and the argmax for
    nothing.
11. **A prefill pass in std.gpu.token** over the decoder's caches (`Prefill32` blocks, as this
    file's plan does), so a prompt is not one command buffer a token.
12. **State in the spec that `step` may go back**: a `step` at a position below the last one
    writes the caches there and attends to positions 0 to `pos` only. ail-llm relies on it to
    reuse a common prefix (std.gpu.46 says only that positions are fed in order from 0).
13. **Errors instead of traps** for what a program can get wrong at run time: `step` past
    `maxn` or with a wrong input length, `open_decoder` on a shape it does not take, a row of
    more than 512 groups in `product` (the head of a wide model). Or a public
    `token.fits(cfg) str` so a program does not copy the rules.
14. **A layer's output for checking** (e.g. `Decoder.read_hidden(layer)` after a `step` in a
    debug mode), so a load check can say which layer differs, as this file's check does.
15. **Rotation tables from the caller** (or `rope_tables` public, or inverse frequencies in
    `TokenCfg`): `step` computes `1 / theta^(2 i / hd)` itself, so a model with scaled RoPE
    cannot use the module, and a reference has to copy the private formula.
16. **Upload from ranges of one `bytes`**: `upload_qmat` joins the parts with `concat` in AIL,
    so the head (116 MB on the 1.5B model) and every matrix is copied twice before the device
    copy. A part that is an offset and a length into the weights file would copy once.
17. **The jobs of a position built once**: `step` rebuilds the list of every job (339 on the
    1.5B model) each token; only `pos` and `n` change. To be measured on the Mac (the `step`
    time against the GPU time of this file's plan).
18. **An ABI guard for hand-built jobs**: the correction added buffers in the middle of the
    packing kernels' arguments and this file's plans (kernels by name, buffers and constants by
    position) kept compiling and would have bound the wrong buffers on Metal; only the replay
    showed it. A version number of the f32 profile's kernel arguments, checked by
    `Device.run_all` or exposed for a program to compare, would make that fail loudly.
