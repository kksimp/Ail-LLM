# Past llama.cpp on the 8 GB M2: budget, floors, ranked ideas (2026-11-30)

> **History.** This is a working document of November 2026, kept as it was written. Much of it has been built or overtaken
> since. What ail-llm does today is in the [README](../README.md) and [USAGE.md](USAGE.md); measured speeds are in
> [BENCHMARKS.md](BENCHMARKS.md).

Research lane `m2`. The question: what takes decode on the M2 from 23 tok/s exact and 32.6
tok/s with `--act 8` past llama.cpp's 47.2 tok/s on the same CPU (its GPU 74.6, mlx-lm's
GPU 83), with today's bits or as an opt-in mode whose quality is checked.

**How far to trust this.** Nothing here ran on the Mac. *Counted* means instructions and
bytes read from the kernel encodings of the pinned AIL (0982d9d15: `compiler/a64/kernels_dp1.ail`,
`kernels_mm.ail`, `kernels_fold.ail`, `compiler/rt/native/rows.ail`). *M2* means a number
already in [REFERENCE.md](REFERENCE.md), [RESEARCH.md](RESEARCH.md) or kksimp/ail issues
1799, 1698 and 1599. *x86* means measured here (4 shared cores, one model run at a time,
A and B alternated in one locked run, noise about 10%). *Estimate* is arithmetic from the
other three and says which. ggml's kernel shape is from memory of its source, not checked
against a copy. Section 6 gives the one command that replaces the estimates on the Mac.

## 1. Summary

1. **llama.cpp's CPU path is in the arithmetic class of `--act 8`, not f32.** For
   quantized weights it rounds each product's input to `i8` (per 256 inputs, by the
   largest magnitude) and runs `sdot` against the 4-bit weights; only the block scales are
   float. So its 21.2 ms a token is the price of a one-lane token on this machine with
   everything around the dot done well, and our 30.7 ms in the same class is 9.5 ms of
   "around the dot".
2. **The dot is already level; the fold is not.** Per 64 weights, counted: ggml's Q4_K
   kernel is about 27 micro-operations and one dependent float add per 256 weights, with
   nothing stored between the dot and the float. Ours is 17 for the dot, 15.5 for the
   fold kernel and about 3 for widening the scales (35), with the sums stored and read
   back and 24 dependent double adds a row; when the scales are bf16 the fold is a loop in
   AIL with two look-ups in a 512 KB table, about 30 to 40 more. Both read 36 bytes per 64
   weights.
3. **A bf16 model never reached the fold kernel, and passes of several tokens never
   did.** `rows_u4i8` (type.bytes.32) reads half-precision scales only, so a model whose
   scales are bf16 (what a 4-bit conversion of a bf16 model gives, and what the trained
   model on the Mac probably is: RESEARCH.md, chain 42 note) folds in AIL for every
   product. And `rows4_k`, the multi-token path, called `block_u4i8` and folded in AIL for
   every model, although the pinned `rows_u4i8` takes 1 to 16 tokens. Both are fixed on
   this branch with the same bits (section 5). On x86 the multi-token change is a clear
   gain; the bf16 change speeds the layers' rows and is level end to end.
4. **Floors on the M2** (section 3): exact about 15 to 20 ms a token (50 to 65 tok/s),
   one lane about 14 to 19 ms (52 to 70 tok/s; llama.cpp's 21.2 ms is the proof it is
   reachable), f32 arithmetic on the CPU no better than 20 ms, Metal 10 to 12 ms (83 to
   100 tok/s; mlx-lm's 12 ms is the proof). Past each floor only tokens a pass help.
5. **Order of work for raw tok/s.** CPU: (i) this branch on the Mac, (ii) the fold
   fused into the dot kernel and vectorised across rows (AIL), (iii) a three-plane
   kernel that loads the weights once (AIL, exact mode only), (iv) fewer and longer
   parallel tasks. GPU: one kernel a product with the fold inside, activations not
   re-packed, and sums defined as trees instead of chains (section 4, idea 6).

## 2. Where a token goes

### The work, counted

A token of the 1.5B shape is 24,119,808 groups of 64 weights (731,136 a layer, 3,646,464
in the head), 771.8 MB of weights and 96.5 MB of scales and biases: 36 bytes a group.
One lane is 1.54 G multiply-adds.

| Per group of 64 weights | loads | SIMD and float ops | all micro-ops | dependent float adds a row of 1,536 | stored between dot and float |
|---|---|---|---|---|---|
| ggml Q4_K against Q8_K, `sdot` (from memory) | 6 | 4 nibble, 4 `sdot`, 2 `addv`, 2 integer scale multiply-adds; a quarter of one float multiply-add and of the scale unpack | about 27 | 6 (`f32`) | nothing |
| ours, one lane: `vec_blk_u4i8_1_dp`, groups of 32 bytes | 6 | 4 nibble, 4 `sdot`, 1 clear; 6 `addp`, 4 `sxtl` and 4 stores per 8 groups | 17 | - | 8 bytes a sum |
| ours, fold of one lane: `vec_fold_mlx`, two rows a pass | 5 | `scvtf`, 3 `fmul`, 3 `fadd` a row and group; 9 loop and reload ops per two rows | 15.5 | 24 (`f64`) | - |
| ours, scales and biases widened to doubles (`rows_halves`) | - | 2 conversions | about 3 | - | 16 bytes |
| ours, exact, three planes in the 4-lane `smmla` kernel | - | 8 `smmla` plus `zip`s; measured 3.4 times the one-lane kernel (M2: 674 against 199 us for the gate rows) | about 58 | - | 32 bytes |
| ours, fold in AIL (`rows4` with bf16 scales) | 5, two of them in a 512 KB table | the same float ops, bounds checks, a list push a row | 30 to 40 (estimate) | 24 | - |

A performance core of the M2 has four SIMD and float pipes at about 3.5 GHz (from
memory), so a group cannot go faster than its SIMD and float ops divided by four: the
one-lane dot about 3 cycles (M2: 199 us for 215,040 groups is 0.93 ns, 3.2 cycles, so the
kernel is at its count), the fold kernel 2 to 2.5, ggml's whole group about 3.

### The time, as far as the M2 numbers say

| | exact | `--act 8` | basis |
|---|---|---|---|
| a whole token | 42.9 to 46.9 ms | 30.7 ms | M2 |
| products, every layer in turn | 40 to 43 ms | 29 ms | M2, chain 42 |
| the dot alone, on four performance cores with perfect scaling | 19 ms (3.4 lane units of 22.4 core-ms) | 5.6 ms | M2 kernel time, estimate |
| so fold, memory, hand-offs and the slow cores together | about 22 ms | about 23 ms | difference |
| outside the products | 3 to 6 ms | 2 to 4 ms | M2 |

The remainder is the same 22 to 23 ms in both modes, so it does not depend on the lanes:
it is the fold (the same 24.1 M terms in both modes), the read of 0.87 GB, and 169 regions.
Two readings fit, and the Mac decides between them (section 6):

- *Fold in AIL* (bf16 scales): 24.1 M terms at 8 to 10 cycles is 55 to 69 core-ms, 14 to
  17 ms on four cores; the rest, 5 to 9 ms, is memory and hand-offs.
- *Fold in the kernel* (half-precision scales): 24.1 M terms at about 3.5 cycles with
  the widening is 24 core-ms, 6 ms on four cores; the rest, about 16 ms, is memory and
  hand-offs. Then one-lane decode is already bound by how the weights arrive (0.87 GB in
  29 ms is 30 GB/s, where mlx-lm's GPU pulls at least 72 GB/s through the same memory
  and llama.cpp's four threads about 47), and the lever is the task shape and prefetch.

On x86 the split is measured: section 5.

### Side by side with llama.cpp at 21.2 ms

| | llama.cpp, Q4_K_M | ail-llm, `--act 8` | closes it |
|---|---|---|---|
| bytes a token | about 0.99 GB (Q6_K tensors are larger) | 0.87 GB | we are ahead |
| activations | `i8`, one scale per 256 | `i8`, one scale per 64 and a rounding correction | ours is finer; costs nothing in the dot |
| dot | `sdot`, 16 weights a step | the same | level |
| scale work per 64 weights | two integer multiply-adds | one double chain term: 3 multiplies, 2 adds, an int to double conversion, two half to double conversions | idea 2 (AIL) |
| float chain | one `f32` add per 256 weights | one `f64` add per 64 weights, in order | the format's (a scale per 64); a tree or a row-parallel fold hides it (ideas 2 and 6) |
| between dot and float | registers | sums stored as 64-bit words and read back by a second kernel | idea 2 |
| fold with bf16 scales | does not arise | a loop in AIL | **built**, idea 1 |
| threads | one region a product, workers spin, each takes a contiguous run of rows | 6 regions a layer of 128-row tasks claimed from a counter by 8 unequal cores | idea 4 |
| input packing | `quantize_row_q8_K`, vector code | a loop in AIL pushing bytes, 2 ms a token | idea 7 (AIL) |
| attention, norms, lists | C, small | 1.3 ms attention, 1.2 ms SwiGLU, list building | small |

## 3. Floors

One token a pass, four performance cores (the slow cores add at most a third of one
each), in-cache cycle counts from section 2, memory at 50 to 72 GB/s (llama.cpp's rate
and the GPU's rate on this machine; LPDDR5 here is about 100 GB/s in theory, from memory).
Compute and the read overlap at best, so a floor is the larger of the two plus what is
outside the products (2 to 3 ms when the lists and packing are vector code).

| Mode | compute at the floor | read | floor | today |
|---|---|---|---|---|
| (a) exact | dot with the weights loaded once for three planes, 12 `sdot` a group, 22 SIMD ops: 5.5 cycles, 38 core-ms, 9.5 ms; fold in order, two rows a vector register: 1.7 ms | 12 to 17 ms | 15 to 20 ms, 50 to 65 tok/s | 42.9 ms |
| (b) one lane | dot 3.2 cycles, 22 core-ms, 5.6 ms; fold 1.7 ms | 12 to 17 ms | 14 to 19 ms, 52 to 70 tok/s | 30.7 ms; llama.cpp 21.2 ms |
| (c) `f32` or `f16` arithmetic on the CPU | a nibble to float conversion and one `fmla` per 4 weights: at best 16 multiply-adds a cycle against `sdot`'s 64: 4 times (b)'s dot, 22 ms | 12 to 17 ms | no better than 25 ms | not built; RESEARCH.md measured float lanes 2.6 times slower on x86 |
| (d) Metal | 1.5 G multiply-adds at the 131 G a second AIL's kernel already reaches: 11.5 ms | 9 to 12 ms | 10 to 12 ms, 83 to 100 tok/s | AIL's plan 48 to 57 ms; mlx-lm 12 ms |

Why exact mode cannot use fewer than three lanes is in IDEAS-fewer-bytes section 3 (every
group needs the third digit; 2.75 lanes by counting) and is relied on here. Two new
angles were checked and are dead: 16-bit digit planes (`smlal` does 4 products an
instruction and `vpmaddwd` 16, against 16 and 32 for the byte forms, so two 16-bit
planes cost more than three byte planes on both machines), and putting two planes in the
spare 4 bits of the weight operand (a dot is linear in each operand, so the two nibbles
of a byte cannot meet different inputs).

Past a floor only tokens a pass help, and only when the pass is bound by the read. On
the M2 that is true for the device (Metal block sums: 16 lanes cost 5.7 times one) and
will be true for the CPU's one-lane mode once the fold is cheap; it is not true of exact
mode on the CPU, whose floor is compute.

## 4. Ranked ideas

Gains are for the M2 and are estimates unless marked. "ail-llm" and "AIL" say where the
change is; issue texts are in section 7.

| # | Idea | Class | M2 gain, with the arithmetic | Where | Risk | Status |
|---|---|---|---|---|---|---|
| 1 | bf16 scales copied to half precision at load, so the layers' 4-bit products run `rows_u4i8` | same bits | if the Mac's model is bf16: the fold falls from 8 to 10 cycles a term to about 3.5, 14 to 17 ms to 6 ms: `--act 8` 30.7 to about 21 ms, exact 42.9 to about 33 ms. If it is half precision already: nothing | ail-llm | 82 MB of anonymous memory and a load of 1 s; a file beside the model would cost neither. x86: the layers' rows 15 to 45% faster, end to end level, the head slower with copies (so it is left out by default) | **built**, x86 measured: not confirmed end to end |
| 1b | passes of several tokens through `rows_u4i8` (sums and fold in the runtime, 1 to 16 tokens) | same bits | the M2's pass of 5 exact tokens is 4.07 steps with the fold in AIL; its kernel is 2.83 one-token kernels (1,905 against 674 us), so with the fold in the runtime a pass of 5 should cost 2.6 to 3.1 steps and drafts pay from about 60% accepted: 1.4 to 1.7 times on edit prompts | ail-llm | none found | **built**, x86: a pass of 5 exact tokens 323 to 514 ms to 260 to 278 ms, 16 one-plane tokens 7.5 to 5 steps; drafts 9.75 to 10.64 and 12.01 to 13.78 tok/s, same ids |
| 2 | dot and fold fused in one CPU kernel, four rows side by side, scales read as halves in place | same bits | fold 15.5 + 3 micro-ops a term to about 5, no sums stored: 6 ms to 2 ms of a token in both modes; with idea 1 `--act 8` reaches about 17 to 19 ms (53 to 59 tok/s), past llama.cpp | AIL | low: the order of a row's adds does not change | proposed, issue A |
| 3 | three planes, weights loaded once (12 `sdot` a group) | same bits | exact dot from 3.4 lane units to 1.8: 19 ms to 10 ms; exact with 1 and 2: about 22 to 24 ms (42 to 45 tok/s) | AIL | low | proposed, issue B |
| 4 | fewer, longer tasks: a worker takes one contiguous run of rows; gate, up, SwiGLU and packing as one region | same bits | unknown until section 6's numbers; up to the 5 to 16 ms that is neither dot nor fold | ail-llm (regions), AIL (static runs, hold) | on x86 it was inside the noise (IDEAS-pass-shape); the M2 has unequal cores | **built** behind `AIL_LLM_TASKS`, `AIL_LLM_FUSE` (section 10): x86 +5 to 8% exact, +13 to 33% `--act 8`, same bits |
| 5 | drafts on the device: block sums on Metal are sublinear in lanes (4 lanes 2.1 times one, 16 lanes 5.7 times) | same bits inside a profile | at mlx-lm's 12 ms a token, 4 tokens a pass at 94% accepted are 3.8 tokens for 2.1 passes: about 150 tok/s on edit prompts; no other runner's drafts are exact | AIL (device fold for every format) then ail-llm | the device path is at 48 to 57 ms today | waits on 6 |
| 6 | the `f32` profile defined for speed on both sides before it freezes: integer one-digit dot, fold as a fixed tree, one kernel a product | new reference | the GPU plan from 48 to 57 ms toward 12 ms (section 4.1); the same definition on the CPU is idea 2 with 4 `f32` rows a register | AIL | a third set of hashes; quality check below | proposed, issue C |
| 7 | packing as a std kernel (the planes and the one-digit form) | same bits | 2 ms a token to about 0.2 ms | AIL | low | proposed, issue D |
| 8 | certified greedy head (one lane and an interval, IDEAS-fewer-bytes) | same tokens | exact head 5.5 to about 4 ms: 1.5 ms of 42.9 | ail-llm | built on another branch | relied on, not repeated |
| 9 | two planes of 8 bits (16-bit activations) as a third arithmetic | new reference | 2 lane units: 30.7 + 5 ms, 28 tok/s where exact gives 23; near-exact tokens | AIL (a two-plane fold) | small gain for a third reference | **built** as `--act 16` (section 10): x86 +11% over exact, 12 of 12 outputs identical |
| - | a cheap pass plus a certified correction for the layers; intervals through the layers | - | none: every bit of a group's sum enters a double that later layers read, and an interval through 28 layers of attention and norms is wider than the logit gaps by orders of magnitude; a certified token would still leave an uncertified cache | - | - | dead |
| - | `--act 8` as the drafter of the exact path on the same cores | - | refuted in IDEAS-ail-only | - | - | dead, relied on |

### 4.1 Why the device plan gives about 20 tok/s where mlx-lm gives 83

Both read the same 0.87 GB and mlx-lm's 12 ms is that read at about 72 GB/s, so its token
is the products at memory speed and almost nothing else. AIL's plan (ADR 1369, read at
4a94d01a8) spends, each op waited for alone: integer product 62.7 ms, fold 38.7,
attention 25.3, packing 25.2, RMSNorm 18.6, adds 14.2; 86 to 108 ms in one command
buffer, 48 to 57 ms in the newest runs. The differences, in the order they cost:

1. **Three dispatches and two intermediate buffers a product** (pack the digits, dot into
   24.1 M stored sums, fold) where MLX's product is one kernel that reads the packed
   weights and the activations as they are, and applies scale and bias inside the row
   loop. The fused dot and fold of ADR 1371 removes the stored sums; the packing pass
   remains.
2. **Sums defined as chains.** The fold adds a row's terms in group order and attention
   adds its weights in position order, because the CPU's exact profile does. A device
   thread walking a chain is slow whatever the total work (ADR 1369: 1,536 threads each
   walking 140 groups take 2 ms), so the fused kernel gives one threadgroup of 32 to one
   output and thread 0 adds 32 terms. MLX reduces with the SIMD-group sum, a tree.
3. **Three digits in the exact form** are four lanes of work (6.2 G multiply-adds a
   token against 1.5 G); the one-digit form is the comparable one.
4. Dispatch count is not it: fewer dispatches did not make the token faster (ADR 1369,
   second run).

So the device floor is the read, 10 to 12 ms, and reaching it needs the profile's
*definition* to allow it: a product is one kernel; a row's value is a fixed binary tree
over its group terms (spelled out, so the CPU's SIMD reduction and the device's are the
same tree and the bits still agree on every machine); the activation is one `i8` digit
with the rounding correction of `--act 8`, or the float itself. The `f32` profile is a
new reference already and is not in ail-llm yet, so the tree can still be chosen
(issue C). The main thread is building `--gpu-token f32` on the plan as it is; this is
what to ask of the next slice.

### 4.2 A second reference, and how its quality would be checked

Ideas 6 and 9 change the numbers. One new reference is enough, and it should be the
device's: the `f32` tree profile with one digit. On the CPU it is `--act 8`'s dot (exact
integers, so any kernel on any machine agrees) and a fold that is cheaper than today's
because a tree of 24 terms has depth 5 instead of 24 and vectorises. A profile whose fold
is exact in any order was also worked out (activation scales that are powers of two, so
every term `s * 2^e * S` is a 28-bit number times a power of two and a row's sum is exact
in binary64 whenever the scales of a row span under 2^19): it needs no fixed order at
all, but a device has no binary64, so it would be a CPU-only third reference. Not
proposed.

Quality check for any such profile, with what exists: `tools/modecheck.py MODEL 96`
(outputs identical and tokens before the first difference, against exact), the KL of the
logits on the check prompts (the `--act 8` numbers to beat: KL up to 0.033, 6 of 12
outputs identical), and ail-train's eval set scored in both modes. Accept when the eval
score is inside its run-to-run spread and the first difference comes no earlier than with
`--act 8`.

## 5. Built on this branch, with x86 numbers

Commit: see the lane report. `ail test src/main.ail`: 48 passed (two new tests:
`kernel_fold_matches_fold_in_ail`, `half_scales_match_bf16_scales`). `./run.sh samebits`:
every line same bits or same tokens with the layers' copies on (the default; the gate's
tiny model has bf16 scales, so the gate now runs the kernel fold against the recorded
hashes), and in earlier builds of this branch with every matrix copied and with the
copies off.

On main (merged with the certified head pick and form drafts) the timing knobs of this
lane are gone: copies are on for the layers and the head of a bf16 file by default, and
`--bf16-fold ail` turns them off; the conversion uses `bf16_half_table` (gtok.ail), one
table for the CPU copies and `--gpu-token`; and a pass of several tokens is one
`rows_u4i8` call also for two tokens of one plane (section 5.4).

### 5.1 Passes of several tokens through `rows_u4i8` (`rows4_kf`)

`rows4_k` called `block_u4i8` and folded in AIL (`scale_rows`, with a table look-up for
every scale). It now makes one `rows_u4i8` call for the tokens of a pass when the scales
are half precision or copied to it: the terms and their order are the kernel's
(type.bytes.32), which are `scale_rows`'s. With at most two tokens of one plane each
token was a one-token call (the one-lane kernel and the two-row fold; on main one call,
section 5.4). The old path was kept for timing by an environment knob, now removed.

x86, the public model (half-precision scales), `blocks MODEL 2`, one locked run, old and
new alternated twice; one pass of k tokens in ms, both readings. The box was loaded (a
single step read 92 to 188 ms in exact mode and 89 to 92 ms with `--act 8`), so the
ratios inside a row are what to read. Every run printed "steps_hidden equals step_hidden:
true", "matvecs_k equals matvecs (mlx): true" and "heads_logits equals head_logits: true".

| tokens a pass | exact, fold in AIL | exact, `rows_u4i8` | `--act 8`, fold in AIL | `--act 8`, `rows_u4i8` |
|---|---|---|---|---|
| 2 | 235, 161 | 139, 147 | 136, 161 | 149, 162 |
| 3 | 288, 236 | 209, 229 | 177, 194 | 161, 157 |
| 4 | 496, 319 | 223, 247 | 207, 230 | 156, 168 |
| 5 | 514, 323 | 260, 278 | 292, 253 | 223, 200 |
| 8 | - | - | 369, 341 | 306, 244 |
| 12 | - | - | 519, 543 | 431, 354 |
| 16 | - | - | 675, 700 | 442, 469 |

With `--act 8` (a step of 90 ms): 4 tokens from 2.3 to 2.6 steps to 1.7 to 1.9, 8 from
3.8 to 4.1 to 2.7 to 3.4, 16 from 7.5 to 7.8 to 4.9 to 5.2. Exact, 5 tokens: 323 to 514
ms to 260 to 278 ms. The heads of 5 and 8 tokens with `--act 8`: 43 to 77 ms to 33 to
34 ms, 58 to 101 ms to 52 ms. Two tokens of one plane do not move.

What a pass is made of now (layer 0, 16 tokens of one plane): products 17.3 ms to
6.8 ms, and 11.8 ms outside them (splitting the parts into a list a token 4.3 ms,
packing 2.1, attention 1.8, SwiGLU 1.3). So the next cost of a long pass is the list
handling around the products, on our side.

Generation, the edit prompt, 100 tokens, drafts on, one reading each in one locked run:
exact 9.75 to 10.64 tok/s (60 of 64 and 60 of 62 drafted tokens chosen), `--act 8`
12.01 to 13.78 tok/s (64 of 74 and 64 of 71); the ids are those of `--no-lookup` in
every run. (The draft counts differ because the policy times its passes.)

### 5.2 bf16 scales copied to half precision (`half_scales`)

A bf16 number has 8 significant bits and a half-precision one 11, so a bf16 scale
converts exactly unless it is under 2^-24 with bits below that or over 65,504; a matrix
with such a value keeps the old path. `load` makes the copies for every 4-bit matrix of
a bf16 file (`QLin.aux`), and `rows4` and `rows4_k` then call `rows_u4i8` with them.
`--bf16-fold ail` turns the copies off.

x86, the public model with its scales rounded to bf16 (a model made for this timing),
`kernels MODEL 2`, off and on alternated twice, ns a row, both readings:

| | exact, fold in AIL | exact, copies | `--act 8`, fold in AIL | `--act 8`, copies |
|---|---|---|---|---|
| q, k, v | 386, 587 | 247, 177 | 280, 285 | 194, 204 |
| o | 219, 231 | 122, 127 | 183, 155 | 85, 95 |
| gate, up | 160, 205 | 100, 93 | 117, 107 | 104, 78 |
| down (140 groups a row) | 757, 813 | 757, 798 | 450, 570 | 470, 554 |
| head | 118, 103 | 143, 124 | 80, 76 | 109, 116 |
| every layer in turn, and the head | 126, 117 ms | 106, 106 ms | 95, 83 ms | 77, 85 ms |

So on x86 the kernel fold takes 15 to 45% off the rows of the layers' small and wide
matrices, nothing off `down`, and the head is slower with it. End to end on this box it
is level (100 tokens of the edit prompt, one reading each: 7.25 against 6.30 tok/s
exact without drafts, 10.32 against 9.49 with drafts; 9.00 against 8.76 and 12.82
against 13.30 with `--act 8`; the same ids in all eight runs). The cost: load 5 to 7 ms
becomes 1.1 to 1.2 s (the conversion is a loop in AIL over 48 M numbers), and peak
resident memory 908 MB becomes 1,011 MB with every matrix copied.

**The head loses with copies, and the cause is not found.** The public model, whose
scales are half precision in the file, with its scales read from the file and from
copies made the same way, `--act 8`, alternated twice: the head 91
and 95 ns a row from the file, 201 and 164 from copies; o 237 and 198 against 144 and
130; gate and up 188 and 136 against 104 and 92; down and q, k, v level. The kernel and
the numbers are the same in both, only where the 14.6 MB of scales and biases lie
differs. So by default the head keeps the file's scales (and on a bf16 model the fold
in AIL). That choice was made on this box and should be re-made on the Mac. On main the
head is copied too, because the certified pick (pick.ail) then runs its one-lane pass on
`rows_u4i8` (section 5.4).

### 5.4 On main: the pick, and one kernel call for every pass

x86, one locked run (`kernels`, `blocks`, `picks` and 100 tokens of the edit prompt
without drafts), the public model's scales rounded to bf16. Numbers on this box moved by
10 to 20% between readings; the ids were the same in every run.

- `kernels`, a whole token: exact 143 ms with the copies off, 127 ms with the layers'
  copies, 120 ms with the head's too; `--act 8` 94, 99 and 97 ms (level).
- `picks` (60 states of the edit prompt, every pick equal): with the head on the file's
  scales the pick is 68% of the full head for one token and 63% for five; with the head's
  copies 68% (`block_u4i8` in the same run 69%) and 53% for five.
- Generation, 100 tokens, no drafts: 6.83 and 7.35 tok/s with the copies off, 7.34 and
  7.88 with the layers' copies, 7.86 and 7.79 with the head's too. Peak resident memory
  942 to 958 MB off, 1,047 MB with the layers' copies, 1,061 to 1,066 MB with the head's;
  load about 90 ms (the conversion is a table look-up a value, matrices in parallel).
- A pass of two tokens of one plane (`--act 8`): one `rows_u4i8` call for both tokens took
  149 and 150 ms against 159 and 156 ms for a call a token (`blocks`, the public model,
  alternated twice); wider passes run the same code either way. So `rows4_kf` makes one
  call.

### 5.3 Tried and not kept

`rows_u4i8` on 64 rows a call (1,536 sums a lane, so the sums and the widened scales
stay in a 48 KB first-level cache) instead of a call a task of 128 rows: slower for
every matrix in both rounds (`--act 8`: head 86 and 90 ns a row against 108 and 139,
gate and up 133 and 130 against 172 and 172). `KF_SUMS` stays 0.

A first version of `rows4_kf` bound the scales' slice of the file to a name before the
call. A slice bound to a name is a copy, so every task copied its matrix's scales:
generation with drafts fell from 10.2 to 3.8 tok/s with the same ids. The slices are
written inside the call now; the line count of drafted passes showed it, not the gate.

Whether it pays on the Mac is the first pair of commands of section 6. The estimate of
section 4 stands on the M2's own numbers (its fold kernel walks two rows in registers
where x86's is bound by the same chain, and its first-level cache is 128 KB where this
box has 48 KB), but it is an estimate, and this box did not confirm it end to end.

## 6. One run on the Mac that settles section 2

`./run.sh kernels MODEL_DIR` now prints `the fold of the sums: in the kernel
(half-precision scales)`, `in the kernel (bf16 scales copied to half precision)` or `in
AIL`. On the Mac's model directory:

```
./run.sh kernels MODEL_DIR --act 8 5
./run.sh kernels MODEL_DIR --act 8 --bf16-fold ail 5
./run.sh blocks MODEL_DIR 3
./run.sh blocks MODEL_DIR --bf16-fold ail 3
```

(`--bf16-fold` matters only for a bf16 model.) The first two say whether the Mac's model
was folding in AIL and what the kernel fold is worth there ("every layer in turn", "a whole
token", and the head's line with and without its copies); the last two give the pass
costs of 2 to 5 tokens with the fold in the runtime against the 1.94 / 3.26 / 3.62 / 4.07
steps of issue 1799. If the first line says half precision, the 16 ms that is neither dot
nor fold is memory and hand-offs, and idea 4 is next: time `AIL_THREADS=4` against the
default and `ROWS_STEP` 256 and 512 again, since both were last tuned when a product
cost three times as much.

## 7. Proposed AIL issues (not filed)

**A. `rows_u4i8`: the dot and the fold in one kernel, rows side by side, bf16 scales.**
Today (0982d9d15) `rows_u4i8` runs `bblock_u4i8` into a list of 64-bit sums, widens a
chunk's scales and biases to doubles (`rows_halves`), then `vec_fold_mlx` walks two rows
with scalar `fmul` and `fadd`: per group and lane 17 micro-operations for the dot, 15.5
for the fold, about 3 for the widening, 24 bytes stored and read back. ggml's Q4_K
kernel is about 27 in all for the same 64 weights. Asked: (1) one assembled kernel a
chunk of 4 rows (ARM64: two `v.2d` accumulators; x86-64: one `ymm`): the four rows'
group sums reduced into one register (`addp`, as `dp1_blk1_g32` does for 8 groups of one
row), converted with `scvtf v.2d`, the four scales read from `sc` in place and widened
with `fcvtl` twice, then `fmul`, `fadd` (never fused) per row lane, `acc = acc + term`
in group order: the bits of the scalar definition, since each row's chain is unchanged.
(2) The same for `k` tokens with tokens in the lanes of a row (today tokens past
`4 * (k / 4)` and every three-plane token of a multi-token call run the AIL loop of
rows.ail). (3) A bf16 form: `rows_u4i8(..., bf16: true)` or `rows_u4i8_bf16`, the value
`f32.from_bits(u16 << 16)` widened; ail-llm copies bf16 scales to half precision at load
to reach the kernel today (97 MB for a 0.87 GB model). Acceptance: one-lane `rows_u4i8`
within 1.5 times `block_u4i8` alone on rows in cache; same floats as today
(`tests/cases/bytes_rows`).

**B. `block_u4i8` and `rows_u4i8` with three planes: the weights loaded and split once.**
One exact token is three digit planes. With `tw` 4 the M2 runs `vec_blk_u4i8_mm`: 674 us
for 8,960 rows of 1,536 columns on one thread against 199 us for one lane, 3.4 times,
with a quarter of the `smmla` work spent on a lane of zeros. Asked: a three-plane
kernel in the shape of `dp1_g32`: per 32 weight bytes two loads and four nibble ops
once, then for each plane four activation loads and four `sdot` into that plane's
accumulator (12 `sdot` a group), the three accumulators reduced and joined as
`s0 + (s1 << 8) + (s2 << 16)` in the kernel (the fold wants only that number). The
activations as three one-lane layouts one after the other (`a ++ b ++ c`, each as
`block_i8` gives for one token), so no `zip` is needed. x86-64: the same with
`vpdpbusd`. Target: at most 1.9 times the one-lane kernel a row in cache. Sums equal
to `dot_u4i8` plane by plane.

**C. The `f32` decode profile (ADR 1369): define sums as trees and a product as one
kernel, before it is frozen.** On the M2 the plan is 48 to 57 ms a token where mlx-lm,
reading the same bytes, is at 12 ms. The profile inherited the exact profile's in-order
sums, which force one device thread to add 32 terms (fold) or `n` weights (attention).
Asked: (1) `fold32` as a fixed binary tree over the groups of a row, padded with `+0.0`
to a power of two, written out with shuffles so the device's and the CPU's reductions
are the same tree; the same for the attention weights' sum and RMSNorm's sum of squares.
(2) One kernel a product: the fused dot and fold of ADR 1371 with the one-digit packing
of its input done by the kernel that produced the input (`rms_pack`, `swiglu_pack` exist),
so a product is one dispatch and nothing is stored between. (3) The same profile as CPU
kernels (`rows_u4i8_f32`: issue A's kernel with four `f32` rows a register and the tree),
so a CPU token and a device token have the same bits and a device draft can be checked
by the CPU or the reverse. (4) Device folds for the GGUF block formats, as asked on issue
1599.

**D. Packing kernels on the CPU.** `xs.pack_planes(group)` and `xs.pack_i8(group)` on a
`List[float]`: the expressions of std.gpu.17 and std.gpu.20, which are ail-llm's
`pack_planes` and `pack_act8` (src/llm/quant.ail): per group the scale (`sum(|x|) / lim`
or `max(|x|) / 127`), `(x * inv).round()`, the digits in `block_i8`'s order (even inputs,
then odd), the scales and the one-digit correction pushed to lists. ail-llm's loops cost
2 ms of a 30 ms token on the M2 (13 us for 1,536 inputs and 30 to 53 us for 8,960 on
x86, four times a layer).

**E. `par`: a static split and held workers** (adds to 1631 and 1648). A decoded token
is 169 regions of 128-row tasks claimed from a counter, so a worker's reads jump 98 KB
at a time and the two core classes of an M2 split the tasks unevenly. Asked: a way to
say "split this range into one contiguous run a worker, sized by the worker's class",
and `par.hold` around a token so workers spin across the 25 to 150 us of work in order
between regions.

## 8. Dead ends relied on

From RESEARCH.md: no exact shortcut inside a product; lookup tables; zero skipping;
attention pruning; entropy-coded weights; float lanes on the CPU. From IDEAS-fewer-bytes:
fewer than three planes for the reference; coarse copies of the head's weights. From
IDEAS-pass-shape: file layout, huge pages, page touching, one-lane calls for every
multi-token pass. From IDEAS-ail-only: an `--act 8` drafter on the same cores. From
IDEAS-memory-wall: trees of drafts from repeats, resynchronising after a miss.

## 9. Not tested

The Mac and ARM64 (every M2 gain above is an estimate); the copy of bf16 scales on a
real bf16 model from a conversion (the bf16 model used here is the public model with its
half-precision scales rounded to bf16, a different model made for timing); 8-bit MLX
models and GGUF files (untouched); `tools/check.sh` against the NumPy reference; the
quality of any new profile; ggml's source (its kernel shape is from memory); why the
head's rows are slower with copied scales; `--act 8` and exact ids differ on other
prompts (on the edit prompt used here both modes and both models chose the same 100
tokens, so "same ids" was checked on one prompt only, plus the gate and the unit tests).

## 10. Ideas 4 and 9 built (lane `tasks`, 2026-11-30)

x86 cloud box (4 cores, shared with another lane's kernel work), the public 1.5B model
(half-precision scales), AIL seed 30a. `ail-llm shape` times whole tokens (a step at
position 64 and the full head) of each variant alternated in one process; "cpu" is
`time.cpu_ms` a token, "switches" the voluntary context switches of all threads a token
(`/proc/self/task/*/status`). Every variant's logits were equal to the first of its
arithmetic in every run.

**Regions a token** (`AIL_PAR_LOG=1`, edit prompt of 225 tokens, `-n 21` minus `-n 1`,
over 20 tokens): 197 exact and with `--act 8` today (28 layers of q,k,v, attention past
128 positions, o, gate and up, SwiGLU, down's packing, down; and the head); 141 with
`AIL_LLM_FUSE=1` (gate, up, SwiGLU and down's packing as one region: `mlp_fused`, and
`mlp_fused_k` for passes; passes now always take `mlp_k`, section 11). `AIL_LLM_TASKS` changes the tasks, not the regions. q, k, v
were already one region (stacked rows). No other merge is possible for one token: every
other pair of neighbouring regions has a whole-vector step between them (RMSNorm,
attention over all of q, the residual).

**Rows a task** (`AIL_LLM_TASKS`: 128 today, 256, 512, `w` = one contiguous run a worker,
`task.threads()` tasks). `shape`, ms a token best and median, then cpu ms and switches a
token, two runs (4 and 8 rounds of 5 tokens):

| variant | exact | `--act 8` |
|---|---|---|
| 128 (today) | 122/133, 118/139; cpu 420, 415; 1,126, 1,089 | 79/99, 70/84; cpu 241, 247; 1,255, 1,417 |
| 256 | 122/128; cpu 396; 803 | 73/94; cpu 227; 950 |
| 512 | 119/131, 123/147; cpu 388, 385; 691, 669 | 66/87, 62/75; cpu 205, 208; 678, 721 |
| `w` | 115/129, 112/147; cpu 379, 383; 703, 678 | 64/93, 57/75; cpu 198, 207; 655, 663 |
| fuse with 128 | 136/151, 140/156; cpu 467, 465; 2,013, 2,002 | 89/103, 83/94; cpu 250, 265; 1,930, 2,269 |
| fuse with 512 | 121/145; cpu 381; 489 | 60/74; cpu 207; 660 |
| fuse with `w` | 109/133, 113/142; cpu 373, 358; 481, 477 | 74/84, 53/64; cpu 178, 183; 423, 476 |
| fuse with 1024 | 144/160; cpu 358; 311 | - |

Wall times move 10 to 20% between rounds here; processor time and switches do not. Fewer,
longer tasks cut both: `w` with fuse takes 14% (exact) and 26% (`--act 8`) of the processor
time and 57% of the switches off a token. Fuse with 128-row tasks is worse than nothing:
140 tasks of 64 gate and 64 up rows are 280 `rows_u4i8` calls of half the size, and the
calls' fixed costs show.

Generation, edit prompt, 100 tokens, two rounds alternated in one locked run (two such
runs for the first rows), tok/s; the 21 runs of the second session all gave the same ids:

| | 128 (today) | `w` | `w` + fuse | 512 + fuse |
|---|---|---|---|---|
| exact, `--no-lookup` | 7.16, 7.62; 7.87, 7.42 | 8.11, 7.84 | 7.99, 7.90; 8.29, 8.03 | 7.85, 7.50 |
| exact, drafts on | 12.60, 12.48; 12.42, 12.76 | 12.17, 12.39 | 12.97, 12.85 | - |
| `--act 8`, `--no-lookup` | 10.93, 10.63; 11.22, 11.64 | 13.34, 12.23 | 14.97, 13.10 | - |

So on x86: `w` + fuse is +5 to 8% exact without drafts, +13 to 33% with `--act 8`,
level with drafts (passes of several tokens are already few and long). On x86 evidence
alone it should be the default (same bits, the gate and unit tests run all shapes). It is
not made the default here because the M2's pool is its performance cores only when
`AIL_THREADS` is unset (conc.par.24), and a contiguous run a worker is what an unequal
pool punishes; the Mac decides:

```
./run.sh shape MODEL_DIR 6 5
./run.sh shape MODEL_DIR --variants "a8+t128 a8+t512 a8+tw a8+t512+fuse a8+tw+fuse" 6 5
AIL_LLM_TASKS=w AIL_LLM_FUSE=1 ./run.sh MODEL_DIR "$(cat PROMPT)" -n 100 --chat --quiet --no-lookup
./run.sh MODEL_DIR "$(cat PROMPT)" -n 100 --chat --quiet --no-lookup
```

(the default variant list is `t128 t256 t512 tw fuse tw+fuse`; add `AIL_THREADS=8` to
both to see the slow cores' effect.)

**`--act 16`** (idea 9): two `i8` planes, `s0 + 256 * s1`, folded with the exact form's
terms. 30a's `rows_u4i8` has no two-plane form, so two forms are built with the same
numbers: `lanes` (default; two one-lane `block_u4i8` calls a product and the fold in AIL,
`rows4_lanes`) and `kernel` (`AIL_LLM_ACT16=kernel`: `rows_u4i8`'s three-plane form with a
zero third plane, the four-lane kernel). `shape`, ms a token best/median and cpu ms:
`lanes` 103/120 and 93/109 (cpu 343, 338), `kernel` 126/151 and 124/138 (cpu 418, 428),
exact 125/139 and 118/139, `--act 8` 76/91 (cpu 245). With `w` + fuse: `lanes` 89/100
(cpu 290). Generation (`--no-lookup`, 100 tokens): 8.50 and 8.63 tok/s (`w` + fuse) where
exact gave 7.4 to 8.3 and `--act 8` 10.6 to 15.0. Quality, `tools/modecheck.py MODEL 96`,
one run each:

| | `--act 16` | `--act 8` |
|---|---|---|
| outputs identical to exact | 12 of 12 | 6 of 12 |
| tokens before the first difference | 1,052 of 1,052 | 724 of 1,052 |
| logits after the prompt, largest difference | 0.003 to 0.005 | 0.26 to 0.40 |
| KL | 0.00000 (5 digits) | up to 0.00199 |
| decode, mean over the prompts | 7.87 to 8.75 tok/s | 8.01 to 11.82 tok/s |
| prefill of the long prompt | 19.6 to 16.6 tok/s (passes, no block form) | 20.7 to 24.8 |

So `--act 16` is near-exact (on these prompts indistinguishable) and about 11% faster
than exact here, against `--act 8`'s 48%. What the kernel would save: the fold in AIL is
about 40% of a `lanes` row (one-lane dot 2 x 63 ns, fold about 100 ns, IDEAS-pass-shape);
a `rows_u4i8` that takes two one-lane planes (`cx` empty, `planes` 2: the dot of each
plane by the one-lane kernel over rows in cache, joined and folded in the kernel) would
make a row about 2 x 63 + 50 ns against exact's 233 + 50: on x86 about 40% off exact's
products, on the M2 (one lane 199 us, four lanes 674 us for the gate rows) 2 x 199 against
674 us of dot. Recommendation: keep it opt-in; it is worth a default only if the Mac shows
the exact token bound by the four-lane kernel and the two-plane kernel exists.


## 11. The glue of a pass (lane `glue2`, 2026-11-30)

`ail-llm glue MODEL_DIR [--act 8] [--at N] [REPS]` now times a whole pass of `steps_hidden`
(1, 2, 3, 5 exact tokens; 1, 4, 8, 16 with `--act 8`) stage by stage over all 28 layers
(`PASS_STAGES`: products, pack, split, norms, rope, kv, attention, swiglu, residual, setup,
and "other", the pass less the stages), then the head's picks for its tokens. The stages are
timed inside the code a pass runs (`layer_fwd_multi`, `matvecs_k_ns`, an empty timer list
costs nothing), not in a copy of it. x86 cloud box, 4 cores shared with another lane's
builds (step 80 to 130 ms where a quiet box gives 90), seed 30a, position 64; medians of
three alternated runs, each the fastest of 5, ms:

| exact, 5 tokens | before | after |
|---|---|---|
| pass | 298 to 301 | 250 to 254 |
| products (after: with SwiGLU and down's packing in the tasks) | 186 to 192 | 203 to 208 |
| pack | 30 to 31 | 22.5 to 23 |
| split (results into a list a matrix and token) | 38 to 41 | 7.2 to 7.5 |
| SwiGLU region | 16 to 17 | 0 |
| attention | 9.3 to 9.4 | 7.8 to 8.7 |
| KV pushes | 3.3 to 3.6 | 1.8 |
| norms, rope, residual, setup | 3.0 | 3.1 |
| other | 6.5 to 8.3 | 2.4 |
| head's picks for the 5 tokens | 95 | 93 to 107 |

| `--act 8`, 16 tokens | before | after |
|---|---|---|
| pass | 456 to 480 | 338 to 339 |
| products | 187 to 194 | 224 to 232 |
| pack | 55 to 58 | 46 to 47 |
| split | 109 to 123 | 20 to 23 |
| SwiGLU region | 42 to 43 | 0 |
| attention | 24 | 18 |
| KV pushes | 11 | 3.6 |
| other | 17 to 19 | 5.6 to 6.3 |

Whole passes (`steps of k`, same runs): exact 2/3/5 tokens 0.82 to 0.95, 0.73 to 0.88,
0.77 to 0.93 of before; `--act 8` 4/8/16 tokens 0.78 to 0.87, 0.75, 0.72 to 0.75. One token
(`step`, the one-token path) unchanged within the noise.

What changed, each the same bits (unit tests, `blocks` and `glue` equality lines on the
half-precision and bf16 models, exact and `--act 8`, `AIL_LLM_FUSE=1`, `AIL_LLM_TASKS=w`,
`--act 16`, `--kv f64`, a Q4_K_M file; samebits; `tools/share.py` K=3):

1. **Results written once.** `rows4_k` pushes the kernel's order (a row's tokens side by
   side) instead of a temporary list scattered token by token, and `split_k` copies a
   matrix's rows for a token straight from the parts with the bias (`part_rows`): one copy
   where there were a scatter, a per-token join and a per-matrix slice. Split 38.6 to 29
   ms (5 tokens), 123 to 78 ms (16).
2. **The MLP of a pass as one region (`mlp_k`).** A task takes the same 128 rows of gate
   and of up, runs SwiGLU on them (a function of each feature alone, so on the kernel's
   order directly) and packs each token's activations for down (whole groups); the gate
   and up results are never split by token and there is no SwiGLU region. Passes take it
   whatever `AIL_LLM_FUSE` says: `mlp_fused_k` (64 rows of each) measured 10 to 18% slower
   a pass and is gone. Pass of 5 a further 0.83 to 0.86 of item 1.
3. **Packing.** Group sums in each token's task; planes joined by `flatten` (a third of
   the time of `extend` here).
4. **Attention of a pass on the decode-step kernels** (`att_task`, `heads16`: the bits
   of `head_out`) in one parallel loop over the tokens' heads, two heads a task, and a
   stream's KV pushes at once (`kv_push_all`). At 300 positions, 5 tokens: one head a task
   21.6 ms, two 17.8, six 16.6 (2 tokens: 9.4, 6.7, 7.1); two kept.
5. **One token's split (`split_1`)**: `flatten` for one matrix without a bias, else one
   copy a matrix.

Tried and not kept: each attention task of a pass packing its heads' outputs for o
(whole groups; the o packing region goes): pack 10% less, attention 15% more, the pass
1.00 to 1.02 exact and 0.95 to 0.98 `--act 8` of before, inside the noise; the one-token MLP as `mlp_fused` with 128 rows of each
(`AIL_LLM_FUSE=1`): a step 126.1 against 127.5 ms, inside the noise; passes of several
tokens in parallel by token (`par` over 5 tokens of 1,536 inputs: 103 to 122 us against
122 to 135 us on one thread); `round()` as truncation and a compare (1.7 against 2.6 ns an
input on x86, but `frinta` is one instruction on the M2) and the digits from two shifts
(no change). The split cost 8 to 10 ns a float inside a pass against 1 to 2 ns for the
same loop in a single-thread test (the parts are made by other cores, on a loaded box):
work moved into the task that made the numbers is what pays, more than faster copies.

Generation, edit prompt, 100 tokens, drafts on, main against this branch alternated in one
`llmrun` session (3 pairs, ids identical in every run, also fix and fresh, exact and
`--act 8`): exact 12.29, 12.02, 12.24 against 10.79, 13.43, 13.21 tok/s (the 10.79 run
drafted 42 tokens where the others drafted 66 to 68: the policy timed its passes in a load
spike); `--act 8` 15.99, 15.34, 16.77 against 17.12, 16.78, 16.43. An earlier session of the
same pairs: exact 11.69, 11.54, 11.04 against 12.48, 12.38, 11.21; `--act 8` 14.79, 15.14,
12.93 against 16.63, 16.16, 16.73.

What is left of a pass of 5 exact tokens outside the products: packing about 9%, attention
3%, the split 3%, the rest 2 to 3%. Packing is now the planes loop itself (7 ns an input on
one thread: `round`, three pushes); the packing kernel of section 7, issue D, is what
removes it. The head's picks for a pass's tokens cost 2.8 to 3 times one token's (95 ms
for 5 against 33) and are not glue: the one-lane bound pass runs once a token.
