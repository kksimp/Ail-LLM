# The shape of a pass: memory order, layout, threads and lanes (2026-11-29)

Research lane `ideas-layout`. The subject is how ail-llm uses the kernels and the memory,
not the kernels themselves. Model: the MLX 4-bit 1.5B coder model (0.87 GB, 28 layers).
AIL pin 555977a9.

**How far to trust the numbers.** Every lane of the day shared one 4-core cloud box
(a Sapphire Rapids Xeon at 2.1 GHz under KVM, 15 GB, load 3 to 28). Model runs were
serialised by a lock, but compiles of other lanes ran beside them. So:

- *Firm*: counts, equality checks, and the one-thread, in-order micro-timings (the fastest
  of 10 to 30 runs of a few milliseconds each; they repeat within 3% across five sessions).
- *Weak*: every 4-thread wall time and every memory-bandwidth figure. They are given as
  A and B alternated inside one locked run, all readings listed. A difference under about
  5% is not shown by them.
- Nothing ran on the Mac or on ARM64.

Tools: `tools/layout/readbench.c` (pure read), `tools/layout/repack.py` (re-packer),
`tools/layout/experiment.patch` (the knobs and benches used here, on the lane's base
commit 575ef95: `ail-llm shape|walk|ksteps MODEL_DIR`, `AIL_LLM_SPLIT`, `AIL_LLM_ROWS`,
`AIL_LLM_SWIG`, `AIL_LLM_TOUCH`, and the `NAME.packed` loader path) and
`tools/layout/fold.patch` (the fold knob of section 4b, on the first commit of this
branch).

## Summary

1. **A step is not at the memory wall on this box; it is 4 to 5 times under it.** Four
   threads read the mapped file at 28 to 31 GB/s (29 ms for the file). The products of a
   token take 120 to 125 ms exact and 78 to 80 ms with `--act 8`; a whole step 144 to 150
   and 96 to 100 ms.
2. **Where the gap is (one thread, exact, 412 ms of products a token):** the kernel 58%,
   the scale and bias fold in AIL 24%, memory 17%. With `--act 8` (259 ms): kernel 24%,
   fold 34%, memory about 35%. Memory time is *added* to compute, not hidden behind it:
   a row costs its in-cache time plus what a pure read of its bytes costs.
3. **At 4 threads a step loses another 15 to 25 ms to hand-offs**: 169 parallel regions a
   token (not 113), about 925 voluntary sleeps a token, and a step is 20 to 25 ms longer
   than its products where one thread shows 3 to 6 ms.
4. **No layout change pays.** A block-interleaved re-pack (weights, scales and biases of a
   kernel call's rows adjacent, matrices in pass order), a pass-order re-pack and a plain
   copy are all within noise of the original file (0% +- 3%), for the real AIL path too.
   2 MB pages give 0% on a pure read here, and reading ahead by touching pages gives 0 to
   3%. The finding of `docs/RESEARCH.md` holds.
5. **One change measured positive and is built**: an exact one-token product runs its
   three digit planes as three passes of the one-lane kernel over a few rows instead of
   one pass of the four-lane kernel. Same integers, same bits. In cache 18% less time a
   row (343 to 280 ns), 15% of a token's product time on one thread, 3 to 5% of a step at
   4 threads here. It is chosen by a timing at load, so a machine where the four-lane
   kernel is faster keeps it.
   A second, smaller one: a pass of exactly two tokens folds with two sums in registers
   and is 22 to 27% shorter on one thread.
6. **Lane budget.** Exact: a pass of 2, 3, 4, 5 tokens costs about 1.55, 2.05, 2.2, 2.3
   steps: the price is paid at the kernel's widths (4, 8, 16 lanes), so the fourth and
   fifth token cost 10 to 15% each and a draft should fill the 16 lanes or not start.
   `--act 8`: the second token costs more than a whole step (2.15 to 2.35 steps for 2),
   then 30 to 40% of a step each; there is no knee, and a pass of 2 can never pay.
   The ideal 16 to 20% needs the two things in section 6.

## 1. The wall and the walk

Pure read of the model file, AVX2 adds over the mapped bytes (`readbench`, best of 5, one
locked run, load 5):

| | 1 thread | 2 threads | 4 threads |
|---|---|---|---|
| mapped file | 70.2 ms, 12.4 GB/s | 35.7 ms, 24.4 GB/s | 30.3 ms, 28.6 GB/s (again: 29.7 ms) |
| mapped with `MAP_POPULATE` | 70.3 ms | | 27.9 ms, 31.1 GB/s |
| anonymous copy, 4 KB pages | 73.0 ms | | 29.0 ms, 30.0 GB/s |
| anonymous copy, 2 MB pages (850 MB of `AnonHugePages`) | 72.5 ms | | 31.7 ms, 27.4 GB/s |

Processor time of the 4-thread read is 75 to 81 ms against 70 for one thread, so four
readers slow each other by about 10%: the bus is near its limit at 30 GB/s, and one core
alone cannot pull more than 12.4 GB/s.

The same bytes through ail-llm (`ail-llm walk`: every product of a token in pass order,
113 products, weights not in cache; "sum" is the sum over the products of each one's
fastest run in 8 walks, which leaves out most of what other programs took):

| threads | exact: products (sum), step | `--act 8`: products (sum), step |
|---|---|---|
| 1 | 411.7 ms, 414.3 ms | 259.2 ms (248.7, 249.8 in another run), 282.0 ms (257.7) |
| 2 | 238.2, 233.5 | 157.4, 155.6 |
| 3 | 176.8, 186.7 | 106.1, 128.3 |
| 4 | 155.5, 152.0 in that run; 120.3 to 126.5 and 144.1 to 151.3 in six quieter ones | 83.2, 100.9; 77.5 to 84.6 and 96.5 to 100.5 in six others |

Against the pure read: one thread 5.9 times (exact) and 3.7 times (`--act 8`) the read
time; four threads 4.2 and 2.7 times for the products, 5.0 and 3.3 times for a step. At 4
threads the walk pulls 7 GB/s (exact) and 11 GB/s (`--act 8`) of the 30 available.

Processor time for 3 walks and 7 steps: 4.23 s user at 1 thread, 4.96 s user and 0.31 s
system at 4 (wall 1.78 s, so a quarter of the four cores' time is asleep). Voluntary
context switches: 1 at one thread; 3,001, 6,023 and 9,246 at 2, 3 and 4 threads, that is
about 925 a token at 4 threads, 5.5 for each parallel region.

### Where one thread's time goes

`ail-llm shape`, one thread, in order, nanoseconds a row (fastest of 10 to 30 runs; five
sessions agree within 3%, the ranges are those sessions):

| matrix | kernel, 4 lanes (exact today) | kernel, 3 x 1 lane | kernel, 1 lane (`--act 8`) | fold alone | `rows4` exact | `rows4` exact, one-lane form | `rows4` `--act 8` |
|---|---|---|---|---|---|---|---|
| o, 1536 x 1536 (1 MB, in L2) | 227 to 240 | 189 to 196 | 62 to 63 | 50 to 53 | 329 to 371 | 268 to 279 | 143 to 152 |
| gate, 8960 x 1536 (7 MB) | 233 to 261 | 195 to 206 | 63 to 66 | 49 to 52 | 340 to 371 | 275 to 286 | 148 to 154 |
| down, 1536 x 8960 (7 MB) | 1355 to 1474 | 1227 to 1303 | 396 to 417 | 281 to 300 | 1895 to 2065 | 1699 to 1759 | 880 to 910 |
| head, first 8960 rows | 237 to 269 | 195 to 205 | 63 to 67 | 49 to 52 | 339 to 363 | 275 to 292 | 148 to 154 |
| head, all 151,936 rows (125 MB, not in cache) | 278 to 306 | 273 to 287 | 139 to 152 | 52 to 54 | 381 to 406 | 355 to 376 | 225 to 236 |

Reading it:

- A row of 768 bytes of weights is read from memory in 62 ns at the one-core rate. The
  one-lane kernel computes it in 63 ns in cache and takes 142 ns from memory: the two
  add up. The same holds for the whole row (`--act 8`: 149 in cache, 230 from memory).
  The compute does not hide the fetch.
- The fold (two table look-ups for the group's scale and bias, three multiplies, an add
  in a chain 24 long) costs 50 ns alone, which is the latency of the 24 dependent
  additions at 2.1 GHz, and 85 to 100 ns in place.
- A token has 1,004,928 row-equivalents of 1,536 columns. Exact, in cache: 240 ns kernel
  and 100 ns fold a row, 341 ms; measured walk 412 ms; the difference, 70 ms, is the pure
  read time of the file on one core. `--act 8`: 63 + 87 ns, 150 ms in cache, 259 ms
  measured.

Which kernels: the pinned AIL assembles `block_u4i8` for x86-64 with AVX2 only
(`compiler/x64/kernels.ail`: `vpmaddubsw`, `vpmaddwd`, xmm for 4 lanes, one ymm for 8, two
ymm for 16; a one-token kernel that takes 32 bytes of weights a step). There is no VNNI
or AVX-512 path and no run-time dispatch for it, although this processor has AVX-512
VNNI and AMX. The lane kernels take 4 bytes of weights a step (8 weights broadcast to
every lane), so a row of 1,536 columns is 192 steps for them and 24 steps for the
one-token kernel.

### What was tried against the memory share

| Tried | Result |
|---|---|
| 2 MB pages (anonymous copy, C) | 0% on a pure read at 1 and 4 threads. The guest's huge pages may not be huge on the host; on this box they are no lever. Cost would be 0.87 GB of private memory instead of shared page cache |
| `MAP_POPULATE` | within noise (27.9 against 29.7 to 30.3 ms); page faults are not the cost: 15,800 to 20,400 minor faults a process (fault-around), once |
| Reading ahead by hand: before each kernel call, read the first 2 or 4 cache lines of every 4 KiB page of the next call's rows (`AIL_LLM_TOUCH`) | one thread, `--act 8`: products 248.7 to 241.9 and 249.8 to 242.7 ms (2.8% both times); the head alone 236 to 235 and 233 ns a row; 4 threads: 79.4, 87.8, 100.0 against 78.8, 97.4, 81.6 (2 lines) and 77.3, 99.3, 79.8 (4 lines) ms: noise. Not kept |
| File order and interleaving | section 2: 0% |
| `fs.map` options | std has none (kksimp/ail#1645 asks for advise and lock) |
| NUMA, affinity | one node; std has no call to pin a thread. `taskset` from outside works, since the pool sizes itself by `sched_getaffinity` |

So on this box the memory share (17% exact, about 35% `--act 8`, one thread) is not
reachable from ail-llm's side. What would reach it is in the kernel: software prefetch
inside the row loop (proposed issue A below).

## 2. Layout experiments

`tools/layout/repack.py SRC DST blk` writes a file that is a pure function of the model:
matrices in pass order (q, k, v, o, gate, up, down for each layer, then the head), each
as blocks of B rows: the B rows' weights, then their scales, then their biases
(`NAME.packed`, B = the rows of one exact kernel call: 16 for 1,536 columns, 2 for
8,960). One kernel call then reads one contiguous range instead of three streams.
`order` writes the same tensors in pass order only. The original file holds the layers in
reverse order with the tensors of a layer scattered.

Equality: the experiment's checksum of three steps' hidden states, of one pass of three
tokens and of the logits is the same text for the original and the packed file, with and
without the one-lane form (`hidden 1339.2286873578823 logits -1513078.3591174167`,
argmax 455) and with `--act 8` (`hidden 977.5755385826446 logits -1526864.8236850826`).

Products of a token, sum of fastest, ms, 4 threads, A, B, C alternated three times in
one locked run (two runs):

| | exact | `--act 8` |
|---|---|---|
| original | 123.2, 120.3, 125.4 | 82.4, 78.2, 79.4 |
| plain copy of the file (control: new pages in the cache) | 122.6, 124.1, 121.8 | 77.5, 79.8, 83.7 |
| block-interleaved, pass order | 132.5, 125.0, 122.9 | 78.4, 87.2, 83.7 |
| original (second run) | 123.4, 120.7, 122.8 | 84.6, 92.5, 80.8 |
| pass order only | 127.9, 128.9, 127.1 | 81.1, 80.8, 81.1 |
| block-interleaved, pass order (second run) | 122.0, 129.1, 132.3 | 91.9, 84.8, 79.5 |

Steps in the same runs: original 147.4, 149.2, 144.1, 164.2, 156.0, 155.5; copy 150.6,
142.4, 148.5; interleaved 149.1, 144.8, 146.1, 146.5, 158.3, 166.9; order 143.3, 153.0,
150.7 ms. (An earlier run of `kernels` had the packed file 4 to 9% ahead on a step; the
controlled runs do not repeat it.)

Verdict: 0% +- 3% for interleaving and for order, in the real AIL path with its separate
fold. Three streams a thread are well inside what the hardware follows, and the scales
and biases are 11% of the bytes. A re-packed cache file would also cost 0.87 GB of disk
and a second copy in the page cache. **Rejected.**

Not built, with reasons:

- *Row blocks sized to L2.* The rows of a kernel call already fit the first-level cache
  (12 to 50 KB); a parallel step is 128 rows (98 KB). There is no second pass over a
  block that a larger one would serve, except the one-lane form's three passes, which
  stay inside one call.
- *q, k, v stacked; gate and up side by side.* The products that share an input already
  run in one region over stacked rows (`stack_rows`). Interleaving gate and up by row in
  the file changes nothing for the walk (above). Interleaving them in the *schedule* is
  idea 3 of the ranked list.

## 3. Thread shape

Regions: `AIL_PAR_LOG=1` over 8 steps prints 1,349 lines, 169 a token: for each layer
q,k,v (16 iterations), o (12), gate and up (140), SwiGLU (8), packing the 8,960 inputs of
down (4), down (12); and the head (1,187). Every region uses 4 of 4 workers; the runtime
cuts a region into at most 16 chunks claimed from a counter, the calling thread works
too, and idle workers spin briefly before they sleep (`compiler/rt/native/task.ail`).
Past 128 positions attention adds a region a layer (197).

| Rows a parallel step (`AIL_LLM_ROWS`) | exact: products, step (two rounds) | `--act 8` |
|---|---|---|
| 32 | 138.4, 176.0; 142.1, 179.7 | |
| 64 | 139.4, 171.7; 135.2, 160.5 | 88.6, 104.7 |
| 128 (now) | 126.5, 151.3; 135.1, 146.2 | 80.7, 106.3 |
| 256 | 137.3, 154.2; 137.4, 155.8 | 87.1, 106.5 |
| 512 | 134.8, 157.8; 127.9, 163.6 | 84.2, 106.7 |
| 2048 | 225.2, 254.7; 227.9, 243.3 (q,k,v, o and down become one or two iterations) | 143.4, 167.4 |

128 stays. Larger steps starve the products of 1,536 rows (down: 31 to 38 ms at 256).

| Other | Result |
|---|---|
| SwiGLU in order instead of 8 parts on the pool (`AIL_LLM_SWIG=1`) | step 155.1, 145.5 against 154.7, 156.6 ms: nothing |
| `AIL_PAR_CLASSES=1` (the pool learns a worker count per site) | products 127.3, step 153.1: level |
| threads 1 to 4 | table in section 1: 1.73, 2.33, 2.65 to 3.3 times for the products; a step 2.7 to 2.9 times |

What a step loses to hand-offs: at one thread a step is 3 to 6 ms longer than its
products (attention, SwiGLU, norms, packing); at 4 threads it is 20 to 25 ms longer
(144 to 150 against 120 to 126). In the walk the regions follow each other at once and
the workers are still spinning; in a step, 60 to 150 us of work in order sits between
them (attention, packing, list copies), the workers go to sleep, and each region starts
with wake-ups (5.5 sleeps a region). On a virtual machine a wake-up is expensive. That is
about 15% of a step here and it is the runtime's (kksimp/ail#1631, #1641, #1648; proposed
issue C adds numbers). What std offers: `AIL_THREADS` (worker count), `AIL_PAR_CLASSES`,
`AIL_PAR_LOG`; no way to pin, to name a core class per region, to size chunks, or to keep
workers awake across a known sequence of regions.

The owner's M2 (4 fast and 4 slow cores) was not measured here. What this box adds to
that question: the small regions (q,k,v at 0.7 ms and o at 0.5 ms in order) are where
extra threads cost more than they give, and 113 of the 169 regions are that small or
smaller.

## 4. Built: the one-lane form of an exact one-token product

Today one exact token is three digit planes in the four-lane kernel (xmm, 4 bytes of
weights a step, 192 steps a row, one lane idle). The one-token kernel takes 32 bytes a
step and costs 63 ns a row, so three passes of it over the same 16 or so rows (12 KB,
in the first-level cache after the first pass) cost 190 ns against 230 to 240, and the
fold reads three lists instead of three lanes of one.

- `QLin.one_lane` (default false), `Planes.xp` (the three planes one by one),
  `pack_planes(x, group, one_lane)`, the branch at the top of `rows4`, and
  `one_lane_wins`: at load both forms are timed over 256 rows of layer 0's o matrix,
  six times each, under a millisecond in all, and the faster is used for every MLX
  4-bit matrix. `AIL_LLM_ONE_LANE=0` or `=1` fixes the choice. `ail-llm kernels` prints
  which form is in use.
- Bits: each plane's group sum is the same exact integer from either kernel
  (type.bytes.24: equal to `dot_u4i8` for that token's activations), the three are
  combined by the same `s0 + (s1 << 8) + (s2 << 16)`, and the float chain is the same
  expression. Unit test `one_lane_matches_four_lanes` (below and above the size that is
  packed in parts, alone and stacked).
- Multi-token passes (`matvecs_k`), `--act 8`, prefill and GGUF models are untouched.

Results are in section 7.

Tried on the same idea and not kept: all passes of several tokens as one-lane calls
(`AIL_LLM_SPLIT=16`). Exact: 2 tokens 270 and 313 ms against 220 and 220; 5 tokens 710
and 593 against 307 and 338: worse, the lane kernels win as soon as their lanes are
used. `--act 8`: 2 tokens 191 and 215 against 206 and 231, 3 tokens 231 and 238 against
232 and 289, 4 tokens 289 and 278 against 267 and 279, more tokens worse: a gain only
at 2 and 3 tokens, inside the noise of this box.

## 4b. Built: the fold of a pass of two tokens

`rows4_k` folds a group for every token through a loop over a list of sums. For two
tokens two sums in registers run the same chains (the same expression a token, so the
same bits). Measured with the knob `AIL_LLM_UN` of `tools/layout/fold.patch` (0: the
list loop; 2: tokens two at a time; 1: one at a time), `ksteps`, a pass of 2 in ms:

| | list loop | two at a time | one at a time |
|---|---|---|---|
| exact, 1 thread (one reading) | 689.5 | 506.1 | |
| `--act 8`, 1 thread (one reading) | 644.5 | 505.5 | |
| exact, 4 threads, two rounds | 251.0, 216.8 | 233.3, 176.8 | 192.0, 213.3 |
| `--act 8`, 4 threads, two rounds | 214.8, 202.4 | 227.0, 177.1 | 187.0, 184.0 |

So a pass of 2 falls from about 2.0 to 1.5 steps exact and from 2.9 to 2.3 with
`--act 8` on one thread (22 to 27%), and in three of four 4-thread pairs. Walking the
groups again for each pair loses from 3 tokens on (one thread, exact, 3 to 5 tokens:
772.9, 856.7, 876.5 against 804.9, 819.4, 976.6 ms; `--act 8`, 16 tokens: 1,923 against
2,392 ms), so only the pass of exactly two tokens takes the new fold (the `nt == 2`
branch of `rows4_k`). Unit test `tokens_in_a_pass_match_one_token` (2, 3 and 5 tokens,
both modes; `ail test`: 31 passed).

The built form against the commit before it (`blocks`, fastest of 2, 4 threads, one
locked run): a pass of 2 exact 221.8 to 190.1 ms, `--act 8` 209.8 to 199.0 ms. Gate with
it: `tools/samebits.py` every line "same bits" or "same tokens"; `blocks` in both modes
"steps_hidden equals step_hidden: true" and "heads_logits equals head_logits: true"; the
80-token `ids` line has the MD5 of section 7 with and without lookup drafts, exact and
`--act 8` (which chose the same tokens on this prompt).

## 5. Lane budget

`ail-llm ksteps`: one pass of k tokens (`steps_hidden`) against one step
(`step_hidden`), fastest of 3, 4 threads, two rounds in one locked run (step 141.7 and
141.6 ms exact, 95.9 and 98.3 ms `--act 8`):

| k | exact, ms | exact, steps | `--act 8`, ms | `--act 8`, steps |
|---|---|---|---|---|
| 1 | 130.5, 148.3 | 0.92, 1.04 | 112.0, 93.0 | 1.16, 0.94 |
| 2 | 219.7, 220.0 | 1.54, 1.55 | 206.2, 231.0 | 2.15, 2.34 |
| 3 | 284.9, 294.5 | 2.01, 2.07 | 232.1, 289.4 | 2.42, 2.94 |
| 4 | 314.5, 304.8 | 2.21, 2.15 | 266.6, 279.4 | 2.78, 2.84 |
| 5 | 306.7, 338.0 | 2.16, 2.38 | 310.8, 319.7 | 3.24, 3.25 |
| 6 | | | 333.8, 340.0 | 3.48, 3.45 |
| 7 | | | 377.0, 377.4 | 3.93, 3.83 |
| 8 | | | 426.3, 387.1 | 4.44, 3.93 |
| 9 | | | 469.1, 467.5 | 4.89, 4.75 |
| 10 | | | 460.4, 521.9 | 4.80, 5.30 |
| 12 | | | 546.9, 576.1 | 5.70, 5.86 |
| 14 | | | 656.0, 672.3 | 6.84, 6.83 |
| 16 | | | 702.5, 749.8 | 7.32, 7.62 |

(11, 13 and 15: 527.4/534.8, 593.0/655.8, 688.7/693.0 ms.) One-thread readings are in
section 7.

These readings are from before section 4b; with it a pass of 2 costs about 1.3 to 1.5
steps exact and 1.9 to 2.3 with `--act 8`, and the thresholds for k = 2 below fall to
about p > 0.4 exact, while `--act 8` still cannot gain from a pass of 2.

**Exact.** The cost follows the kernel's widths: 1 token is 3 lanes in the 4-lane
kernel (xmm), 2 tokens are 6 lanes in the 8-lane kernel (one ymm), 3 to 5 tokens are 9,
12, 15 lanes in the 16-lane kernel (two ymm). Entering a wider kernel costs about half a
step; inside the 16-lane kernel a token more costs 10 to 15% of a step. The knee is
k = 5: 2.2 to 2.4 steps for 5 tokens, 0.45 of a step a token. With a draft accepted
token by token with probability p, a pass of k yields `1 + p + ... + p^(k-1)` tokens:

| k | cost, steps | pays (more tokens a step than plain steps) when |
|---|---|---|
| 2 | 1.55 | p > 0.55 |
| 3 | 2.05 | p > 0.64 |
| 5 | 2.3 | p > 0.52 |

So in exact mode a draft should fill the five places or not start: 5 is the cheapest to
justify and the best when it pays (p = 0.94: 4.45 tokens for 2.3 steps, 1.9 a step).

**`--act 8`.** One token runs in the one-token kernel (63 ns a row) and its fold is two
scalars a group; two tokens leave both: the 4-lane kernel (230 ns a row) and the general
fold of `rows4_k`. So the second token costs 1.15 to 1.35 steps. After that each token
costs 0.3 to 0.4 of a step up to 16; the per-token cost is 0.70 of a step at 4 tokens,
0.49 to 0.55 at 8, 0.46 to 0.48 at 16: flat from 8. There is no knee. A pass of 2 can
never pay (it costs more than two steps); 4 pays above p = 0.78, 8 above 0.80, 16 above
0.87. In this mode a drafted pass needs a far better draft than in exact mode, and the
best size is 8.

## 6. What would make an extra token cost 16 to 20%

That figure is the C study's, measured where the kernel is at the memory wall, so the
weights' fetch is the cost and the lanes are free. Here the fetch is 17 to 35% of one
thread's time, so today most of a token's cost is its own arithmetic and a second token
must pay it again. An extra token would cost a fifth when:

1. **A lane costs only its multiply-add** (kernel; proposed issue B). The lane kernels
   unpack 8 weights a step and broadcast them, 192 steps a row whatever the lanes hold.
   A kernel that unpacks 64 weights a step once and multiplies them with each token's
   own 64 activations (tokens one after the other in `xt`, as three one-lane calls do
   now, but with one load and one nibble split) has 24 steps a row and two multiply-adds
   a token and step. From the measured 63 ns for one lane (of which the load, the split
   and the group's horizontal sum are shared or once a group) a second and third lane
   should cost 15 to 25 ns each: exact one token about 110 ns instead of 190 to 240, and
   a second `--act 8` token about +20 ns on 63.
2. **The fold is not paid in AIL per token** (kksimp/ail issue 1687 asks for a kernel
   that applies the group scales). At 85 to 100 ns a row and token the fold alone is more
   than a whole one-lane kernel pass, and it is bound by a chain of 24 additions a row.
   A kernel that folds four rows side by side in one vector register runs four chains
   for the price of one.
3. **What is outside the products is shared or small**: packing (25 us for 1,536 inputs,
   90 to 150 us for 8,960, per token and layer), attention, SwiGLU, and in `matvecs_k`
   the copy of every product's result into one list a token on the calling thread.
   About 5 to 8% of a step a token today.
4. **The memory share is hidden by prefetch** (proposed issue A), so that it is the same
   one read however many tokens ride on it.

With 1 and 2 the estimate for this box is: exact 1 token about 60% of today's step, each
further token +35 to 40% of that; `--act 8` each further token +30%; with 4 as well,
+20%.

## 7. Ranked list

| # | Change | Kind | Gain here | Status |
|---|---|---|---|---|
| 1 | One-lane form of exact one-token products, chosen by a timing at load | ail-llm, same bits | 18% of a row in cache; 15% of one thread's product time; 3 to 5% of a step at 4 threads | **built on this branch** |
| 1b | Two sums in registers for a pass of two tokens | ail-llm, same bits | a pass of 2: 22 to 27% on one thread (2.0 to 1.5 steps exact, 2.9 to 2.3 `--act 8`) | **built on this branch** |
| 2 | Draft policy from the measured budget: exact fills 5 or does not draft; `--act 8` never passes 2, prefers 8, and needs p > 0.8 | ail-llm, same bits | exact at p = 0.94: 1.9 tokens a step at k = 5 against 1.4 at k = 3 | numbers handed to the drafts lane; not built |
| 3 | gate, up, SwiGLU and the packing of down's input as one region (each parallel step computes the same rows of gate and of up, applies SwiGLU and packs whole groups) | ail-llm, same bits | 56 of 169 regions a token; estimate 2 to 4% of a step at 4 threads (two regions of 70 to 150 us a layer), more where wake-ups are dear | not built: under this box's noise |
| 4 | Kernel: prefetch inside the row loop | AIL (issue A) | up to the memory share: 17% exact, about 35% `--act 8` on one thread; unknown at 4 | proposed |
| 5 | Kernel: tokens one after the other, 64 weights a step | AIL (issue B) | exact one token about 2 times in the kernel; second `--act 8` token from +115% to about +30% | proposed |
| 6 | Runtime: workers stay awake across a step's regions | AIL (issue C) | up to 15% of a step at 4 threads here | proposed, adds to #1631 |
| 7 | Re-packed file (interleaved or pass order) | ail-llm | 0% +- 3% | rejected |
| 8 | 2 MB pages, populate, page touching | ail-llm or std | 0%, 0%, 0 to 3% | rejected on this box |
| 9 | Other row steps, SwiGLU in order, `AIL_PAR_CLASSES` | ail-llm | none | rejected |
| 10 | Every multi-token pass as one-lane calls | ail-llm | worse for exact; level for `--act 8` at 2 and 3 tokens | rejected |

### Results for the built change (item 1)

Gate: `tools/samebits.py` with the form forced on, forced off and timed: every line
"same bits" or "same tokens", and "this machine against tools/samebits.expect: same
bits" three times. `ail test`: 30 passed (29 before, plus `one_lane_matches_four_lanes`).
`ail-llm blocks` with the form on: "steps_hidden equals step_hidden: true",
"heads_logits equals head_logits: true".

Tokens: a 105-token edit prompt, 80 tokens, `--chat`: the `ids` line has the same MD5
(d5b9bc91...) for the form off and on with `--no-lookup` (twice each) and for the timed
choice with lookup drafts on. The timing at load chose the one-lane form on this box.

| A/B in one locked run (off, on, off, on; then timed) | off | on |
|---|---|---|
| one thread, in order, ns a row (five sessions) | 329 to 371 | 268 to 286 |
| the head from memory, one thread, ns a row | 381 to 406 | 355 to 376 |
| products of a token, sum of fastest, 4 threads (`walk`, three rounds) | 124.5, 132.1, 128.6 ms | 118.2, 127.1, 127.9 ms |
| a step in those rounds | 152.3, 149.5, 157.8 ms | 144.2, 150.4, 150.1 ms |
| `kernels`, every layer in turn | 146, 156 ms | 139, 132 ms (timed: 141) |
| `kernels`, a whole step | 146.6, 146.4 ms | 141.6, 147.3 ms (timed: 141.5) |
| decode of the 80 tokens (105-token prompt) | 5.67, 5.80 tok/s | 6.06, 5.75 tok/s |
| earlier run, steps | 182.7, 179.7 ms | 170.3, 167.0 ms |

Firm: 18% of a row in cache and 6% of a row from memory on one thread. Weak: 0 to 7% of
a step at 4 threads, 3 to 5% typical. The gain is smaller from memory because the faster
kernel waits longer for its bytes (section 1).

### One thread: the cost of a pass (the kernels of the lane's base commit)

Exact, step 358.7 ms: k = 1 to 5: 359.5, 598.6, 794.8, 835.7, 998.8 ms, that is 1.00,
1.67, 2.22, 2.33, 2.78 steps (fastest of 2). `--act 8`, one reading each, a pass of one
246.2 ms: k = 2 to 16: 559.5, 636.2, 718.9, 848.7, 891.4, 1008.4, 1020.4, 1187.3, 1396.3,
1463.4, 1604.4, 1787.2, 1658.2, 1772.8, 1847.9 ms, that is 2.27, 2.58, 2.92, 3.45, 3.62,
4.10, 4.14, 4.82, 5.67, 5.94, 6.52, 7.26, 6.73, 7.20, 7.51 passes of one. The shape is
the 4-thread one: exact pays at the kernel widths, `--act 8` pays more than a step for
the second token and about a third of a step for each one after.

## 8. Proposed AIL issues

### A. `block_u4i8` (and the GGUF block kernels): prefetch in the row loop

On x86-64 (Sapphire Rapids under KVM, one thread) the one-token kernel takes 63 ns for a
row of 768 bytes in cache and 142 ns when the rows come from memory (125 MB matrix); a
pure read of those bytes takes 62 ns (12.4 GB/s). The four-lane kernel: 240 against 285.
A whole token of the 0.87 GB model: 341 ms of compute in cache, 412 ms measured, and the
70 ms between is the pure read time of the file. So the fetch is added to the compute
instead of overlapping it, which costs 17% of an exact token and about 35% with 8-bit
activations. From the caller's side nothing helps: 2 MB pages 0%, populate 0%, reading
the first lines of the next call's pages 0 to 3%, file layout 0%. Ask: `prefetcht0` a
fixed distance ahead (to be tuned, 512 bytes to 4 KiB, across page ends) in the row
loops of `rt.vec_blk_u4i8_*` and the Q4_0/Q8_0/Q4_K block kernels, or a
`bytes.prefetch(at, n)` the caller can place. Acceptance: the head (151,936 rows) at one
thread within 15% of its in-cache time a row; same sums.

### B. `block_u4i8`: a layout with the tokens one after the other, 64 weights a step

The 4, 8 and 16 lane kernels broadcast 4 bytes of weights a step. A row of 1,536
columns is 192 steps (230 to 240 ns with 4 lanes on xmm) where the one-token kernel takes
24 steps (63 ns). Consequences measured in ail-llm: one exact token (three digit planes)
is faster as three one-token calls (190 ns) than as one 4-lane call; a second token with
8-bit activations costs 1.15 to 1.35 whole steps because it leaves the one-token
kernel; five exact tokens cost 2.2 to 2.4 steps. Ask: for `xt` of t tokens laid one
after the other (the layout `block_i8` already gives for t = 1), a kernel that loads
and splits 32 bytes of weights once a step and runs `vpmaddubsw`, `vpmaddwd` against
each token's 64 activations, keeping one accumulator a token, with the group's reduction
once a group for all tokens; t from 1 to at least 6. With AVX-512 VNNI where the
processor has it (`vpdpbusd` on zmm, same integers), chosen at run time (ADR 0005).
Acceptance: t tokens cost at most `1 + 0.35 (t - 1)` times one token a row in cache;
sums equal to `dot_u4i8`.

### C. `par`: a step of a model is 169 small regions with work in order between them

Numbers for kksimp/ail#1631, #1641 and #1648 from a real decode (4 threads, 4 cores,
KVM): 169 regions a token (iterations 16, 12, 140, 8, 4, 12 a layer and 1,187 once),
925 voluntary context switches a token (5.5 a region), a quarter of the cores' time
asleep, and a step 20 to 25 ms longer than the sum of its regions timed back to back
(144 to 150 against 120 to 126 ms), where one thread shows 3 to 6 ms. Between two regions
the calling thread works 25 to 150 us in order (packing, attention, list copies), which
is longer than the spin. Asks: (1) a spin long enough to bridge such gaps while a
program keeps starting regions (bounded, for example by the mean gap learned for the
site); (2) `par.hold { ... }` or an equivalent: the caller declares a run of regions and
the workers stay awake inside it; (3) a way to pin workers or to state that the caller
should not be woken by futex for each finished chunk; (4) the chunk count as a hint at the
site (16 chunks for a region of 0.5 ms is 30 us a chunk).

### D. Small ones

- `fs.map` options (adds to #1645): measured here, `MAP_POPULATE` and 2 MB pages give
  nothing for a warm sequential read under KVM; the request stands for cold starts and
  bare metal only.
- A processor-time clock (`time.thread_cpu_ns()`, `time.process_cpu_ns()`) and the count
  of context switches: on a shared machine wall time cannot tell kernel work from
  waiting; this study had to wrap runs in a Python `getrusage`.
- A region inside a `par` element may not read the environment (conc.par.12, correct);
  a cheap process-wide constant read once (`const X = env...` at start) would let
  experiments switch forms without threading a flag through every structure.

## 9. Not tested

- Anything on the Mac or ARM64: the one-lane form is chosen by timing there, but its
  gain or loss is unmeasured; the M2's two core classes and its 16 KiB pages were not
  examined.
- `tools/check.sh` against the NumPy reference was not run (the box was shared; it needs
  minutes of all cores). The evidence for equal bits is in section 7.
- Idea 3 (one region for gate, up, SwiGLU and packing) and the draft policy were not
  built.
- Cold-cache behaviour, GGUF files, 8-bit MLX files, prefill.
- The kernels of 8 and 16 lanes alone (only whole passes were timed).
