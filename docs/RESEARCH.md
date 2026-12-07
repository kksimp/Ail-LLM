# Research round, 2026-11-28: any model, fastest, smallest

Five research lanes (CPU kernels, memory, exact shortcuts, GPU, any model) worked from the
owner's direction: run any model better than other runners do, tokens per second first,
memory second, no tricks tied to one model, opt-in modes welcome, shortcuts wanted when the
output stays identical. This file is what they found, what was built from it, and what is
next. [EDGE.md](EDGE.md) holds the first 13 ideas and their status; [notes/gaps.md](../notes/gaps.md)
the kernel-level gaps.

Measured means on the cloud container (4 Xeon cores, shared, so timings are good to about
15%) with the synthetic model of `tools/synth_model.py`. Nothing ran on the Mac, on ARM64
or on a GPU; those numbers are estimates and say so. Prior art is from memory unless
"checked".

Exactness classes: **(a)** the same bits as today's computation; **(b)** the same tokens;
**(c)** approximate, so an opt-in mode; **(r)** a new reference: the numbers change once,
`tools/ref` with them, and are then again the same bits on every machine and path.

## Built in this round

| What | Class | Result | Where |
|---|---|---|---|
| Same-bits test | - | block path, one-token path, a prefix file and drafts give recorded hashes; equal on the pinned AIL and AIL main, 1 and 4 threads | `./run.sh samebits` |
| Prefix caches in files | a | 220-token prompt, 200 from a file: first token 2.6 s against 14.5 s | `--save-cache`, `--load-cache`, `serve --prefix` |
| Exact speculation | a, greedy and seeded sampling | 100 tokens with a right draft 12.6 s against 30.9 s; half-right 25.2 s; same tokens | `--draft`, `--lookup` |
| No head for fed tokens that are not last | a | 13% of each such token | `feed`, stepwise |
| Greedy memo in the engine | a | a request that types through the last answer: 0 ms for the remembered tokens | `Engine.complete` |

## The frame: what bounds speed

- **Decode is bound by reading the weights.** Each token reads the whole file once
  (0.87 GB for the 1.5B coder model at 4 bits). On an M2 (100 GB/s) that is about 98
  tok/s for any runner; another runner's published 7B figures already sit at 83 to 90% of
  the bus (checked). Nobody wins decode by a better kernel alone once at the bus: only by
  reading fewer bytes (a head restricted to legal tokens) or by getting several tokens out
  of one pass (drafts verified in a block, several sequences in a block).
- **Prefill is bound by arithmetic.** The same published figures scale to 500 to 800 tok/s
  for the 1.5B model on the M2's GPU.
- **On the CPU today ail-llm is 6x under the hardware** (3.1 against 20 to 30 GMAC/s a
  core), and that gap is AIL kernel work (kksimp/ail#1629, #1647).
- **There is no exact shortcut inside a weight product.** Bounds that drop dimensions are
  about sqrt(1536) = 39 times looser than the typical sum, while the best logit sits only
  6 to 10 sigma above the rest (synthetic hidden states). Lookup tables measured 3.1 to
  3.6 GMAC/s, 6 to 8x behind SIMD. The exact wins are around the products.

## 0. CPU kernels: the wall, and tokens per pass

C measurements on the cloud cores (a Sapphire Rapids Xeon; shared, so 4-core numbers are
good to about 20%). Nothing on ARM64.

**Decode is bound by memory as soon as the kernel is a plain AVX2 one.**

| | 1 core | 4 cores |
|---|---|---|
| Pure read of 1 GB (the ceiling) | 11 to 15 GB/s | 42 to 55 GB/s when quiet |
| Exact 4-bit kernel, matrix in L3 | 34 to 38 GMAC/s | 110 to 130 |
| The same kernel walking 805 MB (one token of the 1.5B model) | 13 to 17 GMAC/s | 50 to 60 GMAC/s = 28 to 34 GB/s |

That is 29 to 34 tok/s on these 4 cores against 4.75 today, and AVX2, AVX-VNNI 256 and
AVX-512 VNNI land within 10 to 20% of each other there. Any runner with a decent kernel
sits at the same wall. Past it there are two ways: read fewer bytes, or get more tokens out
of each pass.

**Tokens per pass is the lever.** The cores are 2 to 3 times faster than the memory
feeding them, so more tokens through the same pass are nearly free:

| Tokens a pass | 1 | 2 | 3 | 4 | 8 |
|---|---|---|---|---|---|
| ms a pass | 28.6 | 33.2 | 36.5 | 44.1 | 70.4 |
| ms a token | 28.6 | 16.6 | 12.2 | 11.0 | 8.8 |

A second token costs 16%. So with the integer kernel, a draft of k tokens costs about
`1 + 0.2 (k - 1)` token-times, speculation pays from about 20% acceptance and from blocks
of 2 (today: from about 14 accepted of 32), and two requests decoded together cost little
more than one. With integer sums a token in a block is the token alone, bit for bit. This
is where ail-llm can be faster than a runner that sits at the same wall: its drafts and
batches are exact, so they can be on by default.

- **Exact group sums are free at the wall.** Reducing to one integer per group costs 13 to
  22% in cache and nothing on the whole-model walk, and makes x86-64 and ARM64 agree by
  construction. The float-lane kernel of `tools/ceiling` is not ISA-independent and no
  cheaper: dropped as the target.
- **Block kernel with tokens in the lanes** (weights broadcast, no repack, no reduction):
  190 to 216 GMAC/s on 4 cores with AVX-512 VNNI, 138 to 163 with AVX2, 460 to 700 with
  AMX, against 80 to 87 for an f32 block and 10.8 for `group4` today. Prefill by kernel
  rate: 16 to about 80 tok/s on AVX2 (kksimp/ail#1653).
- **Activation precision by byte planes.** 16 bits costs 13 to 20% in cache and 5 to 15%
  on the walk; three planes would reproduce today's `pack_x` sums bit for bit, which makes
  the new kernel class (a) against the current reference (not measured). Float activations
  are 2.6x slower on the walk.
- **The pool.** A sleeping pool loses 20 to 45 us a region: 0.73x at 16 us and 1.2x at
  78 us, where spinning gives 2.8x and 3.6x. Spin about 200 us then sleep, let the caller
  work, set the chunk count from the region's learned cost (numbers on kksimp/ail#1631).
- **Zero skipping** as a kernel: the exact column-major form is 1.5 to 1.7x dearer per
  multiply, so it wins above about 40% zeros in cache and above about 0 to 20% at the wall,
  and needs a column-major copy of `down`. The real sparsity decides.
- Rejected with measurements: AVX-512 width for decode, rows sharing activation loads, a
  row-interleaved repack (0% on the walk, and it ends the 5 ms mapped load), prefetch. Huge
  pages gave at most 5 to 8%.

## 1. Any model: one normal form for every quantized format

Checked against the `gguf` package (16 formats rebuilt from layout tables, 9.3 M random
weights, 0 mismatches; six IQ formats by an integrality check only): every quantized format
in GGUF and MLX is

```
w[i] = d * sc[j] * (u[i] - z) - dmin * mn[j]
```

with `u` an integer code of at most 8 bits, `sc` and `mn` integer sub-scales, and one or
two floats per block. With activations quantized to `i8` per block, a row's block is an
exact integer sum, and the only float step is one multiply-add per block:

```
I[j] = sum of u[i] * xq[i]            the kernel: unsigned byte times signed byte
S[j] = sum of xq[i]                   once per input, shared by every row
y   += dx * (d * sum(sc[j] * (I[j] - z * S[j])) - dmin * sum(mn[j] * S[j]))
```

A format differs only in a 2 to 6 instruction unpack of 32 codes. One C kernel with
per-shape unpackers, one core, 8960 x 1536:

| Shape | GMAC/s |
|---|---|
| MLX 4-bit, group 64 | 24.8 to 26.3 |
| Q4_0, full integer sum per block, 8 rows reduced together | 20.1 to 23.0 |
| Q4_0, one horizontal sum per 32-weight block | 10.3 to 11.4 |
| Q4_K (integer sub-scales ride in the multiply) | 24.8 to 29.1 |
| Q5_K | 19.5 to 21.4 |
| Q6_K | 14.0 to 18.3 |
| Q8_0 | 13.7 to 19.2 |
| `row4` today | 3.1 |

Decisions this suggests (r, to be confirmed on the real model):

- **Definition A.** A row's value is the float chain over blocks, in order, of
  `d * I` with the full integer `I`. It is the obvious scalar loop, has no vector width in
  it, is what a GPU thread computes, and the 8-rows-at-once reduction equals it bit for bit
  (0 of 8,960 rows differ). The lane-ordered alternative is 10 to 23% faster and writes
  AVX2's shape into the model's meaning: rejected.
- **Quantized prefill uses the integer kernel**, not a dequantize-to-f32 `matmul`
  (kksimp/ail#1630 stays for plain float tensors). Then decode and prefill compute the same
  integers and "a token alone equals a token in a block" holds for every format by
  construction.
- **Activations: `i8` per block** (`dx = max|x| / 127`), which is what the runners being
  raced do, replacing `pack_x`'s 21 bits. Experiment on the real model: greedy tokens and
  perplexity on the check prompts at 8 and 16 bits against today's reference. Under 1% of
  tokens changed with top-two margins under 0.1: 8 bits is the default and 16 an opt-in.
- **Architecture.** Shapes come from the tensors; the config supplies only what tensors
  cannot say. Products that share an input are one group (q, k, v; gate, up; fused tensors;
  a router's chosen experts). The graph must parameterise: norm kind and placement, heads
  and KV heads with `head_dim` not always `dim / heads`, q/k norm, rope layout and theta
  (per layer in some families), a window per layer, soft caps, gated or plain or expert
  feed-forward, activation, embedding scale and tying, and a mixer/memory split for state
  models (no KV cache; `truncate` must return the position it could restore).
- **Tests with no download.** Tiny models need dim 256 for the K, IQ and TQ formats (rows
  are a multiple of 256). The layout oracle is the normal form against the `gguf` package;
  the kernel oracle is definition A in NumPy with int64 sums and a float32 chain in a
  Python loop (NumPy's own `sum` is pairwise).

Two corrections to [PLAN.md](PLAN.md): the dim-64 tiny models, and L10's "context shift
keeps greedy output equal to a recomputed context", which cannot hold (the kept positions'
keys and values were computed while the dropped tokens were visible). The exact options
are to recompute or to keep a prefix cache of the kept part.

Needs from AIL: byte-lane operations or a declarative block dot (kksimp/ail#1647), so the
kernel is AIL code for all formats rather than a std function per format.

## 2. Memory

The "half the RAM" mode exists, but it is not a recoding of the weights. At editor context
lengths it is the KV cache and the collector's heap, and it costs no speed.

| # | Idea | Class | Gain | Speed cost | Needs |
|---|---|---|---|---|---|
| 1 | Scalar lists not scanned by the collector, bounded headroom | a | 258 MB of live `List[float]` costs 870 MB resident, 306 MB as `bytes` (measured); a 4,096-position cache can hold 1.6 GB | none | kksimp/ail#1644 |
| 2 | KV cache in f16 | r | 4x: 115 KB to 29 KB a position; a 7B model at 32k context 7.5 GB to 1.9 GB. **Built and the default since 2026-11-28** (`--kv f64` is the exact mode): a five-request serve session ends at 205 MB of heap instead of 824 MB; on the real 1.5B model 12 of 12 greedy outputs are token-identical | none measured | AIL's `push_f16_le` and `dot_f16_le` (kksimp/ail#1633, ADR 1331); docs/USAGE.md, "The KV cache is half precision" |
| 3 | Every saved cache is a mapped file named by a hash chain of weights and ids | a | saved caches leave the heap (up to 470 MB), are shared between processes, survive restarts, and are dropped free under memory pressure | none until pages are dropped | kksimp/ail#1645; the file format of `kvfile.ail` is the first half |
| 4 | Reused prefill buffers | a | heap 196 MB to about 30 MB; 70 collections per 200 tokens to about none | negative (8.4% of prefill waits on the allocator) | ail-llm, or kksimp/ail#1642 |
| 5 | No second copy of the weights for the GPU | a | 0.87 GB; 4.3 GB for a 7B, which otherwise cannot run on 8 GB | none | kksimp/ail#1623, #1651 |
| 6 | `--mem-budget`: a pinned set of layers plus a streamed tail | a, opt-in | a model one size too large runs at all | passes per second at most disk rate / unpinned bytes | kksimp/ail#1645 |
| 7 | 8-bit KV cache | c, opt-in | 8x against today | none | a quality measurement |

Idea 6, measured on Linux (829 MB file, 500 MB limit): plain mmap reads 828 MB a pass;
with the first 416 MB locked, 412 MB a pass and 1.7x faster; `madvise` on the tail does
not help. Estimate for a 7B model on the 8 GB Mac with a 3 GB weights budget: 1.2 to 2.3
passes a second against 0.35 to 0.7 under system paging. A pass is not a token: the prompt
goes 128 tokens a pass and drafts make decode several tokens a pass, with identical
output. That pairing is the part no runner has.

Rejected for memory: entropy-coded weights. MLX-style 4-bit codes carry 3.6 to 3.75 bits
for Gaussian, Laplace and Student-t weights; with scales and biases 4.5 bits become 3.8 to
4.0 (12 to 15%), and decoding the file every token costs more than a token. Nothing
bit-identical halves a 4-bit model.

## 3. Exact shortcuts

| # | Idea | Class | Gain | Status |
|---|---|---|---|---|
| 1 | Greedy memo along the cache: the chosen next token stored per cached position, plus the last logits | a | a request that types through cached output costs nothing for those tokens (246 ms each today) | built for the last answer |
| 2 | No head for non-final fed tokens; the last layer computes only k and v for them | a | 13% and 3.5% of such tokens | first half built |
| 3 | Speculation with the real seeded sampler replayed over the block | a | sampling is exact too; drafts from the previous completion, or from the inexact GPU path verified exactly | built (`spec.ail`); GPU drafter later |
| 4 | Several sequences in one block, each independent of its batch-mates | a | 3 to 4x total tokens a second from about 8 streams on a CPU (estimate from 62 against 246 ms a token) | next after the block's fixed cost falls |
| 5 | Grammar engine: forced tokens are appended with no head product; a few thousand legal tokens need only those head rows | a for greedy; a for sampling when the mask is first | head share (13% here, 1 to 6% for other vocabularies) and one step per forced token | with EDGE idea 3 |
| 6 | Certified head: a narrow-activation pass plus a bound | a for what the sampler reads | greedy: one `i8` lane, then median 1 to 2 exact rows of 151,936 (most 478 on 990 real states); 67% of a head for one token, 50% for five on x86 (f16 MLX), 78 to 85% on GGUF Q6_K and Q8_0 heads | greedy built, on by default (`src/llm/pick.ail`); top-50 sampling would need a median of 2,000 to 4,300 exact rows from one lane (180 to 500 on GGUF): not built |
| 7 | Counter-based random numbers per position | r | sampled output independent of batching | small |

Rejected, each with a counterexample or a measurement: attention pruning (exact only when
a weight is exactly 0.0; scores [0, 0, -45] with values [1, -1, 1] give 1.43e-20 against
0), lookup tables, zero-column skipping (break-even is 50% zeros, not 30%; synthetic
SwiGLU gives 7 to 16% at 8 bits), SwiGLU saturation, Winograd, Strassen, token deltas,
suffix reuse, early-exit self-drafting.

What speculation costs today: a block has a fixed cost of several steps (33 tokens cost
about 15 steps, 65 about 25), so a draft of 32 breaks even at about 14 accepted tokens.
That fixed cost is `block_x`, allocation and the parallel regions; it falls with
kksimp/ail#1631, #1642 and the integer block kernel.

## 4. GPU (Metal), all estimates

Staged plan for the 1.5B model on an M2:

| Stage | What lands | Decode tok/s |
|---|---|---|
| 0 | today's `--accel` | 5 to 20 |
| 1 | kksimp/ail#1623 | 20 to 35 |
| 2 | results stay on the device, one command buffer a token (#1649) | 35 to 50 |
| 3 | SIMD-group row kernel (#1651) | 60 to 80 |
| 4 | fused kernels, argmax on the device, no copy (#1650, #1651) | 75 to 90 |
| 6 | restricted head, drafts verified in blocks | 105 to 115 plain, more with accepted drafts |

Prefill reaches 500 to 800 tok/s with a tile matmul (#1651).

- **Where AIL can pass the others in plain decode:** dispatch count. They issue roughly 800
  to 1,000 dispatches a token; fused AIL kernels need about 170. Worth 10 to 30% for a
  small model.
- **Exactness.** Carry integer weights and integer activations in f32 below 2^24: every
  multiply-add is exact, so the result equals the CPU's integer kernel under any order,
  fma or fast math. Cost 0 to 5% decode, 10 to 20% prefill. This corrects EDGE idea 5:
  "fast math off, only `+` and `*`" is not a guarantee (the Metal spec fixes neither the
  rounding mode nor denormals, and contracts `a*b+c` even in safe mode; checked), so the
  design must not need it, and the float glue needs a startup probe.
- **Found in AIL's code:** both Metal hosts compile with default options, so fast math is
  on today; kernels cannot call functions, return only `float`, and every result is read
  back; the offload test is `n >= 4096` whatever a pass costs (#1649, #1650).
- **On 8 GB:** everything on the GPU. CPU and GPU together on one product gains at most 10
  to 15% (the bus is shared). The CPU's useful work is drafting and encoding.

## 5. Beyond kernels

| Area | What ail-llm can do that others do not |
|---|---|
| Many requests | one block for all streams, shared copy-on-write prefixes, output proven independent of load |
| Structured output | forced tokens skip the model's head; the AIL checker as one more constraint source |
| Prompt caching | a content-addressed store of KV blocks on disk, valid across builds, back ends and machines |
| Machine tuning | core classes and a worker count per phase learned by the pool (kksimp/ail#1648) |
| Cold first token | read-ahead in graph order while the prompt is tokenized (kksimp/ail#1645) |
| Server | interactive requests pre-empt bulk ones at a token boundary |

## 6. Disk: does AIL reach the drive's speed?

Asked by the owner. An 868 MB file on the cloud disk, page cache dropped before each cold
run; C baselines beside each (details and programs in kksimp/ail#1663).

| Path | AIL, cold | C, cold | Verdict |
|---|---|---|---|
| `fs.map`, every page touched (how ail-llm loads weights) | 2.2 to 2.6 GB/s | 2.1 to 2.7 (mmap) | at C's speed |
| `fs.read_range`, 4 MB at a time | 2.8 GB/s | 2.9 to 3.1 (`read`) | at the disk |
| `fs.read_bytes`, file under 1 GiB | 1.4 to 1.7 GB/s | 2.0 to 2.1 | close |
| `fs.read_bytes`, 2.6 GB file | 0.60 to 0.64 GB/s, 4.5 GB resident | 1.7 to 1.8 | AIL: 2.8x |
| `file.Reader.read`, 1 MiB chunks | 0.71 to 0.75 GB/s | 2.9 to 3.1 | AIL: 4x |
| `fs.write_bytes`, one buffer (no fsync) | 0.95 GB/s | 1.65 to 2.1 | AIL: 2x |
| bytes to floats, `f64_le` per element (warm) | 0.8 GB/s | a memory copy | AIL |

ail-llm's own paths: the weights are mapped, and a cold first token costs 0.27 s more than
a warm one for the 868 MB file, which is the file at about 3 GB/s, so loading a model is
at the disk already. The tokenizer table is mapped too. The one slow path is a prefix cache
file: it decodes at about 0.8 GB/s and encodes at 0.7, where the disk gives 3; that is
bulk byte-to-float conversion, filed with the rest. Parallel `pread` reaches 3.5 to 3.9
GB/s here against 2.2 to 2.7 for any mmap, so page hints or a reading helper could add up
to 40% to a cold load (kksimp/ail#1645); to be measured on the Mac's SSD.

## Order of work

In ail-llm now, needing nothing from AIL: reused prefill buffers; the
experiments below; the format layer (`Shape`, the normal form, a GGUF reader) against
tiny models; several sequences in one block.

When AIL lands: #1629/#1647/#1653 (the integer kernels: decode 4.75 to about 30 tok/s on
the cloud cores, every format, and extra tokens per pass at a fifth of the cost), #1631 and #1641 (regions), #1644 (collector), #1633 (f16
KV), then the GPU issues in the order of the table above.

## Experiments that need the real model

1. `./run.sh samebits MODEL_DIR` on the PC, the Mac and the cloud: the same hashes.
2. Activations at 8, 10, 12, 14 and 16 bits against the reference: tokens changed and
   margins (decides the kernel's definition).
3. KV cache rounded to f16 in the reference: tokens changed over 256 generated tokens.
4. Lookup drafts on real completions: accepted share (`drafts:` line of `--lookup`).
5. The share of generated tokens with exactly one legal choice under a JSON schema and
   under the AIL checker.
6. On the Mac: the NEON `sdot` row kernel's GB/s per core against a pure read (is the Mac
   at the memory wall?); 4 against 8 workers per phase; cost per GPU dispatch; the float
   probe.
7. The share of `down` inputs that round to zero at 8 and 16 bits.

## `block_u4i8` at seed 29a (2026-11-29)

AIL main 886a8413 reads the weight slice of `block_u4i8` in place. Measured with the three
digit planes of the exact 22-bit activations as three tokens (same bits as before in every row
of `tools/samebits.expect`):

| | old kernel | `block_u4i8` |
|---|---|---|
| decode, M2, 750-token prompt | 10.7 to 11.0 tok/s | 11.4 to 11.5 tok/s |
| decode, M2, short prompt | 11.4 tok/s | 12.2 tok/s |
| decode, 4 cloud x86-64 cores | 5.2 tok/s | 6.2 tok/s |
| prefill, M2, 750 tokens | 32 to 34 tok/s | 23.4 tok/s |
| prefill, 4 cloud x86-64 cores | 15.9 tok/s | 13.2 tok/s |

So decode (`matvec`, `matvecs`) uses `block_u4i8` and prefill (`matmul`) keeps the float lanes
that carry two tokens each. What decided it:

- One sums list for each step of the parallel loop. A new list for each call put the workers
  on the allocator's lock (4.2 tok/s on the cloud against 5.2 for the old kernel).
- Three planes cost three lanes a token. Five tokens fill the 16 lanes, 73 ns a token and row
  on x86-64 against about 50 for the float lanes. Fewer planes (8-bit or 16-bit activations)
  would win, but change the numbers: a new reference, not tried here.
- Reading the sums back is scalar and costs about as much as the kernel, and inside a counted
  nest the compiler adds a range scan of all the sums after every call (kksimp/ail issue 1687).

## 8-bit activations (2026-11-29)

`--act 8` (docs/USAGE.md) is the "fewer planes" route: one `i8` lane a token. M2, real 1.5B: decode
10.6 to 18.6 tok/s, prefill 29.7 to 38.1; 4 cloud x86-64 cores: decode 5.7 to 7.1, prefill
16.6 to 20.4. Logits move by about 1 (KL up to 0.033). Tried and dropped: a scale for every
32, 16 or 8 inputs instead of 64 (KL 0.010 to 0.007, 0.002, 0.003 on one prompt), because
`block_u4i8` with groups under 16 bytes leaves its vector path (decode 6.4 to 4.6, 0.9,
0.7 tok/s). Open: 16-bit activations need two lanes, which `block_u4i8` gives the cost of
four; a kernel with `i16` activations would sit between the two modes.

## `fold_planes` for the read back (2026-11-29, AIL c19a10d0)

`fs.fold_planes(out, tw, 1, planes)` (type.bytes.29) turns the kernel's lane sums into
floats in one call. Measured with `ail-llm kernels` (all products of one token, best of
runs, 4-core x86 cloud box, noise about 5%):

| | 1 thread exact | 1 thread `--act 8` | 4 threads exact | 4 threads `--act 8` |
|---|---|---|---|---|
| read back in AIL (kept) | 281 to 293 ms | 151 to 166 ms | 95 to 103 ms | 59 ms |
| `fold_planes` | 289 to 295 ms | 163 to 176 ms | 101 to 106 ms | 65 to 72 ms |

No gain, and a second pass over the sums costs a little, so `rows4` keeps its own loop.
The read back is still a quarter of decode: the win is a kernel that applies the group
scale itself and returns one float a row (asked in kksimp/ail issue 1687).

A sample of the main thread at 4 threads: about 6% is the wait for the `par` step
(futex and clock calls) and about 5% is waking workers, over roughly 170 `par` steps a
token. Fewer, larger steps is the lever on our side.

## GGUF formats on the fixed kernels (2026-11-29)

Per row, exact (three digit planes), 4 threads on the cloud box, against the MLX 4-bit
path on `block_u4i8`:

| | 1,536 columns | 8,960 columns | head, 151,936 rows |
|---|---|---|---|
| MLX 4-bit, `block_u4i8` | 100 ns | 604 ns | 104 ns (88 with `--act 8`) |
| Q4_0, `sums_q4_0` three times | 100 to 106 ns | 625 ns | - |
| Q8_0, `sums_q8_0` three times | 100 to 125 ns | 671 ns | 125 ns (96) |
| Q6_K unpacked to two rows of nibbles, `block_u4i8` with 8-byte groups | - | - | 388 ns (1,005) |
| Q6_K unpacked to Q8_0 blocks, `sums_q8_0` twice a plane | - | - | 217 ns (141) |

Three calls a row over the fixed kernels already equal one three-lane `block_u4i8`
pass. `block_u4i8` with groups of 8 bytes leaves its fast path (one lane most of all),
which is why the first Q6_K version lost. What is missing is in kksimp/ail issue 1698:
K-format kernels, several planes and rows a call, and tokens in lanes for prompts.

## Where a token's time goes, and the Mac's two kinds of core (2026-11-29)

`ail-llm kernels` on the M2 (4 performance and 4 efficiency cores), AIL c19a10d0:

| | exact | `--act 8` |
|---|---|---|
| all products of a token, layer 0 repeated | 72 to 76 ms | 36 to 38 ms |
| every layer in turn (weights not in cache) | 80 ms | 41 ms |
| a whole token when generating | 90 ms (11.1 tok/s) | 53 ms (18.8 tok/s) |

So on the Mac memory is not the limit, and 10 to 12 ms of a token is outside the
products (attention, norms, packing at 2 ms, the parallel steps' starts). In the x86
cloud box `--act 8` loses a third to memory (60 ms against 92); 2 MB pages would give
back 3 to 25 ms of it (C measurement), rows per kernel call do not matter.

Small products cost more per row than large ones on the Mac (q, k, v: 111 ns a row;
gate and up: 61), because a step of 256 rows gives 8 tasks to 8 unequal cores. Measured:

| | exact products | `--act 8` |
|---|---|---|
| `ROWS_STEP` 64 | 69 ms | 36 ms |
| `ROWS_STEP` 128 (now) | 65 ms | 35 ms |
| `ROWS_STEP` 256 (before) | 72 ms | 36 ms |
| `ROWS_STEP` 512 | 81 ms | 35 ms |
| `AIL_PAR_CLASSES=1` | 82 ms, 10.2 tok/s | 37 ms, 19.0 tok/s |
| `AIL_THREADS=4` | 90 ms, 9.6 tok/s | 42 ms, 18.3 tok/s |
| `AIL_THREADS=6` | 80 ms, 10.5 tok/s | 38 ms, 18.5 tok/s |

The default (all 8 threads) is best; the efficiency cores earn their place. In the cloud
box 128 and 256 are level and 64 or less is slower.

## GGUF block kernels (AIL chain 36, 2026-11-29)

`block_q4_0`, `block_q8_0` and `block_q4_k` (type.bytes.30) in a micro-benchmark, one
thread, ns a row of 1,536 columns:

| | one-row kernel, a plane | block, 3 planes | block, 8 lanes | block, 16 lanes |
|---|---|---|---|---|
| Q4_0 | 64 | 171 | 187 | 349 |
| Q8_0 | 80 | 225 | 299 | 565 |
| Q4_K | 65 | 147 | 190 | 315 |

For decode (three planes) the block form is level on small matrices and 40 to 50% slower
where the weights are not in cache (a 248 MB head: 59 ms against 87 ms on one thread), so
decode stays on the one-row kernels. For prompts 16 lanes carry five exact tokens a pass,
and then the kernel is a fifth of the time: the rest is turning sums into floats
(`fold_planes`, 19%) and the scale fold in AIL. Three layouts of that fold were measured
on a 172-token prompt, Q4_0, exact:

| fold | tok/s |
|---|---|
| one token at a time (no block) | 7.2 |
| checked `s0 + 256 * s1 + 65536 * s2` on the kernel's sums | 3.9 (69% in a range scan of the sums) |
| `fold_planes`, then a row and token at a time | 13.1 |
| `fold_planes`, sums moved to a token-major table, a block for all tokens | 8.5 (the move costs more than the kernel) |
| `fold_planes`, then a block for the run's tokens, run by run (kept) | 14.4 |

A row's in-order sum over its blocks is 48 dependent additions; folding a block for
several tokens (or rows) at once runs those chains side by side.

Tried for decode on that idea: four rows folded side by side in `rows4` (same bits).
In the cloud box it is level with one row at a time (99 against 104 ms exact, 61 against
62 ms with `--act 8`), so the out-of-order core already overlaps the rows; not kept.

## Seed 2026.11.29b (AIL 555977a9)

Between the last pin (b40345c0) and this one the kernels changed for ARM64 only: the
multi-token Q4_K kernel on `sdot`. In the x86 cloud box the two pins are level (products
of one token 94 against 102 ms exact, inside the noise).

- The read-back of `rows4` through `fold_planes` instead of `wrapping_add` on the three
  sums: no gain on x86 (106 against 102 ms) and none on the M2 (every layer in turn 66 against
  63 ms, same tokens); not kept.
- `Reader.read_into`: nothing here reads a large file through a reader. The weights, the
  tokenizer tables and prefix caches are mapped (`fs.map`), and a model loads in 4 ms.

On the M2 the new pin with the 128-row step gives exact decode 11.1 to 13.9 tok/s and
`--act 8` 18.8 to 23.1 (products of one token 72 to 61 ms and 36 to 29 ms). Against the
other engines on the same Mac (`docs/REFERENCE.md`): llama.cpp on the CPU decodes at 47
tok/s and reads a prompt at 100, so the CPU gap is 3.4 times on decode exact, 2 times with
`--act 8`, and 3 times on prompts.

## One decoded token on the M2, outside the kernels (2026-11-29)

`ail-llm kernels` now times a whole token (`step`) and the parts outside the products.
M2, 8 threads: a token is 74.6 ms exact and 43.8 ms with `--act 8`; the products are 69
and 37 ms of it, so about 6 ms is outside them (attention at 64 positions 48 us a layer,
SwiGLU 44 us, norms and rotations 2 us each).

A `sample` profile of an `--act 8` decode (9 threads, 29,000 samples): `rows4`, the fold
of the kernel's sums in AIL, has more samples than the kernel (6,139 against 5,262);
workers wait in `__ulock_wait` for 31% and spin for 12%, 7% of all samples are clock
reads inside the spin; packing the 8,960 inputs of the down projection on the main
thread is 6% of that thread. Products at 1, 2, 4 and 8 threads: 108, 58, 34 and 31 ms,
and a whole token is slower at 8 than at 4 (42.5 against 41.4 ms).

| tried in `rows4`, same bits | products of one token, x86, exact / `--act 8` |
|---|---|
| scales through the 65,536-entry table (kept) | 109 / 67 ms |
| `d.f16_le(at)` for each scale | 117 / 77 ms |
| `d.f16s_le` for the rows of a call, then lists | 210 / 82 ms |

Kept: inputs of 4,096 or more are packed in four parts on the pool (8,960 inputs with
`--act 8`: 73 to 37 us on x86). What is left is the runtime's and the kernel's, in
kksimp/ail issues 1698, 1631 and 1648.

## Seed 2026.11.29c (AIL acd10ebd): one token on the block kernels, again

With the advice from kksimp/ail issue 1698 (one reused output list, `block_q4_0` on 32
rows a call), one token through Q4_0 rows on the block kernel against three `sums_q4_0`
calls a row. Same tokens in every form.

| Q4_0 file, products of the layers | `sums_q4_0` (kept) | block | block, one i8 plane in 4 lanes |
|---|---|---|---|
| x86, exact, every layer in turn | 139 ms | 161 ms | 159 ms |
| x86, `--act 8`, every layer in turn | 97 ms | 106 ms | 148 ms |
| M2 under load, exact, every layer in turn | 81 ms | 84 ms | 83 ms |
| M2 under load, `--act 8`, every layer in turn | 47 ms | 51 ms | 77 ms |
| M2 under load, exact decode | 10.2 tok/s | 10.2 tok/s | 10.4 tok/s |
| M2 under load, `--act 8` decode | 16.7 tok/s | 15.5 tok/s | 12.4 tok/s |

On the M2 the four-lane `sdot` form is 15% faster on weights in cache (81 to 67 ms "at
these rates") and level once every layer is read in turn, so decode does not move. The
one-row kernels stay. The M2 was running an AIL gate during these runs, so they compare
the forms with each other and are not reference numbers.

## Seed 2026.11.29d (AIL 5f52cd5a): cheaper par regions, K-format kernels

Cloud box (x86-64, 4 threads), MLX 4-bit directory, `kernels`, the least of 4 alternating runs, the same source
built with 29c and with 29d:

| | 29c | 29d |
|---|---|---|
| a whole token, exact | 133.5 ms | 121.0 ms |
| a whole token, `--act 8` | 89.7 ms | 80.1 ms |

The gain is the par regions (workers stay hot, one clock read in 256 spins); the kernels' own rates are level.

The seed's `sums_q6_k` reads a Q6_K row in place (16 sums a super-block). With it a Q4_K_M file decodes at 7.1
tok/s against 4.9 (exact) and holds 1,014 MiB resident against 1,619, the unpacked copy gone. `block_q6_k` with
more than one lane runs at scalar speed on x86-64 in this seed (a 137-token prompt 0.42 tok/s against 14.4), and
`block_q5_k`, `block_q3_k`, `block_q2_k` at every width; reported on kksimp/ail issue 1698 with a repro.

## Chain 42 (AIL 48ec4a51) on the M2

A decoded token, `kernels`, ms, "every layer in turn" / "a whole token":

| | default pool | `AIL_THREADS=4` | `AIL_THREADS=8` |
|---|---|---|---|
| seed 29d, exact | 72 / 78.1 | 74 / 79.1 | 64 / 70.1 |
| seed 29d, `--act 8` | 35 / 39.2 | 34 / 39.2 | 32 / 37.3 |
| chain 42, exact | 43 / 47.2 | 43 / 48.3 | 40 / 45.4 |
| chain 42, `--act 8` | 29 / 33.2 | 29 / 33.6 | 30 / 35.5 |

The one-token `sdot` kernels take exact decode from 12.3 to 19.6 tok/s and `--act 8` from about 22 to 27.7. The
head is 6.3 ms exact and 4.0 ms with `--act 8`.

- `rows_u4i8` in `rows4` made no difference on the Mac's model directory (its scales are probably bf16, which the
  kernel does not read; not checked). `rows_q4_0` was slower than `sums_q4_0` and the fold in AIL on a Q4_0 file
  (12.7 against 13.2 tok/s, 16.2 against 19.1 with `--act 8`), so `GROWS_KERNEL` is off.
- Q6_K in place (`sums_q6_k`) is fast on ARM64 in chain 42: a Q4_K_M file decodes at 12.7 tok/s (13.2 with the
  unpacked copy) and its peak footprint falls from 638 MB to 160 MB.
- The head on the GPU (`--gpu-head`, notes/gpu-head.md): the pass itself is 3.5 to 4 ms for the exact `u4x` kernel,
  but reading 3.6M sums back takes 240 ms (`Buffer.read_sums` copies a byte at a time), so the exact mode decodes at
  3 tok/s; the `f32` mode is 12.7 ms against the CPU's 6.3 (9.2 ms of it reading 152K floats back), 15.2 tok/s
  against 19.1. Same bits in the exact mode, same top row in `f32`. Waits on kksimp/ail issue 1599.
- Several tokens a pass (PR 41's `blocks`): 2, 3, 4, 5 tokens cost 2.1, 3.3, 3.7, 4.1 steps exact, and the heads of
  5 cost 4.0 heads, so drafts do not pay on the M2 yet (in the cloud box 5 tokens cost 2.8 steps).

## Several streams in one pass (2026-11-29)

`steps_multi(m, mut caches, toks)` (model.ail) feeds the next token of up to `steps_max`
independent streams, each with its own cache and position, through one pass over the
weights: the products go through `matvecs_k`, attention runs per stream on its own cache.
Every stream gets the bits `step_hidden` gives it alone, so its output never depends on
what it is batched with. `decode_batch` (batch.ail) decodes greedily in shared passes,
`steps_max` streams at a time; `ail-llm batch MODEL FILE [--widths "1 2 5"] [--act 8]`
runs each line alone, then the first `w` lines together, and prints `k of w streams same
ids`. `./run.sh samebits` checks 7 streams of different lengths at widths 1, 2, 5, 7
(exact) and 7 (`--act 8`), and that a stream alone gives the ids of a plain run.

Real model, 4-core x86 box shared with other lanes (model runs one at a time), chat
prompts, `-n 60`, exact mode, one session (alone, then together):

| streams | tokens | alone | together | gain |
|---|---|---|---|---|
| 1 | 60 | 4.75 tok/s | 5.08 tok/s | (noise) |
| 2 | 97 | 4.76 | 5.99 | 1.26x |
| 3 | 157 | 4.87 | 6.71 | 1.38x |
| 5 | 277 | 4.89 | 9.84 | 2.01x |

With `--act 8` (16 prompts, widths 1, 2, 4, 8, 16, one session):

| streams | tokens | alone | together | gain |
|---|---|---|---|---|
| 1 | 60 | 8.45 tok/s | 8.66 tok/s | (noise) |
| 2 | 94 | 8.32 | 7.71 | 0.93x |
| 4 | 214 | 8.47 | 10.27 | 1.21x |
| 8 | 454 | 8.44 | 14.03 | 1.66x |
| 16 | 934 | 8.21 | 17.11 | 2.08x |

Two `--act 8` streams gain nothing in this run (one reading, noisy box): the shared pass
pays what is outside the products for both streams (packing, attention, SwiGLU, the per-
stream lists) while one stream's 8-bit products are already cheap. Exact mode gains more
per stream because each token fills three lanes.

59 passes in every case (60 tokens, the first from the prompt's logits); every stream had
the same ids alone and together, and stream 0 alone had the ids of a plain `--no-lookup`
run. The pass widens as streams end (stream 1 stops at 37 tokens).

**The resident server (built, 2026-11-30).** `serve --http` decodes concurrent requests
together. `generate_after`'s loop is a `Stream` value (generate.ail): `advance` picks tokens
until the next needs the model, `feed_alone` feeds it as a request alone always did
(`Spec.feed`: the same passes and drafts), `end` makes the `Generation`. The engine keeps
the live requests (`Engine.start`, `Engine.work`): the first while the active cache is free
takes it with the prefix logic, the memo and the work-ahead hand-off, exactly as a request
alone; the others get a `sealed` copy of the saved or live cache that shares the longest
prefix with their prompt (`own_cache`). A prompt that arrives while others are live is fed
64 ids a pass (`feed_slices`), so they are not stalled for its whole prompt. Each `work`
call feeds every waiting stream: one alone through `feed_alone`, several through one
`steps_streams` and one `heads_logits` per group of `steps_max` (`share_pass`). The HTTP
loop takes every waiting request between passes (`try_recv`); work ahead runs only when no
request is live. Each stream has its own seeded sampler, so a sampled stream is as
independent of its batch as a greedy one.

**Streams and drafts in one pass.** `steps_streams` takes several tokens per stream: token
`j` of stream `s` at position `caches[s].pos + j`, one `matvecs_k` for all, attention per
stream (`steps_multi` is its one-token case). Each stream takes a slot for its chosen
token; the spare slots go one at a time to the stream whose next drafted token is likeliest
to be chosen (the product of `Spec.chance` along its draft, as `draft_len` counts it), while
that raises expected tokens per pass cost (`share_cost`: `pass_cost`, and 0.48 steps a token
past 8 in the 8-bit mode). Drafts from short matches keep their loss budget
(`Spec.budget_shared`, each slot at its marginal cost). Shared passes are not timed into
`Model.costs`.

Measured with `tools/share.py` (K clients: each request alone, then all K at once on a new
server, so none is answered from the memo). Cloud box, 1.5B coder model, AIL 29h, one
`llmrun` session; t/s is total tokens over the client's wall time, prompts included; "dec"
leaves out the prompts' feeding (`ms_first`; meaningful only when no prompt is sliced);
passes are the engine's (shared run: alone + shared); latency is the mean per request.
Every shared answer had the ids of its solo answer.

Chat prompts (16 short coding questions), `-n 60`:

| K | mode | tokens | solo t/s | shared t/s | solo dec | shared dec | passes solo / shared | latency solo / shared |
|---|---|---|---|---|---|---|---|---|
| 1 | exact | 60 | 5.85 | 6.09 | 7.63 | 7.78 | 59 / 59+0 | 10.3 / 9.9 s |
| 2 | exact | 120 | 6.28 | 6.96 | 7.61 | 8.68 | 109 / 1+58 | 9.6 / 17.2 s |
| 3 | exact | 157 | 6.05 | 7.08 | 7.37 | 9.01 | 146 / 1+58 | 8.6 / 20.4 s |
| 5 | exact | 277 | 6.07 | 8.84 | 7.13 | 11.07 | 264 / 0+59 | 9.1 / 29.0 s |
| 8 | `--act 8` | 454 | 8.57 | 13.24 | 9.63 | 16.12 | 443 / 0+59 | 6.6 / 32.8 s |
| 16 | `--act 8` | 917 | 8.75 | 14.42 | 9.77 | 17.38 | 897 / 0+59 | 6.5 / 61.3 s |

Shared decoding gains 1.14x (2), 1.22x (3), 1.55x (5) exact and 1.67x (8), 1.78x (16) with
`--act 8`; with the prompts' feeding included, 1.11x to 1.65x. Few drafts ride along on
these prompts (fresh text): 1 of 5, 1 of 7 and 9 of 13 drafted tokens chosen at K = 2, 3, 5.
`ail-llm batch` measured more (2.01x at 5 exact) because it decodes from caches already fed
and its passes do nothing else; the gap is the per-pass work of the engine and noise.

The edit, bug-fix and fresh prompts (the first two copy much of the prompt), `--chat`,
`-n 100`, drafts on unless said:

| K | mode | passes solo / shared | drafted chosen / fed (shared) | solo t/s | shared t/s |
|---|---|---|---|---|---|
| 1 | exact | 39 / 39+0 | 60 / 62 | 4.40 | 4.44 |
| 2 | exact | 98 / 16+43 | 96 / 109 | 4.58 | 4.23 |
| 3 | exact | 192 / 35+60 | 94 / 102 | 4.93 | 4.75 |
| 2 | exact, no drafts | 198 / 6+96 | - | 3.85 | 3.81 |
| 3 | exact, no drafts | 297 / 2+99 | - | 4.25 | 4.77 |
| 2 | `--act 8` | 93 / 18+37 | 106 / 116 | 5.51 | 5.76 |
| 3 | `--act 8` | 192 / 37+61 | 101 / 109 | 5.95 | 6.96 |

Drafts in spare slots cut two shared edit streams from 102 passes to 59. Here the wall time
is mostly the prompts (225 and 160 tokens fed one after the other, in slices while another
request is live), so the totals move little; the "dec" column is not given because the
sliced prompts' `ms_first` includes the passes they waited through.

## Attention on the decode-step kernels, and prompt memory (AIL 81e99899, 2026-11-30)

`heads16` (src/llm/model.ail) runs the query heads of one KV head through `scores_f16`, `softmax_rows` and
`mix_f16` (AIL ADR 1361) on the default half-precision cache. The kernels' order of operations is `head_out`'s: each
score is `dot_f16_le * scale`; the rows are padded to whole blocks with minus infinity, whose `exp` is 0.0, so the
largest element, the sum in position order and the division are unchanged; each block's values are added as
`block_mix16` adds them. Same bits: `samebits` (expect file unchanged), `check.sh` all match, and the test
`attention_kernels_match_head_out`. Decode steps from 128 positions and prefill blocks run attention as tasks:
one head a task in a step (two heads, which widen a key once for both, were level or slower on 4 threads), one KV
head of a token a task in a block. `kernels` now times the half-precision cache (`--kv f64` for the exact one) and
`--at N` positions.

x86-64 cloud box, 4 shared cores (noisy), one layer's attention, least of 3 to 5 alternating runs:

| positions | loops | kernels | loops, 1 thread | kernels, 1 thread |
|---|---|---|---|---|
| 64 (serial) | 71 us | 49 us | - | - |
| 512 | 143-163 us | 119-131 us | 539 us | 361 us |
| 2,000 | 572-590 us | 490-528 us | 2,175 us | 1,459 us |

Prompt memory: the prompt already goes in blocks of `CHUNK` tokens (128). Peak resident memory of a generation
with 4 new tokens (weights 828 MiB mapped): 9 tokens 881 MiB; 454 tokens 936 MiB in blocks of 128, 920 in blocks of
32, 916 one token at a time; 750 tokens 964-973 MiB in blocks of 128, 961 in blocks of 32 (exact). So the growth
with prompt length is mostly not the block's temporaries (at most 16 MiB at 128 tokens) but the cache (28 KiB a
token at half precision) and the collector's heap around it. Smaller blocks cost prompt speed (750 tokens, best of
3: 32, 64, 128 tokens a block 10.1, 13.9, 17.3 tok/s exact; 14.6, 20.4, 19.4 with `--act 8`), so `CHUNK` stays 128.
## AIL 81e99899 (seed 29e line): K-format prompts on the block kernels

Cloud box (x86-64 with AVX-VNNI, 4 threads shared with other jobs, load 5 to 6). The block kernels against
`block_q4_k`, 512 rows of 2,048 columns, 8 rows a call, the least of 15, in GMAC/s, with the one-row `sums_*`
kernel a token at a time beside them:

| | 1 lane | 4 lanes | 8 lanes | 16 lanes | `sums_*` |
|---|---|---|---|---|---|
| `block_q4_k` | 25.9 | 45.5 | 80.7 | 83.0 | 21 to 24 |
| `block_q6_k` | 21.9 | 40.2 | 55.3 | 58.9 | 20 to 21 |
| `block_q5_k` | 12.7 | 32.6 | 55.8 | 64.7 | 12 to 13 |
| `block_q3_k` | 19.0 | 32.8 | 53.6 | 58.9 | 17 to 18 |
| `block_q2_k` | 17.0 | 32.5 | 60.5 | 68.7 | 16 to 17 |

So Q6_K, Q5_K, Q3_K and Q2_K prompts now run on the block kernels (`grows_block`, `per` 16 or 2), with the fold of
`rows16` and `rows4k`, the same bits as a token alone. A 137-token prompt, the better of two alternating runs:

| prompt tok/s | before, exact | after, exact | before, `--act 8` | after, `--act 8` |
|---|---|---|---|---|
| Q4_K_M file (Q6_K layers) | 7.5 | 12.2 | 13.5 | 15.1 |
| Q5_K_M file | 3.2 | 7.5 | 6.2 | 12.8 |
| Q3_K_M file | 3.3 | 6.2 | 5.6 | 6.3 |
| Q2_K file | 4.2 | 8.1 | 7.8 | 11.5 |

Tried and dropped: one decoded token's K-format rows on the block kernels (the three planes as three lanes, or one
lane with `--act 8`, 8 rows a call) in place of a `sums_*` call a row and plane. The same bits, but slower at every
file and mode (a Q4_K_M file 4.8 against 5.5 tok/s exact, 6.3 against 7.4 with `--act 8`).

`GROWS_KERNEL` (`rows_q4_0`, `rows_q8_0`, `rows_q4_k` for one token): a Q4_0 file decodes 32 tokens in 5.3 s against
6.2 s exact (least of 3) and `kernels` puts every layer at 187 to 206 ms against 221 to 236; with `--act 8` the two
are level (147 to 157 ms). On Q8_0 one `kernels` pair was 321 against 194 ms and the next level (295 against 298),
and on a Q4_K_M file with `--act 8` it was level (167 against 171 ms). Alone, one thread, weights out of cache,
`rows_q4_0` and `rows_q8_0` with three lanes are 1.6 and 1.2 times faster than three `sums_*` and the fold. Off
until the M2 is measured again. `rows_q4_k` still takes one lane a token only (type.bytes.33), and `rows_u4i8` reads
half-precision scales only (type.bytes.32): no bf16 form in this AIL.

## Seed 29e (AIL 81e998991) on the M2: attention kernels, the GPU head, one layer on the GPU

Quiet Mac, `kernels`, a whole token: 47.7 ms exact, 32.1 ms with `--act 8` (chain 42 build in the same session: 49.4
and 33.9). Generation: 20.5 tok/s exact, 30.0 with `--act 8`; a 38-token prompt 23.4 and 38.5 tok/s; an 814-token
prompt 28.9 and 40.9. Attention of one layer: 44 us at 64 positions, 114 us at 512. Same ids as every earlier build.

`kernels --gpu-head greedy` (notes/gpu-head.md), Apple M2 GPU, no Metal errors:

| head | exact | `--act 8` |
|---|---|---|
| CPU | 7.1 ms | 4.5 ms |
| GPU, every sum read back, fold on the CPU | 310 ms (303 ms reading 3.6M words) | 336 ms |
| GPU, greedy: f32 bounds on the device, 90 words read back | 4.2 ms (1.70x), same largest logit and row | 3.8 ms (1.16x) |
| GPU, f32 fold, every logit read back | 17.6 ms (13.3 ms reading) | 19.0 ms |

Layer 0's seven products: CPU 1.6 ms (1.05 ms with `--act 8`); on the GPU with the sums read back 143 ms; with f32
folds on the device and the floats read back 12.6 ms (4 waits, 4.7 ms reading 23,040 words); with all seven products
and folds in one command buffer and nothing read back 1.9 ms, and 28 layers that way 48 ms. So the M2 GPU doing only
the products is level with the CPU (45 ms): a GPU decode pays only if the whole token stays on the device and the
kernels get faster than ours (AIL's fast u4i8 kernel is 2.6 to 3.4 ms for the head alone).

`GROWS_KERNEL` on a Q4_0 file was measured while another job ran (exact 11 to 12 tok/s on against 6 to 9 off, 14.4
against 15.8 with `--act 8`): not conclusive, still off.

`ail-llm serve` crashed (SIGSEGV in `std.file.Writer.write_bytes` under `serve.send`) in that session for this build
and for two older builds that had passed the same check hours before; to be re-run before reporting it.

## Seed 29g (AIL 0982d9d15) on the M2: the device's block sums, exact layers, pass costs

Run of 2026-11-30 at 29cc04d, quiet machine, the 1.5B model. Everything here gave the
CPU's bits or sums.

**Normal decode did not move.** A whole token is 46.9 ms exact and 30.7 ms with `--act 8`
(seed 29e in the same session: 47.7 ms). `rope` and `swiglu` now call AIL's kernels; they
were already under 0.1 ms a layer.

**Passes of several tokens still cost near full steps** (`blocks MODEL 3`), in single
steps: exact 2 / 3 / 4 / 5 tokens 1.94 / 3.26 / 3.62 / 4.07; `--act 8` 2 / 3 / 4 / 5 / 6 /
8 / 16 tokens 1.94 / 2.59 / 3.01 / 4.02 / 4.41 / 7.43 / 11.84. The kernel alone on one
thread: 1 lane 199 us, 4 lanes 674, 8 lanes 1118, 16 lanes 1905. On this machine the
weights are not the cost, the lanes are, so drafts break even at best (19.7 tok/s with
drafts, 19.8 without, on a prompt with little to copy). kksimp/ail issue 1799.

**The Metal block kernels of the GGUF formats are sublinear in lanes** (`kernels
FILE.gguf`, layer 0's seven matrices in one `run_all`, std.gpu.quant):

| lanes | Q4_K_M file | Q4_0 file | Q4_K_M, 28 layers |
|---|---|---|---|
| 1 | 1.50 ms | 1.03 ms | 41 ms |
| 4 | 3.13 ms | 2.16 ms | 87 ms |
| 8 | 4.51 ms | 2.78 ms | 126 ms |
| 16 | 8.60 ms | 7.94 ms | 240 ms |

The CPU's one-token products for that file are 94 ms. So prompts and drafts of GGUF files
belong on the device, but there is no device fold for these formats yet, and reading the
sums back costs 0.1 s (1 lane) to 3.6 s (16 lanes), 90 to 200 ns a word. Asked for on
kksimp/ail issue 1599.

**Exact layers on the device lose by a wide margin today** (`--gpu-layers exact`, MLX
4-bit): 0.24 tok/s against 19.8. Three separate costs: the 28 layers take 24 to 36 s to
upload; each of a layer's four `run_all`s reads a small vector back at about 2.7 us a word
(2.0 s a token); and the binary64 folds are software on Metal, so a token's 448 jobs in
one `run_all` with nothing read back are still 221 ms against the CPU's 43 ms token. The
integer sums themselves are fast: seven products a layer with f32 folds in one command
buffer are 43 ms for 28 layers.

**Heads.** CPU 5.5 ms. AIL's exact kernels with `argmax` on the device: 8.4 ms (6.7 with
`--act 8`), slower, and generation with `--gpu-head greedy` is 18.1 tok/s against 19.8.
Our f32-bounds head (`--gpu-head greedy-msl`) is 3.3 ms and gives the CPU's token.

**A crash in AIL on this Mac.** `file.append("/dev/stdout")` then `write_line` dies with
SIGSEGV in `std.file.Writer.write_bytes` (a 12-line program reproduces it), so `serve`
over standard input crashes and plain `./run.sh samebits` fails its resident-engine line
there. Linux is fine. Reported to kksimp/ail.

## Seed 29h (AIL 4a94d01a8): a whole token in the f32 profile (`--gpu-token`, 2026-11-30)

**Built.** `--gpu-token f32|f32-fused|f32-plain` ([notes/gpu-token.md](../notes/gpu-token.md),
`src/llm/gtok.ail`): every layer, the final norm, the head and the argmax of a decode token
in one `run_all` on AIL's f32 kernels (std.gpu.20, 21, 25), the KV cache on the device in
half precision, the token (or the logits) read back. Beside it the same profile in AIL `f32`
on the CPU, ported from AIL's `tools/gpu/layer/layer.ail`; the mode checks three tokens
against it at load, every layer and logit bit for bit, or stays on the CPU's exact path.

**Verified in the cloud, without Metal.** At this AIL the f32 kernels are MSL only, and on
Vulkan `decode.open32` traps; so no f32 kernel ran on a GPU. The plans of all three forms
ran through AIL's kernels compiled as C++ (`replay.cpp`) against the CPU reference, every
layer's output, the logits and the token byte for byte: the samebits model (both scale
types) and the real 1.5B model at position 17, 677 or 452 dispatches, 0 differences. The
exact paths are unchanged (`samebits` against the recorded hashes).

**bfloat16 scales on the fused forms.** On the M2 the mode ran (load check bit for bit,
`plain`, 677 dispatches, 96 of 96 ids equal to exact) at 85 ms a token against the CPU's 50,
but only `plain`: the Mac's model has bfloat16 scales and `fold_rows_f32` reads halves. The
fused forms now upload each bfloat16 scale and bias as the half of the same value when every
one of the model is exactly a half (decided from the values), so the numbers do not change:
on the samebits model the CPU reference gives the same bits through either, and the
`fused` and `fused1` plans on the converted halves replay with 0 differences, as `plain` on
the originals does.

**Quality.** One digit an activation (`f32`, the fastest form in AIL's numbers) is coarse:
over a 58-token code prompt on the 1.5B model its logits differ from the exact path's by up
to 3.6 (a quarter of the largest), and the top token differs at 4 of 58 positions (where the
exact path's own top two were 0.07 to 0.52 apart). Three digits (`f32-fused`, `f32-plain`)
differ by at most 0.0072 (4e-4 of the largest), the same top token at 58 of 58. Greedy
generations (CPU reference): a 12-token prompt, 48 tokens, both forms equal to the exact ids;
a 32-token chat prompt, 96 tokens, three digits all equal, one digit equal for 86 then one
different token. Not measured: any time on a GPU, and the load check on Metal. The Mac run
decides: `./run.sh kernels MODEL_DIR --gpu-token f32` (and `f32-fused`).

**On the M2 (2026-11-30, b7259e7, another job's tests ran on and off).** All three forms
passed the load check on Metal, bit for bit with the CPU's f32 profile.

| form | ms a token at position 64 / 255 / 1023 | generation, 96 tokens | ids equal to exact |
|---|---|---|---|
| `f32` (one digit, 452 dispatches) | 51.2 / 53.5 / 60.1 | 18.6 to 18.9 tok/s | 18 of 96 |
| `f32-fused` (three digits, 452) | 74.5 / 74.3 / 82.7 | 12.4 to 13.4 tok/s | 96 of 96 |
| `f32-plain` (three digits, 677) | 84.7 / 84.9 / 95.1 | 11.6 to 11.9 tok/s | 96 of 96 |
| CPU, exact | 50 | 19.8 tok/s | - |
| CPU, `--act 8` | 31 | 28.6 tok/s | - |

So the device token is level with the exact CPU token in its coarse form and slower in the
form that keeps the exact path's tokens; it does not pass the CPU yet. Reading only the
token back costs 0.01 ms; reading every logit back costs 100 ms (sampling). The upload is 10
to 14 s at load and 1.4 GB of footprint. Prompts are fed a token a run: a 792-token prompt
runs at 13.6 tok/s against the CPU's 24.7 to 29. What the device spends is not the products:
at AIL's own kernel rate (130 GMAC/s at one lane) a token's 1.5 GMAC are about 12 ms, and
the one-digit token is 50. Sent to kksimp/ail issue 1599.

## Seed 30a (AIL fcbfea2cc): AIL's faster token plan and prompt blocks (`--gpu-token`, 2026-11-30)

**Built.** `--gpu-token` takes the 30a token plan of AIL's `layer.ail token`
([notes/gpu-token.md](../notes/gpu-token.md)): `f32` (one digit) and `f32-fused` (three) are 12
dispatches a layer and 3 for the head, 339 a token on the 1.5B model, from 452 (16 and 4):
`Kernels32.product` with the residual inside it and AIL's measured per-shape layout, `rope_qkv`
with the q, k, v bias, `attn_softmax16`, `attn_blocks` four outputs a thread, and the RMSNorm
in the 16-lane order. AIL measured that plan on the M2 at 24.3 ms a token at position 255 (one
digit, 41 tok/s) and 43.9 (three digits); ail-llm's 29h plans measured 53.5 and 74.3 ms there. `f32-plain` keeps 24 and 5 (677) and the 29h numbers. A prompt now goes in blocks
(`Prefill32`, std.gpu.27 to 36): 23 dispatches a layer and 5 for the head a block, up to 128
tokens a block for one digit and 64 for three on the 1.5B model (the integer sums of gate and
up, 1.7 and 5.2 MB a token, held under 384 MiB); AIL measured 86 prompt tok/s for 128 tokens in
one block on the M2 (one digit, 28 layers; 38 with three digits, ADR 1396), where a prompt token
was one decode token before.

**Block feed and token feed.** By std.gpu.27 and 34 a token in a block has the bits of the
one-token op at its position with the softmax's sum in order, whatever the block size. So the
plain form's blocks equal its decode tokens bit for bit, and the fused forms' do not: their
decode token sums the softmax in the 16-lane order, which `Prefill32` has not. The CPU reference
has both (prompt tokens and decode tokens), the load check runs two blocks and two tokens
against it, and in the fused forms a request reuses only the cache positions a block wrote,
so a request still gets the bits of a fresh run (sent to AIL as a request: a 16-lane softmax
for blocks).

**Verified in the cloud, without Metal** (the f32 and prefill kernels still trap on Vulkan): all
six plans (decode token and a 7-token block, three forms) through AIL's kernels as C++ against
the CPU reference, byte for byte, 0 differences, on the samebits model with both scale types and
on the real 1.5B model (677, 339 and 649 dispatches); negative controls (each of the softmax
order, the RMSNorm mode and the one-digit fold mode changed on one side) are all caught. The
exact paths are unchanged (`samebits` against the recorded hashes).

**Quality** (CPU reference, 1.5B model, 58-token code prompt, one decode token a position):
one digit 2.34 largest logit difference (0.17 of the largest; 3.60 and 0.26 at 29h), the same
top token at 57 of 58 positions (54 at 29h); three digits 0.0055 and 58 of 58. Fed in blocks,
the last token's logits are within 0.82 (one digit) and 0.0024 (three) of the exact path's, the
same top token. A 48-token code generation: both forms all 48 ids equal to the exact path's.

**Not measured:** any time on a GPU. The Mac run decides: `./run.sh kernels MODEL_DIR
--gpu-token f32` (and `f32-fused`) prints ms a token at positions 64, 255 and 1023 and the
prompt lines for 16, 64 and 128 tokens.

**On the M2 at seed 30a (2026-11-30, 14dc70b).** Both forms passed the load check on Metal
(4 prompt blocks and tokens bit-equal to the CPU's f32 profile). Generation, 96 tokens
after a 45-token chat prompt, two runs each:

| form | prompt | decode | ids equal to the exact path |
|---|---|---|---|
| `f32-fused` (three digits, blocks of 64) | 34.7 tok/s | 21.5 tok/s | 96 of 96 |
| `f32` (one digit, blocks of 128) | 79.9 tok/s | 38.0 tok/s | 5 of 96 |
| CPU exact, seed 29h build, same session | 20.6 tok/s | 15.7 to 16.0 tok/s (19.8 quiet) | - |

A 792-token prompt with `f32-fused`: 34.5 tok/s, then 21.4 tok/s. Load is 13 s (the upload).
At seed 29h the same forms decoded at 13.4 and 18.9 tok/s and fed prompts a token a run.
The `kernels --gpu-token` lines did not finish there: AIL 30a breaks the CPU's parallel
tasks on macOS arm64 (kksimp/ail issue 1914), and that command compares with the CPU.


## Decode attention: work-bound on x86-64, a KV head's heads a call (2026-12-07)

One layer's decode attention of the 1.5B coder model (12 query heads, 2 KV heads, head size 128, half-precision
cache), `ail-llm stages MODEL --act 8 --att N 30`, x86-64 cloud box (Xeon 2.1 GHz, 4 cores shared with three other
jobs, load 4 to 7), microseconds, least of 30 (one thread: three runs agree within 3%):

| positions | heads one a call (before) | a KV head's six a call, AIL definitions | the same, x86-64 kernels for two heads | `attention`, 1 thread, before | after |
|---|---|---|---|---|---|
| 64 | 41 | - | - | 37 | 32 |
| 256 | 153 | 146 | 130 | 160 | 132 |
| 1,024 | 623 | - | 529 | 628 | 538 |
| 2,048 | 1,277-1,311 | 1,081 | 1,028 | 1,288-1,323 | 1,075-1,102 |

Parts at 2,048 positions, six heads a call: scores 436, their layout by head 53, softmax 123, mix 453 (heads one a
call: scores 592, softmax 115, mix 562). The cost is linear in the positions from 64 up (0.53 us a position for 12
heads at every length), so attention is not call-bound here: it is the arithmetic. `dot_f16_le`'s definition sums
doubles in 16 partial sums with no fused multiply-add, so AVX2 does a multiply and an add per 4 products, on the two
ports that do both, and the widening of the halves (`vcvtph2ps`, `vcvtps2pd`) takes a share of the same ports. The
scores run at 7.2 G products a second (3.4 a cycle at 2.1 GHz) against a ceiling of 4 a cycle; sharing the widening
between two heads is what moved it (kksimp/ail `rt.vec_scores2h` and `rt.vec_mix16h2` on x86-64, which ARM64
already had). More heads a widened key would save one widening uop in five: about 7% of the scores.

What changed here: `attention` from 128 positions runs `att_split`: on one thread a KV head's heads a call
(`heads16`), on more three pool passes over units of two heads of one KV head, cut so each pass has two tasks a
thread at least: the scores over chunks of the blocks, the softmax of each unit, and the mix over chunks of the
features (each output number is still its own sum over the blocks in order). `AIL_LLM_ATT=heads` keeps the earlier
task a head, to compare. Same bits: the test `attention_kernels_match_head_out` (now with `att_split` on 1 to 5
threads, head sizes 24 and 32), `samebits` on 1, 3 and 4 threads, and 48 greedy tokens after a 300-token prompt
identical on 1 and 4 threads before and after.

On 2 and 4 threads the box was too busy to time (the same run moved by 1.7 times); both forms read 700 to 1,300 us at
2,048 positions. The split's total work is the six-heads-a-call work (17% less than a head a task), so the gain on
the PC and the Mac is to be measured there with `AIL_LLM_ATT=heads` against the default.

llama.cpp (CPU, AVX2 build without VNNI, `llama-bench -p 0 -n 16 -t 1`) on the same box: 5.66, 5.47, 5.05 tok/s at
depths 256, 1,024 and 2,048 without flash attention, 5.59, 5.37, 4.96 with it: its decode grows by about 22 ms a
token from 256 to 2,048 positions, ours by about 27 ms after (32 ms before) on one thread: llama.cpp's f32
multiply-adds do 8 products an instruction where `dot_f16_le` does 4 multiplies and 4 adds. Closing the rest needs
a different definition of the sum (f32 or fused), which changes the logits, so it is not done here.
