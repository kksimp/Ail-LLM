# Where AIL can win: ideas for ail-llm

> **History.** This is a working document of November 2026, kept as it was written. Much of it has been built or overtaken
> since. What ail-llm does today is in the [README](../README.md) and [USAGE.md](USAGE.md); measured speeds are in
> [BENCHMARKS.md](BENCHMARKS.md).

2026-11-28. Proposals from the ideas lane; nothing here is built or measured unless a number
says so. [notes/gaps.md](../notes/gaps.md) is the other half: what AIL lacks to match other
runners kernel for kernel. This file is about what they cannot copy.

Matching llama.cpp's and MLX's kernels makes ail-llm equal at best: they have years of
hand-written SIMD and Metal. An edge has to come from what AIL is:

- **Same bits everywhere.** Float results are defined by the program, not by the target or
  the optimiser (no fused multiply-add unless written, fixed summation orders, AIL's own
  `exp` and `sin`). ail-llm already has a token alone equal to a token in a block, bit for bit.
- **The compiler knows effects and aliasing.** Functions are known pure, values never
  alias, `par` asserts independence, and scheduling may not change results (conc.par.1).
- **One compiler, written in AIL, with its own backends.** The checker is a library in the
  runner's language. The CPU and Metal back ends are the project's to extend. There is no
  LLVM to wait for.
- **Contracts and ranges.** `requires`, `ensures` and typed reads give value ranges the
  compiler may use, and `ail prove` checks them.

"Prior art" below is what I know to exist; no literature search was done. "New" marks the
part I have not seen in any runner.

## Ranking

Payoff is for the product: completion in ail-edit on the 8 GB Mac. Confidence is that the
payoff appears once built.

| # | Idea | Work is in | Payoff | Confidence |
|---|---|---|---|---|
| 1 | Shipped prefix caches | ail-llm | first completion after launch in milliseconds, for any fixed prefix | high |
| 2 | Exact speculation: drafts verified in blocks | ail-llm | 1.5 to 3x decode on code; no change in output | medium, measure first |
| 3 | The checker in the decode loop | ail-llm + an AIL library entry | fewer programs that fail `ail check`; head cost 13% to about 2% | medium |
| 4 | Scores that reproduce on any machine | ail-llm, ail-train | removes the Mac reference pass from every eval | high |
| 5 | One integer kernel, the same bits on CPU and GPU | AIL (#1623, #1629) + ail-llm | GPU speed with no "accel differs" mode; mixed CPU and GPU runs | medium |
| 6 | Proof-carrying kernels | AIL (#1632) | 2x on integer kernels; hand tricks become checked code | medium |
| 7 | Equal variants chosen by measurement at run time | AIL | 1.1 to 1.5x per machine; no tuned constants in source | medium |
| 8 | Region fusion from effects | AIL (#1631) | what #1631 gives, with no change in ail-llm | medium |
| 9 | Vector math equal to scalar math | AIL (#1632) | exact SwiGLU and softmax at vector speed | high |
| 10 | Layout chosen by the compiler | AIL | removes ail-llm's flattening by hand | low, large change |
| 11 | Exact zero skipping | ail-llm | up to 1.3x decode if activations are sparse | unknown, one measurement |
| 12 | A build specialised to the model | AIL + ail-llm | 5 to 15%, and no shader compile at start | medium |
| 13 | Certified head | ail-llm | head cost 13% to a few % | low |

Do first: 4 (a test), then 1 and the measurement for 2 and 11. They need nothing from AIL.

## Status, 2026-11-28 (later the same day)

| # | State |
|---|---|
| 1 | Built: `--save-cache`, `--load-cache`, `serve --prefix` (`src/llm/kvfile.ail`). A file's own hash is the same on every machine. Next: a content-addressed store ([RESEARCH.md](RESEARCH.md) section 2) |
| 2 | Built, off unless asked for: `--draft`, `--lookup` (`src/llm/spec.ail`). 2.4x with a right draft on the synthetic model, same tokens, greedy and seeded sampling. Acceptance on real output not measured. With the integer kernel a second token in a pass costs 16% (kksimp/ail#1653), so drafts pay from about 20% acceptance. 2026-11-29: short drafts go through the decode kernel's lanes (`steps_hidden`, up to 5 tokens a pass, 16 with `--act 8`), bit for bit single steps; real 1.5B model, cloud: 1.35 to 1.55x decode on edit and fix prompts (94% of drafted tokens chosen), level on new code |
| 3 | Filed: kksimp/ail#1637 (the checker as a library) |
| 4 | Test built: `./run.sh samebits`. PC and Mac runs to do |
| 5 | Filed: kksimp/ail#1638, #1650. Corrected: Metal does not guarantee CPU-equal float adds even with fast math off, so the kernel carries integers in f32 below 2^24 (exact under any order) and the glue needs a device probe |
| 6 | Filed: kksimp/ail#1639 |
| 7 | Filed: kksimp/ail#1640, and #1648 for worker counts and core classes |
| 8 | Filed: kksimp/ail#1641 |
| 9 | Filed: kksimp/ail#1632 item 3, with the other families' functions added |
| 10 | Filed: kksimp/ail#1642 |
| 11 | Mostly refuted: break-even is 50% zeros, not 30%, and synthetic SwiGLU gives 7 to 16% at 8 bits. One measurement on the real model left |
| 12 | Held back: tied to one model, which the owner ruled out as a direction |
| 13 | Narrowed: bounds from the weights' high bits fail (100% of rows survive); a narrow-activation pass with a bound works but is worth at most half the head |

## 1. Shipped prefix caches

**What.** The KV cache of a fixed prefix (the system text, the AIL language card, a
project's API outline) is computed once, at release or on the fastest machine in the house,
saved as a file and mapped by every user. A request starts at the end of the prefix with no
prefill for it.

**Why AIL.** A cache is only valid if the machine that uses it would have computed the same
numbers. Other runners' session files hold for one build on one backend; across CPU
families, or CPU against GPU, their results differ in the last bits, and a reused cache
gives output that no fresh run would give. In AIL the cache is a function of the weights
and the token ids alone, so it can be named by a hash of both, shipped, shared between the
PC and the Mac, and checked: recompute any block anywhere and compare bytes.

**Prior art.** Prompt caches on one machine (llama.cpp `--prompt-cache`, ail-llm's engine),
hosted prompt caching. **New:** portable and verifiable caches as release artifacts.

**Needs.** A cache file format (PLAN L10) keyed by a hash of the weights and ids; the
engine's shared blocks already let many requests hold one prefix. The cache is 115 KB a
position in f64 (a 2,000-token prefix is 230 MB), so this wants the f32 or f16 store of
kksimp/ail#1633. From AIL: nothing new, only the promise it already makes.

**First experiment.** Save the logits after one fixed prompt on the PC, the Mac and the
cloud container, compare the bytes. That is also idea 4's test.

## 2. Exact speculation: drafts verified in blocks

**What.** Guess the next k tokens cheaply, feed all k as one block, and keep the longest
run where the model's own choice equals the guess. Draft sources for code: the longest
match of the recent output in the prompt or the open file (identifiers and whole lines
repeat), tokens the grammar forces (idea 3), a smaller model later.

**Why AIL.** In other runners a token fed in a batch and a token fed alone differ in
rounding, so speculation is "nearly the same output" and is tested with tolerances.
ail-llm's block path is bit for bit its one-token path, so the accepted tokens are exactly
the tokens plain decoding gives: speculation becomes an invisible scheduling choice that
`./run.sh trace` can check by equality, and it can be on by default.

**Prior art.** Speculative decoding, prompt lookup decoding (also in llama.cpp). **New:**
the equality guarantee, and drafts from a type checker.

**Payoff.** A block costs 62 ms a token against 246 ms stepped today (4 cloud cores), but
only for long blocks; for under about 6 tokens the one-token path is still faster on the
CPU. On the GPU a short block costs about one token. So this pays after the block kernel
(kksimp/ail#1630) or the Metal path is fast.

**First experiment.** No kernel work: on the check prompts, count the generated tokens a
longest-suffix-match draft predicts. Under 30% accepted, drop the idea.

## 3. The checker in the decode loop

**What.** The model writes AIL, and the AIL checker is an AIL library. Link it into the
runner and ask it, at each step, which tokens can continue the text toward a program that
checks: lexically (no token that cannot start or continue any AIL token here), by scope (a
name that exists), by type (a method the receiver has). Three uses:

- Mask the choice, as grammar-constrained decoding does, but with names and types.
- Compute only the legal rows of the output head (`rows_dot` in the PLAN). The head is
  13% of a token; a mask of a few thousand rows makes it about 2%.
- When one token is legal (a closing bracket, the rest of the only name with this prefix,
  the indent), it is a draft that cannot be wrong: a run of forced tokens goes through as
  one block (idea 2) with nothing to verify.

**Why AIL.** Grammar constraints (GBNF, Outlines) know syntax only. Type-aware decoding
exists in research (monitor-guided decoding through a language server, type-constrained
decoding for TypeScript), always as a second process in another language. Here the checker
and the runner are one program, the mask feeds back into what is computed, and the project
owns both sides. It also serves the project's goal directly: fewer generated programs that
fail `ail check`.

**Needs.** From AIL: an incremental entry to the checker, "given this prefix, what can
follow", fast enough per token. `todo` holes and `uhwhatnow?` already rank what fits at a
point; this is the same question at a cursor. Not filed yet: it needs a design.

## 4. Scores that reproduce on any machine

**What.** ail-train's evals run on the PC through one stack and are re-scored on the Mac
through another because the numbers differ between them. With ail-llm as the scorer, the
tokens are the same on the PC, the Mac and the cloud, so one run is the reference.

**New.** No runner promises the same tokens across x86-64 and ARM64. **Needs.** The
experiment under idea 1, then ail-llm as the scorer in ail-train's eval harness. No speed
gain; it saves a pass on the Mac per eval.

## 5. One integer kernel, the same bits on CPU and GPU

**What.** Keep everything between the scale points in integers: 4- or 8-bit weights times
activations quantized to `i8` or `i16`, summed per group in 32 bits. Integer sums are
exact, so a scalar loop, an AVX2 kernel, NEON and a Metal kernel all give the same group
sums. The floats (one scale per group) are applied in one fixed order on the CPU, or on the
GPU with fast math off and only `+` and `*`.

**Why it matters.** Today `--accel` is a second kernel with its own rounding, its own check
mode and a rule that a token alone and in a block may differ (notes/compiler.md section 9).
With integer kernels the GPU is not an approximation but another place to run the same
function: which products go to the GPU becomes the pool's decision, like the number of
workers, and std.gpu.6 already says a kernel's integer math matches the CPU. Caches made on
the GPU are valid on the CPU (idea 1), small products stay on the CPU with no seam, and a
GPU bug shows as a byte difference instead of a tolerance question.

**Prior art.** Integer-only inference for microcontrollers. **New:** using it to make a
GPU path and a CPU path of a language-model runner agree bit for bit.

**Needs.** kksimp/ail#1623 items 1 and 2 (integer buffers, 32-bit integer math in kernels),
#1629 for the CPU side, and ail-llm's activations at 8 or 16 bits (an accuracy check
against the reference decides which).

## 6. Proof-carrying kernels

**What.** ail-llm's fastest code rests on bounds written in comments: `x_lim` keeps a lane
sum under 2^25 so two tokens fit one float; a group sum fits 32 bits. Written as `requires`
and `ensures`, the compiler can prove them and then use what they license: 16-bit lanes
that cannot wrap, `vpmaddubsw` (twice the width, exact only when the pair sum cannot
saturate), no overflow traps, two logical sums in one lane.

**Why AIL.** C compilers cannot see such ranges through memory and have no contracts;
provers such as Dafny prove and do not optimise. AIL has both in one tool. ADR 1324 turned
`vpmaddubsw` down because it is wrong for some inputs; with a proved range it is right.

**Needs.** kksimp/ail#1632 item 1, plus ranges on elements (a `bytes` whose values are known
to be within a range by construction).

## 7. Equal variants chosen by measurement at run time

**What.** ail-llm holds constants found by timing on one machine: `CHUNK` 128, `ROWS` 16,
`ACCEL_MIN` 4096, "attention in parallel from 128 positions", "blocks from 7 tokens". Each
picks between forms that give the same bits. conc.par.21 already times a region and picks
pool or in-order. Extend the same table to any set of forms the compiler knows are equal
(block sizes, unroll factors, dispatch levels, CPU or GPU after idea 5): time them in
production and keep the fastest per site and machine.

**Why AIL.** Autotuners (ATLAS, FFTW) tune offline and their plans change results, so they
cannot switch mid-run. Here every variant is the same function by construction, so
switching is unobservable. **New:** tuning as a scheduling decision.

## 8. Region fusion from effects

A decoded token is 113 parallel regions with microseconds of pure serial code between them
(kksimp/ail#1631). llama.cpp solves this with a hand-written thread pool that spins. The AIL
compiler knows the glue is pure and the regions independent, so it can turn the run into one
region whose workers stay on while one of them runs the glue: the programmer writes plain
comprehensions and gets the hand-written pool. Needs the runtime half of #1631 first.

## 9. Vector math equal to scalar math

AIL's `exp` is AIL code. Defined branch-free, its vector form runs the same operations per
lane, so `[f(x).exp() for x in xs]` vectorises with the scalar bits. A C library's vector
`exp` differs from its scalar one, which is why exact programs cannot use it. SwiGLU and
softmax are 4 ms of a token now and 10% after the kernel fixes. Filed as #1632 item 3.

## 10. Layout chosen by the compiler

Values in AIL have no identity, so the representation of a `List[List[float]]` that is
always rectangular, or of a `List[float]` that only ever holds f32 values, is the
compiler's to choose: one flat block, four bytes an element. ail-llm does this by hand
(feature-major lists, the planned move to f32). Array languages flatten nested arrays; a
systems language with a collector does not. A large compiler change; listed for the record.

## 11. Exact zero skipping

After SwiGLU many activations are near zero, and quantized to integers (idea 5) they are
exactly zero. A product stored column-major can skip a zero input's whole column, and the
result is the same integer. `down` is 24% of a token. **Measure first** on the real model:
the share of `down`'s 8,960 inputs that quantize to zero at 8 bits. Under 30%, drop it.

## 12. A build specialised to the model

`ail build` with the model's `config.json` as compile-time constants: every trip count is a
constant, so loops unroll, bounds checks fold, the pool's decisions are static, and the
Metal kernels compile at build time instead of at the first token. MLC and TVM compile
models ahead of time with a separate compiler; here it is the ordinary compiler and
ordinary constants. Costs a build per model, so it is for the model ail-edit ships.

## 13. Certified head

For greedy decoding only the largest logit matters. Compute every row from the weights'
high bits, bound each row's error, and finish only rows whose bound reaches the best.
Integer sums make the bound sound. I expect worst-case bounds to be too loose in 1,536
dimensions to prune much; a NumPy check on real hidden states settles it in an hour. Idea
3's mask gets most of the same saving with certainty.

## Not worth doing

- Fast-math or reassociation flags: every idea above stands on exact results.
- A platform BLAS or MLX behind the kernels: the designer ruled it out (kksimp/ail#1599),
  and it would end ideas 1, 2, 4 and 5.
