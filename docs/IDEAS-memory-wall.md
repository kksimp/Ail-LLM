# More tokens out of each pass over the weights

2026-11-29, research lane `ideas-memory`. The frame is [RESEARCH.md](RESEARCH.md): a pass
reads the weights once, a pass can carry several tokens with the bits each would get
alone, so decode speed is tokens a pass times passes a second. This file asks what else
could ride in a pass or save one, and ranks the answers by counts on real output.

Counted means: replayed offline over recorded greedy runs of the real 1.5B coder model
with `tools/replay/replay.py`; no timing, so the machine's load does not enter. Timed
means one run on the shared 4-core cloud box under the box's run lock. Nothing ran on the
Mac.

## The bound

A pass of `k` tokens costs `cost(k)` single steps. With every draft right, decode is
`K / cost(K)` times plain decoding for `K` tokens a pass:

| Cost table | cost(1..K), in steps | Bound |
|---|---|---|
| exact mode today (lane brief) | 1, 1.7, 2.2, 2.6, 2.8 | 5 / 2.8 = 1.79 |
| `--act 8` today (5 and 8 tokens measured, the rest between) | 1, 1.7, 2.2, 2.6, 2.8, 2.97, 3.13, 3.3 | 8 / 3.3 = 2.42 |
| a C kernel at the memory wall (RESEARCH section 0) | 1, 1.16, 1.28, 1.54, .., 2.46 for 8 | 8 / 2.46 = 3.25 |

A chain of `d` drafts whose tokens are each right with chance `p` gives
`1 + p + .. + p^d` tokens for `cost(d + 1)` steps. It pays when that sum is above the
cost: for four drafts today `p` must be above 0.71 (`1 + p + p^2 + p^3 + p^4 = 2.8`), for
one draft above 0.70. At the wall one draft pays from `p = 0.16` and four from about 0.42.
So today only near-certain drafts pay, and the cost table, not the predictor, is what
keeps weak predictors out.

Timed here (exact mode, `ail-llm blocks`, best of 2, one run): a step without the head
175.6 ms; `steps_hidden` of 1 to 5 tokens 1.22, 1.76, 2.40, 2.76, 2.77 steps; the head for
1, 2, 3, 5 tokens 28.2, 43.7, 65.5, 70.7 ms. Two things in it: the multi-token path costs
1.22 steps for one token, so about a fifth of a step is fixed cost of that path and not
of a lane; and the fifth token is free (15 of 16 lanes against 12).

## The replay tool

`tools/replay/record.sh MODEL_DIR OUT.jsonl` records the prompt's ids and the chosen ids
of one greedy run per prompt file (`AIL_LLM_PROMPT_IDS=1` makes `ail-llm` print the
prompt's ids). `tools/replay/replay.py RUNS.jsonl --cost exact|act8|wall|a,b,c..` then
plays draft policies against them: a pass feeds the chosen token and the drafts, keeps
the drafts the recorded run agrees with, and is charged `cost(tokens fed)`.

Check against the engine: for the six runs that also exist with lookup drafts on, the
replay's "shipped" policy gives the engine's own `drafts:` line every time (60 of 64, 61
of 68, 2 of 16, 93 of 93 three times).

`tools/replay/runs.jsonl` holds 8 runs, 840 generated tokens: plain greedy runs of this
model made by other lanes on this box, with the prompt's ids rebuilt by `ail-llm
tokenize` and checked against each run's prompt token count. Six are edits of a file in
the prompt (three of them AIL files whose first 120 output tokens copy the prompt), one a
bug fix with an explanation, one new code. That is thin for new code: one run. The 14
prompts of `tools/replay/prompts/` (six of new code) were queued behind the box's run
lock and had not run when this was written; `record.sh` then `replay.py` gives the wider
table.

## Counts

Speedup is tokens per step against plain decoding. "kept%" is drafted tokens the model
chose.

Exact mode, cost 1, 1.7, 2.2, 2.6, 2.8:

| Policy | All | Passes | Drafted | Kept | kept% | Edit | Fix | New code |
|---|---|---|---|---|---|---|---|---|
| none | 1.000 | 832 | 0 | 0 | | 1.000 | 1.000 | 1.000 |
| shipped (repeat of 3 to 12, pause) | 1.398 | 368 | 503 | 464 | 92 | 1.554 | 1.343 | 0.958 |
| chain, shortest match 1 | 1.135 | 324 | 900 | 508 | 56 | 1.357 | 1.128 | 0.628 |
| chain, shortest match 2 | 1.348 | 342 | 608 | 490 | 81 | 1.543 | 1.262 | 0.864 |
| chain, shortest match 3 | 1.395 | 362 | 519 | 470 | 91 | 1.563 | 1.343 | 0.933 |
| chain, shortest match 4 | 1.384 | 378 | 496 | 454 | 92 | 1.553 | 1.285 | 0.943 |
| chain, shortest match 6 | 1.383 | 398 | 449 | 434 | 97 | 1.539 | 1.234 | 1.000 |
| chain, shortest match 8 | 1.357 | 420 | 427 | 412 | 96 | 1.503 | 1.207 | 1.000 |
| chain cut by expected value | 1.380 | 382 | 490 | 450 | 92 | 1.548 | 1.296 | 0.933 |
| tree, 2 or 3 candidates a node, cut by expected value | 1.380 | 382 | 490 | 450 | 92 | 1.548 | 1.296 | 0.933 |
| resync after a miss: substitution, 1 pass | 1.354 | 352 | 580 | 480 | 83 | 1.537 | 1.311 | 0.867 |
| resync: substitution and insertion as two branches, 3 passes | 1.296 | 349 | 649 | 483 | 74 | 1.500 | 1.200 | 0.811 |
| chain 3 with the other runs as extra history | 1.341 | 358 | 582 | 474 | 81 | 1.505 | 1.343 | 0.867 |
| the repeat chain cut to exactly what is kept (needs the future) | 1.482 | 324 | 508 | 508 | 100 | 1.619 | 1.441 | 1.062 |
| every draft right | 1.775 | 168 | 664 | 664 | 100 | 1.774 | 1.776 | 1.776 |

The longest match counted (4, 6, 8, 12, 16, 24, 48 tokens) changes nothing: 1.386 to 1.395.

The same policies under the other two tables:

| Policy | `--act 8` all | edit | wall all | edit | fix | new code |
|---|---|---|---|---|---|---|
| shipped | 1.601 | 1.925 | 1.848 | 2.369 | 1.534 | 0.977 |
| chain, shortest match 3 | 1.612 | 1.942 | 1.886 | 2.403 | 1.729 | 0.950 |
| chain cut by expected value | 1.557 | 1.867 | 1.936 | 2.406 | 1.740 | 1.040 |
| the repeat chain cut to what is kept | 1.761 | 2.048 | 2.130 | 2.591 | 2.066 | 1.147 |
| every draft right | 2.401 | 2.396 | 3.237 | 3.234 | 3.245 | 3.245 |

How often a candidate is the model's token, where the history is the true one (the
candidate is the token after an earlier occurrence of the last `n` tokens; rank 0 is the
longest match, then the most recent):

| Match length `n` | rank 0 right | rank 1 right | rank 2 right |
|---|---|---|---|
| 1 | 19 of 97 = 20% | 20 of 321 = 6% | 3 of 231 = 1% |
| 2 | 22 of 42 = 52% | 1 of 82 | 0 of 35 |
| 3 | 19 of 23 = 83% | 0 of 44 | 0 of 12 |
| 4 | 14 of 19 = 74% | 0 of 4 | 0 of 3 |
| 5 | 13 of 14 | 0 of 4 | |
| 6 | 12 of 13 | 0 of 3 | |
| 7 to 9 | 30 of 33 = 91% | 0 of 2 | |
| 10 and more | 498 of 502 = 99.2% | 0 of 1 | |

743 of 832 positions have some candidate; at 627 (75%) the first candidate is right.

Tokens a pass, with a linear cost `1 + s (k - 1)` (all runs; edits in brackets):

| `K` | `s = 0.45`, chain 3 | cut to what is kept | all right | `s = 0.2`, chain 3 | cut to what is kept | all right |
|---|---|---|---|---|---|---|
| 2 | 1.24 (1.30) | 1.27 | 1.37 | 1.39 (1.52) | 1.45 | 1.66 |
| 5 | 1.40 (1.57) | 1.51 | 1.78 | 1.79 (2.17) | 1.95 | 2.77 |
| 8 | 1.42 (1.64) | 1.58 | 1.92 | 1.91 (2.44) | 2.14 | 3.31 |
| 16 | 1.34 (1.63) | 1.64 | 2.05 | 1.92 (2.61) | 2.31 | 3.94 |
| 32 | 1.19 (1.49) | 1.67 | 2.13 | 1.82 (2.54) | 2.41 | 4.41 |

A fixed-length chain peaks near 8 to 16 tokens a pass and then loses to its own misses.
Starting at 7 drafts and doubling after a pass kept whole gives 2.01 against 1.92 at
`K = 16` and 2.05 against 1.82 at `K = 32` (`s = 0.2`).

An imagined drafter for the positions where no repeat is found, right with chance `q` a
token, costing `price` steps a drafted token (speedup over all 8 runs; without it the
chain gives 1.395, 1.612 and 1.886):

| `q` | exact, price 0 | 0.1 | 0.2 | `--act 8`, price 0 | 0.1 | wall, price 0 | 0.1 | 0.2 |
|---|---|---|---|---|---|---|---|---|
| 0.5 | 1.395 | 1.395 | 1.395 | 1.612 | 1.612 | 2.113 | 1.993 | 1.919 |
| 0.7 | 1.395 | 1.395 | 1.395 | 1.612 | 1.612 | 2.471 | 2.328 | 2.200 |
| 0.8 | 1.502 | 1.421 | 1.395 | 1.772 | 1.638 | 2.495 | 2.420 | 2.292 |
| 0.9 | 1.628 | 1.555 | 1.488 | 2.077 | 1.910 | 2.738 | 2.530 | 2.365 |
| 0.95 | 1.705 | 1.632 | 1.564 | 2.246 | 2.085 | 3.023 | 2.768 | 2.518 |

## What the counts say

1. **The shipped schedule is at its predictor's ceiling.** 1.398 against 1.482 for the
   same repeats cut by an oracle: 6% is all a better schedule can add in exact mode, and
   match-length gating, shorter matches, longer matches and no pause each land within 1%
   or lose. Leave `spec.ail` as it is.
2. **Trees from repeats are worth nothing.** A second candidate is right in 20 of 321
   cases at match length 1 and in 1 of 183 beyond; the expected-value cut never picks a
   sibling under any of the three tables, so the tree row equals the chain row to the
   digit. A tree needs candidates from a model (its second-best token), not from repeats.
3. **Edit-aware resync loses.** Drafting from the old place in the source after a miss
   (substitution, insertion, or both as branches) keeps 10 to 19 more tokens over 840 and
   pays for them with 60 to 180 more wasted lanes: 1.25 to 1.35 against 1.395. The repeat
   lookup already finds its place again after three tokens.
4. **The other runs as extra history lose** (1.341): they are unrelated prompts, so their
   matches are short and wrong. A project's own files were not tried.
5. **What is left is the cost table and new text.** Edits sit at 1.55 of 1.79 possible.
   The same drafts are worth 1.93 on edits under the `--act 8` table and 2.4 at the wall.
   New code has no repeats (2 of 16 kept), and a drafter for it must be right 80% of the
   time a token at under 0.2 steps a token to pay today, but only 50% at the wall.

For the owner's question (does fast mode pass llama.cpp): the M2 measures 23.1 tok/s with
`--act 8` against 47. If the Mac's passes cost what the cloud's do (not measured), edits
count to 23.1 x 1.93 = 44.5 tok/s, level with it, and new code stays at 23. The route past
it on every prompt is the cost table (rank 1), which lifts both factors.

## Ranked list

Gain is on decode tokens a second; expected = gain x confidence.

| # | Idea | Gain | Confidence | Expected | Arithmetic |
|---|---|---|---|---|---|
| 1 | Cheaper extra lanes: the kernel at the wall's cost table | edits 1.55 to 2.40, all 1.40 to 1.89 (+35%) | 0.7 | +25% | counted with the wall table; the table itself is a C measurement (RESEARCH section 0) |
| 2 | The multi-token path's fixed cost | up to +0.2 steps a drafted pass: 2.8 to 2.6 is +5% on edits | 0.5 | +2.5% | timed: 1.22 steps for one token on that path |
| 3 | Wider passes that grow after a pass kept whole (`--act 8`, 16 lanes) | +5% at 16 tokens, +13% at 32 | 0.5 | +2.5% | counted, `s = 0.2`; needs the timed cost of 9 to 16 tokens |
| 4 | A drafter for new text | exact: 0 below `q = 0.8`, +8% at 0.8 and free, +17% at 0.9; wall: +12% at 0.5, +31% at 0.7 | 0.2 | +2 to 6% | the imagined-drafter table; no such drafter measured here |
| 5 | Heads only as far as drafts are likely kept | at most 0.1 step of 2.8 (3%) | 0.3 | +1% | timed: 5 heads cost 2.5 heads = 0.40 step; one head then four more costs 0.16 + p x 0.37 |
| 6 | A table of layer 0's q, k, v per token | 0.12% of a step | 1.0 | +0.1% | below the 2% bar: not built |
| 7 | Trees from repeat candidates | 0 | 0.95 | 0 | counted: never chosen |
| 8 | Passes overlapped in time (pipelining) | 0 at the wall | 0.9 | 0 | argument below |
| 9 | Resync drafts, session history | negative | 0.8 | negative | counted |

### 1 and 2. The cost table

Every count above scales with it. Today the second token of a pass costs 0.7 steps where
the C kernel pays 0.16, and that single number is why match length 1 or 2 loses, why a
70%-right drafter is worth nothing, and why edits stop at 1.55. Work is in AIL's block
kernel (kksimp/ail issues 1653 and 1698: tokens in lanes at broadcast-weight cost, the
group scale applied inside) and on our side in the path around it: the timed 1.22 steps
for a single token through `steps_hidden` says about 40 ms a pass is spent outside the
lanes (packing per token, the read back of three sums a row and token, lists of lists).
Not profiled here. When the table changes, run the replay with `--cost` to set
`SHORT_MAX` and `MATCH_MIN` again: at the wall the expected-value cut passes the fixed
chain (1.936 against 1.886).

### 3. Passes that grow

`steps_max(true)` is 16 but `SHORT_MAX8` is 8. A repeat that has just been kept whole is
99% right a token (the 10-and-more row), so the pass after it can be 16 wide; after a
miss, back to 8. Counted +5% over the 8 runs with a slope of 0.2 steps a token. The
`--act 8` timings of 9 to 16 tokens were queued behind the run lock and had not come
back; with them it is a ten-line change in `Spec.drop` and `Spec.next` (the block path's
`size` already doubles this way).

### 4. A drafter for new text

The pass has room and nothing to put in it. The table says how good a filler must be.
Candidates and why none is built here:

- The model at 8 bits drafting for the model exact: an 8-bit step is about 0.6 of an
  exact one, so four drafted tokens cost 2.4 steps before the 2.8 of the checking pass.
  Negative at any accuracy.
- A smaller model: three or four serial passes over a third of the bytes cost about 1.3
  steps for four tokens (price 0.3). Today +2% at `q = 0.9` and nothing at 0.8 (1.426
  and 1.395 against 1.395); at the wall +15% at `q = 0.8` (2.178 against 1.886). Needs a
  second model on disk.
- The GPU's inexact path as drafter (RESEARCH section 3): price near 0 on the CPU's
  clock, `q` likely above 0.95. This is the one that reaches the bound, 1.7 exact and 2.2
  to 2.3 with `--act 8`, on every prompt. It is then exactness that the CPU adds, not
  speed over the GPU alone.
- A table of the model's own earlier output by its last few tokens (the memo, keyed by a
  suffix instead of the whole prefix): the unrelated-runs row above is a small version of
  it and loses; a large one was not tried.

### 5. Heads

The pass computes all five heads at once (timed 70.7 ms against 28.2 for one). If the
first draft is refused, four were wasted. One head first and the rest only if the first
draft is kept costs `0.16 + p x 0.37` steps against 0.40; with shipped drafts `p` is 0.92
and the two are level, so it only matters for low-confidence drafts, which do not pay
anyway today.

### 6. Layer 0 is free of context, and it is 0.12%

Layer 0's attention input is `rms(embedding[token])`, so its q, k and v before the
rotation are a pure function of the token, and a table of them is exact. They are 2,048
rows of 1,536 columns: 3.1 M of the 1,543 M weights a token reads (0.20%), or 0.2 ms of a
175.6 ms step at the 100 ns a row measured for these products (0.12%). Nothing further
generalises: layer 0's attention output already mixes the earlier tokens, so `o`, `gate`,
`up` and `down` of layer 0 depend on the whole prefix, and a table over (token, previous
token) covers only position 1. The prefix cache is the form of this idea that pays.

### 8. Passes overlapped in time

Starting pass n+1 on a guessed token while pass n finishes cannot beat the wall. The
wall is bytes read a token: tokens a second = bandwidth / bytes a token. Two tokens share
a read only when they are at the same layer at the same time, which is a wider pass. A
guessed token that starts while its parent is in a later layer reads the early layers'
weights for itself: the bytes a token stay the same, and a wrong guess adds some. Below
the wall (today: the M2 is bound by the kernel, not memory) there are no idle cores to
give it: `par` already uses all of them, and the idle time inside a pass (31% of worker
samples waiting, 12% spinning, RESEARCH "One decoded token on the M2") is between
parallel steps, which lanes of the same pass or fewer, larger steps use without a guess.
A guess from an early layer also costs a head (13% of a step) to make. AIL would allow
it (`spawn` with copies of the arguments, a cache copy shares its blocks, `wait` before
the scope ends); the arithmetic does not.

### The sixteenth lane

Five exact tokens use 15 lanes. The spare lane could carry one 8-bit token, but a token
in a pass must be known before the pass, its 8-bit result cannot be kept in an exact
cache, and all it can give is a guess at one token the next pass's lookup already
drafts at 99% when there is a repeat, and cannot place when there is none. No gain.

## Not tested

- New code beyond one run; the 14 prompts of `tools/replay/prompts/`.
- The timed `--act 8` cost of 1 to 16 tokens, and any cost table on the Mac.
- Sampling: every count is greedy.
- A project's files or a long memo as extra history.
- Where the multi-token path's fixed fifth of a step goes.
