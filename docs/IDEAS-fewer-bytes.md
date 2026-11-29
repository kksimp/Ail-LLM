# Fewer weight bytes (or lanes) a token, same tokens: findings, 2026-11-29

Research lane `ideas-bytes`. The question: can a decode step read fewer of the 0.87 GB of
weights, or use fewer kernel lanes a token, while the chosen token stays exactly the one of
plain decoding? [RESEARCH.md](RESEARCH.md) section 3 rejected bounds over dimensions, lookup
tables, zero skipping and attention pruning on synthetic hidden states; this file measures
the same question on real ones and looks for what was missed.

Measured means: the 4-bit MLX build of the 1.5B coder model, exact mode, real head inputs
and layer inputs recorded from four greedy generations (`AIL_LLM_DUMP`, below), analysed in
NumPy; timings in a 4-core x86-64 cloud box shared by 14 lanes, one model run at a time,
noise about 10%. Nothing ran on the Mac.

## Result in one paragraph

Inside the reference's definition a step's weight bytes cannot fall by more than about 5%:
the layers' products need every bit of every weight (their results feed float sums whose
bits must match), and for the head any sound bound from a coarser copy of the weights needs
about 2.7 of the 4 bits a weight before it rejects a single row. What does work is the
other side of the product: **one `i8` lane of the activations instead of three gives every
head row an interval of 2.5 logits either side** (one standard deviation of the logits,
where the winner stands 11 above the mean), so greedy decoding needs the
exact value of a handful of rows of 151,936 (median 1 to 4, most 98). That is built
(`picks4`, `head_argmax`, `heads_argmax`), equal on 360 real states and in 22 generations,
and takes 70% of the full head's time for one token and 87 to 89% for five in a pass. It saves lanes, not bytes. Tokens a pass past the 16
lanes of one kernel call are built too (`rows4_kk`): the bytes a token fall to a third, the
time a token does not, because past two or three tokens a pass the box is bound by the
kernel and the fold, not by memory.

## Ranked list

| # | Idea | Bytes a token | Lanes | Measured | Status |
|---|---|---|---|---|---|
| 1 | Certified greedy head from one activation lane | same | head 3 to 1 a token | 70% of a head's time for one token, 87 to 89% for five; exact rows a pick: median 1 to 4, most 98; same ids in 22 runs | built, opt-in `AIL_LLM_PICK=1` |
| 2 | The same for top-k sampling (exact logits of the top set only) | same | head 3 to 1 or 2 | top 40: 874 exact rows after one lane (most 7,848), 53 after two (most 79) | not built |
| 3 | More tokens a pass than one kernel call holds | 1/2 at 10 tokens, 1/3 at 15 | same | 67 to 70 ms a token at 5, 10 and 15 tokens a pass: level | built (`steps_max` 15), not used by drafting |
| 4 | Head in two files: top 2 bits of every weight plus all bits of 256 fixed columns, the rest read for surviving rows | head 0.66, a pass 0.95 | same | 9% of rows survive (calibrated on one prompt, tested on another) | not built; needs a 2-bit kernel |
| 5 | Head as 3 bits + 1 bit | head 0.78, a pass 0.97 | same | 0.01% of rows survive | not built |
| 6 | Skip duplicate head rows (an index of classes) | head 0.985 | same | 2,226 of 151,936 rows repeat another exactly (one class of 1,599) | not built: 0.2% of a pass |
| - | Row norms, group norms, low rank, top 1 or 2 bits alone | no gain | | 76 to 100% of rows survive | dead, numbers below |
| - | Fewer than three digit planes for a group | | no gain | 0 of 231,504 groups fit two planes; cannot by arithmetic | dead |
| - | Constant groups (scale 0), zero inputs | no gain | | 0 of 24,118,272 groups; 0.005% of `down`'s inputs are zero (5.2% with `--act 8`, no aligned run of 16) | dead |

Arithmetic for the rows that are built or could be:

- A step's bytes: 868.5 MB, of which gate, up and down 74.9%, the head 15.1% (116.7 MB of
  weights and 14.6 MB of scales and biases), q, k, v and o 9.8%. Scales and biases are
  11.1% of every matrix's bytes and are read in full by any exact method (each is one term
  of a row's in-order float sum).
- #1 on the cloud box: a head is 18 to 22 ms of a 140 to 210 ms step; 30% of it is 5 to
  7 ms, about 3% of a step, which is inside this box's noise end to end (measured: level,
  table below). On the M2 the products are bound by the kernel, not by memory
  (RESEARCH.md, "Where a token's time goes"), so the estimate there is the lane count's:
  up to half the head, 4 to 6% of a token. Not measured.
- #4: 96 bytes of scales and biases + 384 (2 bits) + 64 (the other 2 bits of 256 columns)
  = 544 of 864 bytes a row for every row, the other 320 for 9% of them: 0.66 of the
  head's bytes, 0.051 of a step's. At most 5% where the head is bound by memory, nothing
  where it is not.

## 1. The head from the weight side: what a coarse copy of the weights can prove

A row's logit is `sum over groups of sc * sx * sum(q * xi) + bi * xs`. A two-stage head
reads a summary of each row, bounds the logit from above, and finishes only rows whose
bound reaches the best exact value. 120 real head inputs of a code generation (the bounds
were given the true best logit, the most favourable case):

| Summary of a row (an index built once) | Slack, in standard deviations of the logits | Rows surviving (greedy) | Head bytes read |
|---|---|---|---|
| Row norm (Cauchy-Schwarz) | 42 | 100% | 1.00 |
| Norm about the mean row | 38 | 98% | 0.98 |
| Per group: mean and norm about it | 40 | 100% | 1.22 |
| Top 1 bit of each weight | 31 | 100% | 1.33 |
| Top 2 bits | 13.5 | 87% (second prompt 76%) | 1.43 |
| Top 3 bits | 4.5 | 0.01% | 0.78 |
| Top 2 bits, all 4 of 256 fixed columns | 9.6 | 9% | 0.66 |
| Top 2 bits, all 4 of 512 fixed columns | 7.3 | 0.5% | 0.71 |
| Best rank-256 approximation, exact coefficients | 29 | 96% | 2.15 |
| Best rank-1024 | 12.6 | 71% | 5.46 |
| Best rank-1280 | 7.0 | 5% | 5.97 |

What the real states look like: the best logit sits 11.2 standard deviations above the
mean (8.6 to 14.1; a standard deviation is 2.3 logits), 6.1 logits above the second; the
cosine between the hidden state and the winning row is 0.24; the state's energy is not in
the head's principal directions (the top 256 hold 28.6% of the rows' energy and 18.5% of
the state's); `|x|_1 / |x|_2` is 27 of a possible 39, so the magnitude is spread over the
dimensions, and 256 fixed dimensions hold 29% of it.

Why this is a wall and not a weak bound. A sound bound must hold for every row that the
summary cannot tell from the real one. With `b` of 4 bits a weight known, those rows fill a
box of side `2^(4 - b)` code steps in 1,536 dimensions; its width along the hidden state is
at least that of a ball with as many points, about `9.5 * 2^(4 - b)` code steps times
`|x|_2`, while the logits' own spread is about 3.5 code steps times `|x|_2` and the best
sits 11 of those above the rest. So even the best possible summary needs `9.5 * 2^(4 - b)
< 11 * 3.5`, about 2 bits, before the first row can go, and a real one (bits of each
weight, with an `|x|_1` bound) needs 2.7 to 3: the table. Norms and low rank are the same
bound with fewer bits. The previous round's "bounds over dimensions are 39 times too
loose" is this, and real states do not escape it.

Not measured: cluster centroids with a radius. The radius is a norm about a centre, so it
must be 4 times smaller than the rows' norm about the mean row (slack 38 against the 9
that starts to reject); the spectrum above says a centre would have to explain 94% of a
row's energy.

## 2. The head from the activation side: one lane and an interval (built)

The exact kernel multiplies each 4-bit weight by a 22-bit integer `xi` in three `i8`
planes. Cut each group's `xi` to one `i8`: `xi = c * 2^k + e`, with `k` the group's
smallest shift that keeps `c` within 127, so `|e| <= 2^(k - 1)`. Then for any weights

```
sum(q * xi) = 2^k * sum(q * c) + 7.5 * sum(e) + sum((q - 7.5) * e)
|sum((q - 7.5) * e)| <= 7.5 * sum(|e|)
```

`sum(e)` and `sum(|e|)` depend on the input only, so one lane gives every row an interval
`A +- D` with `D = sum over groups of |sc| * sx * 7.5 * sum(|e|)`, plus 2^-40 of the sum
of the terms' magnitudes for float rounding (both chains round by less than 2^-45 of
it). A row can hold the largest logit only if its upper bound reaches the best lower
bound; those rows are computed by `rows4` as always, and the first largest of them is
`argmax(head_logits)`, ties included. If a bound is not ordered (a NaN) or more than an
eighth of the rows survive, the full product runs.

This is the "certified head" of RESEARCH.md 3.6, with the bound that makes it work: the
error is centred on the middle weight (as `Q_MID` does for `--act 8`), which halves it,
and it is an integer statement about the planes, so it is the same on every machine.

Measured on real head inputs (`ail-llm picks`):

| Head inputs of (120 states each) | Equal picks | Exact rows a pick: median, mean, most | Full head, one state | Pick, one state | Full heads, five states a pass | Picks, five a pass |
|---|---|---|---|---|---|---|
| code from scratch | 120 of 120 | 1, 2, 14 | 18.2 ms | 12.9 ms (70%) | 53.6 ms | 46.8 ms (87%) |
| edit a file | 120 of 120 | 1, 1, 10 | 22.2 ms | 15.7 ms (70%) | 55.4 ms | 49.5 ms (89%) |
| prose | 120 of 120 | 4, 5, 98 | 18.3 ms | 13.0 ms (71%) | 55.6 ms | 48.7 ms (87%) |

(Best of 3 a state. The interval's half width is 2.5 logits at the median, 1.07 standard
deviations of the logits, against a best logit 11 of them above the mean; cutting to
`|c| <= 63` doubles it and leaves a mean of 42 rows. One token runs the fold on scalars;
with several tokens it runs on lists of per-token sums, which is why five gain less: the
fold in AIL, not the lane count, is most of the pass. Two digit planes instead of the
shifted lane give a width of 0.29 logits and 1.1 rows, for two lanes.)

End to end (`--no-lookup` and with lookup drafts, 120 tokens, three prompts, alternated,
same session): the ids are identical in all 22 runs (18 below, and 4 more with the final
build: 5.60 against 5.72 tok/s, and 6.91 against 6.59 with lookup drafts); speed is level within noise, as the
arithmetic above says for this box.

| Prompt | Full head, tok/s | Pick, tok/s | Full, lookup drafts | Pick, lookup drafts |
|---|---|---|---|---|
| code from scratch | 5.40, 5.46 | 5.08, 5.42 | 5.51 (18 of 36 drafted chosen) | 5.21 |
| edit a file | 5.22, 5.39 | 5.29, 5.23 | 6.61 (38 of 49) | 6.57 |
| prose | 5.65, 5.43 | 5.58, 5.39 | 5.46 (3 of 12) | 5.32 |

The made-up tokens of `ail-llm blocks` are the bad case: their logits are flat, many rows
survive and a pick costs 117% of a head (one lane, then the full product). Real text gave
at most 98 exact rows. A caller that needs logits (sampling, `--logits`, the memo's last
logits) keeps the full head.

Where it goes next: on by default for greedy decoding once the generation loop carries
"a pick" as its own type instead of a list of one float; the same interval gives top-k
sampling its exact top set (#2: for the top 40, one lane leaves a mean of 874 rows to compute exactly, two lanes 53); `heads_argmax` already does the five states of
a short draft in five lanes instead of fifteen.

## 3. Digit planes: every group needs all three

`pack_planes` scales each group of 64 inputs so that `sum(|xi|) = 2,236,930`. The mean
`|xi|` is therefore 34,952, and two signed base-256 digits hold -32,896 to 32,639: at
least one input of every non-zero group needs the third plane, by arithmetic, for every
matrix and every input. Measured on real inputs of all 28 layers:

| Input of | Groups | Fit two planes | Largest `|xi|` of a group: least, median, most | Inputs with a non-zero third digit | Inputs that are zero | Zero with `--act 8` |
|---|---|---|---|---|---|---|
| q, k, v | 26,208 | 0 | 75,628 / 194,403 / 1,118,667 | 39% | 0.3% | 2.6% |
| o | 26,208 | 0 | 70,453 / 138,724 / 1,150,779 | 42% | 0.001% | 1.7% |
| gate, up | 26,208 | 0 | 75,150 / 138,871 / 1,434,414 | 43% | 0.001% | 1.6% |
| down | 152,880 | 0 | 83,184 / 224,548 / 2,067,430 | 36% | 0.005% | 5.2% |

(39 tokens of one generation, 28 layers. The last two columns answer experiment 7 of
RESEARCH.md: the real model's `down` inputs are zero far less often than the synthetic 7 to
16%, and never for 16 inputs in a row, so zero skipping has nothing to skip.)

Counting says the same for any other packing: a group's 64 inputs carry 64 x 22 bits and a
lane holds 64 x 8, so a token needs 2.75 lanes; five tokens in 16 lanes is the most there
is. Shifting a group by a constant (and paying it back from a stored sum of the weights)
does not help either: no group has a range under 65,536.

So the lane count of the exact mode is fixed by its reference. Two planes a token is a new
reference (a scale of `sum(|xi|) <= 2^21`, or 16-bit inputs), the open point of the
`--act 8` section of RESEARCH.md, not an exact shortcut.

## 4. More tokens a pass than one kernel call holds (built, level today)

`rows4_k` calls the kernel for four rows at a time (3 KB of weights). `rows4_kk` calls it
again over the same rows for the next five tokens while they are in the first-level
cache, so a pass over the weights serves any number of tokens and the bytes a token fall
with it. `steps_max` is 15 in the exact mode; `steps_hidden` of 15 equals 15 single steps
bit for bit on the real model (`ail-llm blocks`), and a unit test covers 6 to 33 tokens.

| Tokens a pass (`ail-llm blocks`, best of 3) | 1 | 2 | 3 | 4 | 5 | 8 | 10 | 12 | 15 |
|---|---|---|---|---|---|---|---|---|---|
| ms a pass | 143 | 218 | 308 | 333 | 333 | 620 | 679 | 905 | 1,055 |
| ms a token | 143 | 109 | 103 | 83 | 67 | 78 | 68 | 75 | 70 |

(An earlier run with best of 2, under more load: 90, 80 and 78 ms a token at 5, 10 and 15.)

A token costs the same at 5, 10 and 15 a pass: past a few tokens the pass is bound by the
kernel's lanes and the fold of its sums, not by memory, on this box as on the M2. So this
does not pay today, and drafting still uses 5 (`SHORT_MAX`). It will pay when the fold
moves into the kernel (kksimp/ail issue 1687) and for drafts of 6 to 14 tokens, which now
go through a block at 8 to 14 steps.

## 5. What else an index could hold

- Duplicate head rows: 2,226 rows equal another row bit for bit, weights, scales and
  biases (one class has 1,599 members: unused tokens). An index of classes would skip
  1.5% of the head, 0.2% of a step. With #1 it only saves a lane's work. Not worth a file.
- Constant groups (scale 0, so the group needs no weights): none in any matrix.
- The head's 4-bit codes carry 3.70 bits of entropy: nothing to pack, as RESEARCH.md found
  for synthetic weights.
- Layer 0's q, k and v depend on the token alone, so a table by token id would skip them:
  1.5 MB of 868, 0.2%.

## Debug flag and commands

- `AIL_LLM_DUMP=DIR` appends each head input of a generation (the normed last hidden
  state, `dim` little-endian doubles) to `DIR/head.f64`; with `AIL_LLM_DUMP_LAYERS=1` also
  every layer's four product inputs to `h.f64`, `att.f64`, `h2.f64` and `a.f64`. Only the
  one-token path (`--no-lookup`) is recorded.
- `ail-llm picks MODEL_DIR HEAD_F64 [REPS]`: `pick4` and `picks4` against the full head on
  such a file: equal picks, exact rows, times.
- `ail-llm blocks` also times `steps_hidden` up to 15 tokens and `heads_argmax`.
- `AIL_LLM_PICK=1`: greedy generation with no penalty takes its picks from
  `head_argmax` and `heads_argmax`.

## Not tested

The Mac and ARM64; `--act 8` (a pick falls back to the full head there); GGUF formats
(the same interval holds for any format whose codes are bounded; not written); sampling;
more than four prompts; the two-file head of #4 and #5 as code.

## Proposed AIL issue (not filed)

**`block_u4i8` that scales and bounds: one float a row, and an interval mode.** The head
pick and the decode rows both spend more time turning the kernel's group sums into floats
in AIL than in the kernel (issue 1687 asks for the scale fold). For the certified head the
fold is `acc += s * (ga[g] * sum + gb[g]) + z * xs[g]`, `dev += |s| * gt[g]` per group and
token, in order, with `s` and `z` 16-bit floats read from two byte offsets: the same shape
as the exact fold plus one more accumulator. Asked: a variant of `block_u4i8` (or of the
kernel of issue 1687) that takes the scale and bias offsets, the per-group float tables
and a flag, and returns per row and token the in-order float sum and, with the flag, the
sum of `|s| * gt[g]`. The sums must be the scalar loop's bit for bit (one fused chain per
token, no reassociation). And for #4: a `block_u2i8` over 2-bit codes (the top halves of
4-bit weights stored apart), same contract.
