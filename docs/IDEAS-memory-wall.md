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

| Cost table | cost(1..K), in steps of the mode | Bound |
|---|---|---|
| exact mode today (lane brief) | 1, 1.7, 2.2, 2.6, 2.8 | 5 / 2.8 = 1.79 |
| `--act 8` today (timed here, below) | 1, 2.29, 3.01, 3.34, 3.74, 4.48, 4.56, 5.28, 5.35, 5.43, 5.51, 5.9, 6.31, 6.66, 7.34, 7.42 | 8 / 5.28 = 1.51; 16 / 7.42 = 2.16 |
| a C kernel at the memory wall (RESEARCH section 0) | 1, 1.16, 1.28, 1.54, .., 2.46 for 8 | 8 / 2.46 = 3.25 |

A chain of `d` drafts whose tokens are each right with chance `p` gives
`1 + p + .. + p^d` tokens for `cost(d + 1)` steps. It pays when that sum is above the
cost: for four drafts in exact mode `p` must be above 0.71
(`1 + p + p^2 + p^3 + p^4 = 2.8`), for one draft above 0.70. At the wall one draft pays
from `p = 0.16` and four from about 0.42. So today only near-certain drafts pay, and the
cost table, not the predictor, is what keeps weak predictors out.

Timed here, exact mode (`ail-llm blocks`, best of 2, one run): a step without the head
175.6 ms; `steps_hidden` of 1 to 5 tokens 214.6, 309.9, 421.9, 485.7, 487.5 ms (1.22,
1.76, 2.40, 2.76, 2.77 steps); the head for 1, 2, 3, 5 tokens 28.2, 43.7, 65.5, 70.7 ms.
Two things in it: the multi-token path costs 1.22 steps for one token, so about a fifth
of a step is that path's own cost and not a lane's; and the fifth token is free (15 of 16
lanes against 12).

Timed here, `--act 8` (the same command, one run): a step without the head 116.0 ms;
`steps_hidden` of 1 to 16 tokens 129, 259, 346, 381, 424, 557, 511, 606, 678, 661, 594,
635, 678, 713, 795, 793 ms; the head for 1, 2, 3, 5, 8 tokens 14.0, 38.0, 46.0, 62.4,
92.5 ms. So in this mode a second token costs more than a whole step (2.29), eight cost
5.3 and sixteen about 7.4. The lane brief's "8 tokens cost 3.3 steps" is in exact-mode
steps (606 ms of 176), not in steps of this mode. The table above adds the heads (4, 6
and 7 between the timed ones, 9 to 16 at 10 ms a token more) and lets no width cost more
than the next. It is one noisy reading.

## The replay tool

`tools/replay/record.sh MODEL_DIR OUT.jsonl [N]` records the prompt's ids and the chosen
ids of one greedy run per prompt file (`AIL_LLM_PROMPT_IDS=1` makes `ail-llm` print the
prompt's ids). `tools/replay/replay.py RUNS.jsonl --cost exact|act8|act8-16|wall|a,b,c..
[--stats] [--hypo] [--per-run]` then plays draft policies against them: a pass feeds the
chosen token and the drafts, keeps the drafts the recorded run agrees with, and is
charged `cost(tokens fed)`.

Check against the engine: the 16 runs that were also made with lookup drafts on print a
`drafts: A of B` line. The replay's "shipped" policy gives the same A and B for 15 of
them. The sixteenth ends at an end-of-text token, where the engine drafted 4 tokens past
the end that the replay does not know of (6 of 28 against 6 of 24).

`tools/replay/runs.jsonl` holds 18 runs, 2,032 generated tokens:

- 10 recorded here with `record.sh` from `tools/replay/prompts/` (120 tokens each): six
  of new code, unit tests for a function, a translation to another language, a JSON
  answer, an explanation;
- 8 plain greedy runs of this model made by other lanes on this box, the prompt's ids
  rebuilt with `ail-llm tokenize` and checked against each run's prompt token count: six
  edits of a file in the prompt (three are AIL files whose first 120 output tokens copy
  the prompt), a bug fix with an explanation, one of new code.

The four edit prompts of `tools/replay/prompts/` were not recorded (the box's run lock).

## Counts

Speedup is tokens per step against plain decoding in the same mode.

Exact mode, cost 1, 1.7, 2.2, 2.6, 2.8:

| Policy | All | Passes | Kept of drafted | Edit | Fix | New code | Tests | JSON | Explain | Translate |
|---|---|---|---|---|---|---|---|---|---|---|
| none | 1.000 | 2014 | | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| shipped (repeat of 3 to 12, pause) | 1.138 | 1436 | 578 of 740 | 1.558 | 1.343 | 0.991 | 1.131 | 1.005 | 0.988 | 0.959 |
| chain, shortest match 1 | 0.855 | 1232 | 782 of 2465 | 1.357 | 1.128 | 0.691 | 0.976 | 0.909 | 0.674 | 0.624 |
| chain, shortest match 2 | 1.074 | 1331 | 683 of 1201 | 1.543 | 1.262 | 0.906 | 1.106 | 0.960 | 0.938 | 0.934 |
| chain, shortest match 3 | 1.134 | 1401 | 613 of 832 | 1.563 | 1.343 | 0.979 | 1.181 | 1.012 | 0.969 | 0.959 |
| chain, shortest match 4 | 1.142 | 1446 | 568 of 706 | 1.553 | 1.285 | 0.998 | 1.144 | 1.049 | 0.988 | 0.955 |
| chain, shortest match 6 | 1.147 | 1501 | 513 of 562 | 1.539 | 1.234 | 1.013 | 1.214 | 0.995 | 0.971 | 1.000 |
| chain, shortest match 8 | 1.132 | 1549 | 465 of 511 | 1.503 | 1.207 | 1.003 | 1.144 | 0.980 | 1.000 | 1.000 |
| chain cut by expected value | 1.137 | 1462 | 552 of 687 | 1.542 | 1.296 | 0.994 | 1.144 | 1.021 | 0.988 | 0.955 |
| tree, 2 or 3 candidates a node, cut by expected value | 1.137 | 1462 | 552 of 687 | 1.542 | 1.296 | 0.994 | 1.144 | 1.021 | 0.988 | 0.955 |
| resync after a miss: substitution, 1 pass | 1.096 | 1362 | 652 of 1049 | 1.537 | 1.311 | 0.942 | 1.162 | 0.952 | 0.946 | 0.905 |
| resync: substitution and insertion as two branches, 3 passes | 1.032 | 1350 | 664 of 1330 | 1.500 | 1.200 | 0.882 | 1.037 | 0.902 | 0.889 | 0.850 |
| chain 3 with the other runs as extra history | 1.064 | 1325 | 689 of 1258 | 1.492 | 1.343 | 0.912 | 0.996 | 0.997 | 0.941 | 0.867 |
| the repeat chain cut to exactly what is kept (needs the future) | 1.246 | 1232 | 782 of 782 | 1.619 | 1.441 | 1.090 | 1.340 | 1.190 | 1.070 | 1.075 |
| every draft right | 1.775 | 407 | 1607 of 1607 | 1.774 | 1.776 | 1.776 | 1.776 | 1.776 | 1.776 | 1.773 |

With the shipped pause and 4 drafts, the shortest match 3, 4, 5, 6, 8 gives 1.138, 1.136,
1.148, 1.148, 1.132. Over the 8 edit and fix runs the longest match counted (4 to 48
tokens) changes nothing: 1.386 to 1.395.

`--act 8`, the timed table, by the most drafts a pass (`SHORT_MAX8 - 1`) and the shortest
match, all with the pause:

| Most drafts | Shortest match | All | Passes | Kept of drafted | Edit | Fix | New code | Tests | JSON | Explain | Translate |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 3 | 1.035 | 1436 | 578 of 740 | 1.235 | 1.138 | 0.956 | 1.005 | 0.945 | 0.966 | 0.914 |
| 7 (before) | 3 (before) | 1.042 | 1408 | 606 of 853 | 1.351 | 1.125 | 0.933 | 1.015 | 0.937 | 0.937 | 0.894 |
| 7 | 5 | 1.079 | 1441 | 573 of 688 | 1.336 | 1.149 | 0.990 | 1.089 | 0.945 | 0.973 | 0.928 |
| 11 | 3 | 1.095 | 1371 | 643 of 1025 | 1.686 | 1.286 | 0.925 | 1.082 | 0.919 | 0.928 | 0.879 |
| 11 | 4 | 1.112 | 1393 | 621 of 914 | 1.650 | 1.232 | 0.949 | 1.145 | 0.959 | 0.955 | 0.894 |
| 11 (now) | 5 (now) | 1.133 | 1413 | 601 of 800 | 1.624 | 1.204 | 0.990 | 1.168 | 0.942 | 0.968 | 0.923 |
| 11 | 6 | 1.130 | 1449 | 565 of 730 | 1.629 | 1.115 | 0.989 | 1.136 | 0.922 | 0.960 | 1.000 |
| 11 | 8 | 1.122 | 1498 | 516 of 652 | 1.571 | 1.124 | 0.988 | 1.074 | 0.938 | 1.000 | 1.000 |
| 15 | 3 | 1.068 | 1368 | 646 of 1181 | 1.703 | 1.249 | 0.896 | 1.012 | 0.878 | 0.924 | 0.849 |
| 15 | 5 | 1.128 | 1406 | 608 of 863 | 1.672 | 1.184 | 0.978 | 1.166 | 0.915 | 0.956 | 0.912 |
| 15 | 8 | 1.130 | 1478 | 536 of 704 | 1.610 | 1.177 | 0.990 | 1.072 | 0.917 | 1.000 | 1.000 |
| 15, the repeat chain cut to what is kept | 1 | 1.228 | 1130 | 884 of 884 | 1.814 | 1.469 | 1.034 | 1.316 | 1.084 | 1.017 | 1.015 |
| every draft right, 16 a pass | | 2.109 | 135 | 1879 of 1879 | 2.110 | 2.106 | 2.106 | 2.106 | 2.106 | 2.106 | 2.140 |

The wall table (8 a pass):

| Policy | All | Edit | Fix | New code | Tests | JSON | Explain | Translate |
|---|---|---|---|---|---|---|---|---|
| shipped | 1.270 | 2.369 | 1.534 | 1.016 | 1.257 | 1.077 | 1.001 | 0.984 |
| chain, shortest match 2 | 1.248 | 2.403 | 1.702 | 0.968 | 1.367 | 1.074 | 0.969 | 0.965 |
| chain, shortest match 3 | 1.292 | 2.403 | 1.729 | 1.019 | 1.433 | 1.103 | 0.989 | 0.976 |
| 2 drafts, twice as many after each pass kept whole | 1.323 | 2.392 | 1.658 | 1.053 | 1.464 | 1.130 | 1.015 | 1.036 |
| chain cut by expected value | 1.343 | 2.410 | 1.816 | 1.059 | 1.599 | 1.178 | 1.011 | 1.037 |
| tree of 3, other runs as extra history, cut by expected value | 1.351 | 2.317 | 1.705 | 1.099 | 1.511 | 1.128 | 1.022 | 1.041 |
| the repeat chain cut to what is kept | 1.503 | 2.591 | 2.066 | 1.192 | 1.758 | 1.408 | 1.133 | 1.146 |
| every draft right | 3.242 | 3.234 | 3.245 | 3.245 | 3.245 | 3.245 | 3.245 | 3.245 |

How often a candidate is the model's token, where the history is the true one (the
candidate is the token after an earlier occurrence of the last `n` tokens; rank 0 is the
longest match, then the most recent):

| Match length `n` | rank 0 right | rank 1 right | rank 2 right |
|---|---|---|---|
| 1 | 100 of 433 = 23% | 46 of 583 = 8% | 14 of 403 = 3% |
| 2 | 76 of 166 = 46% | 4 of 139 | 0 of 61 |
| 3 | 51 of 79 = 65% | 3 of 56 | 0 of 15 |
| 4 | 38 of 54 = 70% | 0 of 6 | 0 of 3 |
| 5 | 32 of 38 = 84% | 0 of 5 | |
| 6 | 26 of 32 = 81% | 0 of 4 | |
| 7 to 9 | 58 of 68 = 85% | 0 of 4 | |
| 10 and more | 546 of 556 = 98.2% | 0 of 1 | |

1,426 of 2,014 positions have some candidate; at 927 (46%) the first candidate is right.

Tokens a pass, with a linear cost `1 + s (k - 1)` (all runs; the six edits in brackets):

| `K` | `s = 0.45`: chain 3 | 7 drafts, doubling when kept whole | cut to what is kept | all right | `s = 0.2`: chain 3 | doubling | cut to what is kept | all right |
|---|---|---|---|---|---|---|---|---|
| 2 | 1.11 (1.30) | | 1.16 | 1.37 | 1.18 (1.52) | | 1.25 | 1.66 |
| 5 | 1.13 (1.57) | | 1.27 | 1.78 | 1.28 (2.17) | | 1.45 | 2.76 |
| 8 | 1.11 (1.64) | 1.11 (1.64) | 1.30 | 1.92 | 1.30 (2.44) | 1.30 (2.44) | 1.50 | 3.32 |
| 16 | 1.00 (1.63) | 1.12 (1.71) | 1.32 | 2.05 | 1.25 (2.61) | 1.32 (2.68) | 1.54 | 3.94 |
| 32 | 0.88 (1.49) | 1.12 (1.73) | 1.33 | 2.13 | 1.17 (2.54) | 1.33 (2.77) | 1.56 | 4.41 |

An imagined drafter for the positions where no repeat of 3 is found, right with chance
`q` a token (given the ones before were), costing `price` steps a drafted token. Speedup
over all 18 runs; without it the plain chain gives 1.134, 1.012 and 1.292:

| `q` | exact, price 0 | 0.1 | 0.2 | 0.3 | `--act 8` (16 wide), price 0 | 0.1 | wall, price 0 | 0.1 | 0.2 | 0.3 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.3 | 1.134 | 1.134 | 1.134 | 1.134 | 1.012 | 1.012 | 1.411 | 1.326 | 1.292 | 1.292 |
| 0.5 | 1.134 | 1.134 | 1.134 | 1.134 | 1.012 | 1.012 | 1.642 | 1.476 | 1.395 | 1.322 |
| 0.7 | 1.134 | 1.134 | 1.134 | 1.134 | 1.012 | 1.012 | 1.933 | 1.747 | 1.594 | 1.466 |
| 0.8 | 1.316 | 1.198 | 1.134 | 1.134 | 1.012 | 1.012 | 2.111 | 1.880 | 1.721 | 1.586 |
| 0.9 | 1.503 | 1.377 | 1.271 | 1.180 | 1.284 | 1.140 | 2.406 | 2.097 | 1.838 | 1.697 |
| 0.95 | 1.606 | 1.475 | 1.364 | 1.268 | 1.553 | 1.386 | 2.761 | 2.305 | 2.007 | 1.802 |

## What the counts say

1. **In exact mode the shipped schedule is at its predictor's ceiling.** 1.138 against
   1.246 for the same repeats cut by an oracle, and no rule that does not see the future
   gets past 1.148. Shortest match 3 to 6, a cut by expected value and no pause are
   within 1% of each other. `spec.ail`'s exact-mode constants stay.
2. **Trees from repeats are worth nothing today.** A second candidate is right in 46 of
   583 cases at match length 1 and in 7 of 215 beyond. The expected-value cut never picks
   a sibling under the exact or `--act 8` tables (the tree row equals the chain row to
   the digit), and at the wall it adds 0.003. A tree needs candidates from a model (its
   second-best token), not from repeats.
3. **Edit-aware resync loses.** Drafting from the old place in the source after a miss
   (as if one token was replaced, or tokens were inserted, or both as two branches) keeps
   74 to 86 more tokens of 2,014 and pays with 235 to 500 more refused ones: 1.03 to 1.10
   against 1.138. The repeat lookup already finds its place again after three tokens.
4. **Other text as extra history loses** (1.064): the other runs are unrelated prompts,
   so their matches are short and wrong. A project's own files were not tried.
5. **Drafts cost speed on new text in `--act 8`.** With the rule as it was (7 drafts,
   shortest match 3) new code counts to 0.93, a translation to 0.89 and JSON to 0.94 of
   plain decoding, because a refused pass of 8 costs 5.3 steps there. Edits gain only
   1.35. Twelve tokens a pass and a shortest match of 5 count to 1.62 on edits and 0.99
   on new code (1.133 against 1.042 over all runs). Built, see rank 3.
6. **What is left is the cost table and new text.** Edits sit at 1.56 of 1.79 possible in
   exact mode and would be 2.4 at the wall's table. New text (new code, explanations,
   translations: 11 of the 18 runs) is level at best, and a drafter for it must be right
   80% of the time a token at under 0.2 steps a token to pay in exact mode, 90% with
   `--act 8`, but only 30 to 50% at the wall.

For the owner's question (does fast mode pass llama.cpp): the M2 measures 23.1 tok/s with
`--act 8` against 47. If the Mac's passes cost what the cloud's do (not measured), edits
count to 23.1 x 1.62 = 37 tok/s with this branch (31 before) and new code stays at 23.
Drafts alone do not get there. The route is the cost of an extra token in a pass (ranks 1
and 2): at the wall's table the same drafts give edits 2.4 times, and every prompt gains
from the kernel itself.

## Ranked list

Gain is on decode tokens a second; expected = gain x confidence.

| # | Idea | Gain | Confidence | Expected | Arithmetic |
|---|---|---|---|---|---|
| 1 | Cheaper extra tokens in a pass: the wall's cost table | edits 1.56 to 2.37 (+52%), all 1.14 to 1.27 (+12%), and with the cut by expected value 1.34 (+18%) | 0.7 | +8 to 12% over all prompts, +36% on edits | counted with the wall table; the table itself is a C measurement (RESEARCH section 0) |
| 2 | The multi-token path's own cost a token, outside the kernel | exact: 2.8 to 2.6 steps a pass, +5% on edits; `--act 8`: a second token costs 1.29 steps and later ones about 0.3, where the C kernel's costs 0.16: edits 1.62 towards the wall table's 2.4 | 0.5 | +2% exact, up to +20% on edits in `--act 8` | timed: 1.22 steps for one token on that path (exact); 50 ms a token of a 16-wide pass against a 116 ms step (`--act 8`) |
| 3 | `--act 8`: 12 tokens a pass and a shortest match of 5 (built) | all 1.042 to 1.133 (+8.7%); edits 1.35 to 1.62 (+20%); new code 0.93 to 0.99 | 0.6 | +5% in that mode | counted with the timed table, which is one noisy reading; A/B below |
| 4 | A drafter for new text | exact: 0 below `q = 0.8`, +16% at 0.8 and free, +33% at 0.9; wall: +27% at 0.5, +50% at 0.7 | 0.2 | +3 to 7% | the imagined-drafter table; no such drafter measured here |
| 5 | Heads only as far as drafts are likely kept | at most 0.1 step of 2.8 (3%) | 0.3 | +1% | timed: 5 heads cost 2.5 heads = 0.40 step; one head then four more costs 0.16 + p x 0.37 |
| 6 | A table of layer 0's q, k, v per token | 0.12% of a step | 1.0 | +0.1% | below the 2% bar: not built |
| 7 | Trees from repeat candidates | 0 | 0.95 | 0 | counted: never chosen |
| 8 | Passes overlapped in time (pipelining) | 0 at the wall | 0.9 | 0 | argument below |
| 9 | Resync drafts, other text as history | negative | 0.8 | negative | counted |

### 1 and 2. The cost table

Every count above scales with it. In exact mode the second token of a pass costs 0.7
steps where the C kernel pays 0.16, and that number is why match length 1 or 2 loses,
why a 70%-right drafter is worth nothing, and why edits stop at 1.56. With `--act 8` it
is worse: the kernel's lane for a token is one of sixteen, but the token costs 1.29 steps
as the second and about 0.3 as the twelfth. That is not the kernel. Work is in AIL's
block kernel (kksimp/ail issues 1653 and 1698: tokens in lanes at broadcast-weight cost,
the group scale applied inside) and on our side in the path around it: packing per
token, the read back of the sums a row and token, lists of lists, and the heads (two
heads cost 2.7 heads with `--act 8`). Not profiled here. When the table changes, run the
replay with `--cost` to set `SHORT_MAX`, `SHORT_MAX8`, `MATCH_MIN` and `MATCH_MIN8`
again: at the wall the cut by expected value passes every fixed rule (1.343 against
1.292).

### 3. Twelve tokens a pass and a surer match with `--act 8`

`steps_max(true)` is 16 and `SHORT_MAX8` was 8, set when 8 tokens were seen to cost as
much as 5 exact ones. In that mode's own steps the timed table says a token of a pass
keeps getting cheaper up to about 11 to 14 tokens (76 ms a token at 8, 53 at 12, 50 at
16), and a long repeat is 98% right a token, so wider wins on edits. The other half is
the refused pass: it costs 5.3 to 5.9 steps instead of 1, so a draft has to be surer than
in exact mode. A match of 3 is right 65% of the time, of 5 to 9 81 to 85%, of 10 and more
98%; with 11 drafts the shortest match 5 gives up 42 kept tokens of 643 and saves 183
refused ones of 382. Growing the pass only after one kept whole (7 drafts, then 15)
counts no better than a flat 11 and is not worth its state.

Built in `spec.ail`: `SHORT_MAX8 := 12`, `MATCH_MIN8 := 5`, `lookup_draft` takes the
shortest match. Exact mode is untouched. Output is unchanged by construction (drafts are
checked); `./run.sh samebits` and the ids below say the same.

A/B on the cloud box, `--act 8`, 120 tokens, the two builds in turn under the run lock,
generated tok/s of each run and the engine's count of drafts kept:

| Prompt | before (8 a pass, match 3) | now (12 a pass, match 5) | plain (`--no-lookup`) |
|---|---|---|---|
| rename a function in a 225-token file | 9.20, 10.86; 65 of 77 | 9.31, 11.45; 66 of 77 | 8.54 |
| new code (an LRU cache class) | 8.54, 8.90; 7 of 27 | 9.10, 9.36; 5 of 11 | 9.41 |
| translate a function to another language | 8.07, 8.14; 4 of 35 | 8.10, 8.25; 0 of 22 | 8.98 |

Best of two: +5% on the edit, +5% on new code (from 5% under plain decoding to level),
+1% on the translation, which still loses 8% to plain decoding: two passes of 11 drafts
from repeats of 5 and more were refused whole. The five runs of each prompt give one and
the same ids line (120, 120 and 112 tokens). This edit has short repeats (the renamed
function breaks them), so it shows little of the wider pass; the files copied whole,
where the count gives the most, were not timed.

### 4. A drafter for new text

The pass has room and nothing to put in it. The table says how good a filler must be.
Candidates, and why none is built here:

- The model at 8 bits drafting for the exact model: an 8-bit step is 0.66 of an exact one
  (116 ms of 176), so four drafted tokens cost 2.6 steps before the 2.8 of the checking
  pass. Negative at any accuracy.
- A smaller model: four serial passes over a third of the bytes cost about 1.3 steps
  (price 0.3). In exact mode +4% at `q = 0.9` and nothing at 0.8 (1.180 and 1.134 against
  1.134); at the wall +23% at `q = 0.8` (1.586 against 1.292). Needs a second model on
  disk.
- The GPU's inexact path as drafter (RESEARCH section 3): price near 0 on the CPU's
  clock, `q` likely above 0.95. This is the one that nears the bound on every prompt: 1.6
  in exact mode and 1.55 with `--act 8` at today's tables. It is then exactness that the
  CPU adds, not speed over the GPU alone.
- A table of the model's own earlier output by its last few tokens (the memo, keyed by a
  suffix instead of the whole prefix): the other-runs row above is a small version of it
  and loses; a large one was not tried.

### 5. Heads

The pass computes all five heads at once (timed 70.7 ms against 28.2 for one). If the
first draft is refused, four were wasted. One head first and the rest only if the first
draft is kept costs `0.16 + p x 0.37` steps against 0.40; at a match of 5 and more `p` is
0.81 to 0.98 and the two are level, so it only matters for low-confidence drafts, which
do not pay anyway today.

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
parallel steps, which more tokens in the same pass or fewer, larger steps use without a
guess. A guess from an early layer also costs a head (13% of a step) to make. AIL would
allow it (`spawn` with copies of the arguments, a cache copy shares its blocks, `wait`
before the scope ends); the arithmetic does not.

### The sixteenth lane

Five exact tokens use 15 lanes. The spare lane could carry one 8-bit token, but a token
in a pass must be known before the pass, its 8-bit result cannot be kept in an exact
cache, and all it can give is a guess at one token that the next pass's lookup already
drafts at 98% when there is a repeat, and cannot place when there is none. No gain.

## Not tested

- Any cost table on the Mac; the `--act 8` table a second time.
- Sampling: every count is greedy.
- A project's files or a long memo as extra history.
- Where the multi-token path's own cost goes (rank 2).
- The four edit prompts of `tools/replay/prompts/`.
