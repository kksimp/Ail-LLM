# The checker gate

Opt-in mode, built 2026-11-29 (idea 15 of the AIL-only ideas), ported to the current
decode path 2026-12-03 (issue 100). While AIL code is generated, every finished line is
checked by `ail check`; an error is repaired at once with the KV cache kept. Code:
`src/llm/gate.ail`, `src/llm/gate_cmd.ail`; measurement: `tools/gate/run.sh MODEL_DIR`.

## Use

```sh
./run.sh MODEL_DIR "$(cat part.ail)" --gate -n 200 --stop-block   # continue an AIL file, gated
./run.sh MODEL_DIR "Write an AIL function that sums a list" --chat --gate
tools/gate/run.sh MODEL_DIR                                        # the measurement below: 20 tasks, gate against re-prompt
```

- Without `--chat` the prompt's text (with `--ids`, its tokens' text) is the start of the
  AIL program and the output its continuation; the prompt's own lines are never acted on.
  With `--chat` the output alone is checked as a program, so the model should answer in
  bare AIL (a Markdown fence line is an error the gate bans).
- Greedy only: a sampling flag other than `--temp 0` is refused. Drafts, memo files and
  the helper are dropped with one line on standard error (the gate has its own loop).
  Prefix files (`--load-cache`, `--save-cache`), `--logits`, `--stepwise`, `--act`,
  `--kv`, `--gpu-layers` and `--gpu-head exact` work as without it; `--gpu-head greedy`
  keeps the head on the CPU (a ban needs the next best logit).
- With `--gpu-token` the gate is not used: one line on standard error says so and
  decoding goes on there without it (if that mode falls back to the CPU, the gate runs).
- The output is printed whole when the generation ends, since a repair may change an
  earlier line (`mut` at a declaration). Then the usual summary line, ending
  `| checker gate (AIL)`, and `gate:` lines: checks, bad lines and what was done to each
  (`splice`, `ban`, `stands`, `final`), and the work (steps, forced passes, heads,
  discarded tokens).
- Not in `serve`.

**Which `ail`.** `AIL_LLM_AIL` when set, else `AIL` (the variable `./run.sh` builds with),
else `.ail-src/ail` under the working directory (the pinned AIL that `./run.sh` clones;
`./run.sh` runs from the repository root), else `ail` on the `PATH`. Found before the model
loads; none found is an error that says to set `AIL_LLM_AIL`. The checks run
`AIL check --json --no-tests` on a file in the temp directory, removed at the end.

`ail-llm gate MODEL_DIR FILE.ail [plain|gate|reprompt|verify] [N] [AIL]` is the
measurement form: the file's last paragraph is a function's header, the body is
generated after a chat turn (`plain`, `gate`, a re-prompt, or `verify`: `gate` and a
check of the cache against a fresh run). `ail-llm closure AIL FILE.ail...` counts false
errors over every line prefix of valid files.

## What it does

1. **Closure.** The unfinished program (the file so far, then the output) is closed with
   `todo` holes: one in each open block, `_ => todo` in an open `match`, a `main` when
   there is none. A prefix with an open bracket or multi-line string is not checked.
   The last line may be its block's value or a statement, so there are two closures (a
   `todo` after it, or none); an error counts only when both report it. The second check
   runs only when the first has an error.
2. **Check.** `ail check --json --no-tests` on the closed program, through `proc.run`
   (measured 2026-11-29: 21 ms a check, a tenth of a 200 ms step; 0.26 checks an output token).
3. **Splice.** If the diagnostic carries a certain fix, its edits are applied to the
   output's text, the cache is cut back to the first changed token and the corrected
   text is fed as forced tokens, up to 5 a pass (`steps_hidden`), with one head at the
   end. The fix may be on an earlier line (`mut` at a declaration).
4. **Ban.** Else the cache is cut back to the token at the start of the error's span,
   that token is banned at that position, and the head is recomputed from the kept
   hidden state (no pass over the layers). At most 3 repairs a line and 6 bans a
   generation; then the line stands and is reported. Errors of bindings (`expr.bind.*`)
   are never banned: their cause is on another line.
5. The last line is checked when the output ends without a newline; after a repair
   the generation goes on.

Rules that only mean "not written yet" never trigger a repair: a later method of an
`impl`, a method of a type the program declares, and (outside `ail-llm gate`) a name not
found. The rule is a function of the tokens before it, so the output is the same on
every machine.

## Measured 2026-11-29 on the old version (cloud box, 4 shared cores, the public 4-bit 1.5B coder model, untrained on AIL)

These numbers are from the first version (branch of 2026-11-29: its own loop over the
decoder of then, f64 KV cache in `ail-llm gate`). The port keeps the rule and the loop;
`ail-llm gate` now uses the half-precision KV cache, the command line's default. Not yet
measured again.

**False errors.** `ail-llm closure` over every line prefix of 30 corpus programs: 2,583
prefixes, 212 not checked (open bracket), 2,371 checked with 2,408 checks; 1 false error
the gate would act on (an `if` expression broken over two lines).

**20 completions** (`tools/gate/tasks`: two or three AIL functions, then a doc comment
and a signature; the body is generated, stop at the block's end, 120 tokens at most).
Both arms in one session, one after the other per task. The re-prompt arm sends the
diagnostics back as a chat turn, keeps the cache, and regenerates with the first
attempt as the draft, up to 2 turns. Raw tables: `docs/gate-results/run2.txt` (this
version) and `run1.txt` (first version: bans only on the same line, no end-of-output
check; 12 of 20 clean).

| | plain | gate | re-prompt, 1 turn | re-prompt, 2 turns |
|---|---|---|---|---|
| outputs that check clean, of 20 | 4 | 15 | 7 | 7 |

| | gate | re-prompt |
|---|---|---|
| unit | 40 bad lines (16 tasks) | 29 turns (16 tasks) |
| extra work, steps | 192.6 (4.8 a bad line) | 1,780 (61.4 a turn) |
| extra time | 34.8 s (0.87 s a bad line) | 346.3 s (11.9 s a turn) |
| per task with an error | 12.0 steps, 2.2 s | 111 steps, 21.6 s |

Extra work of the gate is everything beyond one step for each token of its final
output: discarded tokens, forced passes (2 tokens 1.7 steps, 5 tokens 2.8, between
them interpolated) and heads alone (0.13). Extra time is its time less the plain step
time of the same task's other arm, so single rows carry the box's noise (some are
negative); the sums are the reading. A re-prompt turn is 71 to 203 tokens fed in blocks
plus the regeneration.

Repairs: 19 splices (9 wrong names of methods, 4 `mut` added at an earlier
declaration, `+` on strings, `for` over a `str`, `in`, and others), 21 bans (12 wrong
methods), 6 lines left standing. The checks: 182 in 3.9 s for 704 output tokens.

**Same bits.** In the 4 tasks with no bad line the gate's tokens equal plain decoding's.
After every gated generation (`verify` mode) the next token's logits from the gated
cache equal those of a fresh run of the final tokens: 20 of 20. So a repaired output
is what a fresh run on the corrected text gives.

## Limits

- The model here does not know AIL, which flatters the gate: the re-prompt arm fails
  because the model cannot use the diagnostic, while a splice needs no model. With the
  trained model errors are rarer and both arms should do better; not measured (the
  trained weights are not in the cloud).
- A ban only says "not this token". The 5 outputs still wrong are cases where
  the model's next choices were wrong too, or a binding error with no fix. More certain fixes in
  the checker turn bans into splices (proposed issue below).
- Check clean is not correct: no task was run against expected output.
- Not combined with lookup drafts, memo files, the helper, sampling, `--gpu-token` or the
  server; the gate is its own greedy loop on the CPU decode path. `--act 8` not measured.
- One process start a check. An in-process checker entry (kksimp/ail#1637) would
  remove the 21 ms.
