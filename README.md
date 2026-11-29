# ail-llm

A local language-model runner written in [AIL](https://github.com/kksimp/ail): it loads an
MLX-quantized model, tokenizes, runs the transformer and generates text, with no Python
and no ML framework. It is a proof of concept for AIL as a systems language and a race
against the usual Python-fronted stacks on start-up time, first-token latency, memory and
tokens per second.

Status: the pure-AIL path works on Linux and macOS. It reads the Qwen2 architecture as
MLX writes it (affine 4-bit or 8-bit weights, group size from `config.json`), and its
output matches a NumPy reference token for token. GGUF, more quantization types and
architectures, the server and speed work come next; Windows comes last.

## Run

```sh
./run.sh MODEL_DIR "fn fib(n int) int" -n 64     # complete a prompt
./run.sh MODEL_DIR "Write hello world in AIL" --chat
./run.sh MODEL_DIR "Write hello world in AIL" --chat --sample --seed 7
./run.sh check MODEL_DIR                         # compare with the NumPy reference
./run.sh serve MODEL_DIR                         # resident engine: JSON lines on stdin/stdout
./run.sh serve MODEL_DIR --http 127.0.0.1:8080   # POST /v1/completions
./run.sh MODEL_DIR "$(cat system.txt)" --save-cache sys.kv   # keep the prompt's KV cache in a file
./run.sh MODEL_DIR "$(cat system.txt) fn main" --load-cache sys.kv   # feed only what follows it
./run.sh trace MODEL_DIR                         # keystroke trace: prefix reuse against fresh runs
./run.sh samebits                                # same-bits test: this machine against the recorded hashes
./run.sh --accel MODEL_DIR "fn fib(n int) int"   # the GPU build (macOS, experimental)
```

`--accel` before any command uses `build/ail-llm-accel`: the matrix kernels in the float
shape that AIL's `accel` offload runs as Metal kernels on macOS (on the CPU elsewhere), see
[notes/compiler.md](notes/compiler.md) section 9. Its results differ from the CPU build by
`f32` rounding, so `./run.sh --accel check MODEL_DIR` allows a different token where the
reference's top two logits are within `ACCEL_MARGIN` (0.25).

Generation is greedy unless `--sample` or any sampling flag is given (`--temp T`, `--top-k K`,
`--top-p P`, `--min-p P`, `--repeat-penalty R`, `--seed S`). Then the values not given come
from the model's `generation_config.json`, else Hugging Face's defaults (temperature 1, top-k
50, top-p 1, no penalty), and `--temp 0` is greedy after the penalty. The chain runs in
Hugging Face's order: repetition penalty (over the prompt and the output), temperature,
top-k, top-p, min-p. Random numbers are xoshiro256** seeded through splitmix64, so a seed
gives the same tokens everywhere; with no `--seed` the clock picks one and it is printed.

`--chat` renders the prompt with the model's chat template (`chat_template.jinja`, or
`chat_template` in `tokenizer_config.json`), with `--system TEXT` as the system message.
There is no Jinja engine: the ChatML family (a template that writes `<|im_start|>`) is
rendered by hand, with a default system text the template spells out as one literal, and
a model with no template whose tokenizer has `<|im_start|>` and `<|im_end|>` is taken as
ChatML. Any other template is an error.

Generation ends at an end-of-sequence id (`config.json` and `generation_config.json`), at
`-n` tokens, or at a stop rule; the text that fires a rule is not output.
`--stop STR` (repeatable) stops before `STR`; `--stop-line` at the first newline after
non-whitespace output; `--stop-block` before the first line indented less than the first
generated line (the end of an AIL or Python block). Output is streamed as soon as no rule
can take it back.

`MODEL_DIR` holds `config.json`, `model.safetensors` and `tokenizer.json` (an MLX model
directory). `run.sh` builds with the AIL commit pinned in `.ail-version`. Timings go to
standard error: load time, prompt tokens per second, time to the first token, and
generated tokens per second. The prompt goes through the model in blocks of 128 tokens, so
each weight is decoded once per block; `--stepwise` feeds it one token at a time instead,
and `--logits FILE` writes the logits after the prompt, to compare the two. They are
identical bit for bit: the block kernel quantizes each token's inputs as the one-token
kernel does and gets the same exact integer sums per group. With 4-bit weights the inputs
are scaled so that a group's sum stays below 2^25, which lets the block kernel carry two
tokens in each float lane (one multiply-add does both) and still be exact.

`./run.sh kernels MODEL_DIR [--act 8] [REPS]` times each one-token product of the first
layer and the head alone, best of REPS (ns a row, and the total for one token). It is
steadier than a whole generation, so use it to compare kernel changes.

The first run with a `tokenizer.json` reads it and caches the tokenizer as a flat table in
`$XDG_CACHE_HOME/ail-llm` (else `~/.cache/ail-llm`, else `ail-llm` in the temporary
directory), named by the file's size and a hash of samples of it (its modification time is
checked too). Later runs map that table and start in a few milliseconds. The model
directory is never written to; delete the cache directory to rebuild.

## Same bits on every machine

`./run.sh samebits` builds a tiny model from SHAKE-256 output (no download), feeds 150 token
ids through the block path, the one-token path and a prefix file, with the exact cache (`--kv f64`) and the default one, and compares SHA-256 hashes of the logits
and of 24 greedy tokens with `tools/samebits.expect`, recorded on x86-64 Linux. "same bits"
on another machine means its numbers are those of every other machine that says so: scores
and KV caches can move between them. `./run.sh samebits MODEL_DIR` prints the hashes for a
real model, to compare by eye. The `--accel` build uses `f32` on the GPU and is not expected
to match.

## Prefix caches in files

`--save-cache FILE` writes the KV cache of the prompt to a file, and `--load-cache FILE`
(or `serve ... --prefix FILE`, any number of them) starts from it: only the tokens after
the longest common prefix with the file's ids are fed. The file names the weights by
their SHA-256 (computed once per weights file, then kept in the cache directory) and
carries a checksum per layer; a file for other weights is refused.

A fresh run and a run from a file give the same bits, and so does a file made on another
machine: `./run.sh samebits` checks the file's own hash and the logits after loading it.
So a long system prompt, a codebase preamble or a set of few-shot examples can be computed
once and handed out with the model. On the synthetic 1.5B-shaped model (4 cloud cores), a
220-token prompt whose first 200 tokens come from a file reaches its first token in 2.6 s
instead of 14.5 s. A file takes 16 bytes per float: 112 KiB per position for that shape
with `--kv f64`, and 4 bytes and 28 KiB with the default cache.

## The KV cache is half precision

The keys and values of the KV cache are kept in half precision, 2 bytes a number instead
of 8, in `bytes` the collector neither scans nor counts in full. Attention reads them in
place (`dot_f16_le`; the values are stored by feature so that a head's output is one such
dot per feature). `--kv f64` (also `serve ... --kv f64`) keeps them exact instead: that
mode is bit-equal to the block-free reference arithmetic and is what `tools/check.sh`
holds to "every token identical".

Rounding the cache moves the logits a little, so the two modes have their own numbers.
Inside each mode everything holds: the same bits on every machine, a token alone equals a
token in a block, and a prefix file (which records the mode, and is refused by the other
one) loads to the same bits. `./run.sh samebits` checks all three for both.

Measured on the real 1.5B 4-bit model (M2, 8 GB; 12 prompts of code and English, greedy,
up to 128 tokens, one prompt of 1,277 tokens): 12 of 12 outputs identical to `--kv f64`,
1,164 of 1,164 tokens. The logits after the prompt differ by 0.010 to 0.026 where the top
two tokens are 2.7 to 10.7 apart. For the 1,277-token prompt and 64 tokens:

| | `--kv f64` | default (f16) |
|---|---|---|
| peak resident memory | 1,594 MB | 1,134 MB |
| prefill | 24.2 tok/s | 24.6 tok/s |
| decode | 6.54 tok/s | 7.01 tok/s |

On the synthetic 1.5B-shaped model, a serve session of five requests with 600-token
prompts (4 cloud cores) ends with a heap of 205 MB instead of 824 MB. A position costs
29 KiB instead of 112 KiB, so a 4,096-token context is 117 MB instead of 470 MB.

## 8-bit activations, an opt-in mode (`--act 8`)

By default the inputs of every 4-bit layer are rounded to 22-bit integers, which keeps the
output on the reference's numbers. `--act 8` (also `serve ... --act 8`) rounds each group
of 64 inputs to `i8` by its largest magnitude instead. One token is then one lane of AIL's
`block_u4i8` kernel instead of three, in decode and in prefill.

What rounding takes from a group's inputs is known exactly (`sum(x) - sx * sum(xi)`), so
the mode gives it back at the middle weight, 7.5; only each input's rounding error times
its weight's distance from the middle is left. That cut the drift about 15 times.

It is faster and it is not the reference any more: the logits move by about 0.4, so greedy
output can leave the default's where two tokens are close. Inside the mode everything
still holds (same bits on every machine, a token alone equals a token in a block, a prefix
file records the mode); `./run.sh samebits` checks it.

Measured with `tools/modecheck.py MODEL_DIR 96 -- --act 8` on the real 1.5B 4-bit model
(M2, 8 GB; 12 prompts of code and English, greedy, one prompt of 750 tokens):

| | default | `--act 8` |
|---|---|---|
| decode, mean over the prompts | 10.6 tok/s | 18.3 tok/s |
| decode after the 750-token prompt | 9.8 tok/s | 15.9 tok/s |
| prefill, 750 tokens | 29.0 tok/s | 35.9 tok/s |

6 of 12 outputs are identical to the default's and 549 of 966 tokens come before the first
difference. After the prompt the top token is the same for 12 of 12, the logits differ by
0.31 to 0.57 where the top two are 0.7 to 9.8 apart, and the KL divergence of the next-token
distribution is at most 0.0018 (without the correction: 3 of 12, 1.0 to 1.8 and 0.033).
Whether the answers are as good has not been scored; `tools/check.sh` does not cover this
mode.

## GGUF files

A model can be one GGUF file in place of a model directory, in every command:

```sh
./run.sh FILE.gguf "Write hello world in AIL" --chat
./run.sh serve FILE.gguf
./run.sh gguf FILE.gguf            # print the metadata and the tensors by type
tools/check.sh FILE.gguf           # greedy tokens against the NumPy reference (tools/ref/gguf_ref.py)
```

The config, the tokenizer and the chat template come from the file's metadata, and the
weights are read in place from the mapped file. What is there:

- **Q4_0 and Q8_0** matrices, on AIL's `sums_q4_0` and `sums_q8_0` kernels. The inputs
  are the same exact integers as for an MLX file (three planes of base-256 digits, one
  kernel call a plane and row), so the default path is exact and `--act 8` is one call.
- **Q4_K** matrices, on AIL's `sums_q4_k`: the 256 inputs of a super-block share one
  scale, since the kernel folds the eight sub-block scales itself. With Q6_K below, the
  common `Q4_K_M` files run.
- **Q6_K** matrices (the head of a Q4_0 file, and half of the value and down projections
  of a `Q4_K_M` file). AIL has no kernel for the
  layout yet, so a Q6_K matrix is unpacked at load into Q8_0's layout (8.5 bits a weight
  in memory, about 0.2 s for a 150,000-row head) and each plane goes through the kernel
  twice, once for each half of a block, since Q6_K has a scale every 16 weights.
- **F32** norms and biases.
- The architecture `qwen2` (the decoder this program runs).

A prompt goes through the layers in blocks of tokens, as for an MLX directory: AIL's
`block_q4_0`, `block_q8_0` and `block_q4_k` take 16 lanes, so one pass over a few rows
carries five tokens of three digit planes each, or 16 tokens with `--act 8`. A token gives
the same bits in a block as alone (`--stepwise`). Decoding stays on the one-row kernels:
the block form measured slower there on weights that are not in cache.

Q6_K matrices take the same road on `block_q8_0` over their unpacked rows, two passes a
run of tokens.

Not there yet: the other K formats (Q5_K, Q3_K, Q2_K), and a kernel for Q6_K.

On the 4-core x86 cloud box, the same 1.5B model as a Q4_0 file (Q6_K head), a Q4_K_M
file, a Q8_0 file and an MLX 4-bit directory:

| | decode, exact | decode, `--act 8` | prompt, exact | prompt, `--act 8` |
|---|---|---|---|---|
| Q4_0 file | 5.9 tok/s | 7.9 tok/s | 14 tok/s | 16 tok/s |
| Q4_K_M file | 5.3 tok/s | 7.7 tok/s | 12.5 tok/s | 21 tok/s |
| Q8_0 file | 5.8 tok/s | 7.4 tok/s | 12 tok/s | 13 tok/s |
| MLX 4-bit directory | 6.2 to 6.9 tok/s | 7.5 tok/s | 19 tok/s | |

`tools/check.sh` gives "all match" for all three files: every greedy token equals the NumPy
reference's, which dequantizes each tensor as its format defines it.

## Drafts

`--draft "ids"` (server: `"draft": "TEXT"` or `"draft_ids"`) gives a guess at the output:
the code an edit will mostly keep, a previous answer. Without one, the next few tokens are
drafted from repeats: the tokens that followed the last earlier occurrence of the most
recent ones. This is on by default; `--no-lookup` (server: `"lookup": false`) turns it off
(`--lookup` is still accepted). Drafted tokens are fed as one block and the model's own choices are read
from it; the first that differs from the draft throws the rest of the block away. Because a
token in a block gets the same bits as a token alone, the output is the output of plain
decoding, greedy or sampled with a seed (`./run.sh samebits` checks it), so a draft can
only change the time. On the synthetic 1.5B-shaped model (4 cloud cores, under load), 100
tokens with a right draft took 12.6 s against 30.9 s, and 25.2 s with a draft right for
the first half. A block has a fixed cost of several steps today, so a caller's draft goes
in blocks of 32 tokens and up, while a draft from repeats rides in the lanes of one pass
over the weights: the chosen token and up to 4 drafted ones (7 with `--act 8`), with one
head pass for all of them ([src/llm/spec.ail](src/llm/spec.ail)).

Structure drafts ([src/llm/template.ail](src/llm/template.ail)) ride in the same lanes.
`--draft-template TEXT` (server: `"draft_template"`) is the expected output with holes
`{?}`, such as a JSON object's keys, quotes and indentation with a hole for each value: while
the output is in a fixed part, or once its tail starts the next fixed part after a hole, the
part's remaining tokens are drafted. A wrong or loose template only costs lanes. On by
default, a line start drafts the expected indentation: the previous line's width, a unit
deeper after a line ending in `:`, `{`, `(` or `[`, a unit shallower after one starting with
`return`, `break`, `continue`, `pass` or `raise`; `--no-indent` (server: `"indent": false`)
turns it off. The `drafts by source` line counts drafted and chosen tokens per source.

## Memo files

`--memo FILE` keeps a file of greedy continuations: for each token prefix a run has seen,
the token that followed it (16 bytes a token, appended after each run). Greedy output is a
function of the weights, the modes that change the numbers (`--kv`, `--act`) and the prefix
ids, and AIL gives every machine the same bits, so the file's header pins the weights'
SHA-256 and the modes and the file serves any run, on any machine, with the same ones. A
run reads the tokens the file knows after its prompt (also when the prompt is an earlier
prompt plus part of its output) and uses them as a draft: the model checks each one, so a
stale or damaged file costs time, never output. `--memo-trust` emits them instead, with no
model work at all; past the file's end the prompt and those tokens are fed in blocks and
generation goes on. Greedy only: with sampling the file is not used. The server takes
`--memo FILE` or `--memo-trust FILE` at startup ([src/llm/memo.ail](src/llm/memo.ail)).
On the 1.5B coder model (edit prompt, 225 tokens, 4 shared cloud cores): a second run of
60 tokens took 2 model passes as a draft instead of 59, and none trusted (the prompt is not
fed either); 120 tokens over a memo of the first 60 drafted those 60 and decoded the rest;
the ids were those of plain decoding every time.
The cross-machine claim rests on `./run.sh samebits` giving the same hashes on x86-64 and
ARM64.

## Serve

`serve` keeps the model, tokenizer and KV cache loaded for an editor that sends nearly the
same prompt on every keystroke. Each request keeps the longest common prefix of token ids
with what the cache holds, cuts the cache back to it and feeds only the rest, so a typed
character costs one or two tokens instead of the whole prompt. Up to six new tokens go
through the one-token path, which is faster for so few than a block. The engine also keeps
up to four earlier caches (at most 4096 positions together, 112 KiB per position for a
28-layer model with two 128-wide KV heads), saved whenever a request would throw away 32
positions or more, so an undo after a mid-prompt edit, or a request from another file,
reuses its old prefix. Greedy output is a function of the ids before it, so the engine
also remembers its last greedy answer: a request that is the same prompt plus some of that
answer (the user typed what was suggested) gets the rest from memory, with no model work
until the answer runs out. The cache is kept in blocks of 16 positions, and caches share the
full blocks of the prefix they have in common, so a saved cache costs only the positions
after the point where it differs. Greedy output is identical to a fresh run (`./run.sh trace`
checks it).

Between requests the engine works ahead (`--ahead N`, 64 tokens by default, `--ahead 0`
off). It keeps decoding the last greedy answer past its end, and it prefetches the likely
next request, prompt plus shown completion encoded again ("accept"), into a cache of its own
with the first tokens after it. A request that asks for more, or that accepts and completes
again, then gets those tokens with no model work. The work goes one pass at a time (one
token, or three of the accepted text), and a task reads the requests so that the engine
looks for one after every pass: a request waits at most one pass. Everything computed ahead
is what the request would compute itself (`tools/ahead.py` checks it and times it).

One JSON object per line on standard input:

```json
{"id": 1, "prompt": "fn fib(n int) int", "max_tokens": 32, "stop": ["\n\n"], "stop_line": false}
```

`"ids": [..]` may replace `"prompt"`. The answer is a line `{"id": 1, "token": "..."}` per
piece of text as it is generated, then `{"id": 1, "done": true, "text", "ids", "finish",
"prompt_tokens", "reused_tokens", "ms_first", "ms_total"}`, or `{"id": 1, "error": "..."}`.
`finish` is `eos`, `stop`, `length` or `cancelled`. The stop rules are those of the command
line: `stop` strings, `stop_line` and `stop_block`. Decoding is greedy unless the request
names `temperature`, `top_k`, `top_p`, `min_p`, `repeat_penalty` or `seed`; the others then
come from `generation_config.json`. With `--http ADDR` the same engine answers
`POST /v1/completions` (the same members, `prompt` text or token ids) with
`{"choices": [{"text", "finish_reason"}], "usage": {..}}`, whole.

## Layout

```
src/main.ail           command line
src/serve/serve.ail    the serve subcommand: JSON lines and /v1/completions
src/llm/st.ail         safetensors header
src/llm/gguf.ail       GGUF header: metadata and the tensor table (`ail-llm gguf FILE` prints them)
src/llm/gguf_model.ail a model from a GGUF file: config from the metadata, layers, norms
src/llm/gq.ail         GGUF formats: Q4_0, Q8_0 and Q4_K rows in place, Q6_K unpacked at load; one token or a block
src/llm/quant.ail      bf16 table, 4- and 8-bit quantized matrix-vector and matrix kernels
src/llm/model.ail      config, loading, the decoder and its KV cache
src/llm/prefill.ail    the prompt in blocks of tokens through each layer together
src/llm/engine.ail     resident engine: KV prefix reuse across requests, saved caches
src/llm/ahead.ail      work ahead while idle: continue the last answer, prefetch the accepted one
src/llm/kvfile.ail     prefix caches in files: save, load, the weights' SHA-256
src/llm/spec.ail       drafts: guessed tokens fed as a block, kept while the model agrees
src/llm/memo.ail       memo files: greedy continuations by a chain hash of the prefix, any machine
src/llm/tok.ail        byte-level BPE tokenizer: pre-tokenizer, BPE over token ids
src/llm/tok_json.ail   reads vocab, merges and added tokens from tokenizer.json
src/llm/tok_table.ail  the tokenizer as one flat table, cached on disk and mapped
src/llm/sample.ail     the sampling chain and its seeded random generator
src/llm/stop.ail       stop rules on the generated text
src/llm/chat.ail       chat templates (the ChatML family)
src/llm/generate.ail   the generation loop that the command line and the server share
tools/ref/ref.py       NumPy reference forward pass (test oracle only)
tools/ref/gguf_ref.py  the same on a GGUF file: Q4_0, Q8_0, Q4_K, Q6_K, F32 and F16 tensors dequantized
tools/make_8bit.py     an 8-bit test model from a 4-bit one, quantized as MLX does
tools/check.sh         checks tokens and generations against the reference
tools/trace.py         keystroke trace: serve against fresh runs, timings and equality
tools/trace-prompt.txt the trace's fixed prompt text
tools/ahead.py         work ahead in serve: paced sessions, off against on, equality
tools/modecheck.py     how far an opt-in mode moves tokens and logits from the default, and the speeds
tools/samebits.py      same-bits test: logits and tokens of a tiny built-in model, hashed (samebits.expect)
tools/synth_model.py   a random model with the 1.5B coder model's shapes, for timing without a download
tools/ceiling/         C reference kernels (measurement only): what the hardware does, for notes/gaps.md
notes/gaps.md          profile and the list of what ail-llm needs from AIL, with the issues filed
docs/EDGE.md           ideas where AIL's design gives ail-llm an edge, ranked, with their status
docs/RESEARCH.md       research round: any format in one kernel, memory, exact shortcuts, GPU plan, order of work
```

## Licence

AGPL-3.0, see [LICENSE](LICENSE).
