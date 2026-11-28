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
```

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
generated tokens per second. The prompt goes through the model in blocks of 64 tokens, so
each weight is decoded once per block; `--stepwise` feeds it one token at a time instead,
and `--logits FILE` writes the logits after the prompt, to compare the two.

The first run with a `tokenizer.json` reads it and caches the tokenizer as a flat table in
`$XDG_CACHE_HOME/ail-llm` (else `~/.cache/ail-llm`, else `ail-llm` in the temporary
directory), named by the file's size and a hash of samples of it (its modification time is
checked too). Later runs map that table and start in a few milliseconds. The model
directory is never written to; delete the cache directory to rebuild.

## Layout

```
src/main.ail           command line
src/llm/st.ail         safetensors header
src/llm/quant.ail      bf16 table, 4- and 8-bit quantized matrix-vector and matrix kernels
src/llm/model.ail      config, loading, the decoder and its KV cache
src/llm/prefill.ail    the prompt in blocks of tokens through each layer together
src/llm/tok.ail        byte-level BPE tokenizer: pre-tokenizer, BPE over token ids
src/llm/tok_json.ail   reads vocab, merges and added tokens from tokenizer.json
src/llm/tok_table.ail  the tokenizer as one flat table, cached on disk and mapped
src/llm/sample.ail     the sampling chain and its seeded random generator
src/llm/stop.ail       stop rules on the generated text
src/llm/chat.ail       chat templates (the ChatML family)
src/llm/generate.ail   the generation loop that the command line and the server share
tools/ref/ref.py       NumPy reference forward pass (test oracle only)
tools/check.sh         checks tokens and generations against the reference
```

## Licence

AGPL-3.0, see [LICENSE](LICENSE).
