# ail-llm

A local language-model runner written in [AIL](https://github.com/kksimp/ail): it loads an
MLX-quantized model, tokenizes, runs the transformer and generates text, with no Python
and no ML framework. It is a proof of concept for AIL as a systems language and a race
against the usual Python-fronted stacks on start-up time, first-token latency, memory and
tokens per second.

Status: the pure-AIL path works on Linux and macOS. It reads the Qwen2 architecture as
MLX writes it (affine 4-bit or 8-bit weights, group size from `config.json`), and its
output matches a NumPy reference token for token. GGUF, more quantization types and
architectures, sampling, the server and speed work come next; Windows comes last.

## Run

```sh
./run.sh MODEL_DIR "fn fib(n int) int" -n 64     # complete a prompt
./run.sh MODEL_DIR "Write hello world in AIL" --chat
./run.sh check MODEL_DIR                         # compare with the NumPy reference
```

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
tools/ref/ref.py       NumPy reference forward pass (test oracle only)
tools/check.sh         checks tokens and generations against the reference
```

## Licence

AGPL-3.0, see [LICENSE](LICENSE).
