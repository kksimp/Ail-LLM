# ail-llm

A twin of [llama.cpp](https://github.com/ggml-org/llama.cpp) written entirely in
[AIL](https://github.com/kksimp/ail): load a model, tokenize, run the transformer, sample
and serve text, with no C, no Python and no ML framework. The goal is llama.cpp's reach
(model formats, quantization types, architectures, command-line tools and an
OpenAI-compatible server) and to beat it, and the Python-fronted stacks, on start-up time,
first-token latency, memory and tokens per second. GPU support comes from the AIL compiler
itself (kksimp/ail#1599), not from hand-written shaders.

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
generated tokens per second.

The first run with a `tokenizer.json` reads it and caches the tokenizer as a flat table in
`$XDG_CACHE_HOME/ail-llm` (else `~/.cache/ail-llm`, else `ail-llm` in the temporary
directory), named by the file's size and a hash of samples of it (its modification time is
checked too). Later runs map that table and start in a few milliseconds. The model
directory is never written to; delete the cache directory to rebuild.

## Layout

```
src/main.ail           command line
src/llm/st.ail         safetensors header
src/llm/quant.ail      bf16 table, 4- and 8-bit quantized matrix-vector kernels
src/llm/model.ail      config, loading, the decoder and its KV cache
src/llm/tok.ail        byte-level BPE tokenizer: pre-tokenizer, BPE over token ids
src/llm/tok_json.ail   reads vocab, merges and added tokens from tokenizer.json
src/llm/tok_table.ail  the tokenizer as one flat table, cached on disk and mapped
tools/ref/ref.py       NumPy reference forward pass (test oracle only)
tools/check.sh         checks tokens and generations against the reference
```

## Licence

AGPL-3.0, see [LICENSE](LICENSE).
