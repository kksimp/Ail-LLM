# ail-llm

A local language-model runner written in [AIL](https://github.com/kksimp/ail): it loads an
MLX-quantized model, tokenizes, runs the transformer and generates text, with no Python
and no ML framework. It is a proof of concept for AIL as a systems language and a race
against the usual Python-fronted stacks on start-up time, first-token latency, memory and
tokens per second.

Status: the pure-AIL path works on Linux and macOS. It reads the Qwen2 architecture as
MLX writes it (affine 4-bit or 8-bit weights, group size from `config.json`), and its
output matches a NumPy reference token for token. Platform math libraries (Accelerate on
macOS, OpenBLAS on Linux) and speed work come next; Windows comes last.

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

## Layout

```
src/main.ail        command line
src/llm/st.ail      safetensors header
src/llm/quant.ail   bf16 table, 4- and 8-bit quantized matrix-vector kernels
src/llm/model.ail   config, loading, the decoder and its KV cache
src/llm/tok.ail     byte-level BPE tokenizer (tokenizer.json)
tools/ref/ref.py    NumPy reference forward pass (test oracle only)
tools/check.sh      checks tokens and generations against the reference
```

## Licence

AGPL-3.0, see [LICENSE](LICENSE).
