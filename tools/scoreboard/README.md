# Parity scoreboard job (Mac and Eva's PC)

One job that re-measures ail-llm against llama.cpp on Kaleb's machines once the AIL chain lands. Each
run writes one Markdown table: prompt (pp) and decode (tg) at 1 thread and at the machine's core
count, ours / llama.cpp and the ratio.

## Run

Copy this folder anywhere on the machine (the project-files mount may not allow running files), then:

- **Mac** (from that folder): `bash run.sh` (or `bash run.sh <Ail-LLM commit>`)
- **PC** (PowerShell, from that folder): `.\run.ps1` (or `.\run.ps1 -Commit <sha>`); it runs `run.sh` in WSL2.

It sets itself up in `~/ail-scoreboard` (in WSL2 on the PC):
1. clones Ail-LLM and builds it at the commit (default `origin/main`) with the AIL commit that
   commit pins (`AIL=/path/to/ail` uses an AIL tree instead);
2. builds llama.cpp 6790357 for the CPU only (`GGML_NATIVE=ON`, no Metal, CUDA, Vulkan or BLAS),
   unless `LLAMA_BENCH=` names an existing llama-bench (then it runs with `-ngl 0 -nopo 1`);
3. finds the standard models (below) in `MODELS=` folders, `~/ail-scoreboard/models`, `~/models`,
   `~/ail-train-work`, `/mnt/e/AIL/models` and `/mnt/e/AIL/models/formats`, or a `MODEL_MAP` file
   of `name path` lines. Missing ones are listed under the table; `FETCH=1` (PC: `-Fetch`)
   downloads them from Hugging Face (public files, needs 16 GB free);
4. before each model, waits for load under 3 and no AIL gate (`mac-gate.sh`, `win-gate`, fan-out,
   selftest, self-host), at most 3 hours (`QUIET_MAX`). In WSL2 it also asks Windows for its CPU
   use (under 25%) and a Windows-side gate. On the Mac, files under `/Volumes` are skipped
   (Kaleb's rule: time from the internal disk; `ALLOW_VOLUMES=1` overrides);
5. per model: one untimed warm-up, then `REPS` (2) interleaved rounds, each ail-llm then
   llama-bench at 1 thread and at `THREADS`; the best of each is kept;
6. writes `~/ail-scoreboard/results/scoreboard-<host>-<time>.md` and prints it (the PC wrapper also
   copies it to `E:\AIL\logs\scoreboard\`).

Same settings as the cloud tables: ail-llm `--act 8 --no-lookup`, `AIL_HUGE_PAGES=1`, a ~420-token
plain-text prompt (`--prompt-file`), 64 decode tokens after it; llama-bench `--repack 0`, `-p` the
prompt's token count for that model, decode `-p 0 -n 64 -d` that count.

## Models

| name | file (public) |
|---|---|
| llama32-1b | bartowski Llama-3.2-1B-Instruct Q4_K_M |
| smollm2-1.7b | bartowski SmolLM2-1.7B-Instruct Q4_K_M |
| gemma3-1b | bartowski google_gemma-3-1b-it Q4_K_M |
| gemma2-2b | bartowski gemma-2-2b-it Q4_K_M |
| phi35-mini | bartowski Phi-3.5-mini-instruct Q4_K_M |
| qwen15-q4km, -q8_0, -q4_0, -f16 | Qwen Qwen2.5-1.5B-Instruct-GGUF |
| qwen15-iq4_xs | bartowski Qwen2.5-1.5B-Instruct IQ4_XS |
| gpt2 | QuantFactory gpt2 Q4_K_M |
| bloom-560m | QuantFactory bloom-560m Q4_K_M |
| gemma4-e2b | unsloth gemma-4-E2B-it Q4_K_M |
| granite-h-350m | ibm-granite granite-4.0-h-350m Q4_K_M |
| qwen35-0.8b | ggml-org Qwen3.5-0.8B Q8_0 |
| lfm2-1.2b | LiquidAI LFM2-1.2B Q4_K_M |
| olmoe-1b-7b | bartowski OLMoE-1B-7B-0924-Instruct Q4_K_M |

`ONLY=gpt2,bloom-560m` (PC: `-Only`) runs a subset. Every knob is listed at the top of `run.sh`.
