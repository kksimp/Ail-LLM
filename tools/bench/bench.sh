#!/usr/bin/env bash
# Races ail-llm against mlx-lm and llama.cpp on one prompt, greedy, from a cold
# process start each time. Run through ./run.sh bench (macOS and Linux).
#
#   ./run.sh bench MODEL_DIR [N_TOKENS] [PROMPT_FILE]
#
# MODEL_DIR is an MLX model directory (used by ail-llm and mlx-lm).
# Optional, by environment:
#   MLX_PY=/path/to/python   a Python with mlx-lm (default ~/ail-train-work/venv/bin/python if present)
#   LLAMA_CLI=/path/to/llama-completion (or an older llama-cli) and GGUF=/path/to/model.gguf   for llama.cpp
#   REPS=3                   runs per engine (the median is reported)
#   AIL_LLM_BIN=build/ail-llm-accel   the GPU build (./run.sh --accel bench)
# Writes results/bench-HOST-DATE.md and prints it.
set -euo pipefail
# The exact mode where a run names none (src/llm/auto.ail).
export AIL_LLM_AUTO="${AIL_LLM_AUTO:-0}"
cd "$(dirname "$0")/../.."
model="${1:?usage: bench.sh MODEL_DIR [N_TOKENS] [PROMPT_FILE]}"
n="${2:-64}"
prompt_file="${3:-tools/bench/prompt.txt}"
reps="${REPS:-3}"
prompt="$(cat "$prompt_file")"
host="$(hostname -s 2>/dev/null || hostname)"
stamp="$(date +%Y-%m-%d)"
out="results/bench-$host-$stamp.md"
mkdir -p results build/bench
os="$(uname -s)"

if [ -z "${MLX_PY:-}" ] && [ -x "$HOME/ail-train-work/venv/bin/python" ]; then
    MLX_PY="$HOME/ail-train-work/venv/bin/python"
fi

# Runs a command, prints "WALL_MS PEAK_RSS_MB" for it; its stdout and stderr go to $1 and $1.err.
timed() {
    local log="$1"; shift
    python3 - "$log" "$@" <<'PY'
import resource, subprocess, sys, time
log, cmd = sys.argv[1], sys.argv[2:]
t0 = time.monotonic()
with open(log, "wb") as out, open(log + ".err", "wb") as err:
    code = subprocess.call(cmd, stdout=out, stderr=err)
wall = int((time.monotonic() - t0) * 1000)
rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
mb = rss // (1024 * 1024) if sys.platform == "darwin" else rss // 1024
if code != 0:
    sys.stderr.write(open(log + ".err").read())
    sys.exit(code)
print(wall, mb)
PY
}

median() { sort -n | awk '{a[NR] = $1} END {if (NR == 0) print "-"; else print a[int((NR + 1) / 2)]}'; }

ail_bin="${AIL_LLM_BIN:-build/ail-llm}"
ail_label="ail-llm (CPU, pure AIL)"
[ "$ail_bin" = build/ail-llm ] || ail_label="ail-llm (--accel, pure AIL)"

rows=()
row() { rows+=("| $1 | $2 | $3 | $4 | $5 | $6 |"); }

# ail-llm: its stderr line has load, prompt tok/s, first token ms, generated tok/s.
bench_ail() {
    local w=() pp=() ft=() tg=() m=()
    for _ in $(seq "$reps"); do
        read -r wall rss < <(timed build/bench/ail.out "$ail_bin" "$model" "$prompt" -n "$n" --quiet)
        line="$(grep '^load' build/bench/ail.out.err)"
        w+=("$wall"); m+=("$rss")
        pp+=("$(sed -E 's/.*tok in [0-9]+ ms \(([0-9.]+|-) tok\/s\) \| first.*/\1/' <<< "$line")")
        ft+=("$(sed -E 's/.*first token at ([0-9]+) ms.*/\1/' <<< "$line")")
        tg+=("$(sed -E 's/.*generated [0-9]+ tok in [0-9]+ ms \(([0-9.]+|-) tok\/s\).*/\1/' <<< "$line")")
    done
    row "$ail_label" "$(printf '%s\n' "${w[@]}" | median)" "$(printf '%s\n' "${ft[@]}" | median)" \
        "$(printf '%s\n' "${pp[@]}" | median)" "$(printf '%s\n' "${tg[@]}" | median)" "$(printf '%s\n' "${m[@]}" | median)"
}

# mlx-lm prints prompt and generation tokens-per-sec; first token is not printed, so
# it is estimated as wall time minus generation time.
bench_mlx() {
    [ -n "${MLX_PY:-}" ] || return 0
    local w=() pp=() tg=() m=() ft=()
    for _ in $(seq "$reps"); do
        read -r wall rss < <(timed build/bench/mlx.out "$MLX_PY" -m mlx_lm.generate --model "$model" \
            --prompt "$prompt" --max-tokens "$n" --temp 0.0 --ignore-chat-template)
        w+=("$wall"); m+=("$rss")
        p="$(sed -nE 's/^Prompt: [0-9]+ tokens, ([0-9.]+) tokens-per-sec.*/\1/p' build/bench/mlx.out)"
        g="$(sed -nE 's/^Generation: ([0-9]+) tokens, ([0-9.]+) tokens-per-sec.*/\1 \2/p' build/bench/mlx.out)"
        pp+=("${p:--}")
        tg+=("$(cut -d' ' -f2 <<< "$g")")
        ft+=("$(awk -v w="$wall" -v g="$g" 'BEGIN {split(g, a, " "); if (a[2] > 0) printf "%d", w - 1000 * (a[1] - 1) / a[2]; else print "-"}')")
    done
    row "mlx-lm (GPU, Python + MLX)" "$(printf '%s\n' "${w[@]}" | median)" "~$(printf '%s\n' "${ft[@]}" | median)" \
        "$(printf '%s\n' "${pp[@]}" | median)" "$(printf '%s\n' "${tg[@]}" | median)" "$(printf '%s\n' "${m[@]}" | median)"
}

# llama.cpp: run once on the CPU (-ngl 0) and once with its default offload.
bench_llama() {
    [ -n "${LLAMA_CLI:-}" ] && [ -n "${GGUF:-}" ] || return 0
    # llama-cli 1.0.0 rejects -no-cnv; llama-completion never chats, so it needs no switch.
    local cnv=-no-cnv
    case "$(basename "$LLAMA_CLI")" in llama-completion*) cnv= ;; esac
    local label ngl
    for ngl in 0 99; do
        label="llama.cpp ($([ $ngl = 0 ] && echo CPU || echo GPU), C++)"
        local w=() pp=() tg=() m=() ft=()
        for _ in $(seq "$reps"); do
            read -r wall rss < <(timed build/bench/llama.out "$LLAMA_CLI" -m "$GGUF" -p "$prompt" -n "$n" \
                --temp 0 -ngl "$ngl" $cnv --no-warmup)
            w+=("$wall"); m+=("$rss")
            p="$(sed -nE 's/.*prompt eval time = +([0-9.]+) ms .* ([0-9.]+) tokens per second.*/\2/p' build/bench/llama.out.err | head -1)"
            ld="$(sed -nE 's/.*load time = +([0-9.]+) ms.*/\1/p' build/bench/llama.out.err | head -1)"
            pe="$(sed -nE 's/.*prompt eval time = +([0-9.]+) ms.*/\1/p' build/bench/llama.out.err | head -1)"
            g="$(sed -nE 's/^.* eval time = .* ([0-9.]+) tokens per second.*/\1/p' build/bench/llama.out.err | tail -1)"
            pp+=("${p:--}"); tg+=("${g:--}")
            ft+=("$(awk -v a="${ld:-0}" -v b="${pe:-0}" 'BEGIN {printf "%d", a + b}')")
        done
        row "$label" "$(printf '%s\n' "${w[@]}" | median)" "~$(printf '%s\n' "${ft[@]}" | median)" \
            "$(printf '%s\n' "${pp[@]}" | median)" "$(printf '%s\n' "${tg[@]}" | median)" "$(printf '%s\n' "${m[@]}" | median)"
    done
}

bench_ail
bench_mlx
bench_llama

cpu="$( [ "$os" = Darwin ] && sysctl -n machdep.cpu.brand_string || grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | sed 's/^ //')"
cores="$( [ "$os" = Darwin ] && sysctl -n hw.ncpu || nproc)"
{
    echo "# Benchmark $host $stamp"
    echo
    echo "$cpu, $cores cores, $os. Model: $(basename "$model") ($(sed -nE 's/.*"bits": ([0-9]+).*/\1/p' "$model/config.json" | head -1)-bit)."
    echo "Prompt: $prompt_file, $n new tokens, greedy, median of $reps cold runs."
    echo
    echo "| Engine | Whole run (ms) | First token (ms) | Prompt (tok/s) | Generate (tok/s) | Peak memory (MB) |"
    echo "|---|---|---|---|---|---|"
    printf '%s\n' "${rows[@]}"
    echo
    echo "Whole run is process start to exit. First token for ail-llm is measured inside the run;"
    echo "for the others it is estimated from their own timings (marked ~)."
} > "$out"
cat "$out"
