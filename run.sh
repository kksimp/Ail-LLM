#!/usr/bin/env bash
# One entry point for macOS and Linux. Builds ail-llm with the AIL commit pinned
# in .ail-version (cloned into .ail-src on first use), then:
#   ./run.sh build                         build only
#   ./run.sh MODEL_DIR "prompt" [options]  generate (-n N, --chat, --sample, --stop, --gpu-head...; see README)
#   ./run.sh tokenize MODEL_DIR FILE       print token ids
#   ./run.sh check MODEL_DIR               compare with the NumPy reference
#   ./run.sh serve MODEL_DIR [--http ADDR] [--prefix FILE]... [--kv f64] [--act 8] [--ahead N]  resident engine: JSON lines on stdin/stdout
#   ./run.sh trace MODEL_DIR               keystroke trace: prefix reuse against fresh runs
#   ./run.sh samebits [MODEL_DIR]          same-bits test: hashes of logits and tokens, equal on every machine
#   ./run.sh bench MODEL_DIR [N]           race against mlx-lm / llama.cpp (tools/bench/bench.sh)
#   ./run.sh draftbench MODEL_DIR [N] [--reps R] [--act 8]  drafts on against --no-lookup, 12 editor prompts
#   ./run.sh --accel ...                   any of the above with the GPU build (macOS): build/ail-llm-accel
# Set AIL=/path/to/ail to use an AIL you already have.
set -euo pipefail
cd "$(dirname "$0")"
pin="$(cat .ail-version)"

# --accel: the matrix kernels in their GPU shape (quant.ail, qdot4), built with AIL's
# `accel` offload, which runs them as Metal kernels on macOS and on the CPU elsewhere.
# Results differ from the CPU build by f32 rounding, so `check` compares within a margin.
exe=build/ail-llm
accel=
if [ "${1:-}" = --accel ]; then
    accel=1
    exe=build/ail-llm-accel
    export AIL_LLM_ACCEL=1
    shift
fi

ail_bin() {
    if [ -n "${AIL:-}" ]; then echo "$AIL"; return; fi
    if [ ! -d .ail-src/.git ]; then
        git clone -q https://github.com/kksimp/ail .ail-src >&2
    fi
    if [ "$(git -C .ail-src rev-parse HEAD)" != "$pin" ]; then
        git -C .ail-src fetch -q origin >&2
        git -C .ail-src checkout -q "$pin" >&2
    fi
    echo "$PWD/.ail-src/ail"
}

build() {
    mkdir -p build
    local src_new
    src_new="$(find src -name '*.ail' -newer "$exe" 2>/dev/null | head -1 || true)"
    if [ ! -x "$exe" ] || [ -n "$src_new" ] || [ .ail-version -nt "$exe" ]; then
        if [ -n "$accel" ]; then
            AIL_ACCEL=1 "$(ail_bin)" build src/main.ail -o "$exe" >&2
        else
            env -u AIL_ACCEL "$(ail_bin)" build src/main.ail -o "$exe" >&2
        fi
    fi
}

cmd="${1:-}"
case "$cmd" in
    "" | -h | --help)
        sed -n '2,14p' "$0"
        ;;
    build)
        build
        echo "built $exe" >&2
        ;;
    draftbench)
        build
        shift
        model="${1:?MODEL_DIR}"
        shift
        n=120
        if [ $# -gt 0 ] && [[ "$1" =~ ^[0-9]+$ ]]; then n="$1"; shift; fi
        exec python3 tools/draftbench/draftbench.py "$exe" "$model" -n "$n" "$@"
        ;;
    bench)
        build
        shift
        AIL_LLM_BIN="$exe" exec tools/bench/bench.sh "$@"
        ;;
    trace)
        build
        shift
        exec python3 tools/trace.py "$exe" "$@"
        ;;
    samebits)
        build
        shift
        exec python3 tools/samebits.py "$exe" "$@"
        ;;
    check)
        build
        exec tools/check.sh "${2:?MODEL_DIR}" ${accel:+--accel}
        ;;
    *)
        build
        exec "$exe" "$@"
        ;;
esac
