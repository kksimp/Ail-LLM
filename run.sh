#!/usr/bin/env bash
# One entry point for macOS and Linux. Builds ail-llm with the AIL commit pinned
# in .ail-version (cloned into .ail-src on first use), then:
#   ./run.sh build                         build only
#   ./run.sh MODEL_DIR "prompt" [options]  generate (-n N, --chat, --sample, --stop...; see README)
#   ./run.sh tokenize MODEL_DIR FILE       print token ids
#   ./run.sh check MODEL_DIR               compare with the NumPy reference
#   ./run.sh serve MODEL_DIR [--http ADDR] resident engine: JSON lines on stdin/stdout
#   ./run.sh trace MODEL_DIR               keystroke trace: prefix reuse against fresh runs
#   ./run.sh bench MODEL_DIR [N]           race against mlx-lm / llama.cpp (tools/bench/bench.sh)
# Set AIL=/path/to/ail to use an AIL you already have.
set -euo pipefail
cd "$(dirname "$0")"
pin="$(cat .ail-version)"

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
    src_new="$(find src -name '*.ail' -newer build/ail-llm 2>/dev/null | head -1 || true)"
    if [ ! -x build/ail-llm ] || [ -n "$src_new" ] || [ .ail-version -nt build/ail-llm ]; then
        "$(ail_bin)" build src/main.ail -o build/ail-llm >&2
    fi
}

cmd="${1:-}"
case "$cmd" in
    "" | -h | --help)
        sed -n '2,12p' "$0"
        ;;
    build)
        build
        echo "built build/ail-llm" >&2
        ;;
    bench)
        build
        shift
        exec tools/bench/bench.sh "$@"
        ;;
    trace)
        build
        shift
        exec python3 tools/trace.py build/ail-llm "$@"
        ;;
    check)
        build
        exec tools/check.sh "${2:?MODEL_DIR}"
        ;;
    *)
        build
        exec build/ail-llm "$@"
        ;;
esac
