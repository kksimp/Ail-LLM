#!/usr/bin/env bash
# One entry point for macOS and Linux. Builds ail-llm with the AIL commit pinned
# in .ail-version (cloned into .ail-src on first use), then:
#   ./run.sh build                         build only
#   ./run.sh MODEL_DIR "prompt" [options]  generate (-n N, --chat, --sample, --stop, --gpu-head...; see docs/USAGE.md)
#   ./run.sh tokenize MODEL_DIR FILE       print token ids
#   ./run.sh whisper MODEL_DIR FILE.wav [--words] [--json]  speech to text (docs/USAGE.md, "Speech recognition")
#   ./run.sh templatecheck [MODEL]...      the chat template engine against jinja2 (and llama-server's
#                                          render with LLAMA_SERVER set); tools/chat/check.py
#   ./run.sh tokcheck MODEL...             token ids against llama.cpp (GGUF) or Hugging Face (tools/tokcheck.py)
#   ./run.sh align MODEL_DIR               lay model.safetensors out so the GPU forms map its weights with no copy
#   ./run.sh check MODEL_DIR               compare with the NumPy reference
#   ./run.sh embedcheck MODEL.gguf [TEXT]...  `embed` against llama-embedding (LLAMA_EMBEDDING, LLAMA_TOKENIZE; tools/embedcheck.py)
#   ./run.sh serve MODEL_DIR [--http ADDR] [--prefix FILE]... [--kv f64|i8] [--act 8] [--ahead N]  resident engine: JSON lines on stdin/stdout
#   ./run.sh kvcheck [MODEL] [-n N] [--variants q8_0,kf16,g16,head,g32,g8,chan] [--long 4096,16384]  --kv i8 forms against f16
#   ./run.sh trace MODEL_DIR               keystroke trace: prefix reuse against fresh runs
#   ./run.sh samebits [MODEL_DIR]          same-bits test: hashes of logits and tokens, equal on every machine
#   ./run.sh prefixcheck [MODEL...]          prefix files (recurrent states too) against fresh runs
#   ./run.sh servecheck MODEL [FLAGS...]    serve under load: several clients against one-shot runs, memory mappings
#   ./run.sh parcheck                      fails when AIL runs a `par for` of src on one thread (conc.par.13), or
#                                          when several tasks may copy to a GPU at once (tools/gpucopies.py),
#                                          or a kernel text defines a name twice (tools/kernelnames.py), or clang
#                                          finds another fault a Mac would refuse it for (tools/checkmsl.py)
#   ./run.sh q6check MODEL.gguf [-n N]     --act 8 --q6 fast against --act 8: greedy tokens, first difference
#   ./run.sh replay [MODEL_DIR]            the f32 token's and prompt blocks' plans (--gpu-token) run by AIL's kernels as C++, any host
#   ./run.sh chat                          the chat window (std.app; builds the app host on first use)
#   ./run.sh chat-shots [DIR]              the window's demo states as PNGs (no model needed)
#   ./run.sh bench MODEL_DIR [N]           race against mlx-lm / llama.cpp (tools/bench/bench.sh)
#   ./run.sh draftbench MODEL_DIR [N] [--reps R] [--act 8]  drafts on against --no-lookup, 14 editor prompts
#   ./run.sh defaultbench MODEL.gguf [N] [--reps R] [--llama DIR] [-- --act 8]  default decode (drafts on) on code, chat
#                                          and a summary against --no-lookup, llama.cpp and its lookup example
#   ./run.sh attbench MODEL [ROUNDS]       CPU prompt attention, exact against AIL_LLM_CPU_ATT=f32 (tools/bench/attbench.py)
#   ./run.sh --accel ...                   any of the above with the GPU build (macOS): build/ail-llm-accel
# Set AIL=/path/to/ail to use an AIL you already have.
set -euo pipefail
cd "$(dirname "$0")"
pin="$(cat .ail-version)"
# Transparent huge pages over AIL's heap on Linux (AIL_HUGE_PAGES, AIL's mem.tune.1): far fewer
# page faults as the heap grows. On a 4-core x86-64 box, prompts of 400 tokens run 4-8% faster
# (Qwen3.5, RWKV7, Mamba, LFM2, dense) and the peak resident size grows ~3%; the numbers are the
# same bits. No effect on macOS or Windows. AIL_HUGE_PAGES=0 turns it off.
export AIL_HUGE_PAGES="${AIL_HUGE_PAGES:-1}"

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

# The pinned AIL source in .ail-src. The build needs it even with AIL set: the checker-guided
# mode (--check-guided) links the compiler's `guide` module from it (src/ail.pkg).
ail_src() {
    if [ ! -d .ail-src/.git ]; then
        git clone -q https://github.com/kksimp/ail .ail-src >&2
    fi
    if [ "$(git -C .ail-src rev-parse HEAD)" != "$pin" ]; then
        git -C .ail-src fetch -q origin >&2
        git -C .ail-src checkout -q "$pin" >&2
    fi
}

# build/guide-lite: level 1 of the compiler's guide (ADR 1472: follow and viable; the lexer and
# the grammar), copied from .ail-src/compiler/guide with its `load` cache taken out, as a package
# of its own that imports only `ailc.syntax`. Linking all of `ailc.guide` pulls in the compiler's
# `mir`, whose enum variants `Atomic` and `Mutex` the native build then takes for the std
# constructors `Atomic(v)` and `Mutex(v)` (kksimp/ail issue to file; docs/USAGE.md).
guide_lite() {
    local g=.ail-src/compiler/guide out=build/guide-lite
    if [ -f "$out/ail.pkg" ] && [ "$out/ail.pkg" -nt .ail-version ] && [ "$out/ail.pkg" -nt run.sh ]; then return; fi
    mkdir -p "$out"
    cp "$g/chart.ail" "$g/grammar.ail" "$g/grammar_text.ail" "$out/"
    sed -e '/^use load$/d' -e 's/^use syntax$/use ailc.syntax/' \
        -e '/## The prelude and standard types the checks load/d' -e '/cache load.LoadCache/d' \
        -e '/cache: load.new_cache(),/d' "$g/guide.ail" > "$out/guide.ail"
    printf 'package ailguide\ndep ailc path ../../.ail-src/compiler caps fs,env,proc,clock,random\n' > "$out/ail.pkg"
}

ail_bin() {
    if [ -n "${AIL:-}" ]; then echo "$AIL"; return; fi
    ail_src
    echo "$PWD/.ail-src/ail"
}

build() {
    mkdir -p build
    ail_src
    guide_lite
    local src_new
    src_new="$(find src -name '*.ail' -newer "$exe" 2>/dev/null | head -1 || true)"
    if [ ! -x "$exe" ] || [ -n "$src_new" ] || [ .ail-version -nt "$exe" ] || [ run.sh -nt "$exe" ] || [ src/ail.pkg -nt "$exe" ]; then
        # `--gc default`: AIL gives a program that listens (`serve --http`) the low-pause collector (mem.gc.11),
        # whose store barriers cost decode about 4.5% on the M2; the default collector's pauses don't matter here.
        if [ -n "$accel" ]; then
            AIL_ACCEL=1 "$(ail_bin)" build --gc default src/main.ail -o "$exe" >&2
        else
            env -u AIL_ACCEL "$(ail_bin)" build --gc default src/main.ail -o "$exe" >&2
        fi
    fi
}

cmd="${1:-}"
case "$cmd" in
    "" | -h | --help)
        sed -n '2,18p' "$0"
        ;;
    build)
        build
        echo "built $exe" >&2
        ;;
    chat|chat-shots)
        # The chat window (src/chat_main.ail): a std.app program that starts this build's
        # `serve`. The host that draws the window comes with AIL (tools/app-host).
        # `chat-shots [DIR]` writes each demo state (src/chat/demo.ail) to DIR/STATE.png
        # (default build/shots) through the host's AIL_APP_SHOT, with no model.
        build
        ail="$(ail_bin)"
        root="$(dirname "$ail")"
        chat=build/ail-llm-chat
        if [ ! -x "$chat" ] || [ -n "$(find src/chat src/chat_main.ail -newer "$chat" 2>/dev/null | head -1)" ] || [ .ail-version -nt "$chat" ]; then
            env -u AIL_ACCEL "$ail" build --gc default src/chat_main.ail -o "$chat" >&2
        fi
        case "$(uname -s)" in
            Darwin) "$root/tools/app-host/macos/run.sh" >&2 ;;
            Linux) "$root/tools/app-host/linux/run.sh" >&2 ;;
        esac
        # The window's Dock and taskbar icon (assets/chat-icon-*.png).
        export AIL_APP_ICON="${AIL_APP_ICON:-$PWD/assets/chat-icon-512.png}"
        if [ "$1" = chat-shots ]; then
            dir="${2:-build/shots}"
            mkdir -p "$dir"
            case "$dir" in /*) ;; *) dir="$PWD/$dir" ;; esac
            for s in welcome chat streaming advanced models loops settings thinking thoughts shared; do
                rm -f "$dir/$s.png"
                AIL_ROOT="$root" AIL_LLM_CHAT_DEMO="$s" AIL_APP_SIZE="${AIL_APP_SIZE:-1280x820}" \
                    AIL_APP_SHOT="$dir/$s.png" AIL_APP_SHOT_EXIT=1 \
                    "$chat" --engine "$PWD/$exe" --ail "$ail" >/dev/null 2>&1 &
                pid=$!
                for _ in $(seq 1 60); do
                    [ -f "$dir/$s.png" ] && break
                    sleep 0.5
                done
                kill "$pid" 2>/dev/null || true
                wait "$pid" 2>/dev/null || true
                if [ -f "$dir/$s.png" ]; then echo "$dir/$s.png"; else echo "chat-shots: no picture for $s" >&2; fi
            done
            exit 0
        fi
        shift
        AIL_ROOT="$root" exec "$chat" --engine "$PWD/$exe" --ail "$ail" "$@"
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
    defaultbench)
        build
        shift
        model="${1:?MODEL.gguf}"
        shift
        n=128
        if [ $# -gt 0 ] && [[ "$1" =~ ^[0-9]+$ ]]; then n="$1"; shift; fi
        exec python3 tools/draftbench/defaultbench.py "$exe" "$model" -n "$n" "$@"
        ;;
    bench)
        build
        shift
        AIL_LLM_BIN="$exe" exec tools/bench/bench.sh "$@"
        ;;
    q35bench)
        build
        shift
        model="${1:?MODEL_DIR}"
        shift
        exec python3 tools/bench/q35bench.py "$exe" "$model" "$@"
        ;;
    attbench)
        build
        shift
        exec python3 tools/bench/attbench.py --bin "$exe" "$@"
        ;;
    trace)
        build
        shift
        exec python3 tools/trace.py "$exe" "$@"
        ;;
    kvcheck)
        build
        shift
        exec python3 tools/kvcheck.py "$exe" "$@"
        ;;
    q6check)
        build
        shift
        exec python3 tools/q6check.py "$@"
        ;;
    templatecheck)
        build
        shift
        exec python3 tools/chat/check.py "$exe" "$@"
        ;;
    samebits)
        build
        shift
        exec python3 tools/samebits.py "$exe" "$@"
        ;;
    parcheck)
        # AIL prints conc.par.13 when a `par for` must run in order (a nested or changed list,
        # an outer variable assigned in the body). The warning comes only from a build that
        # checks every module, so this one builds with an empty cache into a scratch file.
        # First the quick one: no two tasks may copy to a GPU at once (std.gpu.58).
        python3 tools/gpucopies.py
        # And no kernel text may define a name twice: a Mac refuses it, the other devices do not.
        python3 tools/kernelnames.py
        # Every Metal text put together and type-checked by clang, where it is installed: seconds.
        python3 tools/checkmsl.py --test
        python3 tools/checkmsl.py
        ail_src
        tmp="$(mktemp -d)"
        st=0
        out="$(XDG_CACHE_HOME="$tmp/cache" env -u AIL_ACCEL "$(ail_bin)" build --gc default src/main.ail -o "$tmp/ail-llm" 2>&1)" || st=$?
        rm -rf "$tmp"
        if [ "$st" -ne 0 ]; then
            printf '%s\n' "$out" >&2
            echo "parcheck: the build failed" >&2
            exit 1
        fi
        found="$(printf '%s\n' "$out" | grep 'conc\.par\.13' || true)"
        if [ -n "$found" ]; then
            printf '%s\n' "$found"
            echo "parcheck: $(printf '%s\n' "$found" | wc -l | tr -d ' ') par loops run in order" >&2
            exit 1
        fi
        echo "parcheck: every par loop runs on the pool"
        ;;
    servecheck)
        build
        shift
        exec python3 tools/servecheck.py "$exe" "$@"
        ;;
    prefixcheck)
        build
        shift
        exec python3 tools/prefixcheck.py "$exe" "$@"
        ;;
    replay)
        # The f32 token's plan and a prompt block's plan of every form (src/llm/gtok.ail) against its CPU reference, through AIL's
        # tools/gpu/layer/replay.cpp: the device kernels compiled as C++, so no GPU is needed. Default: the
        # samebits model (bfloat16 scales, which the fused forms take as the same values in halves) and a
        # copy with half-precision scales in the file. A 1.5B model takes hours there (an OS thread a GPU
        # thread).
        build
        model="${2:-build/samebits/model}"
        if [ -z "${2:-}" ]; then
            python3 -c 'g = {"__file__": "tools/samebits.py"}; exec(open("tools/samebits.py").read().replace("\nmain()\n", "\n"), g); g["tiny_model"]("build/samebits/model")'
        fi
        src="$(dirname "$(ail_bin)")"
        mkdir -p build/plans
        rm -f build/plans/*.plan
        c++ -O1 -std=c++17 -pthread -ffp-contract=off -o build/replay "$src/tools/gpu/layer/replay.cpp"
        "$exe" kernels "$model" --dump-plan build/plans
        if [ -z "${2:-}" ]; then
            # The same model with half-precision scales in the file (sfmt 0 from the file).
            python3 tools/f16_model.py build/samebits/model build/samebits/model16
            mkdir -p build/plans/f16
            rm -f build/plans/f16/*.plan
            "$exe" kernels build/samebits/model16 --dump-plan build/plans/f16
            exec build/replay build/plans/*.plan build/plans/f16/*.plan
        fi
        exec build/replay build/plans/*.plan
        ;;
    check)
        build
        exec tools/check.sh "${2:?MODEL_DIR}" ${accel:+--accel}
        ;;
    embedcheck)
        build
        shift
        exec python3 tools/embedcheck.py "$@"
        ;;
    tokcheck)
        build
        shift
        exec python3 tools/tokcheck.py "$@"
        ;;
    *)
        build
        exec "$exe" "$@"
        ;;
esac
