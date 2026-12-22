#!/usr/bin/env bash
# Mac binaries of Ail-LLM made on ail-linux, so the 7.5 GB builds stay off the Mac.
#   ail-linux:  WORK=~/ail-llm-pin-e2f0 bash cross-ail.sh make COMMIT...      one build after the other, 7500 MB, 4 cores
#               result: $WORK/cross/out/ail-llm-mac-FULLSHA and its .sha256; copy both to the Mac's ~/ail-train-work/cross-mac/
#   Mac:        AIL=/absolute/path/cross-ail.sh BUILD_ONLY=1 bash SOME-JOB.sh
#               any script that calls `./run.sh build` then gets the ready binary of its checkout's commit and builds nothing.
# A binary built this way has no start-up image (ADR 1191): it computes its constants at every start.
set -uo pipefail
die() { echo "cross-ail: $*" >&2; exit 1; }
here="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
sum() { if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }
if [ "${1:-}" = make ]; then
    [ "$(uname -s)" = Linux ] || die "make runs on Linux"
    shift; [ $# -gt 0 ] || die "make COMMIT..."
    WORK="${WORK:-$HOME/ail-llm-pin-e2f0}"; C="$WORK/cross"; mkdir -p "$C/out" && cd "$C" || exit 1
    [ -d Ail-LLM/.git ] || git clone -q https://github.com/kksimp/Ail-LLM || die "clone"
    for c in "$@"; do
        s=$SECONDS
        git -C Ail-LLM fetch -q origin && { git -C Ail-LLM cat-file -e "$c^{commit}" 2>/dev/null || git -C Ail-LLM fetch -q origin "$c"; } &&
            git -C Ail-LLM checkout -q --detach "$c" || die "checkout $c"
        full="$(git -C Ail-LLM rev-parse HEAD)"; out="$C/out/ail-llm-mac-$full"
        [ -s "$out" ] && [ "$(cat "$out.sha256" 2>/dev/null)" = "$(sum "$out")" ] && { echo "$full already made"; continue; }
        # The pin gate's checkouts hold both compilers, already built: borrow the one this commit pins.
        pin="$(cat Ail-LLM/.ail-version)"
        if [ "$(git -C Ail-LLM/.ail-src rev-parse HEAD 2>/dev/null)" != "$pin" ]; then
            for v in main pin; do
                [ "$(git -C "$WORK/$v/.ail-src" rev-parse HEAD 2>/dev/null)" = "$pin" ] || continue
                rm -rf Ail-LLM/.ail-src; cp -R "$WORK/$v/.ail-src" Ail-LLM/.ail-src; break
            done
        fi
        rm -rf Ail-LLM/build
        (cd Ail-LLM && AIL="$here" AIL_FIX=0 ./run.sh build) >"build-$full.log" 2>&1 && [ -s Ail-LLM/build/ail-llm ] ||
            { grep -A6 '^error' "build-$full.log" | head -40; tail -5 "build-$full.log"; die "build of $full failed"; }
        [ "$(head -c 4 Ail-LLM/build/ail-llm | od -An -tx1 | tr -d ' \n')" = cffaedfe ] || die "$full: not a Mac binary"
        mv Ail-LLM/build/ail-llm "$out"; sum "$out" >"$out.sha256"
        echo "$full: $(wc -c <"$out") bytes, sha256 $(cat "$out.sha256"), AIL ${pin:0:8}, $((SECONDS - s)) s"
    done
    exit 0
fi
# From here on this script stands in for `ail`, called by run.sh from the root of a checkout.
[ "${1:-}" = build ] || die "stands in for \`ail build\` only, not \`ail ${1:-}\`"
unset AIL
[ "$(uname -s)" = Linux ] && exec ./.ail-src/ail "$@" --target aarch64-macos
exe=; prev=; for a in "$@"; do [ "$prev" = -o ] && exe="$a"; prev="$a"; done
[ -n "$exe" ] || die "no -o"
[ -z "${AIL_ACCEL:-}" ] || die "no --accel binaries here"
git diff --quiet HEAD -- src .ail-version || die "the checkout has changes"
f="${CROSS:-$HOME/ail-train-work/cross-mac}/ail-llm-mac-$(git rev-parse HEAD)"
[ -s "$f" ] || die "no $f"
[ "$(sum "$f")" = "$(cat "$f.sha256")" ] || die "$f does not match its sha256"
cp "$f" "$exe.new" && chmod +x "$exe.new" && mv -f "$exe.new" "$exe" && echo "cross-ail: took $f" >&2
