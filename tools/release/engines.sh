#!/usr/bin/env bash
# Builds the ail-llm program of each system for a release, into build/engines/TARGET:
#   tools/release/engines.sh [TARGET...]     default: x86_64-linux x86_64-windows aarch64-macos
# AIL writes the programs of all three systems, so one Linux machine or Mac makes them all. app.sh (app.ps1 on Windows)
# then makes the download around one, on its own system, where smoke.sh (smoke.ps1) tries it. The version is VERSION in
# src/main.ail. It publishes nothing.
set -euo pipefail
cd "$(dirname "$0")/../.."
[ $# -gt 0 ] || set -- x86_64-linux x86_64-windows aarch64-macos
version="$(sed -n 's/^VERSION := "\(.*\)"$/\1/p' src/main.ail)"
[ -n "$version" ] || { echo "engines: no VERSION in src/main.ail" >&2; exit 1; }
if [ -n "$(git status --porcelain)" ]; then
    echo "engines: the checkout has changes; a release is built from a commit" >&2
    [ "${DIRTY:-}" = 1 ] || exit 1
fi
# The pinned AIL source and build/guide-lite, as run.sh makes them (a build for this machine).
./run.sh build
ail="${AIL:-$PWD/.ail-src/ail}"
out=build/engines
rm -rf "$out"
mkdir -p "$out"
# The targets build side by side (about 3 GB of memory and 6 minutes each on 4 cores).
one() {
    local t="$1" exe=ail-llm
    case "$t" in
        x86_64-linux | aarch64-macos) ;;
        x86_64-windows) exe=ail-llm.exe ;;
        *) echo "engines: unknown target $t" >&2; exit 2 ;;
    esac
    mkdir -p "$out/$t"
    # --gc default: as run.sh, the low-pause collector's barriers slow decode.
    env -u AIL_ACCEL "$ail" build --gc default --target "$t" src/main.ail -o "$out/$t/$exe" >&2
    chmod 755 "$out/$t/$exe"
    # A program holds the paths of its sources, which name the account of a personal folder: build in a folder such as
    # /srv/ail-llm or a container's.
    if [ "$(id -un)" != root ] && grep -qaE "/(Users|home)/$(id -un)/" "$out/$t/$exe"; then
        echo "engines: $exe names your home folder; build from a checkout outside it" >&2
        exit 1
    fi
    echo "$out/$t/$exe"
}
pids=()
for t in "$@"; do
    one "$t" &
    pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
