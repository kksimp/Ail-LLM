#!/usr/bin/env bash
# Builds the release downloads into build/release: one archive a system and SHA256SUMS.
#   tools/release/package.sh [TARGET...]     default: x86_64-linux x86_64-windows aarch64-macos
# AIL writes the programs of all three systems, so one Linux machine or Mac makes them all; each archive must still be
# tried on its own system (tools/release/smoke.sh, smoke.ps1) before it is published. The version is VERSION in
# src/main.ail. PREBUILT=DIR takes the programs from DIR/TARGET/ail-llm[.exe] and builds nothing.
# It publishes nothing.
set -euo pipefail
cd "$(dirname "$0")/../.."
[ $# -gt 0 ] || set -- x86_64-linux x86_64-windows aarch64-macos
version="$(sed -n 's/^VERSION := "\(.*\)"$/\1/p' src/main.ail)"
[ -n "$version" ] || { echo "package: no VERSION in src/main.ail" >&2; exit 1; }
if [ -n "$(git status --porcelain)" ]; then
    echo "package: the checkout has changes; a release is built from a commit" >&2
    [ "${DIRTY:-}" = 1 ] || exit 1
fi
# The pinned AIL source and build/guide-lite, as run.sh makes them (a build for this machine).
[ -n "${PREBUILT:-}" ] || ./run.sh build
ail="${AIL:-$PWD/.ail-src/ail}"
out=build/release
rm -rf "$out"
mkdir -p "$out"
# The targets build side by side (about 3 GB of memory and 6 minutes each on 4 cores).
one() {
    local t="$1" name exe dir
    case "$t" in
        x86_64-linux) name=linux-x64 exe=ail-llm ;;
        x86_64-windows) name=windows-x64 exe=ail-llm.exe ;;
        aarch64-macos) name=macos-arm64 exe=ail-llm ;;
        *) echo "package: unknown target $t" >&2; exit 2 ;;
    esac
    dir="ail-llm-$version-$name"
    mkdir -p "$out/$dir/licenses"
    if [ -n "${PREBUILT:-}" ]; then
        cp "$PREBUILT/$t/$exe" "$out/$dir/$exe"
    else
        # --gc default: as run.sh, the low-pause collector's barriers slow decode.
        env -u AIL_ACCEL "$ail" build --gc default --target "$t" src/main.ail -o "$out/$dir/$exe" >&2
    fi
    chmod 755 "$out/$dir/$exe"
    # A program holds the paths of its sources, which name the account of a personal folder: build in a folder such as
    # /srv/ail-llm or a container's.
    if [ "$(id -un)" != root ] && grep -qaE "/(Users|home)/$(id -un)/" "$out/$dir/$exe"; then
        echo "package: $exe names your home folder; build from a checkout outside it" >&2
        exit 1
    fi
    cp docs/INSTALL.md "$out/$dir/README.md"
    cp LICENSE "$out/$dir/LICENSE"
    cp THIRD-PARTY.md "$out/$dir/THIRD-PARTY.md"
    cp .ail-src/LICENSE "$out/$dir/licenses/AIL-LICENSE.txt"
    cp .ail-src/NOTICE "$out/$dir/licenses/AIL-NOTICE.txt"
    if [ "$name" = windows-x64 ]; then
        python3 -c 'import shutil, sys; shutil.make_archive(sys.argv[1], "zip", sys.argv[2], sys.argv[3])' "$out/$dir" "$out" "$dir"
    else
        # COPYFILE_DISABLE: no ._ files from a Mac's tar.
        COPYFILE_DISABLE=1 tar -C "$out" -czf "$out/$dir.tar.gz" "$dir"
    fi
    rm -rf "${out:?}/$dir"
}
pids=()
for t in "$@"; do
    one "$t" &
    pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
cd "$out"
if command -v sha256sum >/dev/null; then sha256sum ail-llm-* > SHA256SUMS; else shasum -a 256 ail-llm-* > SHA256SUMS; fi
cat SHA256SUMS
