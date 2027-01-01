#!/usr/bin/env bash
# Makes ail-llm's download for this system (macOS or Linux; app.ps1 on Windows), into build/release: one app with the
# chat window, the server and the command line:
#   tools/release/app.sh ENGINE [SIGNING OPTIONS of `ail package`]
# ENGINE is the finished ail-llm program for this system (tools/release/engines.sh); it goes inside the app, and is also
# what a terminal and a computer without a screen run: on Linux it is `ail-llm` at the top of the download. AIL's
# `ail package` builds the window and puts the app together, so this needs the pinned AIL (run.sh's .ail-src, or AIL set).
# To sign on a Mac use sign-macos.sh, which signs ENGINE first (Apple looks at every program in the app) and then calls this
# with --sign IDENTITY.
set -euo pipefail
cd "$(dirname "$0")/../.."
engine="$(cd "$(dirname "${1:?ENGINE}")" && pwd)/$(basename "$1")"
shift
version="$(sed -n 's/^VERSION := "\(.*\)"$/\1/p' src/main.ail)"
[ "$("$engine" --version)" = "ail-llm $version" ] || { echo "app: $engine is not version $version" >&2; exit 1; }
ail="${AIL:-}"
if [ -z "$ail" ]; then
    [ -d .ail-src/.git ] || git clone -q https://github.com/kksimp/ail .ail-src
    git -C .ail-src fetch -q origin
    git -C .ail-src checkout -q "$(cat .ail-version)"
    ail="$PWD/.ail-src/ail"
fi
stage=build/app
rm -rf "$stage"
mkdir -p "$stage/engine" "$stage/licenses" build/release
cp -R src/chat src/chat_main.ail "$stage/"
cp assets/chat-icon-512.png "$stage/icon.png"
cp "$engine" "$stage/engine/ail-llm"
cp LICENSE THIRD-PARTY.md "$stage/licenses/"
root="$(dirname "$ail")"
cp "$root/LICENSE" "$stage/licenses/AIL-LICENSE.txt"
cp "$root/NOTICE" "$stage/licenses/AIL-NOTICE.txt"
sed "s/@VERSION@/$version/" tools/release/app.pkg > "$stage/ail.pkg"
AIL_ROOT="$root" "$ail" package "$stage" --out build/release "$@"
if [ "$(uname -s)" = Linux ]; then
    top="$(cd build/release && ls -d ail-llm-"$version"-linux-*/)"
    top="${top%/}"
    python3 tools/release/installer.py "build/release/$top"
    cp docs/INSTALL.md "build/release/$top/README.md"
    rm "build/release/$top/README.txt"
    tar -C build/release -czf "build/release/$top.tar.gz" "$top"
fi
# The programs hold the paths of their sources: none may name a personal folder.
if [ "$(id -un)" != root ] && grep -rqaE "/(Users|home)/$(id -un)/" build/release/ail-llm-*/ build/release/ail-llm.app 2>/dev/null; then
    echo "app: a program names your home folder; build from a checkout outside it (/Users/Shared/ail-llm-release)" >&2
    exit 1
fi
