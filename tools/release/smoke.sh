#!/usr/bin/env bash
# Tries a release archive as a user would, on its own system (Linux or macOS), from an empty directory:
#   tools/release/smoke.sh ARCHIVE.tar.gz MODEL.gguf [EXTRA FLAGS...]
# It runs the unpacked program by itself (no run.sh, no AIL): --version, features, info, a greedy answer twice, and the
# HTTP server. EXTRA FLAGS go to the answer and the server (--gpu-token stdh).
set -euo pipefail
archive="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
model="$(cd "$(dirname "$2")" && pwd)/$(basename "$2")"
shift 2
tmp="$(mktemp -d)"
server=
finish() { [ -z "$server" ] || kill "$server" 2>/dev/null || true; rm -rf "$tmp"; }
trap finish EXIT
fail() { echo "smoke: FAIL: $*" >&2; exit 1; }
cd "$tmp"
tar -xzf "$archive"
dir="$(ls)"
for f in README.md LICENSE THIRD-PARTY.md licenses/AIL-LICENSE.txt licenses/AIL-NOTICE.txt; do
    [ -s "$dir/$f" ] || fail "$f is missing"
done
exe="$tmp/$dir/ail-llm"
v="$("$exe" --version)"
case "$dir" in "ail-llm-${v#ail-llm }-"*) ;; *) fail "--version says '$v' in $dir" ;; esac
"$exe" features | grep -qx chat-completions || fail "features"
"$exe" info "$model" | grep -q '"ok":true' || fail "info"
"$exe" "$model" "Name three colors." --chat -n 24 "$@" > a.txt 2>a.log
"$exe" "$model" "Name three colors." --chat -n 24 "$@" > b.txt 2>b.log
[ -s a.txt ] || fail "no answer"
cmp -s a.txt b.txt || fail "two greedy answers differ"
cat a.txt
port=$((20000 + RANDOM % 20000))
"$exe" serve "$model" --http "127.0.0.1:$port" "$@" >serve.log 2>&1 &
server=$!
body='{"messages":[{"role":"user","content":"Name three colors."}],"max_tokens":24}'
got=
for _ in $(seq 1 120); do
    got="$(curl -fsS -m 120 -H 'Content-Type: application/json' -d "$body" "http://127.0.0.1:$port/v1/chat/completions" 2>/dev/null)" && break
    kill -0 "$server" 2>/dev/null || { cat serve.log >&2; fail "the server stopped"; }
    sleep 1
done
case "$got" in *'"content"'*) ;; *) cat serve.log >&2; fail "the server gave: $got" ;; esac
echo "smoke: ok ($v, $(uname -sm))"
