#!/usr/bin/env bash
# onetoken2: why one-thread decode is slower with AIL PR 3020's faster kernels (onetoken.sh, 2026-12-22). Runs in the same
# WORK folder and uses its builds A (pin + PR 3017) and B (A + PR 3020). Adds:
#   Q  B with the old Q6_K kernel (new Q4_K only)      S  B with the old Q4_K kernel (new Q6_K only)
#   N  B prefetching 8 KB ahead, F  B prefetching 64 KB ahead (A, B, Q and S: 16 KB); kernel bench only
# Each with prefetchnta (default on AMD) and with prefetcht0 (AIL_PF_NTA=0). One thread only. Installs nothing, no sudo,
# writes only under $WORK. About 45 min.     bash onetoken2.sh      env: WORK=~/onetoken-work REPS=5 MODELS="a.gguf b.gguf"
set -uo pipefail
FLAG=17a3e0a1dd47f45f2ae30a4262c98ca5e49a16b4
WORK="${WORK:-$HOME/onetoken-work}"; REPS="${REPS:-5}"; SB="$HOME/ail-scoreboard"
cd "$WORK" || exit 1
LOG="$WORK/onetoken2-$(hostname)-$(date -u +%Y%m%dT%H%MZ).txt"; exec > >(tee "$LOG") 2>&1
echo "log $LOG; $(uname -r); $(grep -m1 'model name' /proc/cpuinfo); load $(cut -d' ' -f1-3 /proc/loadavg)"
for v in A B; do [ -x llm$v/build/ail-llm ] && [ -d ail$v/compiler ] || { echo "no build $v: run onetoken.sh first"; exit 1; }; done
[ -f p.txt ] || { echo "no p.txt: run onetoken.sh first"; exit 1; }
find_model() { local f; for f in "$SB"/models/*.gguf "$HOME"/models/*.gguf "$WORK"/models/*.gguf; do
  [ -f "$f" ] || continue
  case "$(readlink -f "$f")" in /mnt/*) continue;; esac
  case "$(basename "$f" | tr 'A-Z' 'a-z')" in $1) echo "$f"; return;; esac; done; }
[ -n "${MODELS:-}" ] || MODELS="$(find_model '*qwen2.5-1.5b*q4_k_m*') $(find_model '*olmoe*q4_k_m*')"
for v in Q S N F; do
  [ -d ail$v ] || cp -r ailB ail$v
  (cd ail$v && git checkout -q -f --detach "$(git -C ../ailB rev-parse HEAD)" && case $v in
    Q) git checkout -q $FLAG -- compiler/x64/kernels_rows4q6f.ail ;;
    S) git checkout -q $FLAG -- compiler/x64/kernels_rows4q.ail ;;
    N) sed -i 's/^Q4R_PF := 16384$/Q4R_PF := 8192/' compiler/x64/kernels_rows4q.ail ;;
    F) sed -i 's/^Q4R_PF := 16384$/Q4R_PF := 65536/' compiler/x64/kernels_rows4q.ail ;;
  esac && ! git diff --quiet HEAD) || { echo "ail $v failed"; exit 1; }
done
for v in Q S; do
  [ -d llm$v ] || cp -r llmB llm$v
  (cd llm$v && rm -f build/ail-llm && AIL="$WORK/ail$v/ail" ./run.sh build > "$WORK/build$v.log" 2>&1 && [ -x build/ail-llm ]) \
    || { echo "build $v failed"; tail -20 "$WORK/build$v.log"; exit 1; }
done
med() { sort -g | awk '{a[NR]=$1} END{if(NR)print (NR%2)?a[(NR+1)/2]:(a[NR/2]+a[NR/2+1])/2; else print "-"}'; }
cat > m.ail <<'AIL'
use std.time
use std.env

fn noise(n int, seed int) bytes
    mut x := seed
    mut xs := List[u8]()
    for _i in 0..n
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407)
        xs.push_u8((x >> 33) & 255)
    bytes.from_list(xs)

## Best ns a row and super-block of `reps` passes.
fn run(kind int, rows int, nb int, reps int) float
    per := if kind == 4 then 144 else 210
    # half-precision numbers kept finite
    mut raw := List[u8]()
    one := noise(per, 7)
    for i in 0..rows * nb
        for j in 0..per
            hi := if kind == 4 then j == 1 or j == 3 else j == 209
            raw.push_u8(if hi then 0x2c else one.u8(j) ^ (i & 15))
    w := bytes.from_list(raw)
    xb := noise(256 * nb, 9)
    x := xb.block_i8(256 * nb)
    sx := [0.01 for _i in 0..nb]
    mut best := 1.0e18
    mut sum := 0.0
    for _r in 0..reps
        mut ys := List[float]()
        ys.reserve(rows)
        t0 := time.mono_ns()
        if kind == 4
            ys.rows_q4_k_s(w, x, sx, [], nb, 0, rows)
        else
            ys.rows_q6_k_fast(w, x, sx, nb, 0, rows)
        t := (time.mono_ns() - t0).to_float()
        sum += ys[rows - 1]
        best = if t < best then t else best
    if sum == 0.123
        print("x")
    best / (rows * nb).to_float()

fn main()
    a := env.args()
    kind := a[0].to_int() else 4
    nb := a[1].to_int() else 6
    mb := a[2].to_int() else 256
    per := if kind == 4 then 144 else 210
    rows := (mb * 1048576 / (per * nb)) / 4 * 4
    r := run(kind, rows, nb, 12)
    print("Q{kind} nb {nb} {mb} MB: {r:.2} ns")
AIL
for v in A B N F; do ./ail$v/ail build m.ail -o km$v > km$v.log 2>&1 || { echo "bench $v failed"; tail -5 km$v.log; }; done
export AIL_THREADS=1
echo; echo "## Kernels alone, weights streaming from memory (256 MB), ns a row and super-block, best of 12 passes, median of $REPS"
echo "(columns: A B N F with prefetchnta, then A B N F with prefetcht0; huge pages on, then off)"
for hp in 1 0; do for x in "4 6" "4 35" "6 6" "6 35"; do
  rm -f s.*
  for r in $(seq "$REPS"); do for nta in 1 0; do for v in A B N F; do
    [ -x km$v ] && AIL_HUGE_PAGES=$hp AIL_PF_NTA=$nta ./km$v $x 256 | sed 's/.*: //;s/ ns//' >> s.$nta.$v; done; done; done
  l="Q${x% *} nb ${x#* } huge=$hp:"
  for nta in 1 0; do for v in A B N F; do l="$l $(med < s.$nta.$v)"; done; [ $nta = 1 ] && l="$l |"; done; echo "$l"
done; done
export AIL_HUGE_PAGES=1 AIL_LLM_IGNORE_EOS=1
for m in $MODELS; do
  n="$(basename "$m" .gguf)"; rm -f d.* k.*
  for r in $(seq "$REPS"); do for nta in 1 0; do for v in A B Q S; do
    AIL_PF_NTA=$nta ./llm$v/build/ail-llm "$m" --prompt-file p.txt --act 8 --no-lookup -n 64 < /dev/null 2>&1 \
      | sed -n 's/.*generated [0-9]* tok in [0-9]* ms (\([0-9.]*\) tok.*/\1/p' | tail -1 >> d.$nta.$v
  done; done; done
  echo; echo "## $n, decode of 64 tokens, tok/s, median of $REPS"
  for nta in 1 0; do for v in A B Q S; do echo "$v nta=$nta: $(med < d.$nta.$v)  ($(tr '\n' ' ' < d.$nta.$v))"; done; done
  case "$n" in *olmoe*|*OLMoE*) continue;; esac
  echo; echo "## $n, ail-llm kernels --act 8 (3 runs each)"
  for r in 1 2 3; do for v in A B Q S; do echo "-- $v run $r"
    ./llm$v/build/ail-llm kernels "$m" --act 8 --reps 20 2>&1 | grep -E '^(q, k|o:|gate|down|head:|all products|a whole token)'; done; done
done
echo "rc 0; load $(cut -d' ' -f1-3 /proc/loadavg); finished UTC $(date -u +%FT%TZ)"
