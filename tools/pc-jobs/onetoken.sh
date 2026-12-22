#!/usr/bin/env bash
# One-token Q4_K and Q6_K rows (kksimp/ail PR 3020) on a CPU without VNNI. Three ail-llm builds of Ail-LLM 420bceb:
#   P  its AIL pin 9e15c9f5
#   A  P + AIL PR 3017 (the prefetch flag)
#   B  A + AIL PR 3020 (the new kernels)
# First the kernels alone at one thread (ns a row and super-block), then decode of 64 tokens after the prompt at THREADS,
# REPS interleaved runs, and llama-bench at the same depth. Prints every run, medians, ratios and whether the ids agree.
# Writes only under $WORK. Installs nothing, no sudo. Models are read from ext4 (never /mnt). About 60 min.
#   bash onetoken.sh            env: WORK=~/onetoken-work THREADS="1 8 12" REPS=5 MODELS="a.gguf b.gguf" LLAMA_BENCH=path
set -uo pipefail
PIN=9e15c9f5b2ea2a023429b766a924b49acade22b3; FLAG=17a3e0a1dd47f45f2ae30a4262c98ca5e49a16b4; KERN=c1c0ad0e582b06e0d5a921858846963ea302672d; LLM=420bceb8f61f3c887f3e00a68cc7c027e175280b
WORK="${WORK:-$HOME/onetoken-work}"; THREADS="${THREADS:-1 8 12}"; REPS="${REPS:-5}"; SB="$HOME/ail-scoreboard"
mkdir -p "$WORK"; cd "$WORK" || exit 1
LOG="$WORK/onetoken-$(hostname)-$(date -u +%Y%m%dT%H%MZ).txt"; exec > >(tee "$LOG") 2>&1
echo "log $LOG; $(uname -r); $(grep -m1 'model name' /proc/cpuinfo); load $(cut -d' ' -f1-3 /proc/loadavg)"
LB="${LLAMA_BENCH:-$(ls -d "$SB"/llama.cpp/build-cpu-*/bin/llama-bench 2>/dev/null | head -1)}"
[ -x "$LB" ] || echo "no llama-bench: those columns stay empty (set LLAMA_BENCH)"
find_model() { local f; for f in "$SB"/models/*.gguf "$HOME"/models/*.gguf "$WORK"/models/*.gguf; do
  [ -f "$f" ] || continue
  case "$(readlink -f "$f")" in /mnt/*) continue;; esac
  case "$(basename "$f" | tr 'A-Z' 'a-z')" in $1) echo "$f"; return;; esac; done; }
if [ -z "${MODELS:-}" ]; then
  MODELS=""
  for p in '*qwen2.5-1.5b*q4_k_m*' '*olmoe*q4_k_m*' '*gemma-4-e2b*q4_k_m*' '*llama-3.2-1b*q4_k_m*'; do
    m="$(find_model "$p")"; if [ -n "$m" ]; then MODELS="$MODELS $m"; else echo "model $p not on ext4, skipped"; fi
  done
fi
[ -n "$MODELS" ] || { echo "no models"; exit 1; }
[ -d ailP/.git ] || git clone -q https://github.com/kksimp/ail ailP || exit 1
[ -d llmP/.git ] || git clone -q https://github.com/kksimp/Ail-LLM llmP || exit 1
(cd ailP && git fetch -q origin pull/3017/head && git fetch -q origin pull/3020/head) || exit 1
pick() { git -c user.name=job -c user.email=job@localhost cherry-pick "$1" >/dev/null; }
for v in P A B; do
  [ -d ail$v/.git ] || { cp -r ailP ail$v; }
  [ -d llm$v/.git ] || { cp -r llmP llm$v; }
  (cd ail$v && { git cherry-pick --abort 2>/dev/null; git checkout -q -f --detach $PIN; } \
    && { [ $v = P ] || pick $FLAG; } && { [ $v != B ] || pick $KERN; }) || { echo "ail $v failed"; exit 1; }
  (cd llm$v && git fetch -q origin && git checkout -q -f --detach $LLM && rm -f build/ail-llm \
    && AIL="$WORK/ail$v/ail" ./run.sh build > "$WORK/build$v.log" 2>&1 && [ -x build/ail-llm ]) \
    || { echo "build $v failed"; tail -20 "$WORK/build$v.log"; exit 1; }
  echo "$v = AIL $(git -C ail$v log --format=%s -1), Ail-LLM $(git -C llm$v rev-parse --short HEAD)"
done
cat > b.ail <<'AIL'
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
    for kind in [4, 6]
        per := if kind == 4 then 144 else 210
        for nb in [6, 8, 35]
            for kb in [24, 256, 8192]
                rows := (kb * 1024 / (per * nb)) / 4 * 4
                if rows >= 4
                    r := run(kind, rows, nb, 800000000 / (rows * nb * 20))
                    print("Q{kind} nb {nb} {kb} KB: {r:.2} ns")
AIL
med() { sort -g | awk '{a[NR]=$1} END{if(NR)print (NR%2)?a[(NR+1)/2]:(a[NR/2]+a[NR/2+1])/2; else print 0}'; }
echo; echo "## Kernels alone, one thread, median of $REPS, ns a row and super-block (A, B, A/B)"
rm -f k?.txt
for v in A B; do ./ail$v/ail build b.ail -o kb$v > kb$v.log 2>&1 || { echo "kernel bench $v failed"; tail -5 kb$v.log; }; done
for r in $(seq "$REPS"); do for v in A B; do [ -x kb$v ] && AIL_THREADS=1 ./kb$v >> k$v.txt; done; done
[ -f kA.txt ] && sort -u -t: -k1,1 kA.txt | cut -d: -f1 | while read -r l; do
  a=$(grep "^$l:" kA.txt | sed 's/.*: //;s/ ns//' | med); b=$(grep "^$l:" kB.txt | sed 's/.*: //;s/ ns//' | med)
  echo "$l: $a $b $(awk "BEGIN{printf \"%.2f\", $a/$b}")"; done
cat > p.txt <<'TXT'
The harbour town woke slowly that autumn. Fishing boats came in before dawn, their decks stacked with crates of mackerel and herring, and the gulls followed them past the breakwater in a loud white cloud. On the quay, the auction house opened its shutters at six, and buyers from the inland markets argued over prices while the ice machines hummed behind them. By eight the cafes were full of people reading the morning papers, which that week were mostly about the new railway line, the price of diesel and a dispute between the council and the ferry company over the timetable for the winter months.
Further up the hill, the old school had been turned into a library and a small museum. Its collection was modest: a few ship models, a wall of photographs from the great storm of the last century, the logbooks of the lifeboat station and a cabinet of instruments that nobody could quite identify. Volunteers ran it on weekdays, and the most popular exhibit was a map of the coast drawn by a lighthouse keeper who had spent forty years measuring the tides and recording every wreck he saw.
In the evenings the town changed again. Lights came on along the promenade, the fish restaurants set out their tables, and a brass band practised in the hall behind the church. Visitors walked out to the end of the pier to watch the sun go down over the islands, and the locals complained, as they always did, that the summer people had stayed too long. Yet everyone agreed that the season had been a good one
TXT
echo; echo "## Decode, 64 tokens, tok/s"
export AIL_HUGE_PAGES=1 AIL_LLM_IGNORE_EOS=1
ours() { AIL_THREADS=$2 ./llm$1/build/ail-llm "$3" --prompt-file p.txt --act 8 --no-lookup -n "$4" < /dev/null 2>&1; }
for m in $MODELS; do
  n="$(basename "$m" .gguf)"
  d=$(ours P 8 "$m" 2 | grep -o 'prompt [0-9]* tok' | tail -1 | tr -dc 0-9)
  [ -n "$d" ] || { echo "$n: ail-llm failed"; ours P 8 "$m" 2 | tail -3; continue; }
  for t in $THREADS; do
    rm -f r?.txt i?.txt; touch rP.txt rA.txt rB.txt rL.txt
    for r in $(seq "$REPS"); do
      for v in P A B; do
        ours $v $t "$m" 64 > o.txt; sed -n 's/.*generated [0-9]* tok in [0-9]* ms (\([0-9.]*\) tok.*/\1/p' o.txt | tail -1 >> r$v.txt
        grep '^ids' o.txt >> i$v.txt
      done
      [ -x "$LB" ] && "$LB" -m "$m" -t $t --repack 0 -p 0 -n 64 -d "$d" -r 1 -o jsonl 2>/dev/null | grep -o '"avg_ts": *[0-9.]*' | sed 's/.*: *//' >> rL.txt
    done
    P=$(med < rP.txt); A=$(med < rA.txt); B=$(med < rB.txt); L=$(med < rL.txt)
    same=yes; [ -s iP.txt ] && [ "$(cat iP.txt iA.txt iB.txt | sort -u | wc -l)" = 1 ] || same=NO
    echo "$n t$t depth $d: P $P A $A B $B llama $L | A/P $(awk "BEGIN{printf \"%.3f\", $P?$A/$P:0}") B/A $(awk "BEGIN{printf \"%.3f\", $A?$B/$A:0}") B/llama $(awk "BEGIN{printf \"%.2f\", $L?$B/$L:0}") | same ids: $same"
    for v in P A B L; do echo "    $v: $(tr '\n' ' ' < r$v.txt)"; done
  done
done
echo "rc 0; load $(cut -d' ' -f1-3 /proc/loadavg); finished UTC $(date -u +%FT%TZ)"
