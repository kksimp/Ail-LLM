#!/usr/bin/env bash
# PR 798 before its merge: NEW (06db1285) against OLD (111ffad7). Voice converter, word aligner, stem splitter, all --gpu.
#   NEW=/path OLD=/path bash mac-798.sh          book: 4 cores, 2500 MB, 8 minutes, GPU, quiet
# Downloads and deletes nothing; stops under 10 GB free disk or with Discord open.
set -uo pipefail
T="$HOME/ail-train-work"; NEW="${NEW:?}"; OLD="${OLD:?}"; V="$T/seedvc-mac"; A="${SRC:-$T/aligner-mac}"; P="$T/aligner-packed"; DM="$T/music-demucs2"
MODEL="${MODEL:-${DEMUCS_MLX_CACHE_DIR:-$HOME/.cache/demucs-mlx}/htdemucs.safetensors}"
R="$T/pr798/results-$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$R" && cd "$R" || exit 1
put() { echo "$*" | tee -a result.md; }; die() { put "STOP: $*"; exit 1; }
ok() { [ "$(df -g "$HOME" | awk 'NR==2{print $4}')" -ge 10 ] || die "under 10 GB free disk"; if pgrep -x Discord >/dev/null; then die "Discord is open"; fi; }
music="$HOME/Documents/Projects/music"; [ -d "$music/engine" ] || music="/Volumes/MacApkDrive/MovedFromMac/Users/macintosh/Documents/Projects/music"
VPY="$music/engine/.venv-vc/bin/python"
for f in "$NEW" "$OLD" "$V/seedvc.safetensors" "$V/src10.wav" "$V/ref10.wav" "$A/model.safetensors" "$A/audio/lv3m.wav" "$A/audio/carol.wav" "$P/lv3m.ref.jsonl" "$P/carol.ref.jsonl" "$MODEL" "$DM/clip.wav" "$VPY"; do [ -s "$f" ] || die "missing $f"; done
put "# PR 798, $(date -u), load $(sysctl -n vm.loadavg), new $(shasum -a 256 "$NEW" | cut -c1-12), old $(shasum -a 256 "$OLD" | cut -c1-12)"
bad() { grep -niE 'on the CPU|CPU does|plain kernels|GPU packed|error|failed|deadlock' "$1" | head -5 | sed "s/^/  LOOK $1: /" | tee -a result.md; }
info() { echo "$(awk '/ real /{print $1}' "$1" | tail -1) s, footprint $(awk '/peak memory footprint/{print int($1/1048576)}' "$1") MB"; }
cmpw() { "$VPY" - "$1" "$2" <<'PY'
import sys, numpy as np, librosa
a, b = (librosa.load(p, sr=None)[0] for p in sys.argv[1:3])
if np.array_equal(a, b): print("same samples"); sys.exit()
m = lambda y: np.log(librosa.feature.melspectrogram(y=y, sr=44100, n_mels=128) + 1e-5).ravel()
print("%.1f dB, mel corr %.5f" % (10 * np.log10((a ** 2).sum() / ((a - b) ** 2).sum()), np.corrcoef(m(a), m(b))[0, 1]))
PY
}
vc() { ok; # name binary, SV_GPU_FUSE as set by the caller
    SV_PROF=1 /usr/bin/time -l "$2" seedvc convert "$V/seedvc.safetensors" "$V/src10.wav" "$V/ref10.wav" "$1.wav" --steps 30 --gpu >"$1.log" 2>&1 </dev/null; local rc=$?
    put "- $1: exit $rc, $(info "$1.log"); $(grep -E '^(diffusion|total)' "$1.log" | tr '\n' ';') against vc-old-1: $(cmpw vc-old-1.wav "$1.wav")"; bad "$1.log"; }
put ""; put "## seedvc --gpu, 10 s, 30 steps (fuse0 must be the same samples as old)"
vc vc-old-1 "$OLD"; vc vc-new-1 "$NEW"; vc vc-old-2 "$OLD"; vc vc-new-2 "$NEW"
export SV_GPU_FUSE=0; vc vc-new-fuse0 "$NEW"; unset SV_GPU_FUSE
put ""; put "## fa-serve --gpu (output must be the same but for times)"
for c in lv3m carol; do for k in old new; do ok
    b="$OLD"; [ $k = new ] && b="$NEW"
    /usr/bin/time -l "$b" fa-serve "$A/model.safetensors" "$A/audio/$c.wav" --check "$P/$c.ref.jsonl" --gpu >"fa-$c-$k.out" 2>"fa-$c-$k.log" </dev/null; rc=$?
    cat "fa-$c-$k.out" "fa-$c-$k.log" | grep '^window' | grep -v ctc | sort >"fa-$c-$k.txt"
    put "- $c $k: exit $rc, $(cat "fa-$c-$k.out" "fa-$c-$k.log" | grep ' words: ' | tail -1 | sed 's/.*; //'), $(info "fa-$c-$k.log"), $(grep -c . "fa-$c-$k.txt") lines"; bad "fa-$c-$k.log"
done; if [ -s "fa-$c-old.txt" ] && cmp -s "fa-$c-old.txt" "fa-$c-new.txt"; then put "- $c: SAME"; else put "- $c: DIFFERENT, $(diff "fa-$c-old.txt" "fa-$c-new.txt" | grep -c '^[<>]') lines"; fi; done
put ""; put "## demucs --gpu, the 180 s clip"
for k in old new; do ok; b="$OLD"; [ $k = new ] && b="$NEW"
    /usr/bin/time -l "$b" demucs "$MODEL" "$DM/clip.wav" --gpu -o "dm-$k" >"dm-$k.log" 2>&1 </dev/null; put "- $k: exit $?, $(info "dm-$k.log")"; bad "dm-$k.log"
done
for s in drums bass other vocals; do if [ -s "dm-old/$s.wav" ] && cmp -s "dm-old/$s.wav" "dm-new/$s.wav"; then put "- $s: SAME"; else put "- $s: DIFFERENT"; fi; done
put ""; put "done $(date -u), load $(sysctl -n vm.loadavg), results $R"
