#!/usr/bin/env bash
# kksimp/ail PR 3238 (std.gpu.conv picks 64 x 64 tiles for some head counts) on the voice converter's vocoder, 10 s clip.
#   OLD=ail-llm-63e73d1d NEW=ail-llm-c3ea4463 TEST=conv-test-new bash mac-conv3238.sh
# OLD and NEW are the same Ail-LLM source; only the AIL commit differs (c914473b, 2d27480e). SV_GPU_MM=conv makes the vocoder
# use std.gpu.conv instead of its own kernel, and SV_GPU_TILE=std its own choice of tiles (test-only switch). Book: 4 cores, 3000 MB, 8 minutes, GPU, quiet. No downloads, no deletes.
set -uo pipefail
: "${OLD:?}" "${NEW:?}" "${TEST:?}"
V="$HOME/ail-train-work/seedvc-voc-gpu"; R="$HOME/ail-train-work/conv3238/$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$R"; O="$R/result.md"
put() { echo "$*" | tee -a "$O"; }
ok() { if pgrep -x Discord >/dev/null; then put "STOP: Discord is open"; exit 1; fi; }
for f in "$V/voc.safetensors" "$V/dump/vc_mel.f32" "$V/dump/wav.f32"; do [ -s "$f" ] || { put "STOP: missing $f"; exit 1; }; done
put "# AIL PR 3238 on $(sysctl -n machdep.cpu.brand_string), $(date -u), load $(sysctl -n vm.loadavg)"
put "AIL's own test (std_gpu_conv.ail at 2d27480e): $("$TEST" 2>&1 | tail -4 | tr '\n' ' ')"
[ "$("$TEST" 2>&1)" = "gpu conv ok" ] || { put "STOP: the test does not pass"; exit 1; }
put ""; put "| run | round | whole ms | pieces ms | against PyTorch | footprint MB | exit |"; put "|---|---|---|---|---|---|---|"
one() { # name binary knob tile
    ok; local l="$R/$1-$k.log" rc
    env SV_GPU_MM="$3" SV_GPU_TILE="$4" SV_GPU_ONLY=1 /usr/bin/time -l "$2" seedvc voc "$V/voc.safetensors" "$V/dump" --gpu >"$l" 2>&1; rc=$?
    put "| $1 | $k | $(sed -nE 's/^wav on the GPU, .*: ([0-9]+) ms/\1/p' "$l" | tail -1) | $(sed -nE 's/^wav_pieces on the GPU, .*: ([0-9]+) ms/\1/p' "$l" | tail -1) | $(grep -oE 'SNR [0-9.]+ dB' "$l" | tr '\n' ' ') | $(awk '/peak memory footprint/{print int($1/1048576)}' "$l") | $rc |"
    grep -iE 'error|failed|not compile|on the CPU' "$l" | head -3 | tee -a "$O"
}
for k in warm 1 2 3 4; do
    one old "$OLD" conv std; one new "$NEW" conv std; one our-rule "$OLD" conv ""; one old-tile64 "$OLD" conv 64; one own-kernel "$OLD" "" ""
done
put ""; put "done $(date -u), load $(sysctl -n vm.loadavg), results $R"
