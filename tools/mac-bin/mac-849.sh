#!/usr/bin/env bash
# Ail-LLM PR 849 on the Mac (Metal): the planner, voice converter, music VAE and Whisper write the same bytes as before.
#   bash mac-849.sh OLD_EXE NEW_EXE
# OLD_EXE: the newest checked main. NEW_EXE: the build under test. Both with the same AIL if possible.
# Models and inputs: those tools/media/accept/accept-mac.sh links in ~/ail-train-work/accept (run that once before, for
# example PARTS="whisper seedvc ace-lm ace-synth"). A part whose files are missing is reported as SKIPPED, not passed.
# PASS = same bytes. Each part runs old, old, new: when old differs from itself, bytes can't decide and it says so.
# Writes only into a new folder of ~/ail-train-work/accept/out. Deletes nothing. Book it: one GPU job, about 7 GB.
set -uo pipefail
OLD="${1:?usage: mac-849.sh OLD_EXE NEW_EXE}"; NEW="${2:?usage: mac-849.sh OLD_EXE NEW_EXE}"
W="${WORK:-$HOME/ail-train-work/accept}"; M="$W/models"; A="$W/audio"
O="$W/out/pr849-$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$O"
sum() { shasum -a 256 "$1" 2>/dev/null | cut -c1-12; }
bad=0 skip=0 good=0
part() { # name OUTFILE-suffix command... with {exe} and {out}; its output file is {out}
    local n="$1" who exe c s=() ; shift
    for who in old old2 new; do
        exe="$OLD"; [ $who = new ] && exe="$NEW"
        local out="$O/$n-$who" args=()
        for c in "$@"; do c="${c//\{exe\}/$exe}"; args+=("${c//\{out\}/$out}"); done
        "${args[@]}" >"$out.stdout" 2>"$out.log" || echo "$n $who: exit $?, see $out.log"
        [ -s "$out" ] || cp "$out.stdout" "$out"
        grep -qiE 'falls back|on the CPU instead|goes on without' "$out.log" && echo "$n $who: left the GPU, see $out.log"
        [ -s "$out" ] && s+=("$(sum "$out")") || s+=(none-$who)
    done
    if [ "${s[0]}" = "${s[2]}" ]; then good=$((good + 1)); echo "PASS $n: ${s[2]}"
    elif [ "${s[0]}" != "${s[1]}" ]; then bad=$((bad + 1)); echo "UNDECIDED $n: the old program differs from itself (${s[*]})"
    else bad=$((bad + 1)); echo "FAIL $n: old ${s[0]}, new ${s[2]}"; fi
}
has() { local n="$1" f; shift; for f in "$@"; do [ -s "$f" ] || { echo "SKIPPED $n: no $f"; skip=$((skip + 1)); return 1; }; done; }
echo "old $(sum "$OLD"), new $(sum "$NEW")"

has whisper "$M/whisper/weights.safetensors" "$M/whisper/config.json" "$M/whisper/multilingual.tiktoken" "$A/jfk.wav" &&
    part whisper {exe} whisper "$M/whisper" "$A/jfk.wav" --json --vocab "$M/whisper/multilingual.tiktoken" --language en --words --gpu
has voice "$M/voice.ail.safetensors" "$A/jfk.wav" "$A/song20.wav" &&
    part voice {exe} seedvc convert "$M/voice.ail.safetensors" "$A/jfk.wav" "$A/song20.wav" {out} --seed 0 --gpu
if has vae "$M/ace/vae-BF16.gguf" "$A/song20.wav"; then
    afconvert -f WAVE -d LEI16@48000 -c 2 "$A/song20.wav" "$O/in48.wav" || echo "no 48 kHz input"
    part vae-encode {exe} ace vae encode "$M/ace/vae-BF16.gguf" "$O/in48.wav" {out} --chunk 256 --overlap 32 --gpu
    part vae-decode {exe} ace vae decode "$M/ace/vae-BF16.gguf" "$O/vae-encode-old" {out} --chunk 256 --overlap 32 --format wav32 --gpu
fi
for f in acestep-5Hz-lm-0.6B-Q8_0 acestep-5Hz-lm-4B-Q6_K; do
    has "planner $f" "$M/ace/$f.gguf" || continue
    # The plan is written beside the request, so each run has a folder of its own.
    cat >"$O/plan.sh" <<'P'
mkdir -p "$3.d"
printf '{"caption":"Upbeat indie pop with bright electric guitars","lyrics":"[verse]\\nWalking down the open road\\nSunlight on my face\\n\\n[chorus]\\nWe are running free tonight\\nNothing in our way","duration":30.0,"vocal_language":"en","lm_model":"%s","seed":42,"lm_seed":42,"lm_temperature":0.85,"lm_cfg_scale":2.0,"lm_top_p":0.9}' "$4" >"$3.d/request.json"
"$1" ace-lm --models "$2" --request "$3.d/request.json" --device MTL0 --max-seq 4096 </dev/null && cp "$3.d/request0.json" "$3"
P
    part "planner-$f" bash "$O/plan.sh" {exe} "$M/ace" {out} "$f.gguf"
done
echo "$good passed, $bad failed or undecided, $skip skipped; files in $O"
[ $bad = 0 ]
