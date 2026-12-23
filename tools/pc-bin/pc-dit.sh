#!/usr/bin/env bash
# Lane ace-dit, PC job (WSL2, RTX 3070), 2026-12-23: whole songs, `ail-llm ace-synth` against acestep.cpp's CUDA build, and
# the music DiT's kernels one by one. One binary: the tensor-core kernels on (new) or off (old, AIL_ACE_GPU_COOP=none).
# Book: the GPU, 12 threads, 8 GB of memory, about 35 minutes (15 of them setup the first time). PC otherwise idle.
# Everything in ~/ail-work/ace-dit-gpu; reuses model files and acestep.cpp's CUDA build of other music lanes where they are
# (read only); else downloads up to 6 GB. Installs nothing. Deletes only the WAVs it wrote. PARTS="setup prof songs" picks.
# Run from the job commit's folder: bash tools/pc-bin/pc-dit.sh (beside it: ail-llm.xz and in/).
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
WORK="${WORK:-$HOME/ail-work/ace-dit-gpu}"; PARTS="${PARTS:-setup prof songs}"
RES="$WORK/results-$(date -u +%Y%m%dT%H%MZ)"; M="$WORK/models"; mkdir -p "$RES/w" "$M"
log() { echo "[$(date +%T)] $*" | tee -a "$RES/summary.txt"; }
export AIL_GPU="${AIL_GPU:-cuda}"
log "host $(hostname), $(nvidia-smi --query-gpu=name,driver_version,memory.used,utilization.gpu --format=csv,noheader 2>/dev/null), $(nproc) threads, load $(cut -d' ' -f1-3 /proc/loadavg)"
LLM="$WORK/ail-llm"; xz -dc "$HERE/ail-llm.xz" >"$LLM.new" && chmod +x "$LLM.new" && mv "$LLM.new" "$LLM" || { log "no binary"; exit 1; }
log "ail-llm $(sha256sum "$LLM" | cut -c1-16)"
T=acestep-v15-turbo-Q8_0.gguf; S=acestep-v15-sft-Q8_0.gguf
for f in $T $S vae-BF16.gguf Qwen3-Embedding-0.6B-Q8_0.gguf; do
    [ -s "$M/$f" ] && continue
    have="$(find "$HOME/ail-work" -maxdepth 4 -name "$f" -size +50M -not -path "$M/*" 2>/dev/null | head -1)"
    if [ -n "$have" ]; then ln -sf "$have" "$M/$f"; log "using $have"
    else curl -fL --retry 4 -C - -s -o "$M/$f.part" "https://huggingface.co/Serveurperso/ACE-Step-1.5-GGUF/resolve/main/$f" && mv "$M/$f.part" "$M/$f" || { log "no $f"; exit 1; }; fi
done
NVCC="$(command -v nvcc || ls /usr/local/cuda/bin/nvcc /usr/lib/cuda/bin/nvcc 2>/dev/null | head -1)"
ACE="$(find "$HOME/ail-work" -maxdepth 5 -path '*build-cuda*' -name ace-synth -type f 2>/dev/null | head -1)"
if [ -z "$ACE" ] && [[ " $PARTS " == *" setup "* ]]; then
    A="$WORK/acestep.cpp"
    [ -d "$A/.git" ] || git clone -q https://github.com/ServeurpersoCom/acestep.cpp "$A"
    git -C "$A" checkout -q de858d8 && git -C "$A" submodule update -q --init
    [ -n "$NVCC" ] || log "no nvcc: acestep.cpp can't be built for CUDA"
    [ -n "$NVCC" ] && { cmake -S "$A" -B "$A/build-cuda" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_COMPILER="$NVCC" -DCMAKE_CUDA_ARCHITECTURES=86 && cmake --build "$A/build-cuda" -j 8 --target ace-synth; } >"$RES/ace-build.log" 2>&1 || log "acestep.cpp build failed: $(tail -3 "$RES/ace-build.log")"
    ACE="$(find "$A/build-cuda" -name ace-synth -type f 2>/dev/null | head -1)"
fi
log "acestep.cpp: ${ACE:-none}"

# ---- the DiT alone: what a pass costs by kernel, and how close it is to single precision on the CPU
if [[ " $PARTS " == *" prof "* ]]; then
    IN="$HERE/in"; REF="$RES/ref"; mkdir -p "$REF"
    A="--steps 2 --shift 1 --guidance 7 --exact"
    "$LLM" ace-dit "$M/$S" "$IN" "$REF" $A >"$RES/ref.log" 2>&1 || log "CPU reference failed: $(tail -2 "$RES/ref.log")"
    for v in "none 32" "mm 32" "mm 64" "attn 32" "mm,attn 32" "mm,attn 64"; do
        set -- $v; o="$RES/g-$1-$2"; mkdir -p "$o"
        AIL_ACE_GPU_COOP=$1 AIL_ACE_GPU_BT=$2 "$LLM" ace-dit "$M/$S" "$IN" "$o" $A --gpu >"$o.log" 2>&1 || log "$v failed: $(tail -2 "$o.log")"
        python3 - "$o" "$REF" "products+attention on tensor cores: $1, tile $2" <<'PY' | tee -a "$RES/summary.txt"
import sys, math, array
def rd(p):
    b = open(p, 'rb').read(); a = array.array('f'); a.frombytes(b[12:]); return a
r = []
for n in ('dit_step0_vt.bin', 'dit_x0.bin'):
    try:
        a, b = rd(sys.argv[1] + '/' + n), rd(sys.argv[2] + '/' + n)
        r.append('%s %.1f dB' % (n[:-4], 10 * math.log10(sum(y * y for y in b) / max(1e-30, sum((x - y) ** 2 for x, y in zip(a, b))))))
    except Exception as e: r.append('%s: %s' % (n, e))
print(sys.argv[3] + ' | against the CPU: ' + ', '.join(r))
PY
        AIL_ACE_GPU_COOP=$1 AIL_ACE_GPU_BT=$2 AIL_ACE_GPU_SPLIT=1 "$LLM" ace-dit "$M/$S" "$IN" "$o" --steps 8 --shift 1 --guidance 7 --gpu 2>&1 | tee "$o-steps.log" | grep -E "Step|split" | sed -n '1,2p;13,16p' | sed 's/^/    /' | tee -a "$RES/summary.txt"
    done
    for v in "none 32" "mm,attn 32" "mm,attn 64"; do
        set -- $v
        for n in 30 180; do
            d="$IN"; [ $n = 180 ] && d="$RES/in180"
            [ $n = 180 ] && [ ! -d "$d" ] && python3 - "$IN" "$d" <<'PY'
# a 180 s input: the 30 s context six times (timing only)
import sys, os, struct, shutil
a, b = sys.argv[1:]; os.makedirs(b); shutil.copy(a + '/enc_hidden.bin', b)
for n in ('context.bin', 'noise.bin'):
    x = open(a + '/' + n, 'rb').read(); nd, h, w = struct.unpack('<3i', x[:12]); open(b + '/' + n, 'wb').write(struct.pack('<3i', nd, h * 6, w) + x[12:] * 6)
PY
            mkdir -p "$RES/p"
            AIL_GPU_CU_TIMING=2 AIL_ACE_GPU_COOP=$1 AIL_ACE_GPU_BT=$2 "$LLM" ace-dit "$M/$S" "$d" "$RES/p" --steps 2 --shift 1 --guidance 1 --gpu >"$RES/jobs-$1-$2-$n.log" 2>&1
            AIL_ACE_GPU_SPLIT=1 AIL_ACE_GPU_COOP=$1 AIL_ACE_GPU_BT=$2 "$LLM" ace-dit "$M/$S" "$d" "$RES/p" --steps 4 --shift 1 --guidance 1 --gpu 2>&1 | grep split | tail -2 | sed "s/^/$1 $2, $n s: /" | tee -a "$RES/summary.txt"
        done
    done
    head -c 3000 "$RES/jobs-mm,attn-64-30.log" >"$RES/jobs-head.txt"
fi

# ---- whole songs
req() { # file model steps guidance shift seconds
    printf '{"synth_model":"%s","caption":"Upbeat indie pop with bright electric guitars, punchy drums and a female vocal","lyrics":"[verse]\\nWalking down the open road\\nSunlight on my face\\n[chorus]\\nWe are running free tonight","bpm":120,"keyscale":"G major","timesignature":"4","vocal_language":"en","duration":%s,"inference_steps":%s,"guidance_scale":%s,"shift":%s,"seed":42,"output_format":"wav16"}\n' "$2" "$6" "$3" "$4" "$5" >"$1"
}
run() { # label request cmd...
    local lab="$1" rq="$2"; shift 2
    ( : >"$RES/$lab.mem"; while :; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >>"$RES/$lab.mem" 2>/dev/null; sleep 0.3; done ) & local mon=$!
    python3 - "$RES/$lab" "$@" --models "$M" --request "$rq" --vae-chunk 256 --vae-overlap 32 <<'PY'
import sys, subprocess, time, resource
t = time.time(); p = subprocess.run(sys.argv[2:], stdout=open(sys.argv[1] + '.log', 'wb'), stderr=subprocess.STDOUT)
print('whole %.2f s, host peak %d MB, rc %d' % (time.time() - t, resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss // 1024, p.returncode), file=open(sys.argv[1] + '.wall', 'w'))
PY
    kill $mon 2>/dev/null; wait $mon 2>/dev/null
    log "$lab: $(cat "$RES/$lab.wall"), card peak $(sort -n "$RES/$lab.mem" | tail -1) MB | $(grep -oE '^\[(Encode-TextEnc|Encode-Text Batch0|DiT-Generate|VAE-Decode Batch0|Store)\].*[0-9.]+ ms' "$RES/$lab.log" | sed -E 's/\[(Store|DiT-Generate)\] //; s/ \(GPU\)//' | tr '\n' ';')"
}
if [[ " $PARTS " == *" songs "* ]]; then
    for r in 0 1 2 3; do
        for song in "draft30 $T 8 1.0 3.0 30" "final30 $S 50 7.0 1.0 30" "draft180 $T 8 1.0 3.0 180" "final180 $S 50 7.0 1.0 180"; do
            set -- $song; n=$1; shift
            # round 0 warms the files and the driver's kernel cache; the long Final once
            [ $r != 1 ] && [ $n = final180 ] && continue
            for v in new old ace; do
                [ $v = old ] && [ $n = final180 ] && continue
                [ $v = ace ] && [ -z "$ACE" ] && continue
                req "$RES/w/$n-$v.json" "$@"
                case $v in
                    new) run "$n-$v-$r" "$RES/w/$n-$v.json" "$LLM" ace-synth --device MTL0;;
                    old) AIL_ACE_GPU_COOP=none run "$n-$v-$r" "$RES/w/$n-$v.json" "$LLM" ace-synth --device MTL0;;
                    ace) run "$n-$v-$r" "$RES/w/$n-$v.json" "$ACE" --device CUDA0;;
                esac
            done
        done
    done
    python3 - "$RES/w" <<'PY' | tee -a "$RES/summary.txt"
import sys, os, math, array
def rd(p):
    b = open(p, 'rb').read(); i = b.find(b'data') + 8; a = array.array('h'); a.frombytes(b[i:i + (len(b) - i) // 2 * 2]); return a[::7]
for n in ('draft30', 'final30', 'draft180', 'final180'):
    for a, b in (('new', 'old'), ('new', 'ace'), ('old', 'ace')):
        p, q = ['%s/%s-%s0.wav' % (sys.argv[1], n, v) for v in (a, b)]
        if os.path.exists(p) and os.path.exists(q):
            x, y = rd(p), rd(q); print('%s: %s against %s %.1f dB' % (n, a, b, 10 * math.log10(sum(v * v for v in y) / max(1e-9, sum((u - v) ** 2 for u, v in zip(x, y))))))
PY
fi
log "done; $RES"; ls "$RES"
