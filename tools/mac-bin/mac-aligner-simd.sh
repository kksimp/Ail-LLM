#!/usr/bin/env bash
# Mac timing: ail-llm's word aligner (`fa-serve`, CPU and --gpu) against the music engine's own PyTorch aligner (engine/fa.py's
# load_vocals and align_window, CPU, in the engine's ACE-Step-1.5/.venv), on the same two clips and the same windows.
# Lane moe-cpu. One file, text results only. Changes nothing in the music project.
#
#   PART=build bash mac-aligner-simd.sh   clone + build ail-llm, download the model and two public-domain LibriVox recordings
#                                    booking: 8 cores, 7500 MB (the AIL build), 25 minutes, no GPU, quiet no
#   BIN=FILE PART=build ...          the same with a binary of COMMIT made elsewhere, no clone, no build
#                                    booking: 2 cores, 1500 MB, 10 minutes, no GPU, quiet no
#   PART=time bash mac-aligner-simd.sh    the CPU timing
#                                    booking: 8 cores, 2500 MB, 20 minutes, no GPU, quiet YES
#   PART=gpu bash mac-aligner-simd.sh     the GPU timing: `fa-serve --gpu` on the SIMD-group kernels, on the plain ones, and
#                                    PyTorch; then the kernels' options and where the time goes
#                                    booking: 8 cores, 2500 MB, 20 minutes, GPU YES, quiet YES
#
# Results: ~/ail-train-work/aligner-mac/result-aligner-mac.md and result-aligner-mac-simd.md (also printed).
set -euo pipefail
COMMIT="${COMMIT:-76aa2c80f6ef33b77654691c07490f860ff63c0b}"; BRANCH="${BRANCH:-claude/w2v-gpu}"
w="${WORK:-$HOME/ail-train-work/aligner-mac}"; mkdir -p "$w/audio"; cd "$w"
engine="${ENGINE:-}"
if [ -z "$engine" ]; then
  for d in "$HOME/Documents/Projects/music/engine" /Volumes/MacApkDrive/MovedFromMac/Users/macintosh/Documents/Projects/music/engine; do
    if [ -f "$d/fa.py" ]; then engine="$d"; break; fi
  done
fi
py="${PY:-}"
if [ -z "$py" ]; then
  for p in "$engine/ACE-Step-1.5/.venv/bin/python" "$engine/.venv-fa/bin/python"; do if [ -x "$p" ]; then py="$p"; break; fi; done
fi
[ -f "$engine/fa.py" ] && [ -n "$py" ] || { echo "the engine's fa.py or its PyTorch python was not found (ENGINE=DIR PY=PYTHON set them)" >&2; exit 2; }

sha() { if command -v shasum >/dev/null; then shasum -a 256 "$1"; else sha256sum "$1"; fi | cut -d' ' -f1; }
get() { # FILE SHA256 URL
  if [ -s "$1" ] && [ "$(sha "$1")" = "$2" ]; then return 0; fi
  curl -sSfL --retry 3 -o "$1.part" "$3"; mv "$1.part" "$1"
  [ "$(sha "$1")" = "$2" ] || { echo "$1 has another sha256 than expected" >&2; exit 2; }
}

case "${PART:-}" in
build)
  free_mb=$(df -Pk "$w" | awk 'NR==2{print int($4/1024)}')
  need=15000
  if [ -n "${BIN:-}" ]; then
    # 10 GB stay free; the rest is what is not here yet: the model, torchaudio's copy, the clips with their full recordings.
    need=10300
    [ -s model.safetensors ] || need=$((need + 380))
    [ -s "${TORCH_HOME:-$HOME/.cache/torch}/hub/checkpoints/wav2vec2_fairseq_base_ls960_asr_ls960.pth" ] || need=$((need + 380))
    { [ -s audio/lv3m.wav ] && [ -s audio/carol.wav ]; } || need=$((need + 400))
  fi
  need="${FREE_MB:-$need}"
  [ "$free_mb" -gt "$need" ] || { echo "only $free_mb MB free; this needs $need MB so that 10 GB stay free" >&2; exit 2; }
  "$py" -c 'import numpy, torch, torchaudio' || { echo "PyTorch or torchaudio is missing in $py" >&2; exit 2; }
  get model.safetensors 8aa76ab2243c81747a1f832954586bc566090c83a0ac167df6f31f0fa917d74a https://huggingface.co/facebook/wav2vec2-base-960h/resolve/22aad52d435eb6dbaf354bdad9b0da84ce7d6156/model.safetensors
  get audio/lv3m.mp3 9d65f34e7cac8d22951136949f347a59fb7f198657bb09305f46e40f13f55458 https://archive.org/download/count_monte_cristo_0711_librivox/count_of_monte_cristo_001_dumas_64kb.mp3
  get audio/carol.mp3 5a43c89e5d25597d4a116b7d88671398117bc56299d55a23aaa21162176ab31c https://archive.org/download/christmascarols_2015_1512_librivox/ccc15_20_deckthehall_64kb.mp3
  # 44.1 kHz stereo, like the vocal stems the engine aligns, so both sides resample too.
  for f in lv3m carol; do
    [ -s "audio/$f.wav" ] && continue
    if command -v afconvert >/dev/null; then afconvert -f WAVE -d LEI16@44100 -c 2 "audio/$f.mp3" "audio/$f.full.wav"
    else ffmpeg -loglevel error -y -i "audio/$f.mp3" -ar 44100 -ac 2 -c:a pcm_s16le "audio/$f.full.wav"; fi
    "$py" - "audio/$f.full.wav" "audio/$f.wav" <<'PY'
import sys, wave
r = wave.open(sys.argv[1]); o = wave.open(sys.argv[2], "wb"); o.setparams(r.getparams())
o.writeframes(r.readframes(min(r.getnframes(), 180 * r.getframerate()))); o.close()
PY
    : > "audio/$f.full.wav"
  done
  # torchaudio's copy of the model (the engine has it already if it has aligned a song on this Mac).
  "$py" -c 'import torchaudio; torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H.get_model()' >/dev/null
  if [ -n "${BIN:-}" ]; then
    : > built; cp "$BIN" ail-llm; chmod +x ail-llm; echo "$COMMIT" > built
  elif [ "$(cat built 2>/dev/null)" != "$COMMIT" ] || [ ! -x ail-llm ]; then
    : > built
    [ -d Ail-LLM/.git ] || git clone -q https://github.com/kksimp/Ail-LLM.git
    git -C Ail-LLM fetch -q origin "$BRANCH"; git -C Ail-LLM checkout -q -f --detach "$COMMIT"
    (cd Ail-LLM && ./run.sh build) > build.log 2>&1 || { tail -20 build.log >&2; exit 1; }
    cp Ail-LLM/build/ail-llm ail-llm; echo "$COMMIT" > built
  fi
  echo "build part done: ail-llm $COMMIT; now PART=time and PART=gpu (quiet Mac)" ;;
time|gpu)
  [ "$(cat built 2>/dev/null)" = "$COMMIT" ] || { echo "run PART=build first" >&2; exit 2; }
  base64 --decode > req.gz <<'B64'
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
dle6NdGT5VFkG9mgTAbR9eUf3SAF0F8bAAA=
B64
  gunzip -c < req.gz > requests.json
  # The engine's aligner behind fa-serve's protocol, so one driver times both.
  cat > fa_torch.py <<'PY'
import json, os, sys
sys.path.insert(0, sys.argv[1])
import fa
import torch, torchaudio
if os.environ.get("TT"):
    torch.set_num_threads(int(os.environ["TT"]))
bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
model = bundle.get_model().eval()
lab = {c: i for i, c in enumerate(bundle.get_labels())}
audio, sr = fa.load_vocals(sys.argv[2])
print(json.dumps({"ready": True, "threads": torch.get_num_threads(), "torch": torch.__version__}), flush=True)
for line in sys.stdin:
    q = json.loads(line)
    words = [{"word": x} for x in q["words"]]
    r = fa.align_window(model, lab, audio, sr, q["ws"], q["we"], list(range(len(words))), words)
    print(json.dumps({"placed": [[k, *r[k]] for k in sorted(r)]}), flush=True)
PY
  cat > drive.py <<'PY'
import json, os, platform, subprocess, sys, time
eng, py = sys.argv[1:3]
req = json.load(open("requests.json"))
mac = platform.system() == "Darwin"
def sysctl(k):
    return subprocess.run(["sysctl", "-n", k], capture_output=True, text=True).stdout.strip() if mac else ""
perf = int(sysctl("hw.perflevel0.physicalcpu") or 4)
print(f"CPU: {sysctl('machdep.cpu.brand_string') or platform.machine()}, {perf} performance cores of {os.cpu_count()}; "
      f"memory {int(sysctl('hw.memsize') or 0) >> 30} GB; load {os.getloadavg()[0]:.1f}")
gpu = sys.argv[3] == "gpu"
NAMES = {"ail": "ail-llm", "torch": "PyTorch", "gpu": "ail-llm GPU", "plain": "ail-llm GPU, plain kernels"}
OPTS = ["half", "nopf", "ftr2", "fbk16", "fbk64"]
kinds = ["gpu", "plain", "torch"] if gpu else ["ail", "torch"]
ths = [0] if gpu else [0, perf]
def run(kind, clip, th, prof=""):
    env = dict(os.environ); wav = f"audio/{clip}.wav"
    env.pop("AIL_THREADS", None); env.pop("TT", None)
    env.pop("AIL_W2V_GPU", None); env["AIL_W2V_PROF"] = prof or "1"
    if kind in ["plain"] + OPTS: env["AIL_W2V_GPU"] = kind
    if th: env["AIL_THREADS" if kind == "ail" else "TT"] = str(th)
    cmd = [py, "fa_torch.py", eng, wav] if kind == "torch" else ["./ail-llm", "fa-serve", "model.safetensors", wav] + (["--gpu"] if kind != "ail" else [])
    t0 = time.time()
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open("err.txt", "w"), text=True, env=env)
    first = p.stdout.readline(); t1 = time.time()
    if not first: p.wait(); sys.exit(f"{kind} {clip} did not start: {open('err.txt').read()[-1500:]}")
    got = []
    for q in req[clip]:
        p.stdin.write(json.dumps(q) + "\n"); p.stdin.flush()
        line = p.stdout.readline()
        if not line: p.wait(); sys.exit(f"{kind} {clip} stopped: {open('err.txt').read()[-1500:]}")
        got.append(json.loads(line)["placed"])
    t2 = time.time(); p.stdin.close(); p.stdout.read()
    _, st, ru = os.wait4(p.pid, 0); t3 = time.time(); p.returncode = 0
    if st: sys.exit(f"{kind} {clip} ended with status {st}")
    err = open("err.txt").read()
    if kind not in ("ail", "torch", "plain") and "SIMD-group kernels" not in err: sys.exit(f"{kind} {clip}: not on the SIMD-group kernels: {err[-1500:]}")
    if kind not in ("ail", "torch") and "on the CPU" in err: sys.exit(f"{kind} {clip}: a window fell back to the CPU: {err[-1500:]}")
    return dict(load=t1 - t0, align=t2 - t1, wall=t3 - t0, mb=ru.ru_maxrss / (1 << 20 if mac else 1 << 10), info=json.loads(first), got=got, err=err)
bad = 0
for clip in ("lv3m", "carol"):
    print(f"\n## {clip}: {'180 s of speech' if clip == 'lv3m' else 'a sung carol, 139 s'}, {len(req[clip])} windows\n")
    print("| threads | aligner | load s | align s | whole run s | peak MB |\n|---|---|---|---|---|---|")
    ref = None; best = {}; words = None; moved = set(); far = set()
    for kind in kinds: run(kind, clip, 0)      # files read and kernels compiled once, not timed
    for rep in range(3):
        for th in ths:
            for kind in kinds:
                r = run(kind, clip, th); name = f"default ({r['info']['threads']})" if not th and kind == "torch" else th or "default"
                print(f"| {name} | {NAMES[kind]} | {r['load']:.2f} | {r['align']:.2f} | {r['wall']:.2f} | {r['mb']:.0f} |", flush=True)
                best.setdefault((kind, th), []).append(r)
                if kind == "torch" and ref is None: ref = r["got"]
    n = 0; ctc = worst = 0.0
    for (kind, th), rs in best.items():
        for r in rs:
            m = 0; k = 0; tie = 0
            for w, (a, b) in enumerate(zip(ref, r["got"]), 1):
                if [x[0] for x in a] != [x[0] for x in b]: m += max(len(a), len(b)); continue
                for x, y in zip(a, b):
                    k += 1; ctc = max(ctc, abs((x[3] or 0) - (y[3] or 0)))
                    if max(abs(x[1] - y[1]), abs(x[2] - y[2])) > 5e-4:
                        # a known toss-up (ctc 0.0): every path ends it elsewhere
                        if clip == "carol" and w == 12 and x[0] == 16: tie = 1; continue
                        m += 1; worst = max(worst, abs(x[1] - y[1]), abs(x[2] - y[2])); far.add(f"window {w} word {x[0]}: PyTorch {x[1]}-{x[2]}, {kind} {y[1]}-{y[2]}")
            n = max(n, k)
            if m: moved.add((kind, th, m))
    print(f"\nWord times against this Mac's PyTorch: {n} words, " + ("all the same" if not moved else f"different in {sorted(moved)} (aligner, threads, words), by at most {worst * 1000:.0f} ms") + (" (not counting word 16 of window 12, a toss-up)" if clip == "carol" else "") + f"; largest ctc difference {ctc:.3f}")
    for line in sorted(far)[:20]: print("- " + line)
    bad |= any(m > max(2, n // 100) for _, _, m in moved) or worst > 0.025
    med = lambda k, th, f: sorted(r[f] for r in best[(k, th)])[1]
    for th in ths:
        for k in kinds[:-1]:
            print(f"- {NAMES[k]}, {'default threads' if not th else f'{th} threads'}: align {med(k, th, 'align'):.2f} s against PyTorch {med('torch', th, 'align'):.2f} s ({med('torch', th, 'align') / med(k, th, 'align'):.2f}x), "
                  f"whole run {med(k, th, 'wall'):.2f} against {med('torch', th, 'wall'):.2f} s ({med('torch', th, 'wall') / med(k, th, 'wall'):.2f}x) (medians; over 1x = ail-llm faster)")
    if gpu:
        print("\nOther kernel options, two runs each, align s and words that move against the default:")
        for o in OPTS:
            try: rs = [run(o, clip, 0) for _ in range(3)][1:]
            except SystemExit as e: print(f"- {o}: {str(e)[:300]}"); continue
            mv = sum(1 for a, b in zip(best[("gpu", 0)][0]["got"], rs[0]["got"]) for x, y in zip(a, b) if abs(x[1] - y[1]) + abs(x[2] - y[2]) > 5e-4)
            print(f"- {o}: {rs[0]['align']:.2f}, {rs[1]['align']:.2f} s, {mv} words, {rs[0]['mb']:.0f} MB")
        for k in ("gpu", "plain"):
            tot = {}; fr = 0
            for l in run(k, clip, 0, "gpu")["err"].splitlines():
                if " frames, ms: " not in l: continue
                fr += int(l.split("--gpu: ")[1].split()[0])
                for part in l.split("ms: ")[1].split(", "):
                    nm, v = part.rsplit(" ", 1); tot[nm] = tot.get(nm, 0.0) + float(v)
            print(f"- where the time goes, {NAMES[k]}, each job alone, {fr} frames: total {sum(tot.values()):.0f} ms; " + ", ".join(f"{a} {b:.0f}" for a, b in tot.items()))
print(f"\nload at the end {os.getloadavg()[0]:.1f}, torch {best[('torch', 0)][0]['info']['torch']}")
sys.exit(bad)
PY
  res=result-aligner-mac.md; if [ "$PART" = gpu ]; then res=result-aligner-mac-simd.md; fi
  { echo "# word aligner ($PART), ail-llm ${COMMIT:0:8} against engine/fa.py, $(date -u +%FT%RZ)"; "$py" drive.py "$engine" "$py" "$PART"; } 2>&1 | tee "$res" ;;
*) echo "PART=build|time|gpu bash mac-aligner-simd.sh" >&2; exit 2 ;;
esac
