#!/usr/bin/env bash
# Lane rec-cpu, PC job (WSL2, Ryzen 9 5900X): the voice converter's pitch, vocoder and speech encoder stages on the CPU
# against PyTorch, on Ail-LLM main with PR 570 (B) and main just before it (A, the same AIL pin).
# Builds both, runs B's tests and parcheck, compares B's stages with a PyTorch dump, then times whole conversions of the
# 10 s clip (3 diffusion steps: the stages under test don't depend on them) interleaved: A, B, PyTorch, RUNS times per
# thread count. PyTorch runs in one process and its second repeat counts, so its first-call costs stay out.
# Uses ~/ail-work/seedvc of ../seedvc/run.sh; downloads no models. Report: $RES/summary.txt, last line PASS or FAIL.
set -euo pipefail
A_SHA="${A_SHA:-6a83f60b7dedb25dd692ae87378a65488af68c9a}"
B_SHA="${B_SHA:-9cc35f84cc210274f8417e7e34ae43109d482f86}"
SV="${SV:-$HOME/ail-work/seedvc}"
WORK="${WORK:-$HOME/ail-work/rec-cpu-stages}"
RUNS="${RUNS:-5}"
THREADS="${THREADS:-12 24}"
RES="$WORK/results-$(date -u +%Y%m%dT%H%MZ)"
mkdir -p "$RES"
bad=0
log() { echo "[$(date +%T)] $*" | tee -a "$RES/summary.txt"; }
die() { log "$*"; log "FAIL"; exit 1; }
log "host $(hostname), $(nproc) cpus, $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2-)"
W="$SV/seedvc.safetensors"; SRC="$SV/src10.wav"; REFW="$SV/ref10.wav"; PY="$SV/venv/bin/python"
for f in "$W" "$SRC" "$REFW" "$PY" "$SV/ckpt/done" "$SV/seedvc-space/modules"; do [ -e "$f" ] || die "missing $f: run music-parity/seedvc/run.sh first"; done
build() { # dir sha
    local n; n="$(basename "$1")"
    [ -d "$1/.git" ] || git clone -q https://github.com/kksimp/Ail-LLM "$1" || die "clone failed"
    { git -C "$1" fetch -q origin && git -C "$1" checkout -q -f --detach "$2"; } || die "checkout $2 failed"
    rm -f "$1/build/ail-llm"
    (cd "$1" && env -u AIL AIL_FIX=0 ./run.sh build) >"$RES/build-$n.log" 2>&1 || { tail -20 "$RES/build-$n.log" | tee -a "$RES/summary.txt"; die "build $2 failed"; }
    log "built $n at $(git -C "$1" rev-parse --short HEAD), AIL $(cut -c1-8 "$1/.ail-version")"
}
if [ "${SKIP_BUILD:-0}" != 1 ]; then build "$WORK/llm-b" "$B_SHA"; build "$WORK/llm-a" "$A_SHA"; fi
if [ "${SKIP_TESTS:-0}" != 1 ]; then
    if (cd "$WORK/llm-b" && AIL_FIX=0 .ail-src/ail test src/main.ail) >"$RES/test.log" 2>&1; then log "tests ok: $(grep passed "$RES/test.log" | tail -1)"; else bad=1; log "tests FAILED: $(tail -3 "$RES/test.log" | tr '\n' ' ')"; fi
    if (cd "$WORK/llm-b" && env -u AIL AIL_FIX=0 ./run.sh parcheck) >"$RES/parcheck.log" 2>&1; then log "parcheck clean"; else bad=1; log "parcheck FAILED: $(tail -3 "$RES/parcheck.log" | tr '\n' ' ')"; fi
fi
cat >"$WORK/ref_stages.py" <<'PY'
import time as _t; _t00=_t.time()
# Seed-VC f32 CPU reference: runs the f0 44.1 kHz pipeline as seed_vc_wrapper.convert_voice does
# (f0 condition, auto f0 adjust off by default), and dumps every stage as raw little-endian f32.
import sys, os, json, numpy as np, torch, torchaudio, yaml, soundfile as sf, time
SP = os.environ["SEEDVC_SPACE"]
CK = os.environ["SEEDVC_CKPT"]
sys.path.insert(0, SP)
if not hasattr(torch.jit, "script"): torch.jit.script = lambda f: f
import types
for m in ("dac", "dac.nn", "dac.nn.quantize"): sys.modules[m] = types.ModuleType(m)
sys.modules["dac.nn.quantize"].VectorQuantize = object
from modules.commons import build_model, load_checkpoint, recursive_munch
from modules.campplus.DTDNN import CAMPPlus
from modules.bigvgan import bigvgan
from modules.audio import mel_spectrogram
from modules.rmvpe import RMVPE
from transformers import AutoFeatureExtractor, WhisperModel

src_path, ref_path, out = sys.argv[1], sys.argv[2], sys.argv[3]
steps = int(os.environ.get("STEPS", "30"))
cfg_rate = float(os.environ.get("CFG", "0.7"))
auto_f0 = os.environ.get("AUTO_F0", "0") == "1"
threads = int(os.environ.get("THREADS", "4"))
torch.set_num_threads(threads)
os.makedirs(out, exist_ok=True)
meta = {}
def dump(name, t):
    a = (t.detach().cpu().numpy() if torch.is_tensor(t) else np.asarray(t)).astype(np.float32)
    a.tofile(os.path.join(out, name + ".f32"))
    meta[name] = list(a.shape)
times = {}
def tick(k, t0): times[k] = round(time.time() - t0, 4)

cfgp = os.path.join(CK, "seedvc/config_dit_mel_seed_uvit_whisper_base_f0_44k.yml")
config = yaml.safe_load(open(cfgp))
mp = recursive_munch(config["model_params"])
model = build_model(mp, stage="DiT")
model, _, _, _ = load_checkpoint(model, None, os.path.join(CK, "seedvc/DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth"),
                                 load_only_params=True, ignore_modules=[], is_distributed=False)
for k in model: model[k].eval()
model.cfm.estimator.setup_caches(max_batch_size=1, max_seq_length=8192)
sp = config["preprocess_params"]["spect_params"]
sr = 44100; hop = 512
to_mel = lambda x: mel_spectrogram(x, n_fft=sp["n_fft"], num_mels=sp["n_mels"], sampling_rate=sr, hop_size=hop,
                                   win_size=sp["win_length"], fmin=0, fmax=None, center=False)
wm = WhisperModel.from_pretrained(os.path.join(CK, "whisper-small"), torch_dtype=torch.float32); del wm.decoder; wm.eval()
wfe = AutoFeatureExtractor.from_pretrained(os.path.join(CK, "whisper-small"))
camp = CAMPPlus(feat_dim=80, embedding_size=192)
camp.load_state_dict(torch.load(os.path.join(CK, "campplus/campplus_cn_common.bin"), map_location="cpu")); camp.eval()
from modules.bigvgan.env import AttrDict
bv = bigvgan.BigVGAN(AttrDict(json.load(open(os.path.join(CK, "bigvgan/config.json")))), use_cuda_kernel=False)
bv.load_state_dict(torch.load(os.path.join(CK, "bigvgan/bigvgan_generator.pt"), map_location="cpu")["generator"])
bv.remove_weight_norm(); bv.eval()
rm = RMVPE(os.path.join(CK, "rmvpe/rmvpe.pt"), is_half=False, device="cpu")

def whisper_feats(a16):
    assert a16.size(-1) <= 16000 * 30
    inp = wfe([a16.squeeze(0).numpy()], return_tensors="pt", return_attention_mask=True, sampling_rate=16000)
    feats = wm._mask_input_features(inp.input_features, attention_mask=inp.attention_mask)
    o = wm.encoder(feats)
    return feats, o.last_hidden_state[:, :a16.size(-1) // 320 + 1]

LOADT=time.time()-_t00
with torch.inference_mode():
    for rep in range(int(os.environ.get('REPS','2'))):
        times = {}
        T0 = time.time()
        t0 = T0
        src, s1 = sf.read(src_path, dtype="float32"); ref, s2 = sf.read(ref_path, dtype="float32")
        assert s1 == sr and s2 == sr, "give 44.1 kHz mono wavs"
        src = torch.tensor(src)[None]; ref = torch.tensor(ref[: sr * 25])[None]
        tick('read', T0)
        t0 = time.time()
        ref16 = torchaudio.functional.resample(ref, sr, 16000); src16 = torchaudio.functional.resample(src, sr, 16000)
        tick("resample", t0); dump("ref16", ref16); dump("src16", src16)
        t0 = time.time()
        fs, S_alt = whisper_feats(src16); fr, S_ori = whisper_feats(ref16)
        tick("whisper", t0); dump("src_logmel", fs); dump("ref_logmel", fr); dump("S_alt", S_alt); dump("S_ori", S_ori)
        t0 = time.time()
        mel = to_mel(src); mel2 = to_mel(ref)
        tick("mel", t0); dump("mel", mel); dump("mel2", mel2)
        t0 = time.time()
        feat2 = torchaudio.compliance.kaldi.fbank(ref16, num_mel_bins=80, dither=0, sample_frequency=16000)
        feat2 = feat2 - feat2.mean(dim=0, keepdim=True)
        style2 = camp(feat2.unsqueeze(0))
        tick("campplus", t0); dump("fbank", feat2); dump("style2", style2)
        t0 = time.time()
        F0_ori = rm.infer_from_audio(ref16[0], thred=0.03); F0_alt = rm.infer_from_audio(src16[0], thred=0.03)
        tick("rmvpe", t0); dump("F0_ori", F0_ori); dump("F0_alt", F0_alt)
        F0_ori = torch.from_numpy(F0_ori)[None]; F0_alt = torch.from_numpy(F0_alt)[None]
        log_f0_alt = torch.log(F0_alt + 1e-5)
        sh = log_f0_alt.clone()
        if auto_f0:
            vo = torch.median(torch.log(F0_ori[F0_ori > 1] + 1e-5)); va = torch.median(torch.log(F0_alt[F0_alt > 1] + 1e-5))
            sh[F0_alt > 1] = log_f0_alt[F0_alt > 1] - va + vo
        shifted = torch.exp(sh); dump("F0_shift", shifted)
        t0 = time.time()
        cond = model.length_regulator(S_alt, ylens=torch.LongTensor([mel.size(2)]), n_quantizers=3, f0=shifted)[0]
        pcond = model.length_regulator(S_ori, ylens=torch.LongTensor([mel2.size(2)]), n_quantizers=3, f0=F0_ori)[0]
        tick("regulator", t0); dump("cond", cond); dump("pcond", pcond)
        max_ctx = sr // hop * 30
        assert mel2.size(2) + cond.size(1) <= max_ctx, "one window only in this reference"
        cat = torch.cat([pcond, cond], dim=1)
        torch.manual_seed(0)
        z = torch.randn([1, 128, cat.size(1)]); dump("z", z)
        # the CFM's solve_euler with the stored noise, dumping each step
        cfm = model.cfm; est = cfm.estimator
        x = z.clone(); plen = mel2.size(-1)
        px = torch.zeros_like(x); px[..., :plen] = mel2[..., :plen]; x[..., :plen] = 0
        ts = torch.linspace(0, 1, steps + 1); t = ts[0]; xl = torch.LongTensor([cat.size(1)])
        t0 = time.time()
        for s in range(1, steps + 1):
            dt = ts[s] - ts[s - 1]
            d = est(torch.cat([x, x]), torch.cat([px, torch.zeros_like(px)]), xl, torch.stack([t, t]),
                    torch.cat([style2, torch.zeros_like(style2)]), torch.cat([cat, torch.zeros_like(cat)]))
            if s == 1: dump("dphi1", d)
            dp, cf = d.chunk(2, dim=0)
            dp = (1.0 + cfg_rate) * dp - cfg_rate * cf
            x = x + dt * dp; t = t + dt
            if s < steps: x[:, :, :plen] = 0
            if s in (1, 2, steps): dump(f"x{s}", x)
        tick("cfm", t0)
        vc = x[:, :, plen:]; dump("vc_mel", vc)
        # The engine's worker (vc_run.py) vocodes in pieces of 96 frames with 12 frames of context each side.
        t0 = time.time()
        T = vc.size(-1); outs = []
        for a in range(0, T, 96):
            b = min(T, a + 96); lo, hi = max(0, a - 12), min(T, b + 12)
            outs.append(bv(vc[..., lo:hi].float())[..., (a - lo) * 512:(b - lo) * 512])
        tick("bigvgan_pieces", t0); wav = torch.cat(outs, -1)[0]; dump("wav_pieces", wav)
        if os.environ.get("WHOLE"): dump("wav", bv(vc.float())[0])
        times["total"] = round(time.time() - T0, 4)
        sf.write(os.path.join(out, "out.wav"), wav[0].numpy(), sr)
        times['load']=round(LOADT,3); print(json.dumps(times), flush=True)
json.dump({"shapes": meta, "times": times, "steps": steps, "cfg": cfg_rate, "threads": threads}, open(os.path.join(out, "meta.json"), "w"), indent=1)
PY
torch() { # threads run
    local o="$RES/torch-t$1-$2"
    SEEDVC_SPACE="$SV/seedvc-space" SEEDVC_CKPT="$SV/ckpt" STEPS=3 THREADS="$1" REPS=2 "$PY" "$WORK/ref_stages.py" "$SRC" "$REFW" "$RES/tdump" >"$o.out" 2>"$o.err" || { tail -5 "$o.err" | tee -a "$RES/summary.txt"; die "PyTorch t$1 run $2 failed"; }
    log "torch t$1 run $2: $(grep '^{' "$o.out" | tail -1)"
}
ail() { # a|b threads run
    local o="$RES/$1-t$2-$3"
    AIL_THREADS="$2" "$WORK/llm-$1/build/ail-llm" seedvc convert "$W" "$SRC" "$REFW" "$o.wav" --steps 3 >"$o.log" 2>&1 || { tail -5 "$o.log" | tee -a "$RES/summary.txt"; die "$1 t$2 run $3 failed"; }
    log "$1 t$2 run $3: $(grep -E '^[a-z]+ [0-9]+ ms' "$o.log" | tr '\n' ';')"
}
for t in $THREADS; do for r in $(seq 1 "$RUNS"); do
    # The order turns round every other run, so a drift of the machine falls on both builds.
    if [ $((r % 2)) = 1 ]; then ail a "$t" "$r"; ail b "$t" "$r"; else ail b "$t" "$r"; ail a "$t" "$r"; fi
    torch "$t" "$r"
done; done
# B's stages from a PyTorch dump of their inputs and outputs, the whole clip's vocoder pass too.
SEEDVC_SPACE="$SV/seedvc-space" SEEDVC_CKPT="$SV/ckpt" STEPS=3 THREADS=12 REPS=1 WHOLE=1 "$PY" "$WORK/ref_stages.py" "$SRC" "$REFW" "$RES/tdump" >"$RES/torch-dump.out" 2>&1 || die "PyTorch dump failed"
for m in content pitch voc; do
    AIL_THREADS=12 "$WORK/llm-b/build/ail-llm" seedvc $m "$W" "$RES/tdump" >"$RES/$m.out" 2>&1 || { bad=1; log "seedvc $m FAILED: $(tail -2 "$RES/$m.out" | tr '\n' ' ')"; }
    log "$m against PyTorch: $(grep -E 'SNR|voiced' "$RES/$m.out" | tr '\n' ';')"
    # The least that any line may show: encoder 95 dB, pitch 110 dB, vocoder 90 dB.
    case $m in content) least=95;; pitch) least=110;; *) least=90;; esac
    grep -oE 'SNR [0-9.]+' "$RES/$m.out" | awk -v m=$least '{ n++; if ($2 < m) low = 1 } END { exit !(n && !low) }' || { bad=1; log "$m: SNR under $least dB or missing"; }
done
"$PY" - "$RES" "$RUNS" $THREADS <<'PY' | tee -a "$RES/summary.txt"
import sys, re, json, statistics as st
res, runs, threads = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
names = [("pitch", "rmvpe"), ("vocoder", "bigvgan_pieces"), ("content", "whisper")]
print("medians of %d runs, seconds (least to most)" % runs)
for t in threads:
    for ours, theirs in names:
        row = []
        for v in "ab":
            xs = []
            for r in range(1, runs + 1):
                m = re.search(r"^%s (\d+) ms" % ours, open(f"{res}/{v}-t{t}-{r}.log").read(), re.M)
                xs.append(int(m[1]) / 1000)
            row.append(xs)
        xs = []
        for r in range(1, runs + 1):
            last = [l for l in open(f"{res}/torch-t{t}-{r}.out") if l.startswith("{")][-1]
            xs.append(json.loads(last)[theirs])
        row.append(xs)
        print("t%s %-8s" % (t, ours) + "; ".join("%s %.2f (%.2f to %.2f)" % (n, st.median(x), min(x), max(x)) for n, x in zip(["before 570", "with 570", "PyTorch"], row)))
PY
if [ "$bad" = 0 ]; then log "PASS"; else log "FAIL"; fi
echo "results: $RES"
exit "$bad"
