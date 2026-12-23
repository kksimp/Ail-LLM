#!/usr/bin/env python3
"""Times the parts of one fine-tuning step of the reference (Seed-VC's `train.py` as the engine's `vc_train.py` runs
it: batch 1, the top 5 layers and the head learning) in PyTorch, with the real weights, to compare with
`SV_PROF=1 ail-llm seedvc train`.

    python3 tools/media/seedvc_step_ref.py SEEDVC_DIR WEIGHTS_DIR CLIPS_DIR [STEPS]

SEEDVC_DIR holds Seed-VC's `modules/` (the Hugging Face space Plachta/Seed-VC has them). WEIGHTS_DIR holds the
downloads as `huggingface_hub` lays them out by repository name: Seed-VC/ (the DiT checkpoint and its .yml),
campplus/, VoiceConversionWebUI/rmvpe.pt and whisper-small/. CLIPS_DIR: .wav files, one a step in name order.

Not timed: the tone-color converter (`extract_se` and `convert`, OpenVoice's sources); its output is replaced by the clip
itself, so the sum is the step without it. The reference runs the speech encoder twice a step (the clip and its other
voice), the pitch tracker and the speaker encoder once; `ail-llm seedvc train` reads the clip's own once a run.
Needs torch, torchaudio, librosa, transformers, pyyaml, munch, einops, scipy.
"""
import sys, os, time, glob, json, warnings
warnings.simplefilter("ignore")
SV = os.path.abspath(sys.argv[1]); R = os.path.abspath(sys.argv[2]); CLIPS = os.path.abspath(sys.argv[3])
sys.path.insert(0, SV); os.chdir(SV)
import torch, yaml, torchaudio, librosa, numpy as np
import torchaudio.compliance.kaldi as kaldi
if not hasattr(torch.jit, "script"): torch.jit.script = lambda f: f
import types
for _n in ("dac", "dac.nn"):                       # only dac.nn.quantize is needed; its package wants audiotools
    _m = types.ModuleType(_n); _m.__path__ = [SV+"/"+_n.replace(".", "/")]; sys.modules[_n] = _m
from modules.commons import recursive_munch, build_model, load_checkpoint
from modules.audio import mel_spectrogram
cfg = yaml.safe_load(open(R+"/Seed-VC/config_dit_mel_seed_uvit_whisper_base_f0_44k.yml"))
mp = recursive_munch(cfg["model_params"])
model = build_model(mp, stage="DiT")
model, _, _, _ = load_checkpoint(model, None, R+"/Seed-VC/DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth", load_only_params=True, ignore_modules=[], is_distributed=False)
for k in model: model[k].train()
model.cfm.estimator.setup_caches(max_batch_size=1, max_seq_length=8192)
from modules.campplus.DTDNN import CAMPPlus
camp = CAMPPlus(feat_dim=80, embedding_size=192); camp.load_state_dict(torch.load(R+"/campplus/campplus_cn_common.bin", map_location="cpu")); camp.eval()
from modules.rmvpe import RMVPE
rmvpe = RMVPE(R+"/VoiceConversionWebUI/rmvpe.pt", is_half=False, device="cpu")
from transformers import AutoFeatureExtractor, WhisperModel
wm = WhisperModel.from_pretrained(R+"/whisper-small"); fe = AutoFeatureExtractor.from_pretrained(R+"/whisper-small"); del wm.decoder
def semantic(w16):
    i = fe([w.numpy() for w in w16], return_tensors="pt", return_attention_mask=True, sampling_rate=16000)
    f = wm._mask_input_features(i.input_features, attention_mask=i.attention_mask)
    with torch.no_grad():
        o = wm.encoder(f, return_dict=True)
    return o.last_hidden_state[:, :w16.size(-1)//320+1]
est = model.cfm.estimator; layers = est.transformer.layers; keep = 5
for p in model.length_regulator.parameters(): p.requires_grad_(False)
for n, p in est.named_parameters():
    top = n.startswith("transformer.layers.") and int(n.split(".")[2]) >= len(layers)-keep
    p.requires_grad_(top or n.startswith(("transformer.norm","final_mlp","skip_in_linear")))
opt = torch.optim.AdamW([p for p in model.cfm.parameters() if p.requires_grad], lr=1e-5, betas=(0.9,0.98), eps=1e-6, weight_decay=0.01)
sp = cfg["preprocess_params"]["spect_params"]; sr = cfg["preprocess_params"]["sr"]
files = sorted(glob.glob(CLIPS+"/*.wav")); steps = int(sys.argv[4]) if len(sys.argv) > 4 else len(files)
tot = {}
def tick(name, t0):
    d = time.perf_counter()-t0; tot[name] = tot.get(name, 0)+d; return time.perf_counter()
torch.manual_seed(0); secs = 0
for s in range(steps):
    w, _ = librosa.load(files[s % len(files)], sr=sr); secs += len(w)/sr
    waves = torch.from_numpy(w)[None]
    t = time.perf_counter()
    mel = mel_spectrogram(waves, sp["n_fft"], sp["n_mels"], sr, sp["hop_length"], sp["win_length"], sp.get("fmin",0), None if sp.get("fmax","None")=="None" else sp["fmax"])
    L = torch.tensor([mel.size(2)])
    w22 = torchaudio.functional.resample(waves, sr, 22050)
    conv22 = w22                                    # the converter is missing: its output stands in
    conv = torchaudio.functional.resample(conv22, 22050, sr)
    w16 = torchaudio.functional.resample(waves, sr, 16000); c16 = torchaudio.functional.resample(conv, sr, 16000)
    t = tick("mel+resample", t)
    S_ori = semantic(w16); t = tick("speech encoder (clip)", t)
    S_alt = semantic(c16); t = tick("speech encoder (other voice)", t)
    F0 = rmvpe.infer_from_audio_batch(w16); t = tick("pitch", t)
    alt = model.length_regulator(S_alt, ylens=L, f0=F0)[0]; ori = model.length_regulator(S_ori, ylens=L, f0=F0)[0]
    t = tick("length regulator x2", t)
    pl = (torch.rand([1])*(L-1)).floor().long(); pl[torch.rand([1]) < 0.1] = 0
    cond = alt.clone(); cond[0, :pl[0]] = ori[0, :pl[0]]
    n = min(mel.size(2), cond.size(1)); x = mel[:, :, :n]; cond = cond[:, :n]; L = torch.clamp(L, max=n)
    feat = kaldi.fbank(w16, num_mel_bins=80, dither=0, sample_frequency=16000); feat = feat-feat.mean(0, keepdim=True)
    with torch.no_grad(): y = camp(feat[None])
    t = tick("speaker style", t)
    t1 = time.perf_counter(); loss, _ = model.cfm(x, L, pl, cond, y); t = tick("trainer forward", t); t2 = time.perf_counter()
    opt.zero_grad(); loss.backward(); t = tick("trainer backward", t); print("  frames", n, "fwd", round(t2-t1, 3), "back", round(time.perf_counter()-t2, 3))
    torch.nn.utils.clip_grad_norm_(model.cfm.parameters(), 10.0); opt.step(); t = tick("clip+update", t)
    print(s, round(len(w)/sr, 1), "s clip, loss", round(loss.item(), 4), flush=True)
print(json.dumps({"steps": steps, "mean_clip_s": secs/steps, "per_step_s": {k: round(v/steps, 3) for k, v in tot.items()}, "sum": round(sum(tot.values())/steps, 3)}, indent=1))
