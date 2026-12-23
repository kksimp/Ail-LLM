"""The reference side of accept.py: each music model run by the program the engine used before ail-llm.

  python refs.py KIND ARGS...      (needs torch, torchaudio, demucs, transformers<5, onnxruntime, librosa,
                                    openai-whisper, ncnn; accept.sh installs them)

Measurement only. Every kind writes its answer to a file, so accept.py can keep it.
"""
import json, os, random, sys
import numpy as np


def f32_wav(path, mono=False):
    import soundfile as sf
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    return (x.mean(1) if mono else x.T.copy()), sr


def demucs(src, out):
    """The four stems as the separator's apply_model gives them (one shift, overlap 0.25, seed 0), julius to 44.1 kHz."""
    import torch, julius
    from demucs.pretrained import get_model
    from demucs.apply import apply_model
    torch.set_num_threads(len(os.sched_getaffinity(0)))
    x, sr = f32_wav(src)
    x = torch.from_numpy(x)
    if x.shape[0] == 1:
        x = x.repeat(2, 1)
    if sr != 44100:
        x = julius.resample_frac(x, sr, 44100)
    bag = get_model("htdemucs")
    bag.eval()
    random.seed(0)
    with torch.no_grad():
        y = apply_model(bag, x[None], shifts=1, split=True, overlap=0.25, progress=False)[0]
    np.save(out, y.numpy())


def clap(src, model, out):
    """engine/clap_tags.py over a 48 kHz mono clip."""
    import torch
    from transformers import ClapModel, ClapProcessor
    ns = {}
    code = open(os.path.join(os.environ["ENGINE"], "clap_tags.py")).read()
    ns["__file__"] = "clap_tags.py"
    exec(compile(code.split("def main():")[0], "clap_tags.py", "exec"), ns)
    tags, effects = ns["TAGS"], ns["EFFECTS"]
    m = ClapModel.from_pretrained(model).eval()
    proc = ClapProcessor.from_pretrained(model)
    y, sr = f32_wav(src, mono=True)
    n, win = len(y), 10 * sr
    starts = [int(n * f) for f in (0.2, 0.45, 0.7)] if n > 3 * win else [0]
    clips = [y[s:s + win] for s in starts if len(y[s:s + win]) > sr]
    with torch.no_grad():
        names = tags + list(effects)
        te = m.get_text_features(**proc(text=[f"a song with {x}" for x in names], return_tensors="pt", padding=True))
        ae = m.get_audio_features(**proc(audios=clips, sampling_rate=sr, return_tensors="pt"))
        te, ae = te / te.norm(dim=-1, keepdim=True), ae / ae.norm(dim=-1, keepdim=True)
        s = (ae @ te.T).mean(0).numpy()
    z = (s - s.mean()) / (s.std() + 1e-9)
    order = [i for i in np.argsort(-z)]
    fx = []
    for i in order:
        if i >= len(tags) and z[i] > 1.0 and effects[names[i]] not in fx:
            fx.append(effects[names[i]])
    json.dump({"tags": [tags[i] for i in [k for k in order if k < len(tags)][:10] if z[i] > 1.0][:8], "effects": fx[:6],
               "scores": {names[i]: round(float(z[i]), 2) for i in order[:20]}}, open(out, "w"))


def _load_whisper(model):
    """openai-whisper with the MLX folder's weights, in single precision."""
    import torch, whisper
    from safetensors.numpy import load_file
    cfg = json.load(open(os.path.join(model, "config.json")))
    dims = whisper.model.ModelDimensions(**{k: cfg[k] for k in whisper.model.ModelDimensions.__dataclass_fields__})
    m = whisper.model.Whisper(dims)
    sd = {}
    for k, v in load_file(os.path.join(model, "weights.safetensors")).items():
        if k == "alignment_heads":
            heads = torch.zeros(dims.n_text_layer, dims.n_text_head, dtype=torch.bool)
            for a, b in v:
                heads[int(a), int(b)] = True
            m.register_buffer("alignment_heads", heads.to_sparse(), persistent=False)
            continue
        t = torch.from_numpy(v.astype(np.float32))
        if ".conv" in k and k.endswith("weight"):
            t = t.permute(0, 2, 1)
        sd[k.replace("mlp1.", "mlp.0.").replace("mlp2.", "mlp.2.")] = t
    miss, extra = m.load_state_dict(sd, strict=False)
    miss = [k for k in miss if k not in ("encoder.positional_embedding", "decoder.mask")]
    assert not miss and not extra, (miss, extra)
    m.eval()
    return m


def whisper_(src, model, mode, out):
    """mlx-whisper's transcribe as align.py (words) and lyric_score.py (text) call it, by openai-whisper."""
    import torch
    torch.set_num_threads(len(os.sched_getaffinity(0)))
    m = _load_whisper(model)
    import whisper
    x = whisper.load_audio(src)      # ffmpeg to 16 kHz mono 16-bit, as mlx-whisper reads a file
    kw = dict(language="en", condition_on_previous_text=False, fp16=False)
    if mode == "words":
        kw.update(word_timestamps=True, no_speech_threshold=None, hallucination_silence_threshold=2.0)
    else:
        kw.update(no_speech_threshold=0.6)
    if os.environ.get("TEMPERATURE"):
        kw["temperature"] = float(os.environ["TEMPERATURE"])
    r = m.transcribe(x, **kw)
    json.dump({"text": r["text"], "segments": [{"start": s["start"], "end": s["end"], "text": s["text"], "temperature": s["temperature"],
                                                 "words": [[w["word"], w["start"], w["end"], w["probability"]] for w in s.get("words", [])]}
                                                for s in r["segments"]]}, open(out, "w"), default=float)


def fa(src, windows, out):
    """engine/fa.py's align_window over a list of windows ({"ws", "we", "words"} a line), by torchaudio."""
    import torch, torchaudio
    import torchaudio.functional as F
    torch.set_num_threads(len(os.sched_getaffinity(0)))
    bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
    model = bundle.get_model().eval()
    lab = {c: i for i, c in enumerate(bundle.get_labels())}
    x, sr = f32_wav(src, mono=True)
    audio = torchaudio.functional.resample(torch.from_numpy(x), sr, 16000) if sr != 16000 else torch.from_numpy(x)
    with open(out, "w") as f:
        for line in open(windows):
            w = json.loads(line)
            f.write(json.dumps({"placed": _align(model, lab, audio, w["ws"], w["we"], w["words"], F, torch)}) + "\n")


def _align(model, lab, audio, ws, we, letters, F, torch, sr=16000):
    keep = [k for k, c in enumerate(letters) if c]
    if not keep or we - ws < 0.3:
        return []
    tokens = []
    for k in keep:
        tokens += [lab[c] for c in letters[k]] + [lab["|"]]
    tokens = tokens[:-1]
    seg = audio[int(ws * sr):int(we * sr)]
    try:
        with torch.inference_mode():
            em, _ = model(seg.unsqueeze(0))
            em = torch.log_softmax(em, dim=-1)
    except Exception as e:      # a window past the audio's end: fa.py's caller drops the line
        return {"error": str(e)}
    frames = em.shape[1]
    if frames < len(tokens) + 2:
        return []
    try:
        ali, scores = F.forced_align(em, torch.tensor([tokens], dtype=torch.int32), blank=0)
    except Exception:
        return []
    spans = [s for s in F.merge_tokens(ali[0], scores[0].exp()) if s.token != lab["|"]]
    sec, out, pos = (we - ws) / frames, [], 0
    for k in keep:
        chunk = spans[pos:pos + len(letters[k])]
        pos += len(letters[k])
        if len(chunk) != len(letters[k]):
            break
        sc = [float(c.score) for c in chunk]
        out.append([k, round(ws + chunk[0].start * sec, 3), round(ws + chunk[-1].end * sec, 3), round(sum(sc) / len(sc), 3)])
    return out


def dereverb(src, model, out):
    """engine/vocalpolish.py's neural_dereverb on onnxruntime's CPU provider."""
    import re, soundfile as sf
    code = open(os.path.join(os.environ["ENGINE"], "vocalpolish.py")).read()
    ns = {"np": np, "os": os, "DEREVERB_ONNX": model}
    for name in ("_hann", "_stft_c", "_istft_c", "neural_dereverb"):
        body = re.search(rf"^def {name}\(.*?(?=^\S|\Z)", code, re.S | re.M).group(0)
        exec(body.replace('["CoreMLExecutionProvider", "CPUExecutionProvider"], ', ""), ns)
    x, sr = f32_wav(src, mono=True)
    y = ns["neural_dereverb"](x, sr, model)
    sf.write(out, y.astype(np.float32), sr, subtype="FLOAT")


def esrgan(model, src, out):
    """realesrgan-x4plus by ncnn on the CPU in single precision, in 200-pixel tiles with a 10-pixel mirrored margin."""
    import ncnn
    from PIL import Image
    im = np.asarray(Image.open(src).convert("RGB")).astype(np.float32) / 255
    h, w, _ = im.shape
    net = ncnn.Net()
    net.opt.use_vulkan_compute = False
    net.opt.use_fp16_packed = net.opt.use_fp16_storage = net.opt.use_fp16_arithmetic = net.opt.use_bf16_storage = False
    net.load_param(model + ".param")
    net.load_model(model + ".bin")
    pad, tile = 10, 200
    # mirrored once, then held inside: the program's own shader reads outside a side under 11 pixels
    at = lambda n: [min(-i, n - 1) if i < 0 else max(2 * n - 2 - i, 0) if i >= n else i for i in range(-pad, n + pad)]
    big = im[at(h)][:, at(w)]
    res = np.zeros((h * 4, w * 4, 3), np.float32)
    for y in range(0, h, tile):
        for x in range(0, w, tile):
            y1, x1 = min(h, y + tile), min(w, x + tile)
            t = big[y:y1 + 2 * pad, x:x1 + 2 * pad].transpose(2, 0, 1).copy()
            ex = net.create_extractor()
            ex.input("data", ncnn.Mat(t))
            _, o = ex.extract("output")
            o = np.array(o).transpose(1, 2, 0)[4 * pad:4 * (y1 - y + pad), 4 * pad:4 * (x1 - x + pad)]
            res[4 * y:4 * y1, 4 * x:4 * x1] = o
    Image.fromarray((res * 255 + 0.5).clip(0, 255).astype(np.uint8)).save(out)


def _seedvc(names):
    """The networks of the voice converter from the Seed-VC checkout (SEEDVC) and the checkpoints' folder."""
    import types
    import torch
    space, ck = os.environ["SEEDVC"], os.environ["SEEDVC_CKPT"]
    sys.path.insert(0, space)
    torch.jit.script = lambda f: f
    for m in ("dac", "dac.nn", "dac.nn.quantize"):
        sys.modules[m] = types.ModuleType(m)
    sys.modules["dac.nn.quantize"].VectorQuantize = object
    p = lambda *x: os.path.join(ck, *x)
    out = {}
    if "speaker" in names:
        from modules.campplus.DTDNN import CAMPPlus
        out["speaker"] = CAMPPlus(feat_dim=80, embedding_size=192)
        out["speaker"].load_state_dict(torch.load(p("campplus_cn_common.bin"), map_location="cpu"))
        out["speaker"].eval()
    if "dit" in names:
        import yaml
        from modules.commons import build_model, load_checkpoint, recursive_munch
        from modules.bigvgan import bigvgan
        from modules.bigvgan.env import AttrDict
        from modules.rmvpe import RMVPE
        from transformers import AutoFeatureExtractor, WhisperModel
        cfg = yaml.safe_load(open(p("config_dit_mel_seed_uvit_whisper_base_f0_44k.yml")))
        model = build_model(recursive_munch(cfg["model_params"]), stage="DiT")
        model, _, _, _ = load_checkpoint(model, None, p("DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth"), load_only_params=True, ignore_modules=[], is_distributed=False)
        for k in model:
            model[k].eval()
        model.cfm.estimator.setup_caches(max_batch_size=1, max_seq_length=8192)
        voc = bigvgan.BigVGAN(AttrDict(json.load(open(p("bigvgan/config.json")))), use_cuda_kernel=False)
        voc.load_state_dict(torch.load(p("bigvgan/bigvgan_generator.pt"), map_location="cpu")["generator"])
        voc.remove_weight_norm()
        voc.eval()
        w = WhisperModel.from_pretrained(p("whisper-small"), torch_dtype=torch.float32).eval()
        out.update(model=model, vocoder=voc, spect=cfg["preprocess_params"]["spect_params"], content=w,
                   features=AutoFeatureExtractor.from_pretrained(p("whisper-small")), pitch=RMVPE(p("rmvpe.pt"), is_half=False, device="cpu"))
    return out


def _voice(net, a16):
    import torchaudio
    f = torchaudio.compliance.kaldi.fbank(a16, num_mel_bins=80, dither=0, sample_frequency=16000)
    return net((f - f.mean(0, keepdim=True))[None])


def sims(out, *paths):
    """engine/vc_sim.py: the speaker vectors' cosines with the first file's. (paths come after OUT.)"""
    import torch, torchaudio
    net = _seedvc(["speaker"])["speaker"]
    v = []
    with torch.no_grad():
        for p in paths:
            x, sr = f32_wav(p, mono=True)
            x = torch.from_numpy(x)[None]
            v.append(_voice(net, torchaudio.functional.resample(x, sr, 16000) if sr != 16000 else x)[0])
    json.dump({"sims": [float(torch.nn.functional.cosine_similarity(v[0], x, dim=0)) for x in v[1:]]}, open(out, "w"))


def seedvc(src, voice, steps, out):
    """The converter as engine/vc_run.py runs it (pitch on, automatic pitch off, cfg 0.7), clips under 30 s together."""
    import soundfile as sf
    import torch, torchaudio
    torch.set_num_threads(len(os.sched_getaffinity(0)))
    n = _seedvc(["speaker", "dit"])
    from modules.audio import mel_spectrogram
    sp, cfm, reg = n["spect"], n["model"].cfm, n["model"].length_regulator
    mel = lambda x: mel_spectrogram(x, n_fft=sp["n_fft"], num_mels=sp["n_mels"], sampling_rate=44100, hop_size=512, win_size=sp["win_length"], fmin=0, fmax=None, center=False)

    def content(a16):
        i = n["features"]([a16[0].numpy()], return_tensors="pt", return_attention_mask=True, sampling_rate=16000)
        h = n["content"].encoder(n["content"]._mask_input_features(i.input_features, attention_mask=i.attention_mask))
        return h.last_hidden_state[:, :a16.size(-1) // 320 + 1]

    with torch.inference_mode():
        a = []
        for p in (src, voice):
            x, sr = f32_wav(p, mono=True)
            x = torch.from_numpy(x)[None]
            a.append(torchaudio.functional.resample(x, sr, 44100) if sr != 44100 else x)
        a[1] = a[1][:, :44100 * 25]
        a16 = [torchaudio.functional.resample(x, 44100, 16000) for x in a]
        m = [mel(x) for x in a]
        f0 = [torch.from_numpy(n["pitch"].infer_from_audio(x[0], thred=0.03)).float()[None] for x in a16]
        c = [reg(content(x), ylens=torch.LongTensor([y.size(2)]), n_quantizers=3, f0=f)[0] for x, y, f in zip(a16, m, f0)]
        cat = torch.cat([c[1], c[0]], dim=1)
        torch.manual_seed(0)
        y = cfm.inference(cat, torch.LongTensor([cat.size(1)]), m[1], _voice(n["speaker"], a16[1]), None, int(steps), inference_cfg_rate=0.7)[:, :, m[1].size(-1):].float()
        w = []
        for i in range(0, y.size(-1), 96):
            lo, hi = max(0, i - 12), min(y.size(-1), i + 108)
            w.append(n["vocoder"](y[..., lo:hi])[..., (i - lo) * 512:(min(y.size(-1), i + 96) - lo) * 512])
    sf.write(out, torch.cat(w, dim=-1)[0, 0].numpy(), 44100, subtype="FLOAT")


def flux(model, out):
    """The 256 x 256 cover of accept_songs.py by flux_ref.py in single precision, a stage at a time, from MLX's noise for seed 7."""
    import subprocess
    here, d = os.path.dirname(os.path.abspath(__file__)), out + ".stages"
    os.makedirs(d, exist_ok=True)
    noise = os.path.join(d, "noise.npy")
    subprocess.run([os.environ["MLX_PYTHON"], os.path.join(here, "flux_noise.py"), "7", "256", noise], check=True)
    for s in ("te", "dit", "vae"):
        subprocess.run([sys.executable, os.path.join(here, "flux_ref.py"), model, "256", d, "a red fox sitting in snow, album cover", "--latents", noise.replace(".npy", "_bf16.npy"), "--stages", s], check=True)
    os.rename(os.path.join(d, "image.npy"), out)


def chat(asks, model, out):
    """mlx-lm's greedy answers ({"messages", "prefill", "n"} a line), and the prompts' token ids. Needs mlx-lm."""
    from mlx_lm import load, stream_generate
    import mlx.core as mx
    m, t = load(model)
    m.set_dtype(mx.float32)      # the 4-bit weights stay; the CPU's half precision is far slower
    with open(out, "w") as f:
        for line in open(asks):
            a = json.loads(line)
            p = t.apply_chat_template(a["messages"], add_generation_prompt=True, enable_thinking=False, tokenize=False) + a.get("prefill", "")
            ids = t.encode(p, add_special_tokens=False)
            r = list(stream_generate(m, t, ids, max_tokens=a["n"]))
            f.write(json.dumps({"ids": ids, "tokens": [x.token for x in r], "text": "".join(x.text for x in r)}) + "\n")
            f.flush()


if __name__ == "__main__":
    {"demucs": demucs, "clap": clap, "whisper": whisper_, "fa": fa, "dereverb": dereverb, "esrgan": esrgan, "sims": sims, "seedvc": seedvc,
     "chat": chat, "flux": flux}[sys.argv[1]](*sys.argv[2:])
