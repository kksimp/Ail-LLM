# The engine's neural_dereverb (vocalpolish.py), copied verbatim except: providers by DR_PROV (coreml = the engine's order, cpu = CPU only), and timing.
# usage: engine_dereverb.py MODEL.onnx IN.wav OUT.wav
import os, sys, time, numpy as np, soundfile as sf
DEREVERB_ONNX = sys.argv[1]
def _hann(n):
    return (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)).astype(np.float32)   # periodic, like torch


def _stft_c(x, n=2048, hop=512):
    """Centered (reflect) STFT -> [bins, frames] complex, torch.stft-style."""
    w = _hann(n)
    p = np.pad(x, n // 2, mode="reflect")
    frames = 1 + (len(p) - n) // hop
    idx = np.arange(n)[None, :] + hop * np.arange(frames)[:, None]
    return np.fft.rfft(p[idx] * w, axis=1).T


def _istft_c(S, length, n=2048, hop=512):
    w = _hann(n)
    fr = np.fft.irfft(S.T, n, axis=1).astype(np.float32) * w
    total = n + hop * (len(fr) - 1)
    out = np.zeros(total, np.float32)
    norm = np.zeros(total, np.float32)
    for i in range(len(fr)):
        out[i * hop: i * hop + n] += fr[i]
        norm[i * hop: i * hop + n] += w * w
    out = out / np.maximum(norm, 1e-8)
    return out[n // 2: n // 2 + length]


def neural_dereverb(x, sr, model=None):
    """anvuew's dereverb_room (BS-RoFormer, 29 M params, GPL-3.0 weights; outputs are yours) as ONNX:
    8.7 s pieces every 4.35 s, 0.87 s fades, ends reflected, like Music-Source-Separation-Training's
    demix. 44.1 kHz mono in and out. Returns None if the model or onnxruntime isn't installed."""
    model = model or DEREVERB_ONNX
    if not os.path.exists(model) or sr != 44100:
        return None
    try:
        import onnxruntime as ort
    except ImportError:
        return None
    sess = None
    provs = [["CoreMLExecutionProvider", "CPUExecutionProvider"], ["CPUExecutionProvider"]] if os.environ.get("DR_PROV", "cpu") == "coreml" else [["CPUExecutionProvider"]]
    for prov in provs:
        try:
            sess = ort.InferenceSession(model, providers=[p for p in prov if p in ort.get_available_providers()])
            break
        except Exception:  # noqa: BLE001  (CoreML can refuse some graphs: plain CPU then)
            continue
    if sess is None:
        return None
    C, step, fade = 384000, 192000, 38400
    border = C - step
    n0 = len(x)
    xp = np.pad(x.astype(np.float32), border, mode="reflect") if n0 > 2 * border else np.pad(x.astype(np.float32), border)
    win = np.ones(C, np.float32)
    win[:fade] = np.linspace(0, 1, fade)
    win[-fade:] = np.linspace(1, 0, fade)
    out = np.zeros(len(xp) + C, np.float32)
    cnt = np.zeros(len(xp) + C, np.float32)
    i = 0
    while i < len(xp):
        seg = xp[i:i + C]
        L = len(seg)
        if L < C:
            seg = np.pad(seg, (0, C - L), mode="reflect" if L > C // 2 + 1 else "constant")
        S = _stft_c(seg)
        inp = np.stack([S.real, S.imag])[None].astype(np.float32)
        o = sess.run(None, {"mix_spec": inp})[0][0]
        y = _istft_c(o[0] + 1j * o[1], C)
        w = win.copy()
        if i == 0:
            w[:fade] = 1
        if i + step >= len(xp):
            w[-fade:] = 1
        out[i:i + L] += (y * w)[:L]
        cnt[i:i + L] += w[:L]
        i += step
    out = out[: len(xp)] / np.maximum(cnt[: len(xp)], 1e-6)
    return out[border: border + n0]

if __name__ == "__main__":
    x, sr = sf.read(sys.argv[2], dtype="float32")
    t0 = time.time()
    y = neural_dereverb(x, sr, sys.argv[1])
    dt = time.time() - t0
    sf.write(sys.argv[3], y.astype(np.float32), sr, subtype="FLOAT")
    print(f"{len(x)/sr:.2f} s audio in {dt:.2f} s")
