"""Acceptance check of every ail-llm command Lyric Studio runs, with its own arguments, real models and the
reference program's answer on the same input (refs.py; acestep.cpp for songs).

  python accept.py --work DIR [--exe build/ail-llm] [--only demucs,clap,...] [--gpu [--no-ref]] [--quick] [--edge] [--long] [--engine DIR]

--gpu    each command on the CPU, on the GPU and with a GPU that cannot be opened (accept_gpu.py)
--no-ref with --gpu, where the reference programs are not installed: only the GPU against the CPU
--quick  short inputs, a few seconds each
--edge   the odd inputs of each command instead of the main case: silence, mono, 44.1 and 48 kHz, very short, empty
--long   ten minutes of audio
WORK/models holds the models (accept.sh downloads them), WORK/audio the recordings, WORK/ref the reference's
answers (kept: delete one to make it again), WORK/out what ail-llm wrote. Prints one line a check and exits with 1
when one failed; WORK/results.jsonl keeps them all.
"""
import argparse, json, os, subprocess, sys, tempfile, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--work", required=True)
ap.add_argument("--exe", default=os.path.join(HERE, "../../../build/ail-llm"))
ap.add_argument("--only", default="")
ap.add_argument("--gpu", action="store_true")
ap.add_argument("--no-ref", action="store_true")
ap.add_argument("--quick", action="store_true")
ap.add_argument("--edge", action="store_true")
ap.add_argument("--long", action="store_true")
ap.add_argument("--engine", default=os.environ.get("ENGINE", ""), help="the Python engine's folder (clap_tags.py, vocalpolish.py)")
A = ap.parse_args()
W = os.path.abspath(A.work)
EXE = os.path.abspath(A.exe)
M, AUDIO, REF, OUT = (os.path.join(W, d) for d in ("models", "audio", "ref", "out"))
for d in (REF, OUT):
    os.makedirs(d, exist_ok=True)
STAMPED = os.path.join(OUT, time.strftime("gpu-%m%d-%H%M%S"))      # --gpu writes beside the other runs, never over them
results = []
PASS = None      # accept_gpu.Passes with --gpu


def report(name, ok, detail, secs=None, mb=None):
    if A.no_ref and PASS and PASS.mode and "[" not in name:      # a check against the reference: nothing to compare with
        return ok
    if PASS and PASS.mode and "[" not in name:
        name += f" [{PASS.mode}]"
    cost = "" if secs is None else f"  [{secs:.1f} s, {mb} MB]"
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {detail}{cost}", flush=True)
    results.append(ok)
    with open(os.path.join(W, "results.jsonl"), "a") as f:
        f.write(json.dumps({"t": time.strftime("%FT%TZ", time.gmtime()), "name": name, "ok": bool(ok), "detail": detail, "s": secs, "mb": mb}) + "\n")
    return ok


class Ran:
    pass


def run(args, stdin=None, env=None, exe=None):
    """Runs ail-llm (or exe): .rc .out .err .secs .mb (peak resident)."""
    if PASS and PASS.mode and exe is None:
        return PASS.run(lambda a, e: run(a, stdin, {**(env or {}), **e}, EXE), args)
    r = Ran()
    t = time.time()
    with tempfile.TemporaryFile() as so, tempfile.TemporaryFile() as se:
        p = subprocess.Popen([exe or EXE] + args, stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL, stdout=so, stderr=se,
                             env={**os.environ, **(env or {})})
        if stdin is not None:
            try:
                p.stdin.write(stdin.encode())
                p.stdin.close()
            except BrokenPipeError:
                pass
        _, st, ru = os.wait4(p.pid, 0)
        p.returncode = os.waitstatus_to_exitcode(st)
        so.seek(0), se.seek(0)
        r.out, r.err = so.read().decode(errors="replace"), se.read().decode(errors="replace")
    r.rc, r.secs, r.mb = p.returncode, time.time() - t, ru.ru_maxrss // (1 << 20 if sys.platform == "darwin" else 1024)
    return r


def serve_http(args, asks):
    """`serve --http` in the background: each of `asks` with "stream": true, then whole (the server
    remembers an answer: the other way round the stream would be one piece). (ok, what happened, seconds, None)"""
    import http.client, re, threading
    env = {}
    if PASS and PASS.mode:
        args, env, _ = PASS.args(args)
    t = time.time()
    p = subprocess.Popen([EXE] + args, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, env={**os.environ, **env}, text=True)
    said, port = [], None
    try:
        for line in p.stderr:
            said.append(line)
            if m := re.search(r"listening on http://127\.0\.0\.1:(\d+)", line):
                port = int(m.group(1))
                break
        if port is None:
            return False, "the server did not start: " + last("".join(said)), time.time() - t, None
        threading.Thread(target=lambda: said.extend(p.stderr), daemon=True).start()
        notes, ok = [], True
        for a in asks:
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
            c.request("POST", "/v1/completions", json.dumps({**a, "stream": True}))
            r = c.getresponse()
            data = [l[6:] for l in r.read().decode().splitlines() if l.startswith("data: ")]
            ev = [json.loads(d) for d in data if d != "[DONE]"]
            pieces = [e["choices"][0]["text"] for e in ev if e["choices"][0].get("text")]
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
            c.request("POST", "/v1/completions", json.dumps(a))
            whole = json.loads(c.getresponse().read())["choices"][0]["text"]
            good = r.status == 200 and data[-1:] == ["[DONE]"] and len(pieces) > 1 and "".join(pieces) == whole
            ok = ok and good
            notes.append(f"{whole[:60]!r} in {len(pieces)} pieces" + ("" if good else f", which make {''.join(pieces)[:100]!r}"))
        return ok, "; ".join(notes), time.time() - t, None
    finally:
        p.terminate()
        p.wait()


def ref(kind, name, *args, env=None):
    """refs.py KIND ARGS OUT, once: the path of OUT; None when the reference itself fails."""
    out = os.path.join(REF, name)
    if A.no_ref:
        return None
    part, bad = os.path.join(REF, "part-" + name), out + ".failed"
    if os.path.exists(bad):
        return None
    if not os.path.exists(out):
        r = run([os.path.join(HERE, "refs.py"), kind, *args, part], exe=os.environ.get("MLX_PYTHON", sys.executable) if kind == "chat" else sys.executable, env={"ENGINE": A.engine, **(env or {})})
        if r.rc != 0:
            open(bad, "w").write(r.err[-3000:])
            return None
        os.rename(part, out)
    return out


def read(path):
    """A WAV file's samples as f64 [frames, channels] and its rate."""
    import soundfile as sf
    return sf.read(path, dtype="float64", always_2d=True)


def write(name, x, sr, subtype="PCM_16"):
    import soundfile as sf
    p = os.path.join(AUDIO, name)
    if not os.path.exists(p):
        sf.write(p, x, sr, subtype=subtype)
    return p


def snr(got, want):
    e = ((got - want) ** 2).sum()
    return 10 * np.log10(max((want ** 2).sum(), 1e-30) / max(e, 1e-30))


def crashed(r):
    """A trap's trace, not a message."""
    return "trap[" in r.err or "panic" in r.err or "\n  at src/" in r.err


def last(err):
    return " | ".join(err.strip().splitlines()[-2:])[:300]


def tail(r):
    return last(r.err)


def logmel(x, sr, n=2048, hop=1024, mels=80):
    """librosa's melspectrogram (Slaney's bands), as a logarithm."""
    y = np.pad(x.mean(1), n // 2)
    f = np.lib.stride_tricks.sliding_window_view(y, n)[::hop] * (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n))
    to_hz = lambda m: np.where(m < 15, m * 200 / 3, 1000 * np.exp((m - 15) * np.log(6.4) / 27))
    top = 15 + np.log(sr / 2 / 1000) * 27 / np.log(6.4)
    e, hz = to_hz(np.linspace(0, top, mels + 2)), np.arange(n // 2 + 1) * sr / n
    up, down = (hz - e[:-2, None]) / np.diff(e)[:-1, None], (e[2:, None] - hz) / np.diff(e)[1:, None]
    bank = np.maximum(0, np.minimum(up, down)) * (2 / (e[2:] - e[:-2]))[:, None]
    return np.log(bank @ (np.abs(np.fft.rfft(f, axis=1)) ** 2).T + 1e-4)


def resampled(x, a, b):
    from scipy.signal import resample_poly
    from math import gcd
    g = gcd(a, b)
    return resample_poly(x, b // g, a // g, axis=0)


# --------------------------------------------------------------------------------------------- the inputs

def base():
    """Twenty seconds of singing over a band, 48 kHz stereo 16-bit: what a take looks like."""
    v, sr = read(os.path.join(AUDIO, "carol44.wav"))
    s, _ = read(os.path.join(AUDIO, "song20.wav"))
    n = 20 * 44100
    mix = 0.6 * s[:n] + 0.7 * v[10 * sr:10 * sr + n]
    return resampled(mix / max(1.0, np.abs(mix).max() * 1.02), 44100, 48000)


def odd_inputs(rate, kind="PCM_16"):
    """name -> path of the odd inputs, at `rate` where the command takes one rate only."""
    b = base()
    at = lambda sr: b if sr == 48000 else resampled(b, 48000, sr)
    r = rate or 48000
    tag = "" if kind == "PCM_16" else "f"
    k = lambda n, x, sr: write(f"odd-{n}-{sr}{tag}.wav", x, sr, kind)
    d = {"silence": k("silence", np.zeros((8 * r, 2)), r), "mono": k("mono", at(r)[:8 * r].mean(1), r), "stereo": k("stereo", at(r)[:8 * r], r),
         "quiet": k("quiet", at(r)[:8 * r] * 1e-3, r), "clipped": k("clipped", (at(r)[:8 * r] * 8).clip(-1, 1), r),
         "50 ms": k("50ms", at(r)[r:r + r // 20], r), "one sample": k("one", at(r)[r:r + 1], r), "empty": k("empty", np.zeros((0, 2)), r)}
    if rate is None:
        for sr in (44100, 22050, 16000, 96000):
            d[f"{sr} Hz"] = k("rate", at(sr)[:6 * sr], sr)
        d["24-bit"] = write("odd-24.wav", b[:6 * r], r, "PCM_24")
        d["32-bit float"] = write("odd-float.wav", b[:6 * r], r, "FLOAT")
        d.update(odd_headers(b[:6 * r], r))
    return d


def odd_headers(x, sr):
    """The same clip under headers other programs write: WAVE_FORMAT_EXTENSIBLE, tags before the samples, a stream's
    unknown length, a file cut short, and one that is no WAV at all."""
    import struct
    pcm = (x.clip(-1, 1) * 32767).round().astype("<i2").tobytes()
    ch = x.shape[1]
    plain = struct.pack("<HHIIHH", 1, ch, sr, sr * ch * 2, ch * 2, 16)
    ext = struct.pack("<HHIIHHHHI", 0xFFFE, ch, sr, sr * ch * 2, ch * 2, 16, 22, 16, 3) + struct.pack("<H", 1) + bytes.fromhex("000000001000800000aa00389b71")
    c = lambda t, d, n=None: t + struct.pack("<I", len(d) if n is None else n) + d + b"\0" * (len(d) % 2)
    whole = lambda body, n=None: b"RIFF" + struct.pack("<I", len(body) + 4 if n is None else n) + b"WAVE" + body
    out = {"extensible header": whole(c(b"fmt ", ext) + c(b"data", pcm)), "tags first": whole(c(b"LIST", b"INFOISFT\x05\0\0\0Lavf\0") + c(b"fmt ", plain) + c(b"data", pcm) + c(b"LIST", b"INFO")),
           "unknown length": whole(c(b"fmt ", plain) + c(b"data", pcm, 0xFFFFFFFF), 0xFFFFFFFF), "cut short": whole(c(b"fmt ", plain) + c(b"data", pcm))[:len(pcm) // 2 + 1], "not a WAV": b"ID3\4" + pcm[:4000]}
    d = {}
    for n, b in out.items():
        d[n] = os.path.join(AUDIO, "odd-" + n.replace(" ", "-") + ".wav")
        open(d[n], "wb").write(b)
    return d


def ten_minutes(rate, channels, kind="PCM_16"):
    b = base()
    b = b if rate == 48000 else resampled(b, 48000, rate)
    x = np.concatenate([b * g for g in np.linspace(0.4, 1.0, 30)])
    return write(f"long-{rate}-{channels}-{kind}.wav", x if channels == 2 else x.mean(1), rate, kind)


# --------------------------------------------------------------------------------------------- the commands

def demucs_case(name, src, stem):
    weights = os.path.join(M, "demucs/htdemucs.safetensors")
    out = os.path.join(OUT, "stems-" + stem)
    r = run(["demucs", weights, src, "-o", out])
    want = ref("demucs", f"demucs-{stem}.npy", src)
    if want is None or r.rc != 0:
        return report(f"demucs {name}", (r.rc != 0) == (want is None) and not crashed(r), f"exit {r.rc}, reference {'failed' if want is None else 'ran'}: {tail(r)}", r.secs, r.mb)
    y = np.load(want).astype(np.float64)
    worst, low, bad = 0.0, 999.0, ""
    for i, s in enumerate(["drums", "bass", "other", "vocals"]):
        g, sr = read(os.path.join(out, s + ".wav"))
        w = y[i].T / max(1.01 * np.abs(y[i]).max(initial=0), 1)
        if sr != 44100 or g.shape != w.shape:
            bad = f"{s} is {g.shape} at {sr} Hz, reference {w.shape}"
            break
        worst = max(worst, np.abs(g - w).max(initial=0) * 32768)
        low = min(low, snr(g, w)) if np.abs(w).max(initial=0) > 1e-3 else low
    report(f"demucs {name}", not bad and worst <= 2.0, bad or f"four stems, at most {worst:.2f} 16-bit steps from PyTorch (worst stem {low:.0f} dB)", r.secs, r.mb)


def demucs():
    if A.long:
        return demucs_case("ten minutes", ten_minutes(48000, 2), "long")
    if A.edge:
        for n, p in odd_inputs(None).items():
            demucs_case(n, p, "odd-" + n.replace(" ", "-"))
        return
    if A.quick:
        return demucs_case("6 s", write("take6.wav", base()[:6 * 48000], 48000), "take6")
    demucs_case("20 s take", write("take.wav", base(), 48000), "take")


def clap_case(name, src, stem):
    d = os.path.join(M, "clap")
    r = run(["clap", d, src])
    want = ref("clap", f"clap-{stem}.json", src, d)
    line = [l for l in r.out.split("\n") if l.strip().startswith("{")]
    if want is None or r.rc != 0 or not line:
        return report(f"clap {name}", (r.rc != 0) == (want is None) and not crashed(r), f"exit {r.rc}, reference {'failed' if want is None else 'ran'}: {tail(r)}", r.secs, r.mb)
    try:
        g, w = json.loads(line[-1]), json.load(open(want))
    except ValueError as e:
        return report(f"clap {name}", False, f"not JSON ({e}): {line[-1][:200]}", r.secs, r.mb)
    off = max((abs(g["scores"].get(k, 99) - v) for k, v in w["scores"].items()), default=0)
    ok = g["tags"] == w["tags"] and g["effects"] == w["effects"] and off <= 0.0101
    report(f"clap {name}", ok, f"tags {g['tags']}, effects {g['effects']}, scores within {off:.2f}" + ("" if ok else f"; reference {w['tags']} {w['effects']}"), r.secs, r.mb)


def clap():
    d = os.path.join(M, "clap")
    if not os.path.exists(os.path.join(d, "model.safetensors")):
        r = run(["pt2st", os.path.join(d, "pytorch_model.bin"), os.path.join(d, "model.safetensors")])
        report("pt2st", r.rc == 0, f"exit {r.rc} {tail(r)}", r.secs, r.mb)
    if A.long:
        return clap_case("ten minutes", ten_minutes(48000, 1, "FLOAT"), "long")
    if A.edge:
        for n, p in odd_inputs(48000, "FLOAT").items():
            clap_case(n, p, "odd-" + n.replace(" ", "-"))
        return
    if A.quick:
        return clap_case("10 s", write("take10-mono-f.wav", base()[:480000].mean(1), 48000, "FLOAT"), "take10")
    clap_case("20 s take", write("take-mono-f.wav", base().mean(1), 48000, "FLOAT"), "take")
    v, sr = read(os.path.join(AUDIO, "carol44.wav"))
    clap_case("40 s of singing", write("carol40-f.wav", resampled(v[:40 * sr].mean(1), sr, 48000), 48000, "FLOAT"), "carol")


def dereverb_case(name, src, stem, least=20.0):
    m, out = os.path.join(M, "dereverb/dereverb-room.fp16.onnx"), os.path.join(OUT, f"dry-{stem}.wav")
    if os.path.exists(out):
        os.remove(out)
    r = run(["dereverb", m, src, out])
    want = ref("dereverb", f"dry-{stem}.wav", src, m)
    if want is None or r.rc != 0:
        return report(f"dereverb {name}", (r.rc != 0) == (want is None) and not crashed(r), f"exit {r.rc}, reference {'failed' if want is None else 'ran'}: {tail(r)}", r.secs, r.mb)
    (g, sr), (w, _), (x, _) = read(out), read(want), read(src)
    if sr != 44100 or len(g) != len(x) or not np.isfinite(g).all():
        return report(f"dereverb {name}", False, f"{g.shape} at {sr} Hz from {x.shape}, finite {np.isfinite(g).all()}", r.secs, r.mb)
    g, w = g.mean(1), w.mean(1)
    d, big = snr(g, w), np.abs(g - w).max(initial=0)
    report(f"dereverb {name}", d >= least or big < 1e-3, f"{d:.0f} dB from onnxruntime, largest difference {big:.1e}, same length", r.secs, r.mb)


def dereverb():
    if A.long:
        return dereverb_case("ten minutes", ten_minutes(44100, 1, "FLOAT"), "long")
    if A.edge:
        for n, p in odd_inputs(44100, "FLOAT").items():
            if n != "stereo":      # one channel, as the app sends: the reference mixes first, ail-llm cleans each
                x, sr = read(p)
                dereverb_case(n, write("one-" + os.path.basename(p), x.mean(1), sr, "FLOAT"), "odd-" + n.replace(" ", "-"))
        return
    v, sr = read(os.path.join(AUDIO, "carol44.wav"))
    if A.quick:
        return dereverb_case("4 s of singing", write("voice4-f.wav", v[10 * sr:14 * sr].mean(1), sr, "FLOAT"), "voice4")
    dereverb_case("15 s of singing", write("voice15-f.wav", v[10 * sr:25 * sr].mean(1), sr, "FLOAT"), "voice15")


def whisper_case(name, src, stem, mode, temperature=None):
    d, vocab = os.path.join(M, "whisper"), os.path.join(M, "whisper/multilingual.tiktoken")
    a = ["whisper", d, src, "--json", "--vocab", vocab, "--language", "en", "--no-condition"]
    a += ["--words", "--hallucination-silence", "2.0"] if mode == "words" else ["--no-speech-threshold", "0.6"]
    a += ["--temperature", str(temperature)] if temperature is not None else []
    r = run(a)
    t = "" if temperature is None else f"-t{temperature}"
    want = ref("whisper", f"whisper-{stem}-{mode}{t}.json", src, d, mode, env={} if temperature is None else {"TEMPERATURE": str(temperature)})
    label = f"whisper {mode}{'' if temperature is None else f' at temperature {temperature}'} {name}"
    if (want is None and not A.no_ref) or r.rc != 0:
        return report(label, (r.rc != 0) == (want is None) and not crashed(r), f"exit {r.rc}, reference {'failed' if want is None else 'ran'}: {tail(r)}", r.secs, r.mb)
    try:
        g = json.loads(r.out)
    except ValueError as e:
        return report(label, False, f"not JSON: {e}: {r.out[:200]}", r.secs, r.mb)
    open(os.path.join(OUT, f"whisper-{stem}-{mode}{t}.json"), "w").write(r.out)
    if A.no_ref:
        return
    w = json.load(open(want))
    ok, detail = same_words(g, w)
    report(label, ok, detail, r.secs, r.mb)


def same_words(g, w):
    """Transcript `g` against the reference's `w`. A segment the reference sampled (its fallback) differs from draw to
    draw, so the two are compared up to the first of those."""
    end = min((s["start"] for s in w["segments"] if s["temperature"] > 0), default=None)
    segs = [[s for s in j["segments"] if end is None or s["start"] < end - 0.05] for j in (g, w)]
    gw, ww = ([x for s in j for x in s.get("words", [])] for j in segs)
    gt, wt = (" ".join(s["text"].strip() for s in j) for j in segs)
    late = max((max(abs(a[1] - b[1]), abs(a[2] - b[2])) for a, b in zip(gw, ww)), default=0)
    note = "" if end is None else f" up to {end:.1f} s, where the reference fell back to sampling"
    if gt == wt and [a[0] for a in gw] == [b[0] for b in ww] and late <= 0.0401:
        return True, f"{len(wt.split())} words, same text, times within {late * 1000:.0f} ms{note}"
    k = next((i for i, (a, b) in enumerate(zip(gt, wt)) if a != b), min(len(gt), len(wt)))
    return False, f"text {'same' if gt == wt else 'differs'}, {len(gw)} against {len(ww)} timed words, times within {late * 1000:.0f} ms{note}\n       ours ...{gt[max(0, k - 60):k + 100]!r}\n       ref  ...{wt[max(0, k - 60):k + 100]!r}"


def whisper():
    if A.long:
        whisper_case("ten minutes of speech", os.path.join(AUDIO, "speech600.wav"), "long", "words")
        return
    if A.edge:
        for n, p in odd_inputs(None).items():
            whisper_case(n, p, "odd-" + n.replace(" ", "-"), "words")
        for n in ("silence", "empty", "50 ms"):
            whisper_case(n, odd_inputs(None)[n], "odd-" + n.replace(" ", "-"), "text")
        return
    if A.quick:
        return whisper_case("11 s of speech", os.path.join(AUDIO, "jfk.wav"), "jfk", "words")
    v, sr = read(os.path.join(AUDIO, "carol44.wav"))
    carol = write("carol60.wav", np.repeat(v[:60 * sr], 2, 1), sr)
    at16 = write("carol60-16k.wav", resampled(v[:60 * sr], sr, 16000), 16000)
    whisper_case("60 s of singing at 16 kHz", at16, "carol60-16k", "words")
    whisper_case("60 s of singing", carol, "carol60", "words")
    whisper_case("60 s of singing", carol, "carol60", "text")
    whisper_case("11 s of speech", os.path.join(AUDIO, "jfk.wav"), "jfk", "words")
    whisper_case("11 s of speech", os.path.join(AUDIO, "jfk.wav"), "jfk", "text", 0.0)


def fa_case(name, src, windows, stem):
    f = os.path.join(OUT, f"fa-{stem}.jsonl")
    lines = "".join(json.dumps(w) + "\n" for w in windows)
    # ail-llm ends a window with the song; torchaudio's code stretches the times of one that goes past it
    try:
        x, sr = read(src)
        end = len(x) / sr
    except Exception:  # noqa: BLE001  not a WAV
        end = 0
    open(f, "w").write("".join(json.dumps({**w, "we": min(w["we"], end)} if w["ws"] < end else w) + "\n" for w in windows))
    r = run(["fa-serve", os.path.join(M, "w2v/model.safetensors"), src], stdin=lines)
    want = ref("fa", f"fa-{stem}.jsonl", src, f)
    got = [json.loads(l) for l in r.out.splitlines() if l.startswith("{")]
    if want is None and r.rc == 0 and len(got) == len(windows) + 1 and not any(j.get("placed") for j in got):
        return report(f"fa-serve {name}", True, f"no words in {len(windows)} windows; the reference fails", r.secs, r.mb)
    if want is None or r.rc != 0:
        return report(f"fa-serve {name}", (r.rc != 0) == (want is None) and not crashed(r), f"exit {r.rc}, reference {'failed' if want is None else 'ran'}: {tail(r)}", r.secs, r.mb)
    w = [json.loads(l)["placed"] for l in open(want)]
    g = [j.get("placed") for j in got if "ready" not in j]
    if not got or "ready" not in got[0] or len(g) != len(w):
        return report(f"fa-serve {name}", False, f"{len(g)} answers to {len(w)} windows, first line {r.out[:120]!r}", r.secs, r.mb)
    n = same = 0
    ctc, wrong = 0.0, []
    for i, (a, b) in enumerate(zip(g, w)):
        if isinstance(b, dict):       # PyTorch raised: any answer without words is right
            wrong += [] if not a else [i]
            continue
        if a is None or len(a) != len(b):
            wrong.append(i)
            continue
        for x, y in zip(a, b):
            n += 1
            same += x[:3] == y[:3]
            ctc = max(ctc, abs(x[3] - y[3]))
    report(f"fa-serve {name}", not wrong and same >= n - n // 1000 and ctc <= 0.0021, f"{same} of {n} word times as PyTorch's in {len(w)} windows, ctc within {ctc:.3f}" + (f"; windows {wrong[:5]} differ: {g[wrong[0]]} against {w[wrong[0]]}" if wrong else ""), r.secs, r.mb)


def letters(w):
    return "".join(c for c in w.upper() if c.isascii() and (c.isalpha() or c == "'"))


def fa_windows(whisper_json):
    out = []
    for s in json.load(open(whisper_json))["segments"]:
        ws = s["words"]
        if ws:
            out.append({"ws": round(max(0.0, ws[0][1] - 0.6), 3), "we": round(ws[-1][2] + 0.6, 3), "words": [letters(w[0]) for w in ws]})
    return out


def fa():
    carol = os.path.join(AUDIO, "carol60.wav")
    if A.no_ref:
        q = lambda a, b, s: {"ws": a, "we": b, "words": s.split()}
        return fa_case("11 s of speech", os.path.join(AUDIO, "jfk.wav"), [q(0.0, 5.6, "AND SO MY FELLOW AMERICANS ASK NOT"), q(5.0, 11.0, "ASK WHAT YOU CAN DO FOR YOUR COUNTRY")], "jfk")
    if A.long:
        return fa_case("ten minutes of speech", os.path.join(AUDIO, "speech600.wav"), fa_windows(os.path.join(REF, "whisper-long-words.json")), "long")
    if A.edge:
        q = lambda a, b, *w: {"ws": a, "we": b, "words": list(w)}
        for n, p in odd_inputs(None).items():
            fa_case(n, p, [q(0.0, 5.0, "GO", "TELL", "IT"), q(0.0, 0.04, "GO"), q(1.0, 4.0, "ON", "THE", "MOUNTAIN")], "odd-" + n.replace(" ", "-"))
        long_ = ["MOUNTAIN"] * 40
        fa_case("odd windows", carol, [q(1.0, 4.0), q(1.0, 4.0, ""), q(1.0, 4.0, "", "GO", ""), q(2.0, 2.0, "GO"), q(4.0, 2.0, "GO"), q(1.0, 1.31, "A"), q(1.0, 3.0, *long_),
                                       q(58.0, 64.0, "GO", "TELL"), q(70.0, 75.0, "GO"), q(1.0, 6.0, "'", "GO"), q(0.0, 60.0, "GO", "TELL", "IT", "ON", "THE", "MOUNTAIN")], "odd-windows")
        return
    w = fa_windows(os.path.join(REF, "whisper-carol60-words.json"))
    if A.quick:
        return fa_case("three windows of singing", carol, w[:3], "carol60-3")
    fa_case("60 s of singing", carol, w, "carol60")


def esrgan_case(name, im, stem):
    from PIL import Image
    src, out = os.path.join(AUDIO, f"{stem}.png"), os.path.join(OUT, f"{stem}-x4.png")
    im.save(src)
    m = os.path.join(M, "esrgan/realesrgan-x4plus")
    r = run(["esrgan", m, src, out])
    want = ref("esrgan", f"{stem}-x4.png", m, src)
    if want is None or r.rc != 0:
        return report(f"esrgan {name}", (r.rc != 0) == (want is None) and not crashed(r), f"exit {r.rc}, reference {'failed' if want is None else 'ran'}: {tail(r)}", r.secs, r.mb)
    g, w = (np.asarray(Image.open(p).convert("RGB")).astype(np.float64) for p in (out, want))
    if g.shape != w.shape:
        return report(f"esrgan {name}", False, f"{g.shape} against {w.shape}", r.secs, r.mb)
    d = np.abs(g - w)
    report(f"esrgan {name}", d.max() <= 2 or (A.gpu and (d ** 2).mean() < 0.65), f"{(d == 0).mean() * 100:.1f}% of the numbers as ncnn's, the largest difference {d.max():.0f} of 255", r.secs, r.mb)


def esrgan():
    from PIL import Image
    sample = os.path.join(M, "esrgan/input.jpg")
    if os.path.exists(sample):
        im = Image.open(sample).convert("RGB")
    else:       # rings, a slope of colour and grain
        v, u = np.mgrid[0:180, 0:220]
        im = np.stack([128 + 100 * np.sin(np.hypot(u - 90, v - 70) / 4), u * 255 / 219, (v * 7 % 256 + u) / 2], 2) + np.random.default_rng(1).normal(0, 6, (180, 220, 3))
        im = Image.fromarray(im.clip(0, 255).astype(np.uint8))
    if A.long:
        return
    if A.edge:
        esrgan_case("one pixel wide", im.crop((40, 40, 41, 80)), "esr-thin")
        esrgan_case("smaller than the margin", im.crop((40, 40, 46, 46)), "esr-tiny")
        esrgan_case("201 wide (a tile of one pixel)", im.crop((0, 0, 201, 24)), "esr-201")
        esrgan_case("grey", im.convert("L").crop((0, 0, 64, 48)), "esr-grey")
        esrgan_case("with transparency", im.convert("RGBA").crop((0, 0, 64, 48)), "esr-rgba")
        return
    if A.quick:
        return esrgan_case("64 x 48", im.crop((40, 40, 104, 88)), "esr-quick")
    esrgan_case("the reference's sample", im, "esr-sample")


def features():
    if A.edge or A.long:
        return
    r = run(["features"])
    need = {"ace-synth-gpu", "q35-greedy"}
    report("features", r.rc == 0 and need <= set(r.out.split()), f"{' '.join(r.out.split())}", r.secs, r.mb)


CHECKS = {f.__name__: f for f in (features, demucs, clap, dereverb, whisper, fa, esrgan)}


def songs():
    import accept_songs      # again for each pass of --gpu: they keep OUT
    CHECKS.update(accept_songs.checks(sys.modules[__name__]))


if __name__ == "__main__":
    if os.path.exists(os.path.join(HERE, "accept_songs.py")):
        songs()
    os.makedirs(AUDIO, exist_ok=True)
    if A.gpu:
        import accept_gpu
        PASS = accept_gpu.Passes(sys.modules[__name__])

    def one_pass(k):
        def go(mode):
            quick, A.quick = A.quick, A.quick or mode == "broken"
            songs()
            try:
                CHECKS[k]()
            finally:
                A.quick = quick
        return go
    for k in (A.only.split(",") if A.only else list(CHECKS)):
        try:
            if A.gpu and k != "features":
                PASS.check(k, one_pass(k), not A.edge and not A.long)
            else:
                CHECKS[k]()
        except Exception as e:  # noqa: BLE001  one broken check must not hide the others
            import traceback
            traceback.print_exc()
            report(k, False, f"the check itself stopped: {e!r}")
    print(f"{sum(results)} of {len(results)} checks passed")
    sys.exit(0 if all(results) else 1)
