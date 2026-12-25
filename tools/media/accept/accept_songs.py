"""The song and voice commands of accept.py: ace-lm, ace-synth, seedvc, flux, chat. The reference for songs is
acestep.cpp (ACESTEP: its build folder), at the commit and with the patch the engine used."""
import json, os, re, shutil
import numpy as np

DRAFT = {"lm_model": "acestep-5Hz-lm-0.6B-Q8_0.gguf", "synth_model": "acestep-v15-turbo-Q8_0.gguf", "inference_steps": 8, "guidance_scale": 1.0, "shift": 3.0}
FINAL = {"lm_model": "acestep-5Hz-lm-4B-Q6_K.gguf", "synth_model": "acestep-v15-sft-Q8_0.gguf", "inference_steps": 50, "guidance_scale": 7.0, "shift": 1.0}
SONG = {"caption": "melodic trap, dark piano, sliding 808 bass, crisp hi-hats, emotional male vocal",
        "lyrics": "[Verse 1]\nWalking down the empty street\nCity lights beneath my feet\n\n[Chorus]\nWe are young and we are free\nSinging out in harmony",
        "bpm": 120, "duration": 10, "keyscale": "G minor", "timesignature": "4", "vocal_language": "en", "seed": 42, "output_format": "wav16"}
VAE = ["--vae-chunk", "256", "--vae-overlap", "32"]


def checks(acc):
    M, OUT, REF, A = acc.M, acc.OUT, acc.REF, acc.A
    ACE = os.environ.get("ACESTEP", "")
    ace_models = os.path.join(M, "ace")

    def have(*names):
        return all(os.path.exists(os.path.join(ace_models, n)) for n in names)

    logmel = acc.logmel

    def ace(tool, name, req, extra, out, own=lambda d: []):
        """The request through ail-llm and acestep.cpp: (ours, reference's output path or None when it failed)."""
        d = os.path.join(OUT, name)
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
        p = os.path.join(d, "request.json")
        json.dump(req, open(p, "w"), indent=1)
        r = acc.run([tool, "--models", ace_models, "--request", p] + extra + own(d))
        if A.no_ref:
            return r, os.path.join(d, out), None
        rd = os.path.join(REF, name)
        if not os.path.exists(rd):
            os.makedirs(rd)
            json.dump(req, open(os.path.join(rd, "request.json"), "w"), indent=1)
            q = acc.run(["--models", ace_models, "--request", os.path.join(rd, "request.json")] + [x for x in extra if x not in ("--device", "MTL0")] + own(rd), exe=os.path.join(ACE, tool))
            open(os.path.join(rd, "log"), "w").write(f"exit {q.rc} {q.secs:.1f} s {q.mb} MB\n{q.err}")
        w = os.path.join(rd, out)
        return r, os.path.join(d, out), (w if os.path.exists(w) else None)

    def synth(label, name, req, extra=(), least=0.97, keep=None, src=None):
        r, g, w = ace("ace-synth", name, req, list(extra) + VAE, "request0.wav")
        if w is None or r.rc != 0 or not os.path.exists(g):
            made = os.path.exists(g)
            return acc.report(f"ace-synth {label}", (not made) == (w is None) and (r.rc != 0) == (w is None) and not acc.crashed(r),
                              f"exit {r.rc}, song {'made' if made else 'not made'}, reference {'made one' if w else 'made none'}: {acc.tail(r)}", r.secs, r.mb)
        (x, sr), (y, sy) = acc.read(g), acc.read(w)
        if sr != sy or x.shape != y.shape or not np.isfinite(x).all():
            return acc.report(f"ace-synth {label}", False, f"{x.shape} at {sr} Hz, reference {y.shape} at {sy} Hz", r.secs, r.mb)
        a, b = logmel(x, sr), logmel(y, sr)
        flat = b.std() < 1e-6
        c = 1.0 if flat and a.std() < 1e-3 else float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
        logs = r.err + r.out, open(os.path.join(REF, name, "log")).read()      # the lines the app's progress bar reads
        steps, stepsr = (len(re.findall(r"\[DiT\] Step \d+/\d+", t)) for t in logs)
        tiles, tilesr = (re.findall(r"\[VAE\] Tiled decode: \d+ tiles", t)[-1:] for t in logs)
        note = ""
        if keep:     # outside the asked region the source's own samples stay
            s, _ = acc.read(src)
            n = min(len(s), len(x))
            for t0, t1 in keep:
                k = slice(int(t0 * sr), min(n, int(t1 * sr)))
                off = np.abs(x[k] - s[k]).max(initial=0) * 32768
                offr = np.abs(y[k] - s[k]).max(initial=0) * 32768
                note += f", {t0:g}-{t1:g} s off the source by {off:.0f} (reference {offr:.0f}) of 32768"
        ok = (c >= least or acc.snr(x, y) >= 25) and steps == stepsr      # with the energy in a few bands, the empty ones decide the correlation
        ok = ok and tiles == tilesr
        acc.report(f"ace-synth {label}", ok, f"{acc.snr(x, y):.1f} dB from acestep.cpp, log-mel correlation {c:.4f}, {steps} step lines (reference {stepsr}), {tiles or 'no tiles line'}{'' if tiles == tilesr else f' (reference {tilesr})'}{note}", r.secs, r.mb)

    def lm(label, name, req):
        dump = lambda d: ["--dump-logits", os.path.join(d, "logits.f32"), "--dump-tokens", os.path.join(d, "tokens.csv")]
        r, g, w = ace("ace-lm", name, req, ["--device", "MTL0", "--max-seq", "4096"], "request0.json", dump)
        if r.rc != 0 or not os.path.exists(g):
            return acc.report(f"ace-lm {label}", w is None and not acc.crashed(r), f"exit {r.rc}, reference {'wrote a plan' if w else 'wrote none'}: {acc.tail(r)}", r.secs, r.mb)
        if A.no_ref:
            return
        p, q = json.load(open(g)), json.load(open(w)) if w else {}
        n = lambda j: [int(c) for c in str(j.get("audio_codes", "")).split(",") if c.strip()]
        a, b = n(p), n(q)
        lines = [len(re.findall(r"\[LM-Phase2\] Step \d+, \d+ active, \d+ total codes", t)) for t in (r.err + r.out, open(os.path.join(REF, name, "log")).read())]
        used = ("bpm", "keyscale", "duration", "timesignature", "vocal_language")
        given = [k for k in used if req.get(k)]      # what the planner fills in itself is sampled
        differ = [(k, p.get(k), q.get(k)) for k in given if p.get(k) != q.get(k)]
        blank = [k for k in used if not p.get(k) and q.get(k)]
        toks = [open(os.path.join(d, name, "tokens.csv")).read().split() for d in (OUT, REF)]
        kl = float("nan")      # ail-llm takes --dump-logits since the build that writes the file
        lg = [np.fromfile(os.path.join(d, name, "logits.f32"), "<f4").astype(np.float64) for d in (OUT, REF) if os.path.exists(os.path.join(d, name, "logits.f32"))]
        if len(lg) == 2 and len(lg[0]) == len(lg[1]):
            pr = [np.exp(l - l.max()) / np.exp(l - l.max()).sum() for l in lg]
            kl = float((pr[1] * (np.log(pr[1] + 1e-30) - np.log(pr[0] + 1e-30))).sum())
        want = float(p.get("duration", 0)) * 5
        ok = bool(a) and 0.7 * want <= len(a) <= want + 105 and all(0 <= c < 64000 for c in a) and not differ and not blank
        ok = ok and all(l == len(c) // 50 for l, c in zip(lines, (a, b))) and (toks[0] == toks[1] or not all(req.get(k) for k in used))
        acc.report(f"ace-lm {label}", ok, f"{len(a)} codes for {p.get('duration')} s (reference {len(b)}), prompt tokens {'the same' if toks[0] == toks[1] else 'differ'}, first distribution {kl:.4f} nats apart, "
                   f"bpm {p.get('bpm')} key {p.get('keyscale')} (reference {q.get('bpm')} {q.get('keyscale')}), {lines[0]} progress lines (reference {lines[1]})" + (f", differ {differ}" if differ else "") + (f", left blank {blank}" if blank else ""), r.secs, r.mb)

    def plan(mode):
        """A song with the reference planner's codes."""
        p = os.path.join(REF, f"lm-{mode}", "request0.json")
        return json.load(open(p)) if os.path.exists(p) else None

    def ace_lm():
        if A.long:
            return lm("Draft, ten minutes", "lm-long", {**SONG, **DRAFT, "duration": 600, "lm_seed": 7})
        if A.edge:
            lm("no lyrics", "lm-inst", {**SONG, **DRAFT, "lyrics": "[Instrumental]", "lm_seed": 7})
            lm("empty lyrics and style", "lm-empty", {**SONG, **DRAFT, "lyrics": "", "caption": "", "lm_seed": 7})
            lm("nothing set but the words", "lm-bare", {**DRAFT, "caption": SONG["caption"], "lyrics": SONG["lyrics"], "duration": 10, "bpm": 0, "keyscale": "", "timesignature": "", "seed": 1, "lm_seed": 7})
            lm("words with accents and emoji", "lm-utf8", {**SONG, **DRAFT, "lyrics": "[Verse 1]\nCorazón, señor 🎵 “hey” — déjà vu\n", "vocal_language": "es", "lm_seed": 7})
            return lm("one second", "lm-1s", {**SONG, **DRAFT, "duration": 1, "lm_seed": 7})
        if A.quick:
            return lm("Draft, 5 s", "lm-quick", {**SONG, **DRAFT, "duration": 5, "lm_seed": 7})
        lm("Draft", "lm-draft", {**SONG, **DRAFT, "lm_seed": 7})
        if have(FINAL["lm_model"]):
            lm("Final", "lm-final", {**SONG, **FINAL, "lm_seed": 7})

    def ace_synth():
        base = plan("draft") or {**SONG, **DRAFT}
        song = os.path.join(REF, "synth-draft", "request0.wav")
        if A.no_ref:      # the CPU's own song
            song = os.path.join(acc.STAMPED, "cpu", "ace-synth", "synth-draft", "request0.wav")
        cover = {**SONG, "task_type": "cover-nofsq", "lyrics": "", "audio_cover_strength": 1.0, "cover_noise_strength": 0.5}
        cut = lambda x, sr, a, b: x[int(a * sr):int(b * sr)]
        if A.long:
            return synth("Draft, ten minutes", "synth-long", {**(plan("long") or SONG), **DRAFT})
        if A.edge:
            x, sr = acc.read(song)
            srcs = {"silence": acc.write("src-silence.wav", np.zeros((6 * sr, 2)), sr), "mono": acc.write("src-mono.wav", cut(x, sr, 0, 6).mean(1), sr),
                    "44.1 kHz": acc.write("src-44.wav", acc.resampled(cut(x, sr, 0, 6), sr, 44100), 44100), "50 ms": acc.write("src-50ms.wav", x[:sr // 20], sr),
                    "empty": acc.write("src-empty.wav", x[:0], sr)}
            for n, p in srcs.items():
                sec = max(acc.read(p)[0].shape[0] / acc.read(p)[1], 0.05)
                synth(f"blend over {n} audio", "synth-src-" + n.replace(" ", "-"), {**cover, **DRAFT, "duration": round(sec, 3), "seed": 5}, ["--src-audio", p, "--ref-audio", p], 0.9)
            synth("one second", "synth-1s", {**SONG, **DRAFT, "duration": 1}, least=0.9)
            synth("no caption", "synth-nocap", {**SONG, **DRAFT, "duration": 3, "caption": ""}, least=0.9)
            return
        if A.quick:
            return synth("Draft, 5 s", "synth-quick", {**(plan("quick") or {**SONG, "duration": 5}), **DRAFT})
        synth("Draft song", "synth-draft", base)
        if not os.path.exists(song):
            return
        synth("blend, fast", "synth-blend", {**cover, **DRAFT, "seed": 5}, ["--src-audio", song, "--ref-audio", song])
        if have(FINAL["synth_model"]):
            synth("Final song", "synth-final", {**base, **FINAL}, least=0.9)
            synth("blend, best", "synth-blend-best", {**cover, **FINAL, "guidance_scale": 1.0, "seed": 5}, ["--src-audio", song, "--ref-audio", song])
            synth("a line sung again", "synth-resing", {**SONG, **FINAL, "task_type": "repaint", "lyrics": "City lights beneath my feet", "repainting_start": 3.0, "repainting_end": 6.0, "seed": 9},
                  ["--src-audio", song, "--ref-audio", song], 0.9, [(0, 2.9), (6.1, 10)], song)
        if have("acestep-v15-base-Q8_0.gguf"):
            synth("harmonies", "synth-lego", {**SONG, **FINAL, "guidance_scale": 1.0, "synth_model": "acestep-v15-base-Q8_0.gguf", "task_type": "lego", "track": "backing_vocals", "lyrics": "Singing out in harmony",
                                              "repainting_start": 2.0, "repainting_end": 8.0, "seed": 3}, ["--src-audio", song], 0.9, [(0, 1.9), (8.1, 10)], song)

    CK = os.path.join(M, "seedvc")
    vc_weights = os.path.join(acc.W, "out", "voice.ail.safetensors")
    if os.path.exists(os.path.join(M, "voice.ail.safetensors")):      # made before (accept-mac.sh links it)
        vc_weights = os.path.join(M, "voice.ail.safetensors")

    def voices():
        """A singer (44.1 kHz mono, 8 s) and the voice to take (a reader, 10 s)."""
        v, sr = acc.read(os.path.join(acc.AUDIO, "carol44.wav"))
        s, _ = acc.read(os.path.join(acc.AUDIO, "speech600.wav"))
        return acc.write("singer.wav", v[12 * sr:20 * sr].mean(1), sr), acc.write("voice.wav", s[30 * sr:40 * sr].mean(1), sr)

    def weights():
        if os.path.exists(vc_weights) and not (A.edge or A.long or A.gpu or A.quick) and vc_weights.startswith(acc.OUT):
            os.remove(vc_weights)
        if not os.path.exists(vc_weights):
            r = acc.run(["seedvc", "weights", vc_weights, "--dit", os.path.join(CK, "DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth"), "--speaker", os.path.join(CK, "campplus_cn_common.bin"),
                         "--vocoder", os.path.join(CK, "bigvgan/bigvgan_generator.pt"), "--pitch", os.path.join(CK, "rmvpe.pt"), "--content", os.path.join(CK, "whisper-small")])
            acc.report("seedvc weights", r.rc == 0 and os.path.exists(vc_weights), f"exit {r.rc} {acc.tail(r)}", r.secs, r.mb)

    def f0(x, sr):
        import librosa
        return float(np.nanmedian(librosa.pyin(x.astype(np.float32), fmin=60, fmax=1000, sr=sr)[0]))

    def convert(label, stem, voice, srcs, steps=30, want=True, shift=0):
        """`seedvc run` over jobs.json as voice.py writes it; the first chunk against PyTorch's conversion."""
        d = os.path.join(OUT, "vc-" + stem)
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
        chunks = [[p, os.path.join(d, str(k))] for k, p in enumerate(srcs)]
        jobs = os.path.join(d, "jobs.json")
        json.dump({"ref": voice, "steps": steps, "shift": shift, "checkpoint": None, "config": None, "chunks": chunks}, open(jobs, "w"))
        r = acc.run(["seedvc", "run", vc_weights, jobs])
        ev = [json.loads(l) for l in r.out.splitlines() if l.startswith("{")]
        done = [e.get("done") for e in ev if e.get("event") == "chunk"]
        names = [sorted(os.listdir(c[1])) if os.path.isdir(c[1]) else [] for c in chunks]
        if r.rc != 0 or done != list(range(1, len(srcs) + 1)) or not all(names):
            return acc.report(f"seedvc run {label}", not want and r.rc != 0 and not acc.crashed(r), f"exit {r.rc}, chunk events {done}, files {names}: {acc.tail(r)}", r.secs, r.mb)
        if A.no_ref:
            want = False
        note, ok = "", True
        for (src, out), n in zip(chunks, names):
            x, sr = acc.read(os.path.join(out, n[0]))
            s, ss = acc.read(src)
            off = len(x) / sr - len(s) / ss
            ok = ok and sr == 44100 and np.isfinite(x).all() and abs(off) < 0.03
            if len(srcs) <= 3:
                note += f" {n[0]} {len(x) / sr:.2f} s ({off * 1000:+.0f} ms), peak {np.abs(x).max(initial=0):.2f};"
        if len(srcs) > 3:
            note = f"{len(srcs)} pieces, each as long as its source"
        if want:
            w = acc.ref("seedvc", f"vc-{stem}.wav", srcs[0], voice, str(steps))
            if w is None:
                return acc.report(f"seedvc run {label}", False, "the reference failed: " + open(os.path.join(REF, f"vc-{stem}.wav.failed")).read()[-300:])
            (x, sr), (y, _) = acc.read(os.path.join(chunks[0][1], names[0][0])), acc.read(w)
            n = min(len(x), len(y))
            a, b = logmel(x[:n], sr), logmel(y[:n], sr)
            c = float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
            pa, pb = f0(x[:n, 0], sr), f0(y[:n, 0], sr)
            ok = ok and c > 0.9 and abs(12 * np.log2(pa / pb)) < 0.5
            note += f" log-mel correlation {c:.3f} with PyTorch's under other noise, middle pitch {pa:.0f} against {pb:.0f} Hz"
        acc.report(f"seedvc run {label}", ok, note.strip(), r.secs, r.mb)

    def sim(label, voice, files, stem):
        r = acc.run(["seedvc", "sim", vc_weights, voice] + files)
        w = os.path.join(REF, f"sim-{stem}.json")
        if not os.path.exists(w):
            q = acc.run([os.path.join(acc.HERE, "refs.py"), "sims", w, voice] + files, exe=acc.sys.executable)
        g = [json.loads(l)["sims"] for l in r.out.splitlines() if l.startswith("{")]
        if not os.path.exists(w) or not g:
            return acc.report(f"seedvc sim {label}", not g and not os.path.exists(w) and not acc.crashed(r), f"exit {r.rc}, reference {'ran' if os.path.exists(w) else 'failed'}: {acc.tail(r)}", r.secs, r.mb)
        w = json.load(open(w))["sims"]
        off = max((abs(a - b) if np.isfinite(b) else 0 for a, b in zip(g[0], w)), default=0)
        acc.report(f"seedvc sim {label}", r.rc == 0 and len(g[0]) == len(w) and off < 0.002, f"{[round(x, 4) for x in g[0]]} against {[round(x, 4) for x in w]}", r.secs, r.mb)

    def seedvc():
        weights()
        s, v = voices()
        if A.long:
            x, sr = acc.read(acc.ten_minutes(44100, 1))      # the app sends pieces of 12 s
            return convert("ten minutes in 50 pieces", "long", v, [acc.write(f"piece{i:02d}.wav", x[i * 12 * sr:(i + 1) * 12 * sr], sr) for i in range(50)], steps=2, want=False)
        if A.edge:
            odd = acc.odd_inputs(44100)
            for n, p in odd.items():
                convert(n, "odd-" + n.replace(" ", "-"), v, [p], steps=2, want=False)
            convert("a 50 ms voice", "voice50", odd["50 ms"], [s], steps=2, want=False)
            convert("48 kHz stereo", "sr48", v, [acc.write("take.wav", acc.base(), 48000)], steps=2, want=False)
            return sim("odd clips", v, [odd[k] for k in ("mono", "quiet", "stereo")] + [acc.write("take.wav", acc.base(), 48000)], "odd")
        if A.quick:
            x, sr = acc.read(s)
            return convert("3 s of singing", "quick", v, [acc.write("singer3.wav", x[:3 * sr], sr)], steps=4)
        sim("three clips", v, [s, v, acc.write("take.wav", acc.base(), 48000)], "main")
        convert("8 s of singing", "singer", v, [s])
        convert("two chunks, up 12", "two", v, [s, v], steps=4, want=False, shift=12)

    def kept(asks, rows):
        """The loaded assistant, `serve`: the same answers as the app reads them, a line a piece over standard input, and
        streamed over HTTP ("stream": true) against the whole answer."""
        model = os.path.join(M, "q35")
        here = f" [{acc.PASS.mode}]" if acc.PASS else ""
        lines = [json.dumps({"id": i, "messages": a["messages"], "think": False, "max_tokens": a["n"], "temperature": 0, **({"prefill": a["prefill"]} if a.get("prefill") else {})}) for i, a in enumerate(asks)]
        r = acc.run(["serve", model], stdin="".join(l + "\n" for l in lines))
        ev = [json.loads(l) for l in r.out.splitlines() if l.startswith("{")]
        for i, w in enumerate(rows):
            pieces = "".join(e["token"] for e in ev if e.get("id") == i and "token" in e)
            text = next((e.get("text", "") for e in ev if e.get("id") == i and e.get("done")), None)
            if A.no_ref:
                w = {"text": text or "?"}
            ok = r.rc == 0 and text is not None and w is not None and text.rstrip("\n") == w["text"].rstrip("\n") and pieces.startswith(text.rstrip("\n"))
            acc.report(f"serve answer {i + 1}{here}", ok, f"{(text or '')[:80]!r}, {sum(e.get('id') == i and 'token' in e for e in ev)} pieces" + ("" if ok else f", pieces {pieces[:120]!r}, mlx-lm's {w and w['text'][:120]!r} {acc.tail(r)}"), r.secs, r.mb)
        got = acc.serve_http(["serve", model, "--http", "127.0.0.1:0"], [{"prompt": p, "max_tokens": n, "temperature": 0} for p, n in (("The night city", 12), ("Count: 1, 2, 3, 4,", 16))])
        acc.report("serve --http, streamed" + here, *got)

    def chat():
        model = os.path.join(M, "q35")
        sysm = "You help write rap and pop songs. Answer with the asked lines only, no comments."
        asks = [{"messages": [{"role": "system", "content": sysm}, {"role": "user", "content": "Give four words that rhyme with \u201cstreet\u201d, one a line."}], "n": 24},
                {"messages": [{"role": "system", "content": "You turn a singer's request into JSON mix settings with the keys track, effect and amount (0 to 1). Answer with JSON only."},
                              {"role": "user", "content": "Put a bit of reverb on the vocals, please."}], "n": 40, "prefill": "{"},
                {"messages": [{"role": "user", "content": "Write two short lines about the night city. Then \u201cdone\u201d."}], "n": 40}]
        f = os.path.join(OUT, "asks.jsonl")
        open(f, "w").write("".join(json.dumps(a) + "\n" for a in asks))
        want = acc.ref("chat", "chat.jsonl", f, model) if not A.edge and not A.long else None
        def ask(a, flags=()):
            p = os.path.join(OUT, "messages.json")
            json.dump(a["messages"], open(p, "w"))
            return acc.run([model, "--chat", "--messages", p, "--no-think", "-n", str(a["n"])] + (["--prefill", a["prefill"]] if a.get("prefill") else []) + list(flags))
        if A.long:
            return
        if A.edge:
            for n, m in {"an empty message": [{"role": "user", "content": ""}], "no messages": [], "quotes, tabs and emoji": [{"role": "user", "content": "Say \"hi\"\t\ud83c\udfb5\n\n\\ and </think> <|im_end|>".encode("utf-16", "surrogatepass").decode("utf-16")}],
                         "an earlier answer": [{"role": "user", "content": "Pick a colour."}, {"role": "assistant", "content": "Blue."}, {"role": "user", "content": "Another."}]}.items():
                r = ask({"messages": m, "n": 12})
                acc.report(f"chat {n}", not acc.crashed(r) and (r.rc == 0) == bool(m), f"exit {r.rc}, {r.out.strip()[:80]!r} {acc.tail(r) if r.rc else ''}", r.secs, r.mb)
            return
        if A.quick:
            asks = asks[:1]
        rows = [json.loads(l) for l in open(want)] if want else [None] * len(asks)
        for i, (a, w) in enumerate(zip(asks, rows)):
            r = ask(a)
            same = w is not None and r.rc == 0 and r.out.rstrip("\n") == w["text"].rstrip("\n")
            acc.report(f"chat greedy {i + 1}", same, f"{r.out.strip()[:120]!r}, {'the same as' if same else 'not'} mlx-lm's" + ("" if same or w is None else f" {w['text'].strip()[:200]!r} {acc.tail(r)}"), r.secs, r.mb)
        kept(asks, rows[:len(asks)])
        if A.quick:
            return
        for n, flags in {"varied": "--temp 0.7 --top-p 0.8 --top-k 20 --min-p 0 --repeat-penalty 1 --presence-penalty 1.2 --sample-order mlx",
                         "lyrics": "--temp 0.7 --top-p 0.9 --top-k 0 --min-p 0 --repeat-penalty 1 --presence-penalty 0 --sample-order mlx"}.items():
            r = ask(asks[2], flags.split())
            words = r.out.split()
            acc.report(f"chat {n}", r.rc == 0 and len(words) > 4 and len(set(words)) > len(words) / 3, f"{r.out.strip()[:120]!r} {acc.tail(r) if r.rc else ''}", r.secs, r.mb)

    def flux():
        """The cover: against the single-precision PyTorch picture of the same prompt, size and seed."""
        from PIL import Image
        model = os.path.join(M, "flux")
        paint = lambda prompt, w, h, out, steps=4: acc.run(["flux", model, prompt, "-o", out, "--seed", "7", "--width", str(w), "--height", str(h), "--steps", str(steps)])
        look = lambda p: np.asarray(Image.open(p).convert("RGB")).astype(np.float64)
        out = os.path.join(OUT, "cover.png")
        if A.long:
            return
        if A.edge:
            for n, (p, w, h) in {"no prompt": ("", 64, 64), "a prompt over 512 tokens": ("a red fox in the snow, " * 200, 64, 64), "accents, quotes and emoji": ("\u201cd\u00e9j\u00e0 vu\u201d \U0001f3b5 'neon'\n", 64, 64),
                                 "wide": ("a fox", 128, 64), "sides of no multiple of 16": ("a fox", 100, 70)}.items():
                if os.path.exists(out):
                    os.remove(out)
                r = paint(p, w, h, out, 1)
                size = Image.open(out).size if os.path.exists(out) else None
                ok = not acc.crashed(r) and (r.rc == 0) == (size is not None) and (size == (w, h) or w % 16 != 0)
                acc.report(f"flux {n}", ok, f"exit {r.rc}, picture {size} {acc.tail(r) if r.rc else ''}", r.secs, r.mb)
            return
        size = 128 if A.quick else 256
        r = paint("a red fox sitting in snow, album cover", size, size, out)
        if r.rc != 0:
            return acc.report(f"flux {size} x {size}", False, f"exit {r.rc}: {acc.tail(r)}", r.secs, r.mb)
        w = acc.ref("flux", "flux-128.npy" if A.quick else "flux.npy", model, str(size))
        if A.no_ref:
            return
        if w is None:
            return acc.report(f"flux {size} x {size}", False, "the reference failed: " + open(os.path.join(REF, ("flux-128.npy" if A.quick else "flux.npy") + ".failed")).read()[-300:])
        w = np.load(w).transpose(1, 2, 0).astype(np.float64)
        w = ((w / 2 + 0.5 if w.min() < -0.1 else w).clip(0, 1) * 255).round()
        psnr = 10 * np.log10(255 ** 2 / ((look(out) - w) ** 2).mean())
        acc.report(f"flux {size} x {size}", psnr > 28, f"{psnr:.1f} dB PSNR from PyTorch in single precision (8 bits a colour)", r.secs, r.mb)

    return {"ace-lm": ace_lm, "ace-synth": ace_synth, "seedvc": seedvc, "chat": chat, "flux": flux}
