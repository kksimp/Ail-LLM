"""Reference for `ail-llm fa-serve`: the music engine's fine aligner (engine/fa.py
align_window, torchaudio's WAV2VEC2_ASR_BASE_960H) over the windows of a timing file.

  python ref.py VOCALS.wav WORDS.json OUT.jsonl [--emit K DIR]

Writes one line per window: {"ws", "we", "words": [letters...], "placed": [[k, s, e, ctc], ...]},
the requests and answers of the fa-serve protocol. --emit K DIR also writes window K's
log-softmax emission (frames x 29 singles) to DIR/em.f32 and its 16 kHz segment to DIR/seg.f32.
Measurement only: needs torch, torchaudio and numpy.
"""
import json, re, sys
import numpy as np
import torch, torchaudio
import torchaudio.functional as F

PAD = 0.6


def load_vocals(path):
    import wave
    with wave.open(path) as w:
        sr, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
        a = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16 if sw == 2 else np.int32)
    a = a.astype(np.float32).reshape(-1, ch).mean(1) / (32768.0 if sw == 2 else 2 ** 31)
    return torchaudio.functional.resample(torch.from_numpy(a), sr, 16000), 16000


def clean(word):
    return re.sub(r"[^A-Z']", "", word.upper())


def align_window(model, lab, audio, sr, ws, we, letters, emit=None):
    keep = [k for k, c in enumerate(letters) if c]
    if not keep or we - ws < 0.3:
        return []
    tokens = []
    for k in keep:
        tokens += [lab[c] for c in letters[k]] + [lab["|"]]
    tokens = tokens[:-1]
    seg = audio[int(ws * sr):int(we * sr)]
    with torch.inference_mode():
        em, _ = model(seg.unsqueeze(0))
        em = torch.log_softmax(em, dim=-1)
    if emit:
        em[0].numpy().astype("<f4").tofile(emit + "/em.f32")
        seg.numpy().astype("<f4").tofile(emit + "/seg.f32")
    frames = em.shape[1]
    if frames < len(tokens) + 2:
        return []
    try:
        ali, scores = F.forced_align(em, torch.tensor([tokens], dtype=torch.int32), blank=0)
    except Exception:
        return []
    spans = F.merge_tokens(ali[0], scores[0].exp())
    sec = (we - ws) / frames
    letters_sp = [s for s in spans if s.token != lab["|"]]
    out, pos = [], 0
    for k in keep:
        n_ch = len(letters[k])
        chunk = letters_sp[pos:pos + n_ch]
        pos += n_ch
        if len(chunk) != n_ch:
            break
        sc = [float(c.score) for c in chunk]
        out.append([k, round(ws + chunk[0].start * sec, 3), round(ws + chunk[-1].end * sec, 3),
                    round(sum(sc) / len(sc), 3)])
    return out


def main():
    vocals, words_path, out_path = sys.argv[1:4]
    emit_k, emit_dir = -1, None
    if "--emit" in sys.argv:
        i = sys.argv.index("--emit")
        emit_k, emit_dir = int(sys.argv[i + 1]), sys.argv[i + 2]
    torch.set_num_threads(4)
    words = json.load(open(words_path))["words"]
    bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
    model = bundle.get_model().eval()
    lab = {c: i for i, c in enumerate(bundle.get_labels())}
    audio, sr = load_vocals(vocals)
    total = len(audio) / sr
    by_line = {}
    for i, w in enumerate(words):
        if not (w.get("adlib") or w.get("extra") or w.get("skipped")):
            by_line.setdefault(w["line"], []).append(i)
    lines = sorted(by_line)
    with open(out_path, "w") as f:
        for n, li in enumerate(lines):
            idx = by_line[li]
            prev_end = words[by_line[lines[n - 1]][-1]]["end"] if n > 0 else 0.0
            next_start = words[by_line[lines[n + 1]][0]]["start"] if n + 1 < len(lines) else total
            ws = max(0.0, words[idx[0]]["start"] - PAD, (prev_end + words[idx[0]]["start"]) / 2 - 0.15)
            we = min(total, words[idx[-1]]["end"] + PAD, (words[idx[-1]]["end"] + next_start) / 2 + 0.15)
            letters = [clean(words[i]["word"]) for i in idx]
            placed = align_window(model, lab, audio, sr, ws, we, letters, emit_dir if n == emit_k else None)
            f.write(json.dumps({"ws": ws, "we": we, "words": letters, "placed": placed}) + "\n")
    print(json.dumps({"total": total, "windows": len(lines)}))


if __name__ == "__main__":
    main()
