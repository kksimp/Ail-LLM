# Reads the stems the finished ~/ail-train-work/music-demucs run left; writes nothing. Is the low bass SNR a near-silent stem?
# Usage: ~/Documents/Projects/music/engine/.venv-llm/bin/python bass-level.py [~/ail-train-work/music-demucs]
import os, sys, wave
import numpy as np
root = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/ail-train-work/music-demucs")
def rd(p):
    with wave.open(p) as r:
        if r.getsampwidth() != 2: raise ValueError(f"{p}: not 16-bit")
        return np.frombuffer(r.readframes(r.getnframes()), "<i2").reshape(-1, r.getnchannels()) / 32768.0
def db(x): return 20 * np.log10(max(float(np.sqrt((x ** 2).mean())), 1e-9))
print("levels in dBFS; one 16-bit step is 3.05e-05; two 16-bit files differ by about -98 dBFS from rounding alone")
for song, secs in (("song441_20s", 20), ("song441", 20), ("song441", None)):
    dirs = {"ail": f"{root}/ail-{song}", "mlx16": f"{root}/mlx-default-{song}/{song}", "mlx32": f"{root}/mlx-fp32-{song}/{song}"}
    print(f"## {song}, {'first %d s' % secs if secs else 'whole song'}")
    for s in ("drums", "bass", "other", "vocals"):
        x = {}
        for k, d in dirs.items():
            try: x[k] = rd(f"{d}/{s}.wav")[: secs * 44100 if secs else None]
            except (OSError, EOFError, ValueError, wave.Error) as e: print(f"  {s} {k}: {e}")
        for a, b in (("ail", "mlx16"), ("ail", "mlx32"), ("mlx16", "mlx32")):
            if a in x and b in x:
                n = min(len(x[a]), len(x[b])); e = x[a][:n] - x[b][:n]
                print(f"  {s:6s} {a} vs {b}: stem {db(x[b][:n]):6.1f}  error {db(e):6.1f}  SNR {db(x[b][:n]) - db(e):5.1f}  max error {abs(e).max() * 32768:.0f} steps")
