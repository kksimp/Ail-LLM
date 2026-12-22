# cmp.py REF.jsonl MAIN.json NEW.json: word times and ctc of NEW against MAIN and torchaudio's REF. Prints one line.
# Then a line for each word whose time is not MAIN's or not REF's. Exit 0 when every time is the same as both, 1 when some
# moved, 2 when a file is short.
import json, sys
def rows(p, skip_ready):
    out = []
    for l in open(p):
        if l.strip():
            j = json.loads(l)
            if skip_ready and "ready" in j: continue
            out.append(j["placed"])
    return out
ref, main, new = rows(sys.argv[1], False), rows(sys.argv[2], True), rows(sys.argv[3], True)
if not (len(ref) == len(main) == len(new)):
    print(f"windows differ: torch {len(ref)}, main {len(main)}, this {len(new)}"); sys.exit(2)
def diff(a, b):
    n = moved = ctc = 0; worst = cmax = 0.0; lines = []
    for w, (x, y) in enumerate(zip(a, b)):
        if [p[0] for p in x] != [p[0] for p in y]:
            moved += 1; lines.append(f"window {w+1}: words placed differ ({len(x)} and {len(y)})"); continue
        for p, q in zip(x, y):
            n += 1; dt = max(abs(p[1]-q[1]), abs(p[2]-q[2])); dc = abs(p[3]-q[3])
            worst = max(worst, dt); cmax = max(cmax, dc)
            if dc > 0.0005: ctc += 1
            if dt > 0.0005: moved += 1; lines.append(f"window {w+1} word {p[0]}: {p[1]}-{p[2]} -> {q[1]}-{q[2]} ({dt*1000:.0f} ms)")
    return n, moved, worst, ctc, cmax, lines
bad = 0; text = []; more = []
for name, a in (("main", main), ("torch", ref)):
    n, moved, worst, ctc, cmax, lines = diff(a, new)
    if n == 0: bad = 1
    text.append(f"vs {name}: {moved} of {n} word times moved (largest {worst*1000:.0f} ms), {ctc} ctc differ (largest {cmax:.3f})")
    if moved: bad = 1; more += [f"    vs {name} {l}" for l in lines]
print("; ".join(text)); print("\n".join(more), end="\n" if more else "")
sys.exit(bad)
