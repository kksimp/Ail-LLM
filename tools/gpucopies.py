#!/usr/bin/env python3
"""Fails when several tasks may write one GPU device's buffers at once.

On CUDA and Vulkan one task at a time copies to a device (std.gpu.58): the copies share the device's staging memory, and
copies made at once damage each other without an error. Every task started in src (`spawn`, `... par for`) is looked at:
starting a function that takes a GPU device, a buffer or a struct with one as a field is an error, as is a copy written in
the loop itself. Structs further out (a whole model) are not followed: the CPU's loops take them too. Parallel copies go through `q35_put_cuts` (src/llm/gq35.ail), which copies from one task on those devices.

    tools/gpucopies.py          run by `./run.sh parcheck`
    tools/gpucopies.py --test   checks the checker
"""
import re
import sys
from pathlib import Path

# The only function that may be started with a buffer: `q35_put_cuts` starts it on Metal only.
ALLOWED = {"q35_copy_part"}
FN = re.compile(r"^(?:pub )?fn (?:(\w+)\.)?(\w+)(?:\[[^\]]*\])?\(")
STRUCT = re.compile(r"^(?:pub )?struct (\w+)")
COPIES = re.compile(r"\.(?:put_range|write_f32|write_i32|write_f64|upload_range)\(")


def strip(line):
    """The line without its comment; text in quotes is kept."""
    return "" if line.lstrip().startswith("#") else line


def words(text):
    """The words of `text`; `gpu.Buffer` is one."""
    return set(re.findall(r"gpu\.\w+|\w+", text))


def find(files):
    """(file, line number, text, why) of each parallel use of a device. `files` maps names to sources."""
    lines = {f: [strip(x) for x in s.split("\n")] for f, s in files.items()}
    structs, fns = {}, {}
    for ls in lines.values():
        for i, l in enumerate(ls):
            if m := STRUCT.match(l):
                for x in ls[i + 1 :]:
                    if x.strip() and not x.startswith(" "):
                        break
                    structs.setdefault(m[1], set()).update(words(x))
            elif m := FN.match(l):
                head, j = l, i
                while head.count("(") > head.count(")") and j + 1 < len(ls):
                    j += 1
                    head += " " + ls[j]
                fns.setdefault(m[2], []).append(words(head[m.end() :]) | {m[1]})
    gpu = {"gpu.Device", "gpu.Buffer"}
    gpu |= {s for s, t in structs.items() if t & gpu}
    bad = []
    for f, ls in lines.items():
        for i, l in enumerate(ls):
            if re.search(r"\bspawn\b", l):
                body = l.split("spawn", 1)[1]
            elif re.search(r"\bpar for\b", l):
                body = l
                # A statement loop: its body is the lines indented below it.
                pad = len(l) - len(l.lstrip())
                j = i + 1
                while l.lstrip().startswith("par for") and j < len(ls) and (not ls[j].strip() or len(ls[j]) - len(ls[j].lstrip()) > pad):
                    body += "\n" + ls[j]
                    j += 1
            else:
                continue
            why = ["copies to a buffer"] if COPIES.search(body) else []
            for c in sorted(set(re.findall(r"(\w+)\(", body)) - ALLOWED):
                hit = [t & gpu for t in fns.get(c, [])]
                # A name that other functions off the GPU share can't be told apart.
                if hit and all(hit):
                    why.append(f"{c} takes {', '.join(sorted(hit[0]))}")
            if why:
                bad.append((f, i + 1, l.strip(), "; ".join(why)))
    return bad


def test():
    head = "struct W\n    b gpu.Buffer\n\nfn put(v W, k int) bool\n    true\n\nfn plain(k int) int\n    k\n\n"
    cases = [
        ("    g.add(spawn put(v, k))", 1),
        ("    a := [put(v, k) par for k in 0..4]", 1),
        ("    par for k in 0..4\n        b.put_range(k, d, 0, 1)", 1),
        ("    a := [plain(k) par for k in 0..4]\n    b.put_range(0, d, 0, 1)", 0),
        ("    g.add(spawn plain(k))", 0),
        ("    # g.add(spawn put(v, k))", 0),
    ]
    for body, want in cases:
        got = find({"t.ail": head + "fn run()\n" + body + "\n"})
        if len(got) != want:
            sys.exit(f"gpucopies --test: {body!r}: {len(got)} found, {want} expected")
    print(f"gpucopies --test: {len(cases)} cases right")


if __name__ == "__main__":
    if sys.argv[1:] == ["--test"]:
        test()
        sys.exit()
    root = Path(__file__).resolve().parent.parent
    bad = find({str(p.relative_to(root)): p.read_text() for p in sorted((root / "src").rglob("*.ail"))})
    for f, n, l, why in bad:
        print(f"{f}:{n}: {why}: {l}", file=sys.stderr)
    if bad:
        sys.exit("gpucopies: several tasks may write one GPU's buffers (std.gpu.58); copy through q35_put_cuts")
    print("gpucopies: no two tasks write a GPU's buffers at once")
