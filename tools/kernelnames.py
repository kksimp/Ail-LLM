#!/usr/bin/env python3
"""Fails when a kernel or a function of it is written twice in one source text.

A Mac's Metal compiler refuses such a text ("redefinition of ..."), and every model of the plan then runs on the CPU; the
translation for CUDA and Vulkan takes it. A name may stand in both branches of an `#if`, and a function may have several
argument lists.

    tools/kernelnames.py          run by `./run.sh parcheck`
    tools/kernelnames.py --test   checks the checker
"""
import re
import sys
from pathlib import Path

HEAD = re.compile(r"^\s*(?:template\s*<[^>]*>\s*)?(?:(?:inline|static|kernel|constexpr)\s+)*[A-Za-z_]\w*\s+(\w+)\s*\(([^;{]*?)\)\s*\\?\{", re.M | re.S)
NOT = {"if", "for", "while", "switch", "return", "else"}


def twice(text):
    """(line, name, first line) of each definition that `text` has before outside other branches of an `#if`."""
    marks, path, n = [], [], 0
    for i, l in enumerate(text.split("\n")):
        w = re.match(r"\s*#\s*(ifdef|ifndef|if|elif|else|endif)\b", l)
        if w:
            k = w.group(1)
            if k.startswith("if"):
                n += 1
                path.append((n, 0))
            elif k == "endif" and path:
                path.pop()
            elif path:
                path[-1] = (path[-1][0], path[-1][1] + 1)
        marks.append(tuple(path))
    seen, out = {}, []
    for m in HEAD.finditer(text):
        name = m.group(1)
        if name in NOT or m.group(0).split()[0] in NOT:
            continue
        line = text[: m.start(1)].count("\n")
        args = "kernel" if re.search(r"\bkernel\b", m.group(0)) else re.sub(r"\s+", " ", m.group(2))
        for first, at in seen.get((name, args), []):
            other = any(a[0] == b[0] and a[1] != b[1] for a, b in zip(at, marks[line]))
            if not other:
                out.append((line, name, first))
                break
        seen.setdefault((name, args), []).append((line, marks[line]))
    return out


def test():
    k = "kernel void a(int x) \\{\n}\n"
    cases = [(k, 0), (k + k, 1), ("#ifdef Q\n" + k + "#else\n" + k + "#endif\n", 0), ("#ifdef Q\n" + k + "#endif\n" + k, 1),
             ("float f(int x) { return x; }\nfloat f(float x) { return x; }\n", 0), ("float f(int x) { return x; }\n" * 2, 1)]
    for body, want in cases:
        got = twice(body)
        if len(got) != want:
            sys.exit(f"kernelnames --test: {body!r}: {len(got)} found, {want} expected")
    print(f"kernelnames --test: {len(cases)} cases right")


def main():
    if sys.argv[1:] == ["--test"]:
        return test()
    bad = 0
    for f in sorted(Path("src").rglob("*.ail")):
        s = f.read_text()
        for m in re.finditer(r'"""(.*?)"""', s, re.S):
            at = s[: m.start(1)].count("\n") + 1
            for line, name, first in twice(m.group(1)):
                print(f"{f}:{at + line}: {name} is defined before in the same text, at line {at + first}", file=sys.stderr)
                bad += 1
    if bad:
        sys.exit("kernelnames: a Mac refuses a kernel text that defines a name twice")
    print("kernelnames: no kernel text defines a name twice")


main()
