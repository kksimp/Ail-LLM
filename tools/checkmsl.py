#!/usr/bin/env python3
"""Type-checks every Metal kernel text of src with clang, on a machine that has no Metal compiler.

The translation that CUDA and Vulkan take (std.gpu.msl) accepts more than Apple's compiler: a name defined twice, a pointer of the
wrong memory, `max` of a float and a half. On a Mac one such line refuses the whole text, and its models run on the CPU without a
word. This puts each text together as `dev.library` and `dev.pipeline` get it, with the values of VALUES for what a model decides,
and checks it against a stand-in for <metal_stdlib> (tools/msl_stub.h) whose halves, vectors and address spaces are real types.
The Mac's compiler has the last word: a cast from one address space to another, for one, passes here and not there.

    tools/checkmsl.py [--keep DIR] [-v] [FILE.ail ...]    run by `./run.sh parcheck`; --keep writes the texts to DIR
    tools/checkmsl.py --test                              checks the checker
"""
import itertools
import os
import platform
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STUB = Path(__file__).resolve().parent / "msl_stub.h"

# What a model, a device or a setting decides, by the name it has in a text's expression: the first value is the usual one. Every
# other value is tried once with the rest at their first; a text with up to 48 combinations has them all.
VALUES = {
    "dev.spirv()": [False],
    # Heads, lanes and tokens.
    "hd": [64, 32, 128], "c.hd": [64, 32, 128], "m.cfg.hd": [64, 32, 128], "m.cfg.n_heads": [4, 2, 8], "m.cfg.n_kv": [2],
    "nq": [2, 1, 4], "c.n_heads": [4], "c.n_kv": [2], "g.hk": [64, 32], "g0.hk": [64, 32], "g.hh": [1], "g.nv": [4, 8], "g.nk": [4, 2],
    "tm": [256], "att": [16, 8], "fl": [True, False], "fast": [True], "simd": [True, False], "grows": [4, 1], "win": [0, 512],
    "ggem.ail:n": [1, 2, 4], "ghyb_attp.ail:n": [1, 2, 4], "ghyb_attp.ail:b": [1], "ghyb_attx.ail:n": [4, 2], "ghyb_ds4.ail:n": [1, 2, 4], "ghyb_dsa.ail:n": [1, 2, 4],
    "ghyb_ink.ail:n": [1, 2, 4], "ghyb_mm3.ail:n": [1, 2, 4], "ghyb_q4x.ail:n": [1, 2, 4], "gkprod.ail:n": [2, 4], "gkprod.ail:f": [6, 8],
    "kv32": [False, True], "c.kv32": [False, True], "m.cfg.kv32": [False, True], "single": [False, True], "wide32": [False, True], "loops": [False, True],
    "gates": [False, True], "c.noncausal": [False, True],
    "qg": [0, 256], "hyb_qk_odd(m)": [False, True], "ghyb.ail:k": [4, 3], "ghyb.ail:p": [1, 4], "ghyb.ail:q": [1, 4], "taps": [3, 2],
    "ghyb_q4x.ail:p": [1, 2], "parts": [1, 3],
    "ghyb_attp.ail:gate": ["1.0f", "(1.0f + exp(-(g)))"], "ghyb_attp.ail:kv": ["", "#define HY_KV float\n#define HY_KV4 float4\n"],
    # The parts of one kind.
    "r.hs": [64, 32], "r.v7": [True, False], "d.ihd": [64, 32], "d.idim": [64, 32], "m.mal": ["none", "some"], "none": ["none"],
    "hy4f_of(m)": ["none", "some"], "dsa_sinks(m)": [0, 1], "dsa_single(m)": [False, True], "s.hc": [4], "g.hc": [4], "hc": [4, 2], "ns": [4],
    "o.h": [2], "o.r": [4], "o.p": [4], "o.n": [2], "o.na": [2], "rd": [32], "ghyb_nemo.ail:p": [1, 2],
    "hyb_gdn_tiled(g)": [False, True], "g.tiled": [False, True], "form": ["", "((v) * (1.0f - (a)))"], "g.l2": [0.0, 1.0], "eps": [0.00001],
    "g.sig": [False, True], "fbits(l2)": [925353388],
    "e[0]": ["", "#define Q35_PRE 1\n"], "e[2]": ["=Q35_SIMD_MSL", "=Q35_PRE_MSL", "=Q35_MSL"],
    "num": ["half", "float"], "patt": ["fl", "pass"],
    "fmt": [3, 2], "nt": [1, 2], "nr[i]": [2, 4], "xt": ["half", "float"], "sg": [16, 8], "sgs": [16, 8], "kv16": [True, False],
    "lean": [False, True], "norm": [0, 1],
    # The music, speech and picture models.
    "bm": [32, 64], "bn": [32, 16], "wm": [2, 4], "wf": [0, 1, 2], "pf": [0, 1], "fbk": [32], "ws": [""], "bk": [32], "wino_simd.ail:f": [0, 1],
    'knob.contains("half")': [False, True], 'knob.contains("pf")': [False, True], 'knob.contains("ftr1")': [False, True],
    "kv_half": [False, True], "hid_half": [False, True], 'dmp_num(knob, "pan", 4)': [4], "tr": [2], "nb": [2, 4],
    "ty": ["half", "float"], "half": [False, True], "xh": [False, True], "qh": [False, True], "half_v": [False, True],
    "flux_gk.ail:half": [0, 1], "packed_gpu.ail:ni": [4], "nj": [4], "wt": [0, 1], "pconv_gpu.ail:m": [32], "pconv_gpu.ail:n": [32], "plain": [False, True],
    "th": [32], "al": ["packed_"], "whisper_gpu_mul.ail:g": [0, 1], "whisper_gpu_mul.ail:n": [1, 2], "whisper_gpu_mul.ail:r": [2, 4],
    "whisper_gpu_mul.ail:pk": [0, 1], "whisper_gpu_mul.ail:tm": [32], "tn": [32],
}


class Unknown(Exception):
    """A name without a value here."""


# ---- AIL ----

TOKEN = re.compile(r'\s*(?:(\d+\.\d+|\d+)|([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)|(==|!=|<=|>=|[-+*/%()<>,\[\]|&])|(")|([?]))')


def unquote(text, i, end):
    """The parts of the AIL string that starts at `i`: plain text, and the expressions in its braces; and where it ends."""
    parts, now = [], []
    while not text.startswith(end, i):
        c = text[i]
        if c == "\\":
            n = text[i + 1]
            now.append({"n": "\n", "t": "\t", "\n": ""}.get(n, n))
            i += 2
        elif c == "{":
            depth, j, quote = 1, i + 1, False
            while depth:
                d = text[j]
                if d == '"':
                    quote = not quote
                elif not quote:
                    depth += (d == "{") - (d == "}")
                j += 1
            parts += ["".join(now), (text[i + 1 : j - 1],)]
            now, i = [], j
        else:
            now.append(c)
            i += 1
    parts.append("".join(now))
    return parts, i + len(end)


class Source:
    """The constants and the functions of `src` that texts are made of."""

    def __init__(self, files):
        self.consts, self.fns, self.files, self.values, self.file = {}, {}, {}, VALUES, ""
        for path in files:
            text = path.read_text()
            self.files[path] = text
            for m in re.finditer(r'^(?:pub )?([A-Z]\w*) := (?:("""|")|(-?\d+)$)', text, re.M):
                if m.group(2):
                    self.consts.setdefault(m.group(1), unquote(text, m.end(2), m.group(2))[0])
                else:
                    self.consts.setdefault(m.group(1), int(m.group(3)))
            for m in re.finditer(r"^(?:pub )?fn (\w+)\((.*?)\) str\n((?:    .*\n|\n)+)", text, re.M):
                names = [p.split()[0] for p in re.split(r",\s*", m.group(2)) if p.strip()]
                self.fns.setdefault(m.group(1), (names, m.group(3)))


class Scope:
    """Names and their values: arguments, the lines `name := expression` above a place, and VALUES. `asked` gathers those of VALUES."""

    def __init__(self, src, lines, given, chosen, asked):
        self.src, self.lines, self.given, self.chosen, self.asked = src, lines, given, chosen, asked

    def get(self, name):
        if name in ("true", "false"):
            return name == "true"
        if name in self.given:
            return self.given[name]
        if name in self.src.consts:
            v = self.src.consts[name]
            return v if isinstance(v, int) else self.text(v)
        for i in range(len(self.lines) - 1, -1, -1):
            m = re.match(rf"\s*(?:mut )?{re.escape(name)} := (.+)$", self.lines[i])
            if m and name not in self.src.values and f"{self.src.file}:{name}" not in self.src.values:
                try:
                    return Scope(self.src, self.lines[:i], self.given, self.chosen, self.asked).value(m.group(1))
                except Unknown:
                    raise Unknown(f"{name}` or for `{m.group(1)}") from None
        return self.ask(name)

    def ask(self, name):
        # A name has one meaning in all files, or `FILE:name` its own there.
        values = self.src.values.get(f"{self.src.file}:{name}", self.src.values.get(name))
        if values is None:
            raise Unknown(name)
        self.asked.setdefault(name, values)
        v = self.chosen.get(name, values[0])
        # `=NAME`: that constant.
        return self.get(v[1:]) if isinstance(v, str) and v.startswith("=") else v

    def text(self, parts):
        return "".join(p if isinstance(p, str) else show(self.value(p[0])) for p in parts)

    def value(self, code):
        p = Parser(self, code)
        v = p.choice()
        if code[p.i :].strip():
            raise Unknown(code.strip())
        return v


def show(v):
    return str(v).lower() if isinstance(v, bool) else str(v)


class Parser:
    def __init__(self, scope, code):
        self.s, self.code, self.i = scope, code, 0

    def peek(self):
        m = TOKEN.match(self.code, self.i)
        return m.group(0).strip() if m else ""

    def take(self, want=None):
        m = TOKEN.match(self.code, self.i)
        if not m or want is not None and m.group(0).strip() != want:
            raise Unknown(self.code.strip())
        self.i = m.end()
        return m

    def choice(self):
        if self.peek() != "if":
            return self.either()
        # Both branches are worked out, so that their names are known: a value there may choose another text.
        self.take()
        c = self.either()
        self.take("then")
        a = self.choice()
        if self.peek() == "elif":
            self.i = self.code.index("elif", self.i) + 2
        else:
            self.take("else")
        b = self.choice()
        return a if c else b

    def either(self):
        v = self.both()
        while self.peek() == "or":
            self.take()
            w = self.both()
            v = v or w
        return v

    def both(self):
        v = self.compared()
        while self.peek() == "and":
            self.take()
            w = self.compared()
            v = v and w
        return v

    def compared(self):
        if self.peek() == "not":
            self.take()
            return not self.compared()
        v = self.sum()
        if self.peek() in ("==", "!=", "<", ">", "<=", ">="):
            op = self.take().group(0).strip()
            w = self.sum()
            return {"==": v == w, "!=": v != w, "<": v < w, ">": v > w, "<=": v <= w, ">=": v >= w}[op]
        return v

    def sum(self):
        v = self.product()
        while self.peek() in ("+", "-"):
            v = v + self.product() if self.take().group(0).strip() == "+" else v - self.product()
        return v

    def product(self):
        v = self.one()
        while self.peek() in ("*", "/", "%"):
            op = self.take().group(0).strip()
            w = self.one()
            v = v * w if op == "*" else v // w if op == "/" else v % w
        return v

    def one(self):
        m = self.take()
        num, name, op, quote, _ = m.groups()
        if num:
            v = float(num) if "." in num else int(num)
        elif quote:
            parts, self.i = unquote(self.code, self.i, '"')
            v = self.s.text(parts)
        elif op == "(":
            v = self.choice()
            if self.peek() == "else":
                # A setting that is not given.
                self.take()
                v = self.choice()
            self.take(")")
        elif name and self.code.startswith("(", self.i):
            return self.call(name)
        elif name:
            if self.code.startswith("[", self.i):
                end = self.code.index("]", self.i) + 1
                name, self.i = name + self.code[self.i : end], end
            v = self.s.get(name)
        else:
            raise Unknown(self.code.strip())
        while self.code.startswith((".max(", ".min("), self.i):
            least = self.code[self.i + 1 : self.i + 4]
            self.i += 5
            w = self.choice()
            self.take(")")
            v = max(v, w) if least == "max" else min(v, w)
        return v

    def call(self, name):
        args = []
        start = self.i
        depth = 0
        while True:
            depth += {"(": 1, ")": -1}.get(self.code[self.i], 0)
            self.i += 1
            if not depth:
                break
        whole = name + self.code[start : self.i]
        base, _, last = name.rpartition(".")
        if last in ("max", "min"):
            v, w = self.s.get(base), self.s.value(self.code[start + 1 : self.i - 1])
            return max(v, w) if last == "max" else min(v, w)
        if name == "env.get":
            return None
        if last == "to_str":
            return show(self.s.get(base))
        if last == "replace":
            old, new = (self.s.value(a) for a in pieces(self.code[start + 1 : self.i - 1]))
            return self.s.get(base).replace(old, new)
        # A function written in place: `name := |a int| expression`.
        for i, l in enumerate(self.s.lines):
            m = re.match(rf"\s*{re.escape(name)} := \|(\w+) \w+\| (.+)$", l)
            if m:
                arg = self.s.value(self.code[start + 1 : self.i - 1])
                return Scope(self.s.src, self.s.lines[:i], {**self.s.given, m.group(1): arg}, self.s.chosen, self.s.asked).value(m.group(2))
        if name not in self.s.src.fns:
            return self.s.ask(whole)
        names, body = self.s.src.fns[name]
        for a in pieces(self.code[start + 1 : self.i - 1]):
            # A struct handed on is no value: its fields are, by their names there.
            try:
                args.append(self.s.value(a))
            except Unknown:
                args.append(None)
        lines = [x for x in body.rstrip().split("\n") if x.strip() and not x.strip().startswith("#")]
        given = {n: a for n, a in zip(names, args) if a is not None}
        return Scope(self.s.src, lines[:-1], given, self.s.chosen, self.s.asked).value(lines[-1].strip())


def pieces(code):
    """The arguments of a call."""
    out, depth, quote, at = [], 0, False, 0
    for i, c in enumerate(code):
        if c == '"':
            quote = not quote
        elif not quote:
            depth += (c in "([{") - (c in ")]}")
            if c == "," and depth == 0:
                out.append(code[at:i])
                at = i + 1
    return [x.strip() for x in out + [code[at:]] if x.strip()]


# The plans for NVIDIA's cards: their texts only ever go through the translation for CUDA and Vulkan, and so do those elsewhere that are
# put together from GNV_ constants.
NVIDIA = ("gnv", "gkprod_nv", "gkrows", "ghyb_attq")

CALL = re.compile(r"\b(?:dev|\w+\.dev)\.(library|pipeline)\(")


def texts(src, path):
    """(place, setting, text) of each Metal text that `path` hands to a device."""
    body = src.files[path]
    src.file = path.name
    for m in CALL.finditer(body):
        line_at = body.rfind("\n", 0, m.start()) + 1
        if body[line_at : m.start()].lstrip().startswith("#"):
            continue
        depth, j, quote = 1, m.end(), False
        while depth:
            c = body[j]
            if c == "\\":
                j += 1
            elif c == '"':
                quote = not quote
            elif not quote:
                depth += (c == "(") - (c == ")")
            j += 1
        args = pieces(body[m.end() : j - 1])
        if m.group(1) == "pipeline" and len(args) < 2:
            continue
        # The lines of the function before the call.
        top = max(body.rfind("\nfn ", 0, m.start()), body.rfind("\npub fn ", 0, m.start()), body.rfind("\n@test fn ", 0, m.start()))
        lines = body[top + 1 : line_at].split("\n")
        where = f"{path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}:{body[: m.start()].count(chr(10)) + 1}"
        if "COOP" in args[0] or "coop" in args[0]:
            continue  # NVIDIA's tensor cores only
        if path.name.startswith(NVIDIA) or "GNV_" in args[0] or any(re.match(rf"\s*{re.escape(args[0])} := .*GNV_", l) for l in lines):
            continue
        if "conv.CONV_MSL" in args[0]:
            continue  # AIL's own text
        asked, seen = {}, set()

        def never(t):
            # Kernels for NVIDIA's tensor cores, and the attention for two to four queries a key head with one.
            return "coop_" in t or "#define G3W_NQ 1\n" in t or "#define Q35_ATT " in t and "#define Q35_NQ 1\n" in t

        first = Scope(src, lines, {}, {}, asked).value(args[0])
        if not never(first):
            yield where, {}, first
        seen.add(first)
        # Names that only another setting asks for are found on the way.
        done = set()
        for _ in range(4):
            names = list(asked)
            count = 1
            for n in names:
                count *= len(asked[n])
            if count <= 48:
                sets = [dict(zip(names, c)) for c in itertools.product(*(asked[n] for n in names))]
            else:
                sets = [{n: v} for n in names for v in asked[n]]
            for s in sets:
                k = tuple(sorted((a, str(b)) for a, b in s.items()))
                if k in done:
                    continue
                done.add(k)
                t = Scope(src, lines, {}, s, asked).value(args[0])
                if t not in seen:
                    seen.add(t)
                    if not never(t):
                        yield where, s, t
            if list(asked) == names:
                break


def unnamed(src, path, have):
    """The kernels that `path` asks for by name in a library none of whose texts has them; `have`: the texts of each place."""
    body, out = src.files[path], []
    for m in re.finditer(r'\b(\w+)\.pipeline\(\s*\w+,\s*"(\w+)"', body):
        top = body.rfind("\n}", 0, m.start())
        opened = [x for x in re.finditer(rf"\b{m.group(1)} := (?:\w+\.)?dev\.library\(", body[: m.start()]) if x.start() > top]
        if not opened:
            continue
        line = body[: opened[-1].start()].count("\n") + 1
        made = [t for where, ts in have.items() if where.endswith(f"{path.name}:{line}") for t in ts]
        if made and not any(re.search(rf"\bkernel\s+void\s+{m.group(2)}\s*\(", t) for t in made):
            out.append(f"{path.relative_to(ROOT)}:{body[: m.start()].count(chr(10)) + 1}: error: no kernel `{m.group(2)}` in its library")
    return out


# ---- Metal ----

VEC = r"(?:float|half|int|uint|short|ushort|char|uchar|bool|long|ulong)[234]"
SCALAR = r"(?:float|half|int|uint|short|ushort|char|uchar|bool|long|ulong|size_t)"
SPACE = ("device", "constant", "threadgroup", "thread", "threadgroup_imageblock")


def prepared(clang, text, name):
    """`text` as C++ for the stand-in, or the preprocessor's complaint."""
    text = re.sub(r"#include\s*<metal_\w+>", "", text).replace("using namespace metal;", "").replace("metal::", "")
    done = subprocess.run([clang, "-E", "-x", "c++", "-D__METAL_VERSION__=310", "-Wno-everything", "-"], input=f'#line 1 "{name}"\n{text}\n',
                          text=True, capture_output=True)
    if done.returncode:
        return None, done.stderr
    out = re.sub(r"\[\[[^\[\]]*\]\]", "", done.stdout)
    # Metal's plain `1.0` is a float; C++'s a double.
    out = "\n".join(l if l.startswith("#") else re.sub(r"(?<![\w.])((?:\d+\.\d*|\.\d+)(?:[eE][-+]?\d+)?|\d+[eE][-+]?\d+)(?![\w.])", r"\1f", l) for l in out.split("\n"))
    bad = slots(done.stdout, name) + bare(out, name)
    # C++ has no `float4(a, b)` for a vector.
    out = re.sub(rf"\b({VEC}|packed_{VEC})\s*\(", lambda m: f"make<{m.group(1)}>(", out)
    out = re.sub(r"\b(vec<[^<>]*>)\s*\(", r"make<\1>(", out)
    out = re.sub(rf"\b(u?long|uint|ushort|uchar|half)\(", r"\1(", out)
    # A kernel's own threadgroup memory.
    out = re.sub(r"(^|[;{}])(\s*)threadgroup(\s+\w+\s+\w+\s*[\[;,])", r"\1\2static threadgroup\3", out, flags=re.M)
    return out, bad


PLACES = {"thread_position_in_grid", "thread_position_in_threadgroup", "thread_index_in_threadgroup", "thread_index_in_simdgroup", "threadgroup_position_in_grid",
          "threads_per_grid", "threads_per_threadgroup", "threads_per_simdgroup", "threadgroups_per_grid", "simdgroup_index_in_threadgroup", "simdgroups_per_threadgroup",
          "dispatch_threads_per_threadgroup"}


def slots(text, name):
    """What is wrong with the arguments of the kernels: a buffer's number taken twice or over 30, an unknown place, no attribute."""
    out = ""
    for m in re.finditer(r"\bkernel\s+void\s+(\w+)\s*\(", text):
        depth, j = 1, m.end()
        while depth and j < len(text):
            depth += (text[j] == "(") - (text[j] == ")")
            j += 1
        args = text[m.end() : j - 1]
        taken = re.findall(r"\[\[\s*(buffer|threadgroup)\s*\(\s*(\d+)\s*\)\s*\]\]", args)
        wrong = [f"{k}({n}) twice" for k, n in {x for x in taken if taken.count(x) > 1}]
        wrong += [f"{k}({n}): 30 is the last" for k, n in taken if int(n) > 30]
        wrong += [f"no place `{a}`" for a in re.findall(r"\[\[\s*(\w+)\s*\]\]", args) if a not in PLACES]
        wrong += [f"`{a}` has no place" for a in pieces(re.sub(r"^#.*$", "", args, flags=re.M)) if "[[" not in a]
        out += "".join(f"{name}: error: kernel {m.group(1)}: {w}\n" for w in wrong)
    return out


def bare(text, name):
    """Pointers and references without an address space, which Metal refuses."""
    out, line = "", 0
    for l in text.split("\n"):
        m = re.match(r'#\s*(\d+) "', l)
        if m:
            line = int(m.group(1)) - 1
            continue
        line += 1
        for m in re.finditer(rf"\b((?:\w+\s+){{0,3}})({VEC}|{SCALAR})\s+(const\s+)?[*&]\s*(\w+)", l):
            if not any(w in SPACE for w in m.group(1).split()):
                out += f"{name}:{line}: error: `{m.group(0).strip()}`: no address space\n"
    return out


def check(clang, text, name):
    """The errors of Metal text `text`, or nothing."""
    code, bad = prepared(clang, text, name)
    if code is None:
        return bad
    cmd = [clang, "-x", "c++", "-std=c++17", "-fsyntax-only", "-ferror-limit=8", "-fno-lax-vector-conversions", "-Wno-everything", *(["-march=x86-64-v3"] if platform.machine() in ("x86_64", "AMD64") else []),
           "-fno-caret-diagnostics", "-include", str(STUB), "-"]
    done = subprocess.run(cmd, input=code, text=True, capture_output=True)
    return bad + (done.stderr if done.returncode else "")


# A kernel with `{}` for a line, and lines a Mac refuses (or takes, with False).
KERNEL = """
inline float twice(float x) { return 2.0f * x; }
inline float of(device const float *p, int i) { return p[i]; }
kernel void k(device float *a [[buffer(0)]], device const half4 *b [[buffer(1)]], constant int &n [[buffer(2)]],
              threadgroup float *t [[threadgroup(0)]], uint i [[thread_position_in_grid]], uint sl [[thread_index_in_simdgroup]]) {
    threadgroup half own[8];
    float f = a[i];
    half h = b[i].x;
    BODY
}
"""
CASES = [
    ("a[i] = max(f, 0.0f) + twice(1.0) + float(own[i]);", False),
    ("a[i] = max(f, h);", True),
    ("a[i] = max(f, float(h));", False),
    ("float4 v = b[i];", True),
    ("float4 v = float4(b[i]); a[i] = dot(v, v) + (v * 2.0f).x;", False),
    ("float4 v = float4(b[i].xy, f);", True),
    ("a[i] = of(t, 0);", True),
    ("a[i] = of(a, 0);", False),
    ("device float *p = t;", True),
    ("float *p = a;", True),
    ("thread float *p = &f; *p = 1.0f;", False),
    ("threadgroup half *p = own; p[0] = h; threadgroup float *q = own;", True),
    ("n = 3;", True),
    ("b[i] = half4(h);", True),
    ("a[i] = as_type<float>(h);", True),
    ("a[i] = float(as_type<half2>(f).x) + simd_sum(f);", False),
    ("a[i] = simd_shuffle(f, ushort(sl ^ 1));", False),
    ("a[i] = missing(f);", True),
    ("int j = min(int(i), 3u);", True),
    ("int f = 1;", True),
]


def test(clang):
    """The checker against small kernels."""
    texts = [(KERNEL.replace("BODY", body), want) for body, want in CASES]
    good = KERNEL.replace("BODY", "")
    texts += [(good + good, True), (good.replace("buffer(2)", "buffer(1)"), True), (good.replace("buffer(2)", "buffer(31)"), True),
              (good.replace(" [[buffer(2)]]", ""), True), (good.replace("thread_index_in_simdgroup", "thread_in_simdgroup"), True)]
    wrong = 0
    for text, want in texts:
        out = check(clang, text, "test")
        if bool(out) != want:
            print(f"checkmsl --test: {'not refused' if want else 'refused'}:{text}\n{out}")
            wrong += 1
    print(f"checkmsl --test: {len(texts) - wrong} of {len(texts)} cases right")
    return 1 if wrong else 0


def main():
    args = sys.argv[1:]
    keep = None
    loud = "-v" in args
    args = [a for a in args if a != "-v"]
    if args[:1] == ["--keep"]:
        keep = Path(args[1])
        keep.mkdir(parents=True, exist_ok=True)
        args = args[2:]
    clang = shutil.which("clang++") or shutil.which("clang++-18") or shutil.which("clang")
    if clang is None:
        print("checkmsl: clang++ not found; skipping")
        return 0
    if args[:1] == ["--test"]:
        return test(clang)
    files = sorted((ROOT / "src").rglob("*.ail"))
    src = Source(files)
    jobs, bad = [], 0
    for path in [Path(a).resolve() for a in args] or files:
        try:
            for where, setting, text in texts(src, path):
                jobs.append((where, setting, text))
        except Unknown as e:
            print(f"checkmsl: {path.name}: no value for `{e}`: add it to VALUES")
            bad += 1
    known = {}
    for where, setting, text in jobs:
        known.setdefault(text, (where, setting))
    if keep:
        for i, (text, (where, setting)) in enumerate(known.items()):
            (keep / f"{i:04}.metal").write_text(f"// {where} {setting or ''}\n{text}")
    found = {}
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        for (text, (where, setting)), out in zip(known.items(), pool.map(lambda t: check(clang, t[0], t[1][0].split("/")[-1].replace(":", "+")), known.items())):
            for l in out.split("\n"):
                if "error" in l or l.startswith("fatal"):
                    found.setdefault(l, (where, setting))
    for l, (where, setting) in found.items():
        print(f"{where} {setting or ''}: {l}")
    have = {}
    for where, _, text in jobs:
        have.setdefault(where, []).append(text)
    for path in files:
        for l in unnamed(src, path, have):
            print(l)
            bad += 1
    places = len(have)
    print(f"checkmsl: {len(known)} Metal texts of {places} places, {len(found) + bad} errors")
    return 1 if found or bad else 0


if __name__ == "__main__":
    sys.exit(main())
