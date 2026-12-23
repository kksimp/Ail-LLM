#!/usr/bin/env python3
"""Writes src/llm/pre_data.ail: llama.cpp's pre-tokenizers as data.

    python3 tools/unicode/gen_pre.py [LLAMA_CPP_SRC_DIR]

Reads llama.cpp's src/llama-vocab.cpp and src/unicode.cpp (fetched at LLAMA_TAG
when no directory is given) and writes, for every pre-tokenizer type, its list of
regexes and whether its pieces are byte-encoded; for every `tokenizer.ggml.pre`
name, its type and the options its branch of llama_vocab::impl::load sets; and
which regexes pre.ail splits with a port of llama.cpp's hand-written function.
Nothing is model-specific: the tokenizer code reads these tables only.
"""
import re
import sys
import unicodedata
import urllib.request

LLAMA_TAG = "b13638"


def fetch(src, name):
    if src:
        return open(f"{src}/src/{name}", encoding="utf-8").read()
    url = f"https://raw.githubusercontent.com/ggml-org/llama.cpp/{LLAMA_TAG}/src/{name}"
    return urllib.request.urlopen(url).read().decode("utf-8")


def strip_comments(s):
    out, i, n = [], 0, len(s)
    while i < n:
        if s.startswith("//", i):
            while i < n and s[i] != "\n":
                i += 1
        elif s[i] == '"':
            j = i + 1
            while s[j] != '"':
                j += 2 if s[j] == "\\" else 1
            out.append(s[i:j + 1])
            i = j + 1
        else:
            out.append(s[i])
            i += 1
    return "".join(out)


def c_string(lit):
    """The text of a C string literal (with its quotes)."""
    body, out, i = lit[1:-1], [], 0
    simple = {"n": "\n", "r": "\r", "t": "\t", "\\": "\\", '"': '"', "'": "'", "0": "\0"}
    while i < len(body):
        c = body[i]
        if c != "\\":
            out.append(c)
            i += 1
            continue
        e = body[i + 1]
        if e in simple:
            out.append(simple[e])
            i += 2
        elif e == "u":
            out.append(chr(int(body[i + 2:i + 6], 16)))
            i += 6
        elif e == "U":
            out.append(chr(int(body[i + 2:i + 10], 16)))
            i += 10
        elif e == "x":
            j = i + 2
            while j < len(body) and body[j] in "0123456789abcdefABCDEF":
                j += 1
            out.append(chr(int(body[i + 2:j], 16)))
            i = j
        else:
            raise SystemExit(f"unknown escape \\{e} in {lit}")
    return "".join(out)


LIT = re.compile(r'"(?:[^"\\]|\\.)*"')


def ail_str(s):
    out = []
    for c in s:
        if c == "\\":
            out.append("\\\\")
        elif c == '"':
            out.append('\\"')
        elif c == "{":
            out.append("\\{")
        elif c == "\n":
            out.append("\\n")
        elif c == "\r":
            out.append("\\r")
        elif c == "\t":
            out.append("\\t")
        elif ord(c) < 0x20 or ord(c) == 0x7F:
            out.append("\\u{%x}" % ord(c))
        else:
            out.append(c)
    return '"' + "".join(out) + '"'


# llama.cpp builds its patterns in C++ with a small expression language
# (src/llama-vocab-regex.h). The same expressions are valid Python once the C++ around
# them is taken off, so the classes below give them the same operators and `rx` writes
# each as a regex text for rx.ail.
LETTERS = ("Lu", "Ll", "Lt", "Lmo")
CAT_TEXT = {"space": r"\s", "Lu": r"\p{Lu}", "Ll": r"\p{Ll}", "Lt": r"\p{Lt}", "Lmo": r"\p{Lm}\p{Lo}", "M": r"\p{M}", "N": r"\p{N}",
            "P": r"\p{P}", "S": r"\p{S}", "digit": r"\d"}


def unit(c, inside):
    ch = chr(c)
    if ch in "\n\r\t":
        return {"\n": "\\n", "\r": "\\r", "\t": "\\t"}[ch]
    if ch in ("\\]-^[" if inside else "\\.^$*+?()[]{}|"):
        return "\\" + ch
    # A mark, a format character or an unassigned one is unreadable in the source.
    if c >= 128 and unicodedata.category(ch)[0] not in "LNPS":
        return "\\u{%X}" % c
    return ch


class Expr:
    def __add__(self, o):
        return Cat(self, to_expr(o))

    def __radd__(self, o):
        return Cat(to_expr(o), self)

    def __or__(self, o):
        return Alt(self, to_expr(o))


class Cset(Expr):
    """Code points: (ranges or cats) minus (ex, a plain Cset), then `neg`."""

    def __init__(self, ranges=(), cats=(), ex=None, neg=False):
        self.ranges, self.cats, self.ex, self.neg = list(ranges), list(cats), ex, neg

    def __or__(self, o):
        o = to_expr(o)
        if not isinstance(o, Cset) or self.neg or o.neg or self.ex or o.ex:
            return Alt(self, o)
        return Cset(self.ranges + o.ranges, self.cats + [c for c in o.cats if c not in self.cats])

    def __sub__(self, o):
        return Cset(self.ranges, self.cats, o if self.ex is None else self.ex | o, self.neg)

    def __invert__(self):
        return Cset(self.ranges, self.cats, self.ex, not self.neg)

    def body(self):
        cats, out = sorted(self.cats, key=list(CAT_TEXT).index), []
        if all(c in cats for c in LETTERS):
            out.append(r"\p{L}")
            cats = [c for c in cats if c not in LETTERS]
        out = [CAT_TEXT[c] for c in cats if c == "space"] + out + [CAT_TEXT[c] for c in cats if c != "space"]
        for a, b in self.ranges:
            out.append(unit(a, True) if a == b else f"{unit(a, True)}-{unit(b, True)}")
        return out

    def rx(self):
        if self.ex is not None:
            if self.neg:
                raise SystemExit("complement of a difference: not supported")
            return f"(?:(?!{self.ex.rx()}){Cset(self.ranges, self.cats).rx()})"
        b = self.body()
        if self.neg and b == [r"\s"]:
            return r"\S"
        if not self.neg and len(b) == 1:
            if self.ranges and self.ranges[0][0] == self.ranges[0][1]:
                return unit(self.ranges[0][0], False)
            if not self.ranges and b[0].count("\\") == 1:
                return b[0]
        return "[" + ("^" if self.neg else "") + "".join(b) + "]"


class Cat(Expr):
    def __init__(self, *kids):
        self.kids = [k for e in kids for k in (e.kids if isinstance(e, Cat) else [e])]

    def rx(self):
        return "".join(f"(?:{k.rx()})" if isinstance(k, Alt) else k.rx() for k in self.kids)


class Alt(Expr):
    def __init__(self, *kids):
        self.kids = [k for e in kids for k in (e.kids if isinstance(e, Alt) else [e])]

    def rx(self):
        return "|".join(k.rx() for k in self.kids)


class Text(Expr):
    """A finished piece: `alone` when a quantifier can follow it as it is."""

    def __init__(self, s, alone=False):
        self.s, self.alone = s, alone

    def rx(self):
        return self.s


def to_expr(x):
    if isinstance(x, Expr):
        return x
    return Cset([(x, x)]) if isinstance(x, int) else Cset([(ord(x), ord(x))])


def rep(e, lo, hi):
    e = to_expr(e)
    alone = isinstance(e, Cset) or getattr(e, "alone", False)
    q = {(0, 1): "?", (0, -1): "*", (1, -1): "+"}.get((lo, hi)) or (
        "{%d}" % lo if lo == hi else "{%d,}" % lo if hi < 0 else "{%d,%d}" % (lo, hi))
    return Text((e.rx() if alone else f"(?:{e.rx()})") + q)


def ranges(s):
    out, i = [], 0
    while i < len(s):
        if i + 2 < len(s) and s[i + 1] == "-":
            out.append((ord(s[i]), ord(s[i + 2])))
            i += 3
        else:
            out.append((ord(s[i]), ord(s[i])))
            i += 1
    return Cset(out)


def any_of(sets):
    res = Cset()
    for x in sets:
        res = res | to_expr(x)
    return res


class Regex:
    """llama_vocab_regex: an expression, and the hand-written splitter that does the same."""

    def __init__(self, e, fast=None):
        self.text, self.fast = to_expr(e).rx(), fast
        if '"' in self.text:
            raise SystemExit(f"a quote in {self.text}: write it another way")


def dsl(uni):
    """The names of llama_vocab_regex_dsl."""
    a = uni.index("bool unicode_cpt_is_han(")
    han = [(int(x, 16), int(y, 16)) for x, y in
           re.findall(r"cpt >= 0x([0-9A-F]+) && cpt <= 0x([0-9A-F]+)", uni[a:uni.index("\n}", a)])]
    if not han:
        raise SystemExit("no ranges in unicode_cpt_is_han")
    env = {f"unicode_split_{m}": m for m in re.findall(r"std::vector<size_t> unicode_split_(\w+)\(", uni)}
    env.update({n: Cset(cats=[n]) for n in ("Lu", "Ll", "Lt", "M", "N", "P", "S", "space", "digit")})
    env.update(
        L=Cset(cats=LETTERS), Lm=Cset(cats=["Lmo"]), Lo=Cset(cats=["Lmo"]), han=Cset(han),
        cset=to_expr, llama_vocab_regex=Regex, rep=rep, ranges=ranges, any_of=any_of,
        none_of=lambda xs: ~any_of(xs), range=lambda x, y: Cset([(ord(x), ord(y))]),
        opt=lambda e: rep(e, 0, 1), star=lambda e: rep(e, 0, -1), plus=lambda e: rep(e, 1, -1),
        lit=lambda s: Cat(*[to_expr(c) for c in s]),
        icase=lambda e: Text(f"(?i:{to_expr(e).rx()})", True),
        ahead=lambda e: Text(f"(?={to_expr(e).rx()})"), not_ahead=lambda e: Text(f"(?!{to_expr(e).rx()})"),
        eol=lambda: Text("$"),
        # A word boundary: the one use follows a digit, so the next code point must not be a word's.
        word_b=lambda: Text(r"(?![\p{L}\p{M}\p{N}_])"),
    )
    return env


def py(e):
    """A C++ expression as Python: its braces are lists (not those in a literal)."""
    lit = re.compile(r'"(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\'|[{}]')
    return lit.sub(lambda m: {"{": "[", "}": "]"}.get(m.group(0), m.group(0)), e)


def types_and_exprs(vocab, uni):
    a = vocab.index("llama_vocab_bpe_pre llama_vocab_get_bpe_pre(")
    body = strip_comments(vocab[a:vocab.index("    return res;", a)])
    env = dsl(uni)
    groups, labels, exprs, raw, extra, lists = [], [], None, False, [], 0
    # Statements and labels in order; an expression runs to the `;` at the end of its line.
    for m in re.finditer(
            r'case (LLAMA_VOCAB_PRE_TYPE_\w+):|(default):|const (?:cset|expr)\s+(\w+)\s*=(.*?);\n'
            r'|const llama_vocab_regex (\w+)\((.*?)\);\n|res\.regexes = \{(.*?)\};\n'
            r'|if \(type == LLAMA_VOCAB_PRE_TYPE_(\w+)\) \{\s*res\.regexes\.push_back\((.*?)\);\s*\}'
            r'|(res\.byte_encode = false;)|(break;)', body, re.S):
        g = m.groups()
        if g[0]:
            labels.append(g[0][len("LLAMA_VOCAB_PRE_TYPE_"):])
        elif g[1]:
            labels.append("DEFAULT")
        elif g[2]:
            env[g[2]] = eval(f"({py(g[3])})", env)
        elif g[4]:
            env[g[4]] = eval(f"llama_vocab_regex({py(g[5])})", env)
        elif g[6]:
            lists += 1
            exprs = [x if isinstance(x, Regex) else Regex(x) for x in eval(f"[{py(g[6])}]", env)]
        elif g[7]:
            extra.append((g[7], eval(f"({py(g[8])})", env)))
        elif g[9]:
            raw = True
        elif labels:
            for t in labels:
                groups.append(([t], exprs + [x for n, x in extra if n == t], raw))
            labels, exprs, raw, extra = [], None, False, []
    if body.count("res.regexes = {") != lists:
        raise SystemExit("a list of regexes was not read")
    return groups


OPTS = {
    "ignore_merges = true;": "PF_IGNORE_MERGES",
    "add_bos = true;": "PF_ADD_BOS",
    "clean_spaces = false;": "PF_NO_CLEAN",
    "escape_whitespaces = true;": "PF_ESCAPE_SPACES",
    "special_bos_id = LLAMA_TOKEN_NULL;": "PF_NO_BOS_TOKEN",
    "metaspace_prepend_scheme = LLAMA_METASPACE_PREPEND_SCHEME_ALWAYS;": "PF_METASPACE_ALWAYS",
    "add_sep = true;": "PF_ADD_SEP",
}


def names(vocab):
    a = vocab.index("if (tokenizer_pre.empty())")
    b = vocab.index('"unknown pre-tokenizer type', a)
    body = strip_comments(vocab[a:b])
    out = []
    for m in re.finditer(r'((?:tokenizer_pre == "[^"]*"\s*(?:\|\|\s*)?)+)\)\s*\{(.*?)\}', body, re.S):
        ns = re.findall(r'tokenizer_pre == "([^"]*)"', m.group(1))
        blk = m.group(2)
        t = re.search(r"pre_type = LLAMA_VOCAB_PRE_TYPE_(\w+);", blk).group(1)
        flags = [v for k, v in OPTS.items() if k in blk]
        rest = re.sub(r"pre_type = \w+;", "", blk)
        for k in OPTS:
            rest = rest.replace(k, "")
        rest = rest.replace("normalizer_opts.lowercase = false;", "")
        if rest.strip():
            raise SystemExit(f"unknown option in the branch of {ns}: {rest.strip()}")
        for n in ns:
            out.append((n, t, flags))
    return out


# The hand-written splitters pre.ail has too, for speed; rx.ail runs the other regexes.
CUSTOMS = {
    "gpt2": "CX_GPT2", "llama3": "CX_LLAMA3", "qwen2": "CX_QWEN2", "qwen35": "CX_QWEN35",
    "k2_horizon": "CX_K2_HORIZON", "newlines": "CX_NEWLINES",
}


def listing(items, lead, tail):
    """A list as `ail fmt` lays it out: on one line when it has one item or fits 100 columns."""
    line = f"{lead}[{', '.join(items)}]{tail}"
    if len(items) == 1 or len(line) <= 100:
        return line + "\n"
    pad = " " * (len(lead) - len(lead.lstrip()))
    return f"{lead}[\n" + "".join(f"{pad}    {x},\n" for x in items) + f"{pad}]{tail}\n"


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else None
    vocab = fetch(src, "llama-vocab.cpp")
    uni = fetch(src, "unicode.cpp")
    groups = types_and_exprs(vocab, uni)
    types = [t for g in groups for t in g[0]]
    ns = names(vocab)
    for n, t, _ in ns:
        if t not in types:
            raise SystemExit(f"{n}: type {t} has no regexes")
    cs = sorted({(e.text, CUSTOMS[e.fast]) for g in groups for e in g[1] if e.fast in CUSTOMS}, key=lambda c: c[1])
    o = []
    o.append(f"# Generated by tools/unicode/gen_pre.py from llama.cpp {LLAMA_TAG} (src/llama-vocab.cpp,\n")
    o.append("# src/unicode.cpp). Do not edit; run the generator.\n#\n")
    o.append("# llama.cpp's pre-tokenizers as data: each type's regexes, each\n")
    o.append("# `tokenizer.ggml.pre` name's type and options, and the regexes it splits with\n")
    o.append("# a hand-written function that pre.ail ports.\n\n")
    o.append(f'## The llama.cpp release these tables come from.\npub PRE_LLAMA_TAG := "{LLAMA_TAG}"\n\n')
    o.append("## The pre-tokenizer types, by number.\nPRE_TYPE_NAMES := [\n")
    for t in types:
        o.append(f'    "{t}",\n')
    o.append("]\n\n## The regexes of each type, by number: each regex re-splits the pieces of the one before.\nPRE_TYPE_EXPRS := [\n")
    for labels, exprs, _ in groups:
        for _t in labels:
            o.append(listing([f'r"{e.text}"' for e in exprs], "    ", ","))
    o.append("]\n\n## The types whose pieces are raw UTF-8, not GPT-2's byte characters.\n")
    o.append(listing([f'"{t}"' for labels, _e, raw in groups if raw for t in labels], "PRE_RAW_TYPES := ", "") + "\n")
    o.append("## The options a `tokenizer.ggml.pre` name sets (llama_vocab::impl::load).\n")
    for i, f in enumerate(["PF_IGNORE_MERGES", "PF_ADD_BOS", "PF_NO_CLEAN", "PF_ESCAPE_SPACES", "PF_NO_BOS_TOKEN", "PF_METASPACE_ALWAYS", "PF_ADD_SEP"]):
        o.append(f"pub {f} := {1 << i}\n")
    o.append("\n## Each `tokenizer.ggml.pre` name: (name, type name, options).\nPRE_NAMES := [\n")
    for n, t, fl in ns:
        o.append(f'    ({ail_str(n)}, "{t}", {" | ".join(fl) if fl else "0"}),\n')
    o.append("]\n\n## The hand-written splitters (`unicode_split_*`) pre.ail ports.\n")
    for i, c in enumerate(CUSTOMS.values()):
        o.append(f"CX_{c[3:]} := {i + 1}\n")
    o.append("\n## The regexes a port of llama.cpp's hand-written function splits, and which one.\nPRE_CUSTOM := [\n")
    for e, c in cs:
        o.append(f'    (r"{e}", {c}),\n')
    o.append("]\n")
    open("src/llm/pre_data.ail", "w", encoding="utf-8", newline="\n").write("".join(o))
    print(f"wrote src/llm/pre_data.ail: {len(types)} types, {len(ns)} names, {len(cs)} hand-written regexes (llama.cpp {LLAMA_TAG})")


main()
