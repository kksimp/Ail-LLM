#!/usr/bin/env python3
"""Writes src/llm/pre_data.ail: llama.cpp's pre-tokenizers as data.

    python3 tools/unicode/gen_pre.py [LLAMA_CPP_SRC_DIR]

Reads llama.cpp's src/llama-vocab.cpp and src/unicode.cpp (fetched at LLAMA_TAG
when no directory is given) and writes, for every pre-tokenizer type, its list of
regexes and whether its pieces are byte-encoded; for every `tokenizer.ggml.pre`
name, its type and the options its branch of llama_vocab::impl::load sets; and
which regexes llama.cpp splits with a hand-written function instead of std::regex.
Nothing is model-specific: the tokenizer code reads these tables only.
"""
import re
import sys
import urllib.request

LLAMA_TAG = "b12973"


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


def types_and_exprs(vocab):
    a = vocab.index("struct llm_tokenizer_bpe : llm_tokenizer {")
    b = vocab.index("std::vector<std::string> regex_exprs;", a)
    body = strip_comments(vocab[a:b])
    body = body[body.index("switch (vocab.get_pre_type())"):]
    groups, labels, exprs, raw = [], [], None, False
    for m in re.finditer(r'case (LLAMA_VOCAB_PRE_TYPE_\w+):|default:|regex_exprs = \{(.*?)\};|byte_encode = false;|break;', body, re.S):
        t = m.group(0)
        if t.startswith("case"):
            labels.append(m.group(1)[len("LLAMA_VOCAB_PRE_TYPE_"):])
        elif t == "default:":
            labels.append("DEFAULT")
        elif t.startswith("regex_exprs"):
            exprs = [c_string(x) for x in LIT.findall(m.group(2))]
        elif t.startswith("byte_encode"):
            raw = True
        else:
            if labels:
                groups.append((labels, exprs, raw))
            labels, exprs, raw = [], None, False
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


CUSTOMS = {
    "gpt2": "CX_GPT2", "llama3": "CX_LLAMA3", "qwen2": "CX_QWEN2", "qwen35": "CX_QWEN35",
    "k2_horizon": "CX_K2_HORIZON", "kimi_k2": "CX_KIMI_K2", "afmoe": "CX_AFMOE",
    "newlines": "CX_NEWLINES", "raon": "CX_RAON",
}


def customs(uni):
    a = uni.index("static std::vector<size_t> unicode_regex_split_custom(")
    b = uni.index("return bpe_offsets;", a)
    body = strip_comments(uni[a:b])
    out = []
    for m in re.finditer(r"if \((.*?)\)\s*\{\s*bpe_offsets = unicode_regex_split_custom_(\w+)\(", body, re.S):
        for lit in LIT.findall(m.group(1)):
            out.append((c_string(lit), CUSTOMS[m.group(2)]))
    return out


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else None
    vocab = fetch(src, "llama-vocab.cpp")
    uni = fetch(src, "unicode.cpp")
    groups = types_and_exprs(vocab)
    types = [t for g in groups for t in g[0]]
    ns = names(vocab)
    for n, t, _ in ns:
        if t not in types:
            raise SystemExit(f"{n}: type {t} has no regexes")
    cs = customs(uni)
    o = []
    o.append(f"# Generated by tools/unicode/gen_pre.py from llama.cpp {LLAMA_TAG} (src/llama-vocab.cpp,\n")
    o.append("# src/unicode.cpp). Do not edit; run the generator.\n#\n")
    o.append("# llama.cpp's pre-tokenizers as data: each type's regexes, each\n")
    o.append("# `tokenizer.ggml.pre` name's type and options, and the regexes it splits with\n")
    o.append("# a hand-written function (pre.ail ports each of those).\n\n")
    o.append(f'## The llama.cpp release these tables come from.\npub PRE_LLAMA_TAG := "{LLAMA_TAG}"\n\n')
    o.append("## The pre-tokenizer types, by number.\nPRE_TYPE_NAMES := [\n")
    for t in types:
        o.append(f'    "{t}",\n')
    o.append("]\n\n## The regexes of each type, by number: each regex re-splits the pieces of the one before.\nPRE_TYPE_EXPRS := [\n")
    for labels, exprs, _ in groups:
        for _t in labels:
            o.append("    [\n")
            for e in exprs:
                o.append(f"        {ail_str(e)},\n")
            o.append("    ],\n")
    o.append("]\n\n## The types whose pieces are raw UTF-8, not GPT-2's byte characters.\nPRE_RAW_TYPES := [\n")
    for labels, _e, raw in groups:
        if raw:
            for t in labels:
                o.append(f'    "{t}",\n')
    o.append("]\n\n")
    o.append("## The options a `tokenizer.ggml.pre` name sets (llama_vocab::impl::load).\n")
    for i, f in enumerate(["PF_IGNORE_MERGES", "PF_ADD_BOS", "PF_NO_CLEAN", "PF_ESCAPE_SPACES", "PF_NO_BOS_TOKEN", "PF_METASPACE_ALWAYS", "PF_ADD_SEP"]):
        o.append(f"pub {f} := {1 << i}\n")
    o.append("\n## Each `tokenizer.ggml.pre` name: (name, type name, options).\nPRE_NAMES := [\n")
    for n, t, fl in ns:
        o.append(f'    ({ail_str(n)}, "{t}", {" | ".join(fl) if fl else "0"}),\n')
    o.append("]\n\n## The hand-written splitters (`unicode_regex_split_custom`).\n")
    for i, c in enumerate(CUSTOMS.values()):
        o.append(f"CX_{c[3:]} := {i + 1}\n")
    o.append("\n## The regexes llama.cpp splits with a hand-written function, and which one.\nPRE_CUSTOM := [\n")
    for e, c in cs:
        o.append(f"    ({ail_str(e)}, {c}),\n")
    o.append("]\n")
    open("src/llm/pre_data.ail", "w", encoding="utf-8", newline="\n").write("".join(o))
    print(f"wrote src/llm/pre_data.ail: {len(types)} types, {len(ns)} names, {len(cs)} hand-written regexes (llama.cpp {LLAMA_TAG})")


main()
