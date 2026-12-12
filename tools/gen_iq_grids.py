#!/usr/bin/env python3
"""Writes src/llm/iq_grids.ail: the codebooks of llama.cpp's I-quant formats
(IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S), taken from ggml's
ggml/src/ggml-common.h (MIT License, Copyright (c) 2023-2026 The ggml authors).

    tools/gen_iq_grids.py PATH/TO/ggml-common.h > src/llm/iq_grids.ail

Each grid entry is 8 (IQ1, IQ2) or 4 (IQ3) small values, byte j of the C
table's word. Every value is one of a few (ggml's own sets, as gguf-py's
`grid_map`), so an entry is stored as its values' indices, 2 or 3 bits each,
in two little-endian bytes written as hex; iq_grids.ail turns them back into
floats when it is compiled.
"""
import re
import sys

GRIDS = [
    # (C name, AIL name, entries, values an entry, the values)
    ("iq2xxs_grid", "IQ2XXS", 256, 8, [0x08, 0x19, 0x2B]),
    ("iq2xs_grid", "IQ2XS", 512, 8, [0x08, 0x19, 0x2B]),
    ("iq2s_grid", "IQ2S", 1024, 8, [0x08, 0x19, 0x2B]),
    ("iq3xxs_grid", "IQ3XXS", 256, 4, [0x04, 0x0C, 0x14, 0x1C, 0x24, 0x2C, 0x34, 0x3E]),
    ("iq3s_grid", "IQ3S", 512, 4, [0x01, 0x03, 0x05, 0x07, 0x09, 0x0B, 0x0D, 0x0F]),
    ("iq1s_grid", "IQ1S", 2048, 8, [-1, 0, 1]),
]
PER_LINE = 64


def table(src, name):
    m = re.search(r"GGML_TABLE_BEGIN\(\w+, " + name + r", \w+\)(.*?)GGML_TABLE_END", src, re.S)
    return [int(v, 16) for v in re.findall(r"0x[0-9a-fA-F]+", m.group(1))]


def main():
    src = open(sys.argv[1]).read()
    print("# The codebooks of llama.cpp's I-quant formats, written by tools/gen_iq_grids.py")
    print("# from ggml's ggml/src/ggml-common.h (do not edit by hand). ggml is MIT")
    print("# licensed, Copyright (c) 2023-2026 The ggml authors.")
    print("#")
    print("# A grid entry is 8 (IQ1, IQ2) or 4 (IQ3) weights, byte j of ggml's word")
    print("# weight j; each is one of a few values, so an entry is kept as their indices")
    print("# into those values, 2 or 3 bits each, in two little-endian bytes of hex.")
    print("# `iq_grid` expands them, when this is compiled, into one float a weight:")
    print("# entry `k`'s weight `j` is `GRID[per * k + j]`.")
    for cname, name, n, per, vals in GRIDS:
        words = table(src, cname)
        assert len(words) == n, (cname, len(words))
        bits = 2 if len(vals) == 3 else 3
        codes = []
        for w in words:
            c = 0
            for j in range(per):
                b = (w >> (8 * j)) & 255
                v = b - 256 if vals[0] < 0 and b > 127 else b
                c |= vals.index(v) << (bits * j)
            codes.append(c.to_bytes(2, "little").hex())
        print()
        print(f"## ggml's `{cname}`: {n} entries of {per} weights.")
        vtext = ", ".join(f"{v}.0" for v in vals)
        print(f"{name}_GRID := iq_grid({name}_HEX, {n}, {per}, {bits}, [{vtext}])")
        print()
        print(f"{name}_HEX := [")
        for i in range(0, n, PER_LINE):
            print(f'    "{"".join(codes[i:i + PER_LINE])}",')
        print("]")
    print()
    print("## A grid of `n` entries of `per` weights from its hex lines: entry `k` is")
    print("## the 16-bit little-endian word at byte `2 * k`, its weight `j` the")
    print("## `bits`-bit index at bit `bits * j` into `vals`.")
    print("fn iq_grid(hex List[str], n int, per int, bits int, vals List[float]) List[float]")
    print('    b := bytes.from_hex(hex.join("")) else return []')
    print("    mut out := List[float]()")
    print("    for k in 0..n")
    print("        c := b.u16_le(2 * k)")
    print("        for j in 0..per")
    print("            out.push(vals[(c >> (bits * j)) & ((1 << bits) - 1)])")
    print("    out")


main()
