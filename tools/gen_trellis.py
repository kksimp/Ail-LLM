#!/usr/bin/env python3
"""Writes src/llm/trellis_table.ail: the codebook of the trellis formats
(TQ2_T, TQK6, TQK7, TQP5, TQP6, TQP7) of agentionai's llama.cpp fork
(https://gitlab.com/agentionai-group/llama.cpp), taken from its
ggml/src/ggml-common.h (MIT License, Copyright (c) 2023-2026 The ggml authors).

    tools/gen_trellis.py PATH/TO/ggml-common.h > src/llm/trellis_table.ail

2048 pairs of half-precision floats, each half two little-endian bytes of hex.
"""
import re
import sys

PER_LINE = 64


def main():
    src = open(sys.argv[1]).read()
    m = re.search(r"GGML_TABLE_BEGIN\(uint16_t, tq2t_lut_f16, 4096\)(.*?)GGML_TABLE_END", src, re.S)
    v = [int(x, 16) for x in re.findall(r"0x[0-9a-fA-F]+", m.group(1))]
    assert len(v) == 4096, len(v)
    print("# The codebook of the trellis formats, written by tools/gen_trellis.py from")
    print("# ggml/src/ggml-common.h of agentionai's llama.cpp fork (do not edit by hand):")
    print("# https://gitlab.com/agentionai-group/llama.cpp, MIT licensed, Copyright (c)")
    print("# 2023-2026 The ggml authors. 2048 pairs of half-precision floats, two")
    print("# little-endian bytes of hex each (`TRELLIS_PAIRS`, trellis.ail).")
    print()
    print("TRELLIS_HEX := [")
    for i in range(0, 4096, PER_LINE):
        print(f'    "{"".join(x.to_bytes(2, "little").hex() for x in v[i:i + PER_LINE])}",')
    print("]")


main()
