#!/usr/bin/env python3
"""A GGUF file of only the tokenizer.* keys of another, read from the first bytes of that
file: a vocabulary for tools/tiny_gguf.py where the model itself is too big to download.

    curl -sL -r 0-25000000 -o HEAD.bin URL_OF_THE_GGUF
    tools/vocab_head.py HEAD.bin VOCAB.gguf

The prefix must hold the whole key-value section (tens of MB for a large vocabulary).
Needs llama.cpp's gguf-py (GGUF_PY names its directory, default ../llama.cpp/gguf-py).
"""
import os
import struct
import sys

sys.path.insert(0, os.environ.get("GGUF_PY", os.path.join(os.path.dirname(__file__), "..", "..", "llama.cpp", "gguf-py")))
import gguf  # noqa: E402

SZ = {0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2), 4: ("<I", 4), 5: ("<i", 4), 6: ("<f", 4),
      7: ("<?", 1), 10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8)}


def main():
    b = open(sys.argv[1], "rb").read()
    o = 0

    def rd(f, n):
        nonlocal o
        v = struct.unpack_from(f, b, o)[0]
        o += n
        return v

    def s():
        nonlocal o
        n = rd("<Q", 8)
        v = b[o:o + n].decode("utf8", "surrogatepass")
        o += n
        return v

    def val(t):
        if t == 8:
            return s(), None
        if t == 9:
            et = rd("<I", 4)
            n = rd("<Q", 8)
            return [val(et)[0] for _ in range(n)], et
        f, n = SZ[t]
        return rd(f, n), None

    rd("<I", 4)
    rd("<I", 4)
    rd("<Q", 8)
    nkv = rd("<Q", 8)
    w = gguf.GGUFWriter(sys.argv[2], "llama")
    for _ in range(nkv):
        k = s()
        t = rd("<I", 4)
        v, et = val(t)
        if not k.startswith("tokenizer."):
            continue
        if t == 9:
            w.add_key_value(k, v, gguf.GGUFValueType.ARRAY, sub_type=gguf.GGUFValueType(et))
        else:
            w.add_key_value(k, v, gguf.GGUFValueType(t))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


if __name__ == "__main__":
    main()
