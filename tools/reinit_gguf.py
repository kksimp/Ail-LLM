#!/usr/bin/env python3
"""A GGUF file's shapes and metadata with new random F32 weights, for checking a graph against
llama.cpp where the only small file of an architecture has weights too small to separate its
logits (a published tiny random model). Its text is noise; only the arithmetic is checked.

    tools/reinit_gguf.py IN.gguf OUT.gguf [--arch NEW] [--drop PREFIX]... [--seed N]

--arch renames the architecture and its keys; --drop leaves out the tensors and keys whose names
(after `blk.N.` for tensors, after `ARCH.` for keys) start with PREFIX. Needs numpy and llama.cpp's
gguf-py (GGUF_PY names its directory, default ../llama.cpp/gguf-py).
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.environ.get("GGUF_PY", os.path.join(os.path.dirname(__file__), "..", "..", "llama.cpp", "gguf-py")))
import gguf  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--arch")
    ap.add_argument("--drop", action="append", default=[])
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    r = gguf.GGUFReader(a.src)
    old = r.fields["general.architecture"].contents()
    arch = a.arch or old
    w = gguf.GGUFWriter(a.out, arch)
    for name, f in r.fields.items():
        if name.startswith("GGUF.") or name == "general.architecture" or name == "general.file_type":
            continue
        new = name
        if name.startswith(old + "."):
            rest = name[len(old) + 1:]
            if any(rest.startswith(p) for p in a.drop):
                continue
            new = f"{arch}.{rest}"
        v = f.contents()
        if f.types[0] == gguf.GGUFValueType.ARRAY:
            w.add_key_value(new, v, gguf.GGUFValueType.ARRAY, sub_type=f.types[-1])
        else:
            w.add_key_value(new, v, f.types[0])
    for t in r.tensors:
        n = t.name
        base = n.split(".", 2)[2] if n.startswith("blk.") else n
        if any(base.startswith(p) for p in a.drop):
            continue
        shape = tuple(int(x) for x in reversed(t.shape))
        cols = shape[-1]
        z = rng.standard_normal(shape)
        if "norm" in base or "res_score" in base:
            x = 1.0 + 0.1 * z if "res_score" not in base else z
        elif base == "ssm_a":
            x = -np.abs(1.0 + 0.5 * z)
        elif base.startswith("ssm_dt") or base.startswith("ssm_conv1d"):
            x = 0.5 * z
        elif base.startswith("ffn_gate_inp"):
            x = 0.5 * z
        elif base.startswith("exp_probs_b"):
            x = 0.1 * z
        elif base == "token_embd.weight":
            x = z
        elif base == "output.weight":
            x = 0.6 * z
        else:
            x = z / np.sqrt(cols)
        w.add_tensor(n, x.astype(np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


if __name__ == "__main__":
    main()
