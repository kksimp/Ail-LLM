#!/usr/bin/env python3
"""A GGUF file's shapes and metadata with new random F32 weights, for checking a graph against
llama.cpp where the only small file of an architecture has weights too small to separate its
logits (a published tiny random model). Its text is noise; only the arithmetic is checked.

    tools/reinit_gguf.py IN.gguf OUT.gguf [--arch NEW] [--drop PREFIX]... [--drop-tensor PREFIX]...
                         [--set KEY=JSON]... [--add KEY=JSON]... [--shape NAME=JSON]... [--vocab FROM.gguf]
                         [--seed N] [--keep]

--arch renames the architecture and its keys; --drop leaves out the tensors and keys whose names
(after `blk.N.` for tensors, after `ARCH.` for keys) start with PREFIX; --drop-tensor the tensors
whose full names start with PREFIX. --set gives key `ARCH.KEY` a new value of the same type (JSON);
--add adds key KEY (full name; JSON: an int or a list of ints is INT32, a float FLOAT32, a string).
--shape gives every tensor named NAME (after `blk.N.`) a new shape (JSON, numpy order: rows last
but one), for metadata changed with --set. --vocab takes the tokenizer from another GGUF file and
sizes the embedding and output rows to it. --keep keeps the weights (quantized ones as stored). Needs numpy and llama.cpp's
gguf-py (GGUF_PY names its directory, default ../llama.cpp/gguf-py).
"""
import argparse
import json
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
    ap.add_argument("--drop-tensor", action="append", default=[])
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--shape", action="append", default=[])
    ap.add_argument("--add", action="append", default=[])
    ap.add_argument("--vocab")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--keep", action="store_true", help="keep the weights (F32): only rename, drop and set")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    r = gguf.GGUFReader(a.src)
    old = r.fields["general.architecture"].contents()
    arch = a.arch or old
    w = gguf.GGUFWriter(a.out, arch)
    sets = {f"{arch}.{k}": json.loads(v) for k, v in (x.split("=", 1) for x in a.set)}
    shapes = {k: tuple(json.loads(v)) for k, v in (x.split("=", 1) for x in a.shape)}
    n_vocab = 0
    if a.vocab:
        vr = gguf.GGUFReader(a.vocab)
        for name, f in vr.fields.items():
            if name.startswith("tokenizer."):
                if f.types[0] == gguf.GGUFValueType.ARRAY:
                    w.add_key_value(name, f.contents(), gguf.GGUFValueType.ARRAY, sub_type=f.types[-1])
                else:
                    w.add_key_value(name, f.contents(), f.types[0])
        n_vocab = len(vr.fields["tokenizer.ggml.tokens"].contents())
        if f"{arch}.vocab_size" in [n.replace(old + ".", arch + ".", 1) for n in r.fields]:
            sets.setdefault(f"{arch}.vocab_size", n_vocab)
    for name, f in r.fields.items():
        if name.startswith("GGUF.") or name == "general.architecture" or name == "general.file_type":
            continue
        if a.vocab and name.startswith("tokenizer."):
            continue
        new = name
        if name.startswith(old + "."):
            rest = name[len(old) + 1:]
            if any(rest.startswith(p) for p in a.drop):
                continue
            new = f"{arch}.{rest}"
        v = sets.pop(new, f.contents())
        if f.types[0] == gguf.GGUFValueType.ARRAY:
            w.add_key_value(new, v, gguf.GGUFValueType.ARRAY, sub_type=f.types[-1])
        else:
            w.add_key_value(new, v, f.types[0])
    if sets:
        raise SystemExit(f"reinit_gguf: no such keys: {', '.join(sets)}")
    T = gguf.GGUFValueType
    for k, v in (x.split("=", 1) for x in a.add):
        v = json.loads(v)
        if isinstance(v, list):
            w.add_key_value(k, v, T.ARRAY, sub_type=T.INT32 if all(isinstance(e, int) for e in v) else T.FLOAT32)
        else:
            w.add_key_value(k, v, T.STRING if isinstance(v, str) else T.INT32 if isinstance(v, int) else T.FLOAT32)
    for t in r.tensors:
        n = t.name
        base = n.split(".", 2)[2] if n.startswith("blk.") else n
        if any(base.startswith(p) for p in a.drop) or any(n.startswith(p) for p in a.drop_tensor):
            continue
        shape = tuple(int(x) for x in reversed(t.shape))
        if base in shapes:
            shape = shapes[base]
        if n_vocab and base in ("token_embd.weight", "output.weight"):
            shape = (n_vocab,) + shape[1:]
        if a.keep and t.tensor_type not in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16):
            w.add_tensor(n, t.data, raw_shape=t.data.shape, raw_dtype=t.tensor_type)
            continue
        if a.keep:
            w.add_tensor(n, np.asarray(t.data, dtype=np.float32).reshape(shape))
            continue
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
