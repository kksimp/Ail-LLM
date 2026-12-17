#!/usr/bin/env python3
"""Adds a Gemma 4 assistant's ordered embedding to its GGUF file. Hugging Face's assistant
(`use_ordered_embeddings`) scores 2048 centroids and gives logits only to the tokens of the
best 32 clusters; llama.cpp's converter leaves `masked_embedding.*` out and computes every
logit. This copies the file and adds `masked_embd_centroids.weight` (F32) and
`masked_embd_ordering` (I32), llama.cpp's names for them, which ail-llm's assistant then
uses (llama.cpp loads the file as before: both tensors are optional there).

    tools/g4a_centroids.py ASSISTANT.gguf HF_DIR OUT.gguf

HF_DIR holds the assistant's model.safetensors. Needs numpy and llama.cpp's gguf-py
(GGUF_PY, default ../llama.cpp/gguf-py).
"""
import json
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.environ.get("GGUF_PY", os.path.join(os.path.dirname(__file__), "..", "..", "llama.cpp", "gguf-py")))
import gguf  # noqa: E402


def safetensors(path, names):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        head = json.loads(f.read(n))
        out = {}
        for name in names:
            h = head[name]
            a, b = h["data_offsets"]
            f.seek(8 + n + a)
            raw = f.read(b - a)
            dt = h["dtype"]
            if dt == "BF16":
                v = (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
            elif dt == "F32":
                v = np.frombuffer(raw, dtype=np.float32)
            elif dt in ("I64", "I32"):
                v = np.frombuffer(raw, dtype=np.int64 if dt == "I64" else np.int32)
            else:
                raise SystemExit(f"{name}: unexpected {dt}")
            out[name] = v.reshape(h["shape"])
        return out


def main():
    src, hf, out = sys.argv[1:4]
    r = gguf.GGUFReader(src)
    arch = r.fields["general.architecture"].contents()
    t = safetensors(os.path.join(hf, "model.safetensors"), ["masked_embedding.centroids.weight", "masked_embedding.token_ordering"])
    w = gguf.GGUFWriter(out, arch)
    for name, f in r.fields.items():
        if name.startswith("GGUF.") or name == "general.architecture":
            continue
        v = f.contents()
        if f.types[0] == gguf.GGUFValueType.ARRAY:
            w.add_key_value(name, v, gguf.GGUFValueType.ARRAY, sub_type=f.types[-1])
        else:
            w.add_key_value(name, v, f.types[0])
    for x in r.tensors:
        w.add_tensor(x.name, np.array(x.data), raw_dtype=x.tensor_type)
    w.add_tensor("masked_embd_centroids.weight", np.ascontiguousarray(t["masked_embedding.centroids.weight"], dtype=np.float32))
    w.add_tensor("masked_embd_ordering", np.ascontiguousarray(t["masked_embedding.token_ordering"], dtype=np.int32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


if __name__ == "__main__":
    main()
