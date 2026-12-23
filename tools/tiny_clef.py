#!/usr/bin/env python3
"""A tiny random Clef decision file on another backbone, for checking `ail-llm decide`
against llama-server's /v1/systemone where no real checkpoint fits the machine (clef-omni
is a 30B mixture of experts, clef2 larger still). The backbone comes from tools/tiny_gguf.py
(clef2's from tools/reinit_gguf.py on a tiny Qwen4-Exp checkpoint); this adds a
random Clef head (2 routing and 2 joint blocks, 32 wide, 4 heads), the `{arch}.decision.*`
keys and the `systemone` template of a real Clef file, and renames the architecture.

    tools/tiny_clef.py BACKBONE.gguf CLEF.gguf ARCH OUT.gguf [--seed N]

Needs numpy and llama.cpp's gguf-py (GGUF_PY, default ../llama.cpp/gguf-py).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.environ.get("GGUF_PY", os.path.join(os.path.dirname(__file__), "..", "..", "llama.cpp", "gguf-py")))
import gguf  # noqa: E402


def copy_field(w, name, f, rename=None):
    v = f.contents()
    if f.types[0] == gguf.GGUFValueType.ARRAY:
        w.add_key_value(rename or name, v, gguf.GGUFValueType.ARRAY, sub_type=f.types[-1])
    else:
        w.add_key_value(rename or name, v, f.types[0])


def main():
    back_path, clef_path, arch, out = sys.argv[1:5]
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 1
    rng = np.random.default_rng(seed)
    back = gguf.GGUFReader(back_path)
    clef = gguf.GGUFReader(clef_path)
    barch = back.fields["general.architecture"].contents()
    carch = clef.fields["general.architecture"].contents()
    w = gguf.GGUFWriter(out, arch)
    for name, f in back.fields.items():
        if name.startswith(barch + "."):
            copy_field(w, name, f, arch + name[len(barch):])
        elif name.startswith("tokenizer.") and name != "tokenizer.chat_template.systemone":
            copy_field(w, name, f)
    w.add_key_value("tokenizer.chat_template.systemone", clef.fields["tokenizer.chat_template.systemone"].contents(),
                    gguf.GGUFValueType.STRING)
    for name, f in clef.fields.items():
        if name.startswith(carch + ".decision.") and not name.endswith("_count"):
            copy_field(w, name, f, arch + name[len(carch):])
    kv = lambda k, v: w.add_key_value(f"{arch}.{k}", v, gguf.GGUFValueType.UINT32)
    kv("decision.routing_block_count", 2)
    kv("decision.block_count", 2)
    kv("decision.head_count", 4)
    w.add_key_value(f"{arch}.attention.layer_norm_epsilon", 1e-5, gguf.GGUFValueType.FLOAT32)
    dim = back.fields[barch + ".embedding_length"].contents()
    h, ff = 32, 128
    for t in back.tensors:
        w.add_tensor(t.name, np.array(t.data).reshape(list(reversed(t.shape.tolist()))), raw_dtype=t.tensor_type)

    def t(name, *shape, one=False, sd=None):
        if one:
            a = 1.0 + 0.1 * rng.standard_normal(shape)
        else:
            a = rng.standard_normal(shape) * (sd if sd is not None else 1.0 / np.sqrt(shape[-1]))
        w.add_tensor(name, a.astype(np.float32))

    def norm(name, n):
        t(name + ".weight", n, one=True)
        t(name + ".bias", n, sd=0.05)

    def attn(p):
        for x in ("q", "k", "v", "o"):
            t(f"{p}_{x}.weight", h, h)
            t(f"{p}_{x}.bias", h, sd=0.05)

    for il in range(4):
        p = f"dec.blk.{il}"
        if il < 2:
            norm(f"{p}.cross_attn_norm_kv", h)
        else:
            norm(f"{p}.attn_norm", h)
            attn(f"{p}.attn")
        norm(f"{p}.cross_attn_norm", h)
        attn(f"{p}.cross_attn")
        norm(f"{p}.ffn_norm", h)
        t(f"{p}.ffn_up.weight", ff, h)
        t(f"{p}.ffn_up.bias", ff, sd=0.05)
        t(f"{p}.ffn_down.weight", h, ff)
        t(f"{p}.ffn_down.bias", h, sd=0.05)
    norm("decision.hidden_norm", dim)
    for n in ("option_summary_norm", "field_norm", "option_norm"):
        norm("decision." + n, h)
    for n in ("memory", "question", "option_question", "global", "option_context", "option_lexical"):
        t(f"decision.proj_{n}.weight", h, dim)
    w.add_tensor("decision.scales", np.array([1.0, 0.5, 0.25], dtype=np.float32))
    t("token_types.weight", 3, h, sd=0.1)
    t("decision.scorer.weight", h, 4 * h)
    t("decision.scorer.bias", h, sd=0.05)
    t("decision.scorer_out.weight", 1, h, sd=2.0)
    t("decision.scorer_out.bias", 1, sd=0.05)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


if __name__ == "__main__":
    main()
