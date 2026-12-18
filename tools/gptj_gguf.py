#!/usr/bin/env python3
"""Converts a Hugging Face GPT-J checkpoint (GPTJForCausalLM) to GGUF architecture `gptj`.
llama.cpp names the architecture and maps GPT-J's tensor names (gguf-py) but its
convert_hf_to_gguf.py has no class for it; this registers one and runs that converter, so
the tokenizer, metadata and types are llama.cpp's own.

    tools/gptj_gguf.py HF_DIR --outfile OUT.gguf [--outtype f32|f16|bf16|q8_0] [converter flags]

Needs llama.cpp's converter and its Python requirements (torch, transformers); LLAMA_CPP
names the checkout (default ../llama.cpp). GPT-J's query and key rows rotate in adjacent
pairs (`rotate_every_two`), llama.cpp's "normal" rotation, so they are written as they are;
`rope.dimension_count` is `rotary_dim`.
"""
import os
import sys

root = os.environ.get("LLAMA_CPP", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "llama.cpp"))
sys.path.insert(0, root)
sys.path.insert(0, os.path.join(root, "gguf-py"))

import gguf  # noqa: E402
import conversion  # noqa: E402
from conversion import ModelBase, TextModel  # noqa: E402


@ModelBase.register("GPTJForCausalLM")
class GPTJModel(TextModel):
    model_arch = gguf.MODEL_ARCH.GPTJ

    def set_gguf_parameters(self):
        h = self.hparams
        n_embd = h["n_embd"]
        self.gguf_writer.add_block_count(self.block_count)
        self.gguf_writer.add_context_length(h["n_positions"])
        self.gguf_writer.add_embedding_length(n_embd)
        self.gguf_writer.add_feed_forward_length(h.get("n_inner") or 4 * n_embd)
        self.gguf_writer.add_head_count(h["n_head"])
        self.gguf_writer.add_head_count_kv(h["n_head"])
        self.gguf_writer.add_rope_dimension_count(h.get("rotary_dim") or n_embd // h["n_head"])
        self.gguf_writer.add_rope_freq_base(10000.0)
        self.gguf_writer.add_layer_norm_eps(h["layer_norm_epsilon"])
        self.gguf_writer.add_file_type(self.ftype)

    def modify_tensors(self, data_torch, name, bid):
        if name.endswith((".attn.bias", ".attn.masked_bias")):
            return
        yield from super().modify_tensors(data_torch, name, bid)


conversion.TEXT_MODEL_MAP["GPTJForCausalLM"] = "gpt2"  # any loaded module: the class is registered above

import convert_hf_to_gguf  # noqa: E402

if __name__ == "__main__":
    convert_hf_to_gguf.main()
