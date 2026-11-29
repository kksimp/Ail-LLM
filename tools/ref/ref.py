"""Reference Qwen2 forward pass in NumPy, for testing ail-llm only.

Reads an MLX affine-quantized safetensors model (4 or 8 bits), tokenizes with
the Hugging Face `tokenizers` library, and greedily generates tokens. Its
output is the oracle that the AIL runner's tests compare against.

    python3 tools/ref/ref.py MODEL_DIR "prompt" [N_TOKENS]
"""

import json
import struct
import sys

import numpy as np


def load(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    data = np.memmap(path, dtype=np.uint8, mode="r", offset=8 + n)
    out = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        a, b = info["data_offsets"]
        raw = data[a:b]
        if info["dtype"] == "BF16":
            u16 = raw.view(np.uint16).astype(np.uint32) << 16
            arr = u16.view(np.float32)
        elif info["dtype"] == "F16":
            arr = raw.view(np.float16).astype(np.float32)
        elif info["dtype"] == "U32":
            arr = raw.view(np.uint32)
        elif info["dtype"] == "F32":
            arr = raw.view(np.float32)
        else:
            raise SystemExit(f"unsupported dtype {info['dtype']}")
        out[name] = arr.reshape(info["shape"])
    return out


def dequant(t, prefix, bits, group):
    w = t[prefix + ".weight"]
    scales = t[prefix + ".scales"]
    biases = t[prefix + ".biases"]
    per = 32 // bits
    mask = (1 << bits) - 1
    rows = w.shape[0]
    q = np.empty((rows, w.shape[1] * per), dtype=np.float32)
    for j in range(per):
        q[:, j::per] = ((w >> (bits * j)) & mask).astype(np.float32)
    q = q.reshape(rows, -1, group)
    out = q * scales[:, :, None] + biases[:, :, None]
    return out.reshape(rows, -1)


class Model:
    def __init__(self, d):
        cfg = json.load(open(f"{d}/config.json"))
        self.cfg = cfg
        q = cfg["quantization"]
        self.bits, self.group = q["bits"], q["group_size"]
        t = load(f"{d}/model.safetensors")
        self.t = t
        self.n_layers = cfg["num_hidden_layers"]
        self.n_heads = cfg["num_attention_heads"]
        self.n_kv = cfg["num_key_value_heads"]
        self.dim = cfg["hidden_size"]
        self.hd = self.dim // self.n_heads
        self.eps = cfg["rms_norm_eps"]
        rp = cfg.get("rope_parameters") or {}
        self.theta = rp.get("rope_theta", cfg.get("rope_theta", 10000.0))
        self.embed = dequant(t, "model.embed_tokens", self.bits, self.group)
        self.layers = []
        for i in range(self.n_layers):
            p = f"model.layers.{i}."
            L = {}
            for name in ["q_proj", "k_proj", "v_proj", "o_proj"]:
                L[name] = dequant(t, p + "self_attn." + name, self.bits, self.group)
            for name in ["q_proj", "k_proj", "v_proj"]:
                L[name + ".b"] = t[p + "self_attn." + name + ".bias"]
            for name in ["gate_proj", "up_proj", "down_proj"]:
                L[name] = dequant(t, p + "mlp." + name, self.bits, self.group)
            L["ln1"] = t[p + "input_layernorm.weight"]
            L["ln2"] = t[p + "post_attention_layernorm.weight"]
            self.layers.append(L)
        self.norm = t["model.norm.weight"]
        self.head = self.embed
        self.k = [[] for _ in range(self.n_layers)]
        self.v = [[] for _ in range(self.n_layers)]

    def rms(self, x, w):
        x64 = x.astype(np.float64)
        return (x64 / np.sqrt(np.mean(x64 * x64) + self.eps) * w).astype(np.float64)

    def rope(self, x, pos):
        half = self.hd // 2
        inv = 1.0 / (self.theta ** (np.arange(half, dtype=np.float64) * 2.0 / self.hd))
        ang = pos * inv
        c, s = np.cos(ang), np.sin(ang)
        a, b = x[..., :half], x[..., half:]
        return np.concatenate([a * c - b * s, b * c + a * s], axis=-1)

    def step(self, tok, pos):
        x = self.embed[tok].astype(np.float64)
        for i, L in enumerate(self.layers):
            h = self.rms(x, L["ln1"])
            q = L["q_proj"] @ h + L["q_proj.b"]
            k = L["k_proj"] @ h + L["k_proj.b"]
            v = L["v_proj"] @ h + L["v_proj.b"]
            q = self.rope(q.reshape(self.n_heads, self.hd), pos)
            k = self.rope(k.reshape(self.n_kv, self.hd), pos)
            v = v.reshape(self.n_kv, self.hd)
            self.k[i].append(k)
            self.v[i].append(v)
            K = np.stack(self.k[i])  # [T, kv, hd]
            V = np.stack(self.v[i])
            rep = self.n_heads // self.n_kv
            out = np.empty((self.n_heads, self.hd))
            for hh in range(self.n_heads):
                kv = hh // rep
                sc = K[:, kv, :] @ q[hh] / np.sqrt(self.hd)
                sc = np.exp(sc - sc.max())
                sc /= sc.sum()
                out[hh] = sc @ V[:, kv, :]
            x = x + L["o_proj"] @ out.reshape(-1)
            h = self.rms(x, L["ln2"])
            g = L["gate_proj"] @ h
            u = L["up_proj"] @ h
            x = x + L["down_proj"] @ (g / (1.0 + np.exp(-g)) * u)
        x = self.rms(x, self.norm)
        return self.head @ x


def main():
    d, prompt = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    from tokenizers import Tokenizer

    tk = Tokenizer.from_file(f"{d}/tokenizer.json")
    ids = tk.encode(prompt).ids
    print("prompt_ids", " ".join(map(str, ids)))
    m = Model(d)
    logits = None
    for pos, t in enumerate(ids):
        logits = m.step(t, pos)
    out = []
    pos = len(ids)
    for _ in range(n):
        nxt = int(np.argmax(logits))
        top = np.sort(logits)[-2:]
        print(f"tok {nxt} logit {logits[nxt]:.4f} margin {top[1] - top[0]:.4f}", flush=True)
        out.append(nxt)
        if nxt in m.cfg["eos_token_id"] if isinstance(m.cfg["eos_token_id"], list) else nxt == m.cfg["eos_token_id"]:
            break
        logits = m.step(nxt, pos)
        pos += 1
    print("gen_ids", " ".join(map(str, out)))
    print("text", json.dumps(tk.decode(out)))


if __name__ == "__main__":
    main()
