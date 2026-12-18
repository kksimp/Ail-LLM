"""Granite Switch (graniteswitch) in float64, as llama.cpp's graph computes it
(src/models/granite-switch.cpp). The reference for src/llm/gsw.ail.

Granite's decoder (fused attn_qkv, the embedding, residual, attention and logit scales) where
every matrix adds a LoRA delta `B_s (A_s x)` of the token's adapter slot s (slot 0's, zeros in
converted files, is read like the others, as llama.cpp does).
The slot comes from a causal router: each position has a key `+gain` if its token is one of
`adapters.token_ids_activate` (value: the adapter's slot, its index plus 1), else `-gain` (value
0); the slot of position t is the softmax over positions 0..t of the keys, times the values,
clamped to [0, count] and rounded (in f32, halves away from zero). An activating token is embedded as its
`adapters.token_ids_substitute` token. With `rope.scaling.finetuned` false nothing rotates."""
import numpy as np

from gguf_ref import GModel, dequant, read_gguf


class GswModel(GModel):
    def __init__(self, path):
        super().__init__(path)
        data, meta, t = read_gguf(path)
        arch = meta["general.architecture"]
        g = lambda k, d=None: meta.get(f"{arch}.{k}", d)
        n = g("adapters.count")
        self.n_ad = n
        self.gain = float(g("adapters.router_gain", 0.0))
        act = [int(v) for v in g("adapters.token_ids_activate")]
        sub = [int(v) for v in g("adapters.token_ids_substitute")]
        self.slot_of = {tk: i + 1 for i, tk in enumerate(act)}
        self.sub_of = dict(zip(act, sub))
        if not g("rope.scaling.finetuned", True):
            self.rope_on = [False] * self.n_layers
        self.lora = []
        for i in range(self.n_layers):
            p = f"blk.{i}"
            d = {}
            for k, nm in (("q", "attn_q"), ("k", "attn_k"), ("v", "attn_v"), ("o", "attn_output"),
                          ("g", "ffn_gate"), ("u", "ffn_up"), ("d", "ffn_down")):
                d[k] = (self.mat3(data, t[f"{p}.{nm}.lora_a"]), self.mat3(data, t[f"{p}.{nm}.lora_b"]))
            self.lora.append(d)
        self.toks = []

    @staticmethod
    def mat3(data, info):
        shape = info[1]  # numpy order: slots, rows, cols
        return dequant(data, info).astype(np.float64).reshape(shape)

    def delta(self, ab, x, s):
        a, b = ab
        return b[s] @ (a[s] @ x)

    def slot(self):
        # In f32, position by position, as llama.cpp's attention: with two adapters seen the
        # others' weights vanish and the mean lands on .5, which rounds away from zero.
        f = np.float32
        mx = f(self.gain if any(tk in self.slot_of for tk in self.toks) else -self.gain)
        num, den = f(0.0), f(0.0)
        for tk in self.toks:
            e = np.exp(f(self.gain if tk in self.slot_of else -self.gain) - mx, dtype=f)
            num = f(num + e * f(self.slot_of.get(tk, 0)))
            den = f(den + e)
        v = min(max(float(f(num / den)), 0.0), float(self.n_ad))
        return int(np.floor(v + 0.5))

    def step(self, tok, pos):
        self.toks.append(tok)
        s = self.slot()
        x = self.embed[self.sub_of.get(tok, tok)].astype(np.float64) * self.emb_scale
        nh, nkv, hd = self.n_heads, self.n_kv, self.hd
        for i, L in enumerate(self.layers):
            lr = self.lora[i]
            h = self.norm(x, L["ln1"], L["ln1b"])
            q = L["q_proj"] @ h + self.delta(lr["q"], h, s)
            k = L["k_proj"] @ h + self.delta(lr["k"], h, s)
            v = L["v_proj"] @ h + self.delta(lr["v"], h, s)
            q, k = q.reshape(nh, hd), k.reshape(nkv, hd)
            if self.rope_on[i]:
                q = self.rope_at(q, pos, self.inv)
                k = self.rope_at(k, pos, self.inv)
            self.k[i].append(k.reshape(nkv, hd))
            self.v[i].append(v.reshape(nkv, hd))
            K, V = np.stack(self.k[i]), np.stack(self.v[i])
            q = q.reshape(nh, hd)
            out = np.empty((nh, hd))
            for hh in range(nh):
                kv = hh // (nh // nkv)
                sc = K[:, kv, :] @ q[hh] * self.scale
                e = np.exp(sc - sc.max())
                out[hh] = (e / e.sum()) @ V[:, kv, :]
            att = out.reshape(-1)
            o = L["o_proj"] @ att + self.delta(lr["o"], att, s)
            x = x + o * self.res_scale
            h = self.norm(x, L["ln2"], L["ln2b"])
            gt = L["gate_proj"] @ h + self.delta(lr["g"], h, s)
            u = L["up_proj"] @ h + self.delta(lr["u"], h, s)
            a = gt / (1.0 + np.exp(-gt)) * u
            x = x + (L["down_proj"] @ a + self.delta(lr["d"], a, s)) * self.res_scale
        x = self.norm(x, self.norm_w, self.norm_b)
        y = np.concatenate([self.head[r:r + 16384] @ x for r in range(0, self.head.shape[0], 16384)])
        return y / self.logit_scale
