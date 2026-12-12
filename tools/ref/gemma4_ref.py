"""Gemma 4's dense decoders in float64, as llama.cpp's gemma4 graph computes them
(src/models/gemma4.cpp): heads of their own width in the sliding-window and global layers,
q, k and v norms, unscaled attention, GeGLU, the per-layer inputs, the output scale and the
shared keys and values of the last layers. The reference for src/llm/gemma4.ail. Other decoders whose
window layers have heads of their own width (Domyn-Edge) run here too: their own activation, the scale
1 / sqrt of each layer's width, rotation only where rope_on says, values without a norm."""
import numpy as np

from gguf_ref import GModel, dequant, dequant_rows, read_gguf


def gelu(x):
    return 0.5 * x * (1.0 + np.tanh(0.7978845608028654 * (x + 0.044715 * x ** 3)))


class G4Model(GModel):
    def __init__(self, path):
        super().__init__(path)
        data, meta, t = read_gguf(path)
        self.data, self.t = data, t
        arch = meta["general.architecture"]
        self.g4 = arch == "gemma4"
        g = lambda k, d=None: meta.get(f"{arch}.{k}", d)
        f64 = lambda name: dequant(data, t[name]).astype(np.float64)
        get = lambda name: self.cached(path, data, t[name])
        self.hd_full = g("attention.key_length")
        self.hd_swa = g("attention.key_length_swa", self.hd_full)
        nr = g("rope.dimension_count_swa", self.hd_swa)
        self.inv_g4swa = 1.0 / (g("rope.freq_base_swa", 10000.0 if self.g4 else g("rope.freq_base", 10000.0)) ** (np.arange(nr // 2, dtype=np.float64) * 2.0 / nr))
        self.kv_from = self.n_layers - g("attention.shared_kv_layers", 0)
        self.has_pl = "per_layer_token_embd.weight" in t
        if self.has_pl:
            self.pl_proj = get("per_layer_model_proj.weight")
            self.pl_norm = f64("per_layer_proj_norm.weight")
            self.pl = len(self.pl_norm)
        self.g = []
        for i in range(self.n_layers):
            p = f"blk.{i}"
            G = {"out_scale": f64(f"{p}.layer_output_scale.weight")[0] if f"{p}.layer_output_scale.weight" in t else 1.0}
            if self.has_pl:
                G.update({"inp_gate": f64(f"{p}.inp_gate.weight"), "proj": f64(f"{p}.proj.weight"),
                          "post_norm": f64(f"{p}.post_norm.weight")})
            self.g.append(G)

    def heads(self, v, nh, hd, w):
        v = v.reshape(nh, hd)
        v = v / np.sqrt(np.mean(v * v, axis=1, keepdims=True) + self.eps)
        return v * w if w is not None else v

    def rope(self, x, pos, inv):
        half = x.shape[-1] // 2
        ang = pos * inv
        c, s = np.cos(ang), np.sin(ang)
        a, b = x[..., :half], x[..., half:]
        return np.concatenate([a * c - b * s, b * c + a * s], axis=-1)

    def step(self, tok, pos):
        dim = self.dim
        x = dequant_rows(self.data, self.t["token_embd.weight"], tok, tok + 1)[0].astype(np.float64)
        x = x * np.sqrt(dim) if self.g4 else x * self.emb_scale
        if self.has_pl:
            pl = self.pl
            row = dequant_rows(self.data, self.t["per_layer_token_embd.weight"], tok, tok + 1)[0].astype(np.float64)
            proj = (self.pl_proj @ x) / np.sqrt(dim)
            pli = [(self.rms(proj[i * pl:(i + 1) * pl], self.pl_norm) + row[i * pl:(i + 1) * pl] * np.sqrt(pl)) / np.sqrt(2.0)
                   for i in range(self.n_layers)]
        for i, L in enumerate(self.layers):
            G = self.g[i]
            swa = bool(self.swa[i])
            hd = self.hd_swa if swa else self.hd_full
            inv = self.inv_g4swa if swa else self.inv
            h = self.rms(x, L["ln1"])
            rot = (lambda v: self.rope(v, pos, inv)) if self.rope_on[i] else (lambda v: v)
            q = rot(self.heads(L["q_proj"] @ h, self.n_heads, hd, L["qn"]))
            src = i if i < self.kv_from else self.kv_from - (2 if swa else 1)
            if src == i:
                k = rot(self.heads(L["k_proj"] @ h, self.n_kv, hd, L["kn"]))
                v = self.heads(L["v_proj"] @ h, self.n_kv, hd, None) if self.g4 else (L["v_proj"] @ h).reshape(self.n_kv, hd)
                self.k[i].append(k)
                self.v[i].append(v)
            K, V = np.stack(self.k[src]), np.stack(self.v[src])
            start = max(0, pos + 1 - self.swa[i]) if swa else 0
            rep = self.n_heads // self.n_kv
            out = np.empty((self.n_heads, hd))
            for hh in range(self.n_heads):
                kv = hh // rep
                sc = (K[start:, kv, :] @ q[hh]) * (1.0 if self.g4 else 1.0 / np.sqrt(hd))
                sc = np.exp(sc - sc.max())
                out[hh] = (sc / sc.sum()) @ V[start:, kv, :]
            post = lambda v, w: self.rms(v, w) if w is not None else v
            ao = post(L["o_proj"] @ out.reshape(-1), L["post1"]) + x
            h2 = self.rms(ao, L["ln2"])
            gt = L["gate_proj"] @ h2
            act = gelu(gt) if self.gelu else gt / (1.0 + np.exp(-gt))
            y = post(L["down_proj"] @ (act * (L["up_proj"] @ h2)), L["post2"]) + ao
            if self.has_pl:
                gp = gelu(G["inp_gate"] @ y) * pli[i]
                y = y + self.rms(G["proj"] @ gp, G["post_norm"])
            x = y * G["out_scale"]
        x = self.rms(x, self.norm_w)
        y = np.concatenate([self.head[r:r + 16384].astype(np.float64) @ x for r in range(0, len(self.head), 16384)])
        return self.fin_cap * np.tanh(y / self.fin_cap) if self.fin_cap else y
