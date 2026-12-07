"""Gemma 3n in float64, as llama.cpp's gemma3n graph computes it (src/models/gemma3n.cpp):
AltUp's four streams, LAuReL, the per-layer inputs, activation sparsity in the first ten
layers, and the last layers attending over the keys and values of layer 18 or 19. The
reference for src/llm/gemma3n.ail; gguf_ref.py runs it for `gemma3n` files."""
import numpy as np

from gguf_ref import GModel, dequant, dequant_rows, read_gguf

ALTUP, ACT, KV_LAYERS, SPARSE_LAYERS, SPARSE_STD = 4, 0, 20, 10, 1.6448533535003662


def gelu(x):
    return 0.5 * x * (1.0 + np.tanh(0.7978845608028654 * (x + 0.044715 * x ** 3)))


class G3nModel(GModel):
    def __init__(self, path):
        super().__init__(path)
        data, meta, t = read_gguf(path)
        self.data, self.t = data, t
        f64 = lambda name: dequant(data, t[name]).astype(np.float64)
        get = lambda name: self.cached(path, data, t[name])
        dim = self.dim
        up, un = get("altup_proj.weight"), get("altup_unembd_proj.weight")
        self.up = [np.asarray(up[k]).reshape(dim, dim) for k in range(ALTUP - 1)]
        self.unembd = [np.asarray(un[k]).reshape(dim, dim) for k in range(ALTUP - 1)]
        self.pl_proj = get("per_layer_model_proj.weight")
        self.pl_norm = f64("per_layer_proj_norm.weight")
        self.pl = len(self.pl_norm)
        self.g = []
        for i in range(self.n_layers):
            p = f"blk.{i}"
            self.g.append({
                "router": f64(f"{p}.altup_router.weight"),
                "router_norm": f64(f"{p}.altup_router_norm.weight"),
                "predict": f64(f"{p}.altup_predict_coef.weight").reshape(ALTUP * ALTUP, ALTUP),
                "correct": f64(f"{p}.altup_correct_coef.weight").reshape(ALTUP, ALTUP),
                "correct_scale": f64(f"{p}.altup_correct_scale.weight"),
                "laurel_l": f64(f"{p}.laurel_l.weight"),
                "laurel_r": f64(f"{p}.laurel_r.weight"),
                "laurel_norm": f64(f"{p}.laurel_post_norm.weight"),
                "inp_gate": get(f"{p}.inp_gate.weight"),
                "proj": get(f"{p}.proj.weight"),
                "post_norm": f64(f"{p}.post_norm.weight"),
            })

    def modalities(self, G, x):
        return np.tanh(G["router"] @ (self.rms(x, G["router_norm"]) / self.dim))

    def step(self, tok, pos):
        dim, eps = self.dim, self.eps
        e = dequant_rows(self.data, self.t["token_embd.weight"], tok, tok + 1)[0].astype(np.float64) * np.sqrt(dim)
        row = dequant_rows(self.data, self.t["per_layer_token_embd.weight"], tok, tok + 1)[0].astype(np.float64)
        proj = (self.pl_proj @ e) / np.sqrt(dim)
        pl = self.pl
        pli = [(self.rms(proj[i * pl:(i + 1) * pl], self.pl_norm) + row[i * pl:(i + 1) * pl] * np.sqrt(pl)) / np.sqrt(2.0)
               for i in range(self.n_layers)]
        xs = [e]
        for k in range(ALTUP - 1):
            a = self.up[k] @ e
            xs.append(a * np.linalg.norm(e) / np.linalg.norm(a))
        xs = np.stack(xs)
        for i, L in enumerate(self.layers):
            G = self.g[i]
            co = (G["predict"] @ self.modalities(G, xs[ACT])).reshape(ALTUP, ALTUP)
            pred = xs + co @ xs
            act = pred[ACT]
            h = self.rms(act, L["ln1"])
            laurel = h + self.rms(G["laurel_r"] @ (G["laurel_l"] @ h), G["laurel_norm"])
            inv = self.inv_swa if self.swa[i] else self.inv
            q = self.qk_norm(L["q_proj"] @ h, L["qn"], self.n_heads)
            q = self.rope_at(q, pos, inv)
            src = i
            if i >= KV_LAYERS:
                src = KV_LAYERS - (2 if self.swa[i] else 1)
            else:
                k = self.qk_norm(L["k_proj"] @ h, L["kn"], self.n_kv)
                k = self.rope_at(k, pos, inv)
                v = (L["v_proj"] @ h).reshape(self.n_kv, self.hd)
                v = v / np.sqrt(np.mean(v * v, axis=1, keepdims=True) + eps)
                self.k[i].append(k)
                self.v[i].append(v)
            K, V = np.stack(self.k[src]), np.stack(self.v[src])
            start = max(0, pos + 1 - self.swa[i]) if self.swa[i] else 0
            rep = self.n_heads // self.n_kv
            out = np.empty((self.n_heads, self.hd))
            for hh in range(self.n_heads):
                kv = hh // rep
                sc = K[start:, kv, :] @ q[hh]
                sc = np.exp(sc - sc.max())
                out[hh] = (sc / sc.sum()) @ V[start:, kv, :]
            o = self.rms(L["o_proj"] @ out.reshape(-1), L["post1"])
            al = (o + act + laurel) / np.sqrt(2.0)
            h2 = self.rms(al, L["ln2"])
            gt, u = L["gate_proj"] @ h2, L["up_proj"] @ h2
            if i < SPARSE_LAYERS:
                cut = gt.mean() + np.sqrt(((gt - gt.mean()) ** 2).sum() / (len(gt) - 1)) * SPARSE_STD
                gt = np.maximum(gt - cut, 0.0)
            dn = self.rms(L["down_proj"] @ (gelu(gt) * u), L["post2"])
            y = dn + al
            cc = G["correct"] @ self.modalities(G, y) + 1.0
            nx = pred + cc[:, None] * (y - act)[None, :]
            gp = gelu(G["inp_gate"] @ (nx[ACT] * G["correct_scale"])) * pli[i]
            pp = self.rms(G["proj"] @ gp, G["post_norm"])
            for j in range(ALTUP):
                if j != ACT:
                    nx[j] = nx[j] + pp
            xs = nx
        t2 = np.linalg.norm(xs[ACT])
        s = xs[ACT].copy()
        k = 0
        for j in range(ALTUP):
            if j != ACT:
                u = self.unembd[k] @ xs[j]
                s = s + u * t2 / np.linalg.norm(u)
                k += 1
        x = self.rms(s / ALTUP, self.norm_w)
        # The head in slices: a float32 table times a float64 vector makes a float64 copy.
        y = np.concatenate([self.head[r:r + 16384].astype(np.float64) @ x for r in range(0, len(self.head), 16384)])
        return self.fin_cap * np.tanh(y / self.fin_cap)
