"""NemoChonk's decoder in float64, as llama.cpp's nemochonk graph computes it
(src/models/nemochonk.cpp): three residual streams, delta-net layers of three updates a token,
one-KV-head attention over the positions its lightning indexer picks, and squared-ReLU experts in a
latent width. The reference for src/llm/nemo.ail."""
import numpy as np

from gguf_ref import dequant, dequant_rows, read_gguf, stop_ids


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def act(u):
    return np.maximum(16.0 * np.tanh(u / 16.0), 0.0) ** 2


class NemoModel:
    def __init__(self, path):
        self.data, self.meta, self.t = read_gguf(path)
        self.cfg = {"eos_token_id": stop_ids(self.meta)}
        g = self.g = lambda k, d=None: self.meta.get(f"nemochonk.{k}", d)
        self.n = g("block_count") - g("nextn_predict_layers", 0)
        self.eps, self.leps = g("attention.layer_norm_rms_epsilon"), g("attention.layer_norm_epsilon")
        self.head, self.on, self.hr = (self.f64(k) for k in ("output.weight", "output_norm.weight", "hc_head_read.weight"))
        self.L = []
        for i in range(self.n):
            p = f"blk.{i}."
            self.L.append({k[len(p):]: self.f64(k) for k in self.t if k.startswith(p)})
        self.st = [dict(k=[], v=[], ik=[], x=[], S=None) for _ in range(self.n)]

    def f64(self, name):
        return dequant(self.data, self.t[name]).astype(np.float64)

    def rms(self, x, w):
        return x / np.sqrt(np.mean(x * x) + self.eps) * w

    def ln(self, x, w, b):
        x = x - x.mean()
        return x / np.sqrt(np.mean(x * x) + self.leps) * w + b

    def att(self, L, st, x):
        g = self.g
        hd, nh, d, h, top = (g(k) for k in ("attention.key_length", "attention.head_count", "attention.indexer.key_length",
                                            "attention.indexer.head_count", "attention.indexer.top_k"))
        st["k"].append(L["attn_k.weight"] @ x)
        st["v"].append(L["attn_v.weight"] @ x)
        st["ik"].append(self.ln(L["indexer.attn_k.weight"] @ x, L["indexer.k_norm.weight"], L["indexer.k_norm.bias"]))
        K, V, I = (np.stack(st[k]) for k in ("k", "v", "ik"))
        if len(K) > top:
            q = L["indexer.attn_q_b.weight"] @ self.ln(x, L["indexer.q_norm.weight"], L["indexer.q_norm.bias"])
            s = np.maximum(I @ q.reshape(h, d).T, 0.0) @ (L["indexer.proj.weight"] @ x)
            keep = np.sort(np.argsort(-s, kind="stable")[:top])
            K, V = K[keep], V[keep]
        a = (L["attn_q.weight"] @ x).reshape(nh, hd) @ K.T / np.sqrt(hd)
        w = np.exp(a - a.max(axis=1, keepdims=True))
        return L["attn_output.weight"] @ (w / w.sum(axis=1, keepdims=True) @ V).reshape(-1)

    def rec(self, L, st, x):
        h, d = self.g("ssm.group_count"), self.g("ssm.state_size")
        v = self.g("ssm.inner_size") // h
        r = len(L["ssm_beta.weight"]) // h
        st["x"].append(np.concatenate([L[f"attn_{k}.weight"] @ x for k in "qkv"]))
        w = L["ssm_conv1d.weight"]
        past = st["x"][-w.shape[1]:]
        c = sum(w[:, w.shape[1] - len(past) + j] * y for j, y in enumerate(past))
        c = c * sig(c)
        n2 = lambda y: y / np.sqrt((y * y).sum(axis=-1, keepdims=True) + 1e-6)
        q = n2(c[:h * d].reshape(h, d))
        k = n2(c[h * d:h * d * (1 + r)].reshape(r, h, d))
        val = c[h * d * (1 + r):].reshape(r, h, v)
        beta = sig(L["ssm_beta.weight"] @ x).reshape(r, h)
        dec = np.logaddexp(0.0, L["ssm_alpha.weight"] @ x + L["ssm_dt.bias"]) * L["ssm_a.weight"]
        lo = self.g("ssm.decay_min", 0.0)
        if lo < 0.0:
            dec = np.clip(dec, lo, 0.0)
        S = np.zeros((h, v, d)) if st["S"] is None else st["S"]
        S = S * np.exp(dec)[:, None, None]
        for j in range(r):
            err = (val[j] - np.einsum("hvd,hd->hv", S, k[j])) * beta[j][:, None]
            S = S + err[:, :, None] * k[j][:, None, :]
        st["S"] = S
        z = L["attn_gate.weight"] @ x
        o = np.einsum("hvd,hd->hv", S, q) / np.sqrt(d) * (z * sig(z)).reshape(h, v)
        o = o / np.sqrt(np.mean(o * o, axis=1, keepdims=True) + self.eps)
        return L["attn_output.weight"] @ (o.reshape(-1) * L["ssm_norm.weight"])

    def moe(self, L, i, x, routed):
        used = self.g("expert_used_count")
        used = used[i] if isinstance(used, list) else used
        lg = L["ffn_gate_inp.weight"] @ routed
        p = sig(lg)
        s = (lg if self.g("router_bias_space") == "logit" else p) + L["exp_probs_b.bias"]
        ids = np.argsort(-s, kind="stable")[:used]
        w = p[ids]
        if self.g("expert_weights_norm"):
            w = w / w.sum()
        w = w * self.g("expert_weights_scale")
        lat = L["ffn_latent_down.weight"] @ routed
        y = sum(a * (L["ffn_down_exps.weight"][e] @ act(L["ffn_up_exps.weight"][e] @ lat)) for a, e in zip(w, ids))
        y = L["ffn_latent_up.weight"] @ self.rms(y, L["ffn_routed_norm.weight"])
        return y + L["ffn_down_shexp.weight"] @ act(L["ffn_up_shexp.weight"] @ x)

    def step(self, tok, pos):
        e = dequant_rows(self.data, self.t["token_embd.weight"], tok, tok + 1)[0].astype(np.float64)
        s = np.stack([e] * 3)
        for i, L in enumerate(self.L):
            read = lambda k, n: self.rms(L[f"hc_{k}_read.weight"] @ s, L[n + ".weight"])
            write = lambda k, y: L[f"hc_{k}_mix.weight"].reshape(3, 3) @ s + np.outer(L[f"hc_{k}_write.weight"], y)
            h = read("attn", "attn_norm")
            routed = read("moe", "ffn_pre_exp_norm") if "hc_moe_read.weight" in L else None
            s = write("attn", (self.rec if "ssm_alpha.weight" in L else self.att)(L, self.st[i], h))
            if "ffn_norm.weight" not in L:
                continue
            h = read("ffn", "ffn_norm")
            y = self.moe(L, i, h, routed) if routed is not None else L["ffn_down.weight"] @ act(L["ffn_up.weight"] @ h)
            s = write("ffn", y)
        return self.head @ self.rms(self.hr @ s, self.on)
