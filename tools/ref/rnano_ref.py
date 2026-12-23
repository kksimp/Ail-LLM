"""Raon-1 nano (raon1nano) in float64, as the model's own code computes it
(modeling_raon1_nano.py), on the folded tensors of its GGUF files. The reference for
src/llm/rnano.ail, which reads the streams' mix another way (its step, not the table).

`hyper_connection.count` streams; each half of a layer reads `sum pre_i x_i` and writes stream d as
`post_d * out + sum_s H[d][s] x_s`, from `m = hc_*_fn . flat / sqrt(mean(flat^2) + eps) + hc_*_base`:
pre = sigmoid(m[:S]), post = magnitude * sigmoid(m[S:2S]), and H from `hc_*_chart` (a matrix A,
then S x S numbers c, then S x S numbers b): e = A m, rho = 1 + max(0, max(e * c)), H = b + e / rho.
Delta attention where `head_count_kv` is 0 (`attn_qkv` holds the output gate too, `ssm_f_a` the rates
and the rates plus the write gate), else latent attention with no rotation and an output gate. After
the MLP every stream gets norm(proj . (gelu(inp_gate . sum of the streams) * the layer's input))."""
import numpy as np

from gguf_ref import GModel, dequant, dequant_rows, read_gguf, stop_ids

sig = lambda v: 1.0 / (1.0 + np.exp(-v))
sp = lambda v: np.logaddexp(0.0, v)


def rms(x, w, eps):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w


class RNanoModel:
    def __init__(self, path):
        data, meta, t = read_gguf(path)
        self.data, self.t = data, t
        g = lambda k, d=None: meta.get(f"raon1nano.{k}", d)
        get = lambda name: GModel.cached(path, data, t[name])
        vec = lambda name: dequant(data, t[name]).astype(np.float64).reshape(-1)
        self.S, self.heps, self.mag = (g(f"hyper_connection.{k}") for k in ("count", "epsilon", "magnitude"))
        self.eps, self.leps = g("attention.layer_norm_rms_epsilon"), g("attention.latent_norm_rms_epsilon")
        self.hk, self.lb = g("kda.head_dim"), g("kda.gate_lower_bound")
        self.rank, self.rope = g("attention.kv_lora_rank"), g("rope.dimension_count")
        self.kq = 1.0 / np.sqrt(g("attention.key_length_mla"))
        nh, kv = g("attention.head_count"), g("attention.head_count_kv")
        self.pl = g("embedding_length_per_layer_input")
        self.plp, self.pln = get("per_layer_model_proj.weight"), vec("per_layer_proj_norm.weight")
        self.out_norm = vec("output_norm.weight")
        self.head = get("output.weight" if "output.weight" in t else "token_embd.weight")
        self.cfg = {"eos_token_id": stop_ids(meta)}
        self.L = []
        for i in range(g("block_count") - g("nextn_predict_layers", 0)):
            p = f"blk.{i}."
            L = {n: get(p + n + ".weight") for n in ("attn_output", "ffn_up", "ffn_down", "inp_gate", "proj",
                                                     "hc_attn_fn", "hc_ffn_fn")}
            L.update({n: vec(p + n + ".weight") for n in ("attn_norm", "ffn_norm", "post_norm", "hc_attn_base",
                                                          "hc_attn_chart", "hc_ffn_base", "hc_ffn_chart")})
            L["nh"] = nh[i]
            if kv[i] == 0:
                L.update({n: get(p + n + ".weight") for n in ("attn_qkv", "ssm_f_a", "ssm_f_b")})
                L["conv"] = vec(p + "ssm_conv1d.weight").reshape(3 * nh[i] * self.hk, -1)
                L["dt"], L["norm"] = vec(p + "ssm_dt.bias"), vec(p + "ssm_norm.weight")
                L["hist"], L["M"] = [], np.zeros((nh[i], self.hk, self.hk))
            else:
                L.update({n: get(p + n + ".weight") for n in ("attn_q_a", "attn_q_b", "attn_kv_a_mqa", "attn_gate")})
                L["qn"], L["kvn"] = vec(p + "attn_q_a_norm.weight"), vec(p + "attn_kv_a_norm.weight")
                L["kb"] = dequant(data, t[p + "attn_k_b.weight"]).astype(np.float64).reshape(nh[i], self.rank, -1)
                L["vb"] = dequant(data, t[p + "attn_v_b.weight"]).astype(np.float64).reshape(nh[i], -1, self.rank)
                L["keys"], L["vals"] = [], []
            self.L.append(L)

    def pre(self, xs, L, site):
        S = self.S
        flat = xs.reshape(-1)
        m = L[f"hc_{site}_fn"] @ flat / np.sqrt(np.mean(flat * flat) + self.heps) + L[f"hc_{site}_base"]
        ch, n = L[f"hc_{site}_chart"], S * S * len(m)
        e = ch[:n].reshape(S * S, len(m)) @ m
        rho = 1.0 + max(0.0, np.max(e * ch[n:n + S * S]))
        # The table's rows go by the source stream first.
        H = (ch[n + S * S:] + e / rho).reshape(S, S).T
        return sig(m[:S]) @ xs, self.mag * sig(m[S:2 * S]), H

    def delta(self, L, h):
        nh, hk = L["nh"], self.hk
        n = nh * hk
        both = L["attn_qkv"] @ h
        L["hist"] = (L["hist"] + [both[:3 * n]])[-L["conv"].shape[1]:]
        c = sum(x * w for x, w in zip(L["hist"][::-1], L["conv"].T[::-1]))
        q, k, v = (c * sig(c)).reshape(3, nh, hk)
        l2 = lambda x: x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)
        q, k = l2(q), l2(k)
        f = L["ssm_f_a"] @ h
        rk = len(f) - 2 * nh
        b, bw = f[rk:rk + nh], f[rk + nh:]
        decay = np.exp(self.lb * sig(L["ssm_f_b"] @ f[:rk] + L["dt"])).reshape(nh, 1, hk)
        v = v * np.exp(sp(-b) - sp(-bw))[:, None]
        M = L["M"] * decay
        M = M + sig(b)[:, None, None] * (v - np.einsum("hvk,hk->hv", M, k))[:, :, None] * k[:, None, :]
        L["M"] = M
        o = rms(np.einsum("hvk,hk->hv", M, q) / np.sqrt(hk), L["norm"], self.eps)
        return L["attn_output"] @ (o.reshape(-1) * sig(both[3 * n:]))

    def latent(self, L, h):
        nh, rank = L["nh"], self.rank
        q = (L["attn_q_b"] @ rms(L["attn_q_a"] @ h, L["qn"], self.leps)).reshape(nh, -1)
        kv = L["attn_kv_a_mqa"] @ h
        lat = rms(kv[:rank], L["kvn"], self.leps)
        # Keys and values unfolded a head, as the model's code keeps them.
        L["keys"].append(np.concatenate([np.einsum("hrn,r->hn", L["kb"], lat), np.tile(kv[rank:], (nh, 1))], 1))
        L["vals"].append(np.einsum("hvr,r->hv", L["vb"], lat))
        sc = np.einsum("hn,thn->ht", q, np.array(L["keys"])) * self.kq
        p = np.exp(sc - sc.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        o = np.einsum("ht,thv->hv", p, np.array(L["vals"])).reshape(-1)
        return L["attn_output"] @ (o * sig(L["attn_gate"] @ h))

    def step(self, tok, pos):
        row = lambda n: dequant_rows(self.data, self.t[n], tok, tok + 1).astype(np.float64).reshape(-1)
        x = row("token_embd.weight")
        xs = np.tile(x, (self.S, 1))
        pli = (rms((self.plp @ x).reshape(-1, self.pl), self.pln, self.eps)
               + np.sqrt(self.pl) * row("per_layer_token_embd.weight").reshape(-1, self.pl)) / np.sqrt(2.0)
        for i, L in enumerate(self.L):
            cur, post, H = self.pre(xs, L, "attn")
            h = rms(cur, L["attn_norm"], self.eps)
            y = self.delta(L, h) if "M" in L else self.latent(L, h)
            xs = H @ xs + post[:, None] * y
            cur, post, H = self.pre(xs, L, "ffn")
            g, u = np.split(L["ffn_up"] @ rms(cur, L["ffn_norm"], self.eps), 2)
            xs = H @ xs + post[:, None] * (L["ffn_down"] @ (g * sig(g) * u))
            z = L["inp_gate"] @ xs.sum(0)
            z = 0.5 * z * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (z + 0.044715 * z ** 3)))
            xs = xs + rms(L["proj"] @ (z * pli[i]), L["post_norm"], self.eps)
        y = rms(xs.mean(0), self.out_norm, self.eps)
        return np.concatenate([self.head[r:r + 16384] @ y for r in range(0, self.head.shape[0], 16384)])
