"""Metis 1.6 in float64, as llama.cpp's metis16 graph computes it (src/models/metis16.cpp): the
physical layers (Mamba-2 or attention without positions, then a latent mixture of experts) run
`pass_count` times, each pass with its own caches and states; the hidden state is
`hyper_connection.count` streams, read into each sublayer by a mix and a read vector of the pass
and written back by a write vector; a depth memory of entries made inside the token (after each
attention layer and at the end of each pass) is read before each layer and blends into the
streams; the router reads the latent and routing features. The reference for src/llm/metis.ail."""
import numpy as np

import ssm_ref
from gguf_ref import dequant, dequant_rows, read_gguf


def silu(x):
    return x / (1.0 + np.exp(-x))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


class MetisModel:
    def __init__(self, path):
        from gguf_ref import GModel
        data, meta, t = read_gguf(path)
        self.data, self.t = data, t
        a = "metis16"
        g = lambda k, d=None: meta.get(f"{a}.{k}", d)
        self.n_layers = g("block_count")
        self.n_pass = g("metis.pass_count")
        self.n_phys = self.n_layers // self.n_pass
        self.dim, self.nh = g("embedding_length"), g("attention.head_count")
        kv = g("attention.head_count_kv")
        self.kvl = kv if isinstance(kv, list) else [kv] * self.n_layers
        self.hd = g("attention.key_length", self.dim // self.nh)
        self.eps = g("attention.layer_norm_rms_epsilon")
        self.ns = g("hyper_connection.count")
        self.n_mem = g("metis.memory_length")
        self.used = g("expert_used_count")
        self.lim = g("metis.continuation_logit_limit")
        get = lambda name: GModel.cached(path, data, t[name]) if name in t else None
        vec = lambda name: dequant(data, t[name]).astype(np.float64).reshape(-1)
        self.vec = vec
        f64 = lambda name: np.asarray(get(name), dtype=np.float64)
        self.se = f64("stream_embd.weight").reshape(self.dim, self.ns)
        for n in ("state_write", "meta_write", "query", "key", "value", "out",
                  "route_state", "route_retr", "route_diff", "route_hist"):
            setattr(self, "m_" + n, get(f"depth_mem_{n}.weight"))
        for n in ("query", "key", "value", "out", "route", "stream_gate"):
            setattr(self, "mb_" + n, vec(f"depth_mem_{n}.bias"))
        self.eb = f64("depth_mem_entry_bias.weight")
        self.sg = f64("depth_mem_stream_gate.weight").reshape(self.ns, self.dim)
        self.c_state, self.c_retr = get("cont_hidden_state.weight"), get("cont_hidden_retr.weight")
        self.c_diff, self.c_route = get("cont_hidden_diff.weight"), get("cont_hidden_route.weight")
        self.c_b = vec("cont_hidden.bias")
        self.c_out, self.c_out_b = vec("cont_output.weight"), vec("cont_output.bias")[0]
        self.L = []
        for i in range(self.n_phys):
            p = f"blk.{i}"
            L = {k: vec(f"{p}.{k}.weight") for k in (
                "attn_norm", "ffn_norm", "hc_attn_mix", "hc_attn_read", "hc_attn_write",
                "hc_ffn_mix", "hc_ffn_read", "hc_ffn_write")}
            L["ssm"] = ssm_ref.load(meta, a, t, get, i)
            if L["ssm"] is None:
                L["qkv"], L["o"] = get(f"{p}.attn_qkv.weight"), get(f"{p}.attn_output.weight")
                L["ld"], L["lu"] = get(f"{p}.attn_pass_lora_down.weight"), get(f"{p}.attn_pass_lora_up.weight")
                L["pg"] = vec(f"{p}.attn_pass_gate.weight")
            L["lat_d"], L["lat_u"] = get(f"{p}.ffn_latent_down.weight"), get(f"{p}.ffn_latent_up.weight")
            L["router"] = f64(f"{p}.ffn_gate_inp.weight")
            L["router_b"], L["sel_b"] = vec(f"{p}.ffn_gate_inp.bias"), vec(f"{p}.exp_probs_b.bias")
            L["ee"] = f64(f"{p}.ffn_exp_embd.weight").reshape(len(L["router"]), -1)
            L["gu"], L["down"] = get(f"{p}.ffn_gate_up_exps.weight"), get(f"{p}.ffn_down_exps.weight")
            L["sh"] = [get(f"{p}.ffn_{w}_shexp.weight") for w in ("gate", "up", "down")]
            self.L.append(L)
        self.norm = vec("output_norm.weight")
        self.head = get("output.weight") if "output.weight" in t else get("token_embd.weight")
        self.K = [[] for _ in range(self.n_layers)]
        self.V = [[] for _ in range(self.n_layers)]
        self.st = [ssm_ref.new_state(self.L[i % self.n_phys]["ssm"]) if self.L[i % self.n_phys]["ssm"] else None
                   for i in range(self.n_layers)]
        self.cfg = {"eos_token_id": [meta.get("tokenizer.ggml.eos_token_id")]}

    def rms(self, x, w=None):
        y = x / np.sqrt(np.mean(x * x) + self.eps)
        return y * w if w is not None else y

    def hc_read(self, xs, mix, read, norm, p):
        ns = self.ns
        m = mix.reshape(-1, ns, ns)[p]
        mixed = m @ xs
        src = read.reshape(-1, ns)[p] @ xs
        return self.rms(src, norm), mixed

    def hc_write(self, mixed, write, u, p):
        w = write.reshape(-1, self.ns)[p]
        return mixed + w[:, None] * u[None, :]

    def mem_read(self, xs):
        ns, nm = self.ns, self.n_mem
        bk, bv = np.stack(self.bank_k), np.stack(self.bank_v)
        projs = []
        for s in range(ns):
            q = self.m_query @ xs[s] + self.mb_query
            w = softmax((bk @ q) / np.sqrt(nm))
            projs.append(self.m_out @ (w @ bv) + self.mb_out)
        projs = np.stack(projs)
        gate = sigmoid((xs * self.sg).sum(axis=1) + self.mb_stream_gate)
        return xs + projs * gate[:, None], projs.mean(axis=0)

    def mem_write(self, xs, summ, ent, conf, cont, entry):
        meta = np.concatenate([summ, [ent, conf, cont]])
        e = self.m_state_write @ xs.mean(axis=0) + self.m_meta_write @ meta + self.eb[entry]
        self.bank_k.append(self.m_key @ e + self.mb_key)
        self.bank_v.append(self.m_value @ e + self.mb_value)

    def route(self, state, summ, diff, hist):
        f = self.m_route_state @ state
        if summ is not None:
            f = f + self.m_route_retr @ summ
        if diff is not None:
            f = f + self.m_route_diff @ diff
        if hist is not None:
            f = f + self.m_route_hist @ hist
        return np.tanh(f + self.mb_route)

    def attn(self, L, li, h, p, pos):
        hd, nh, nkv = self.hd, self.nh, self.kvl[li]
        qkv = L["qkv"] @ h + (L["lu"] @ (L["ld"] @ h)) * L["pg"][p]
        q = qkv[:nh * hd].reshape(nh, hd)
        k = qkv[nh * hd:(nh + nkv) * hd].reshape(nkv, hd)
        v = qkv[(nh + nkv) * hd:].reshape(nkv, hd)
        self.K[li].append(k)
        self.V[li].append(v)
        K, V = np.stack(self.K[li]), np.stack(self.V[li])
        rep = nh // nkv
        out = np.empty((nh, hd))
        for hh in range(nh):
            sc = (K[:, hh // rep, :] @ q[hh]) / np.sqrt(hd)
            sc = np.exp(sc - sc.max())
            out[hh] = (sc / sc.sum()) @ V[:, hh // rep, :]
        return L["o"] @ out.reshape(-1)

    def moe(self, L, h, feats):
        lat = L["lat_d"] @ h
        lg = L["router"] @ np.concatenate([lat, feats]) + L["router_b"]
        sel = lg + L["sel_b"]
        ids = []
        for _ in range(self.used):
            best = -1
            for e in range(len(sel)):
                if e not in ids and (best < 0 or sel[e] > sel[best]):
                    best = e
            ids.append(best)
        w = softmax(lg[ids])
        ffn = L["down"].shape[-1]
        y = np.zeros(len(lat))
        for j, e in enumerate(ids):
            gu = np.asarray(L["gu"][e], dtype=np.float64) @ lat
            y = y + w[j] * (np.asarray(L["down"][e], dtype=np.float64) @ (silu(gu[:ffn]) * gu[ffn:]))
        sg, su, sd = L["sh"]
        y = y + sd @ (silu(sg @ lat) * (su @ lat))
        summ = w @ L["ee"][ids]
        pr = softmax(lg)
        ent = -float(np.sum(pr * np.log(np.clip(pr, 1e-9, 1.0))))
        return L["lat_u"] @ y, summ, ent, float(pr.max())

    def step(self, tok, pos):
        ns = self.ns
        e = dequant_rows(self.data, self.t["token_embd.weight"], tok, tok + 1)[0].astype(np.float64)
        xs = e[None, :] + self.se.T
        self.bank_k, self.bank_v = [], []
        prev = xs.mean(axis=0)
        hist, cont, entry = None, 0.0, 0
        summ = ent = conf = None
        for p in range(self.n_pass):
            for ip in range(self.n_phys):
                li = p * self.n_phys + ip
                L = self.L[ip]
                retr = None
                if self.bank_k:
                    xs, retr = self.mem_read(xs)
                feats = self.route(xs.mean(axis=0), retr, None, hist)
                h, mixed = self.hc_read(xs, L["hc_attn_mix"], L["hc_attn_read"], L["attn_norm"], p)
                if L["ssm"] is None:
                    cur = self.attn(L, li, h, p, pos)
                else:
                    cur = ssm_ref.forward(L["ssm"], self.st[li], h, self.eps)
                xs = self.hc_write(mixed, L["hc_attn_write"], cur, p)
                h, mixed = self.hc_read(xs, L["hc_ffn_mix"], L["hc_ffn_read"], L["ffn_norm"], p)
                cur, summ, e1, c1 = self.moe(L, h, feats)
                if L["ssm"] is None or ip == self.n_phys - 1:
                    ent, conf = e1, c1
                xs = self.hc_write(mixed, L["hc_ffn_write"], cur, p)
                hist = 0.5 * summ if hist is None else 0.5 * hist + 0.5 * summ
                if L["ssm"] is None:
                    self.mem_write(xs, summ, ent, conf, cont, entry)
                    entry += 1
            xs, retr = self.mem_read(xs)
            state = xs.mean(axis=0)
            diff = state - prev
            feats = self.route(state, retr, diff, hist)
            hh = silu(self.c_state @ state + self.c_retr @ retr + self.c_diff @ diff + self.c_route @ feats + self.c_b)
            logit = float(self.c_out @ hh) + self.c_out_b
            scale = max(np.sqrt(np.mean(state * state)), 1e-6)
            innov = np.sqrt(np.mean(diff * diff))
            logit += np.tanh(innov / scale) - 0.5
            cont = float(sigmoid(min(max(logit, -self.lim), self.lim)))
            self.mem_write(xs, summ, ent, conf, cont, entry)
            entry += 1
            prev = state
        x = self.rms(xs.mean(axis=0), self.norm)
        return np.asarray(self.head @ x, dtype=np.float64)
