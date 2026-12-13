"""Qwen4-Exp (qwen4exp) in float64, as llama.cpp's graph computes it (src/models/qwen4exp.cpp).
The reference for src/llm/q4x.ail.

The hidden state is `hyper_connection.count` streams (hc), each the embedding at first. Before a
sublayer, each stream is RMS-normed with its own row of `hc_*_norm` (xn); `hc_*_down xn / hc`
through SiLU and `hc_*_up` gives a gate of every stream's every feature; the sublayer reads the
mean over the streams of `xn * sigmoid(gate)`, and stream s adds the output times
`2 sigmoid(hc_*_inject xn / hc)[s]`. The last such read (`output_hc_*`, no inject) is the output
norm.

Layers are Qwen 3.5's gated delta nets (the heads' normed outputs times the sigmoid, not the SiLU,
of z) or its gated attention (query and gate a head, query and key RMS-normed, the first
`rope.dimension_count` features turned NeoX-style, output times sigmoid of the gate). Attention
layers whose `attention.compress_ratios` entry r is not 0 read only some positions (QSA): an
indexer key `indexer.k_proj x` is kept a position; block j of r positions has the key
`rms(mean of its members' keys) k_norm` turned at `j r`; the query heads
`rms(indexer.q_proj x) q_norm` turned at the position score each complete block
`sum_h relu(q_h . key) / sqrt(key_length)`, and attention reads the members of the
`top_k / r` best and the positions after the last complete block.

The experts are Qwen 3.5's (softmax, the picked weights normed, a sigmoid-gated shared expert).

PLE, before the `ple.layers` layer: the token and the `ngram_size - 1` before it (an EOS or a
missing one, and every one before it, reads as EOS) hash, for each n from 2, to `heads_per_ngram`
rows of `per_layer_token_embd`; `ple_key` of them gives each stream a key, `ple_value` a value.
Stream s's gate is `sigmoid(sign(d) sqrt(max(|d|, 1e-6)))`, `d = rms(key_s) nk_s . rms(x_s) nq_s /
sqrt(dim)`; `value * gate_s`, RMS-normed by `ple_norm_conv` a stream, goes through a causal
depthwise convolution of `ple.conv_kernel` taps `ngram_size` positions apart and SiLU, and stream s
adds `value * gate_s` plus that."""
import numpy as np

from ds4_ref import f16
from gguf_ref import GModel, dequant, dequant_rows, read_gguf, stop_ids


class Q4xModel(GModel):
    def __init__(self, path, kv16=False):
        data, meta, t = read_gguf(path)
        self.data, self.t, self.kv16 = data, t, kv16
        arch = meta["general.architecture"]
        g = lambda k, d=None: meta.get(f"{arch}.{k}", d)
        get = lambda name: GModel.cached(path, data, t[name]).astype(np.float64)
        vec = lambda name: dequant(data, t[name]).astype(np.float64).reshape(-1)
        self.n_layers = g("block_count") - g("nextn_predict_layers", 0)
        self.dim, self.nh, self.nkv = g("embedding_length"), g("attention.head_count"), g("attention.head_count_kv")
        self.hd = g("attention.key_length")
        self.eps = g("attention.layer_norm_rms_epsilon")
        self.ln, self.groups, self.rms_bias, self.mscale, self.post_eps = False, 1, False, 1.0, None
        self.hc, self.lr = g("hyper_connection.count"), g("hyper_connection.low_rank")
        nr = g("rope.dimension_count")
        self.inv = g("rope.freq_base", 10000.0) ** (-np.arange(nr // 2, dtype=np.float64) * 2.0 / nr)
        rec = g("attention.recurrent_layers")
        if rec is None:
            iv = g("full_attention_interval", 4)
            rec = [(i + 1) % iv != 0 for i in range(self.n_layers)]
        self.ratios = list(g("attention.compress_ratios", [0] * self.n_layers))[:self.n_layers]
        self.nih, self.idim, self.top = g("attention.indexer.head_count"), g("attention.indexer.key_length"), g("attention.indexer.top_k")
        self.kp = max(self.ratios) if self.ratios else 0
        self.ple = list(g("ple.layers", []) or [])
        if self.ple:
            self.ng, self.per = g("ple.ngram_size"), g("ple.heads_per_ngram")
            self.mult = [int(v) for v in g("ple.layer_multipliers")]
            self.offs = [int(v) for v in g("ple.head_offsets")]
            self.sizes = [int(v) for v in g("ple.head_vocab_sizes")]
            self.eos = g("ple.eos_token_id")
            self.etab = t["per_layer_token_embd.weight"]
            self.pk = g("ple.conv_kernel")
            self.tsc = vec("per_layer_token_embd.scale")[0] if "per_layer_token_embd.scale" in t else 1.0
        hcm = lambda p: {"norm": vec(f"{p}_norm.weight"), "up": get(f"{p}_up.weight"),
                         "di": get(f"{p}_down_inject.weight") if f"{p}_down_inject.weight" in t else None,
                         "down": get(f"{p}_down.weight") if f"{p}_down.weight" in t else None,
                         "inj": get(f"{p}_inject.weight") if f"{p}_inject.weight" in t else None}
        self.toks = []
        self.L = []
        for i in range(self.n_layers):
            p = f"blk.{i}"
            L = {"i": i, "hca": hcm(f"{p}.hc_attn"), "hcf": hcm(f"{p}.hc_ffn"), "rec": bool(rec[i]), "r": self.ratios[i]}
            if L["rec"]:
                hk, nk, nv = g("ssm.state_size"), g("ssm.group_count"), g("ssm.time_step_rank")
                hv = g("ssm.inner_size") // nv
                if f"{p}.attn_qkv_gate.weight" in t:
                    both = get(f"{p}.attn_qkv_gate.weight")
                    qkv, z = both[:2 * nk * hk + nv * hv], both[2 * nk * hk + nv * hv:]
                else:
                    qkv, z = get(f"{p}.attn_qkv.weight"), get(f"{p}.attn_gate.weight")
                if f"{p}.ssm_beta_alpha.weight" in t:
                    ba = get(f"{p}.ssm_beta_alpha.weight")
                else:
                    ba = np.concatenate([get(f"{p}.ssm_beta.weight"), get(f"{p}.ssm_alpha.weight")])
                L["gdn"] = {"qkv": qkv, "z": z, "ba": ba, "tiled": True, "sig": True,
                            "dt": vec(f"{p}.ssm_dt.bias"), "a": vec(f"{p}.ssm_a"),
                            "w": get(f"{p}.ssm_conv1d.weight"), "norm": vec(f"{p}.ssm_norm.weight"),
                            "out": get(f"{p}.ssm_out.weight"), "hk": hk, "nk": nk, "nv": nv, "hv": hv,
                            "hist": [], "S": None}
            else:
                L.update(q=get(f"{p}.attn_q.weight"), k=get(f"{p}.attn_k.weight"), v=get(f"{p}.attn_v.weight"),
                         o=get(f"{p}.attn_output.weight"), qn=vec(f"{p}.attn_q_norm.weight"),
                         kn=vec(f"{p}.attn_k_norm.weight"), K=[], V=[])
                if L["r"]:
                    L.update(iq=get(f"{p}.indexer.q_proj.weight"), ik=get(f"{p}.indexer.k_proj.weight"),
                             iqn=vec(f"{p}.indexer.q_norm.weight"), ikn=vec(f"{p}.indexer.k_norm.weight"),
                             raw=[], pools=[])
            if i in self.ple:
                L.update(pkey=get(f"{p}.ple_key.weight"), pval=get(f"{p}.ple_value.weight"),
                         pnk=vec(f"{p}.ple_norm_key.weight"), pnq=vec(f"{p}.ple_norm_query.weight"),
                         pnc=vec(f"{p}.ple_norm_conv.weight"), pw=get(f"{p}.ple_conv1d.weight").reshape(self.hc * self.dim, -1),
                         phist=[])
            L["moe"] = self.load_moe(arch, meta, t, data, i)
            L["moe"]["norm"] = True
            L["moe"]["gating"] = 1
            self.L.append(L)
        self.head_hc = hcm("output_hc")
        self.embed_t = t["token_embd.weight"]
        self.head = get("output.weight") if "output.weight" in t else get("token_embd.weight")
        self.cfg = {"eos_token_id": stop_ids(meta)}

    def rms1(self, x):
        return x / np.sqrt(np.mean(x * x) + self.eps)

    def hc_mix(self, X, H):
        hc, d = self.hc, self.dim
        xn = np.stack([self.rms1(X[s]) * H["norm"][s * d:(s + 1) * d] for s in range(hc)])
        flat = xn.reshape(-1)
        inj = None
        if H["di"] is not None:
            li = H["di"] @ flat / hc
            lo, inj = li[:self.lr], li[self.lr:]
        else:
            lo = H["down"] @ flat / hc
            if H["inj"] is not None:
                inj = H["inj"] @ flat / hc
        lo = lo / (1.0 + np.exp(-lo))
        gate = (H["up"] @ lo).reshape(hc, d)
        mixed = np.mean(xn / (1.0 + np.exp(-gate)), axis=0)
        return mixed, inj

    def hc_add(self, X, y, inj):
        w = 2.0 / (1.0 + np.exp(-inj))
        return np.stack([X[s] + y * w[s] for s in range(self.hc)])

    def rope(self, x, pos):
        return self.rope_neox(x, pos, self.inv)

    def attn(self, L, h, pos):
        nh, nkv, hd = self.nh, self.nkv, self.hd
        qf = (L["q"] @ h).reshape(nh, 2 * hd)
        q, gate = qf[:, :hd], qf[:, hd:].reshape(-1)
        k = (L["k"] @ h).reshape(nkv, hd)
        v = (L["v"] @ h).reshape(nkv, hd)
        q = self.rope(np.stack([self.rms(x, L["qn"]) for x in q]), pos)
        k = self.rope(np.stack([self.rms(x, L["kn"]) for x in k]), pos)
        L["K"].append(f16(k) if self.kv16 else k)
        L["V"].append(f16(v) if self.kv16 else v)
        sel = list(range(pos + 1))
        if L["r"]:
            sel = self.qsa(L, h, pos)
        K = np.array([L["K"][j] for j in sel])
        V = np.array([L["V"][j] for j in sel])
        out = np.empty((nh, hd))
        for hh in range(nh):
            kh = hh // (nh // nkv)
            s = K[:, kh] @ q[hh] / np.sqrt(hd)
            e = np.exp(s - s.max())
            out[hh] = (e / e.sum()) @ V[:, kh]
        out = out.reshape(-1) / (1.0 + np.exp(-gate))
        return L["o"] @ out

    def qsa(self, L, h, pos):
        r, d = L["r"], self.idim
        kr = L["ik"] @ h
        L["raw"].append(f16(kr) if self.kv16 else kr)
        if (pos + 1) % r == 0:
            j = pos // r
            pk = self.rms(np.mean(L["raw"][j * r:(j + 1) * r], axis=0), L["ikn"])
            pk = self.rope(pk.reshape(1, d), j * r).reshape(-1)
            L["pools"].append(f16(pk) if self.kv16 else pk)
        q = (L["iq"] @ h).reshape(self.nih, d)
        q = self.rope(np.stack([self.rms(x, L["iqn"]) for x in q]), pos)
        nv = (pos + 1) // r
        sc = [np.sum(np.maximum(q @ L["pools"][j], 0.0)) / np.sqrt(d) for j in range(nv)]
        picks = sorted(sorted(range(nv), key=lambda j: (-sc[j], j))[:self.top // r])
        sel = [j * r + m for j in picks for m in range(r)]
        return sel + list(range(nv * r, pos + 1))

    def ple_rows(self, pos):
        ctx = [self.toks[pos]]
        cut = False
        for s in range(1, self.ng):
            tk = self.toks[pos - s] if pos - s >= 0 else -1
            cut = cut or tk < 0 or tk == self.eos
            ctx.append(self.eos if cut else tk)
        M = (1 << 64) - 1
        rows = []
        for n in range(2, self.ng + 1):
            mixed = (ctx[0] * self.mult[0]) & M
            for j in range(1, n):
                mixed ^= (ctx[j] * self.mult[j]) & M
            for gg in range(self.per):
                hh = (n - 2) * self.per + gg
                rows.append(mixed % self.sizes[hh] + self.offs[hh])
        return rows

    def ple_fwd(self, L, X, pos):
        hc, d = self.hc, self.dim
        emb = np.concatenate([dequant_rows(self.data, self.etab, r, r + 1).astype(np.float64).reshape(-1)
                              for r in self.ple_rows(pos)]) * self.tsc
        key = (L["pkey"] @ emb).reshape(hc, d)
        val = L["pval"] @ emb
        gated = []
        for s in range(hc):
            kn = self.rms1(key[s]) * L["pnk"][s * d:(s + 1) * d]
            qn = self.rms1(X[s]) * L["pnq"][s * d:(s + 1) * d]
            dd = np.sum(kn * qn) / np.sqrt(d)
            gt = 1.0 / (1.0 + np.exp(-np.sign(dd) * np.sqrt(max(abs(dd), 1e-6))))
            gated.append(val * gt)
        nrm = np.concatenate([self.rms1(gated[s]) * L["pnc"][s * d:(s + 1) * d] for s in range(hc)])
        L["phist"].append(nrm)
        K, dil = self.pk, self.ng
        c = np.zeros(hc * d)
        for k in range(K):
            j = pos - (K - 1 - k) * dil
            if j >= 0:
                c = c + L["phist"][j] * L["pw"][:, k]
        c = c / (1.0 + np.exp(-c))
        return np.stack([X[s] + gated[s] + c[s * d:(s + 1) * d] for s in range(hc)])

    def step(self, tok, pos):
        self.toks.append(tok)
        x = dequant_rows(self.data, self.embed_t, tok, tok + 1).astype(np.float64).reshape(-1)
        X = np.stack([x.copy() for _ in range(self.hc)])
        for L in self.L:
            if "pkey" in L:
                X = self.ple_fwd(L, X, pos)
            cur, inj = self.hc_mix(X, L["hca"])
            y = self.gdn(L["gdn"], cur) if L["rec"] else self.attn(L, cur, pos)
            X = self.hc_add(X, y, inj)
            cur, inj = self.hc_mix(X, L["hcf"])
            X = self.hc_add(X, self.moe_fwd(L["moe"], cur, cur), inj)
        out, _ = self.hc_mix(X, self.head_hc)
        return self.head @ out
