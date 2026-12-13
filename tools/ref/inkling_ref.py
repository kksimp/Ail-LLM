"""Inkling 2 (inkling2) and its looped form (inkling2_loop) in float64, as llama.cpp's graphs
compute them (src/models/inkling2.cpp, inkling2-loop.cpp). The reference for src/llm/inkling.ail.

No rotation: each layer's attention adds a learned bias by distance (a table of `relative_length`
numbers a distance, mixed per head by a product of the input), less a per-head sink of the input.
Keys and values come through causal short convolutions (with input-dependent taps on the
full-attention layers), the output and the MLP's too. The residual is attention over depth: the
inputs of every `attn_res.block_size`-th layer are kept, and each attention, MLP and the output
read a softmax mix of them (RMS-normed) with learned queries. The looped form runs layers
`loop.start` to `loop.end` `loop.count` times, each pass after the first mixing messages from the
previous pass into its inputs."""
import numpy as np

from gguf_ref import dequant, dequant_rows, read_gguf, stop_ids


class InklingModel:
    def __init__(self, path):
        from gguf_ref import GModel
        data, meta, t = read_gguf(path)
        self.data, self.t = data, t
        arch = meta["general.architecture"]
        g = lambda k, d=None: meta.get(f"{arch}.{k}", d)
        get = lambda name: GModel.cached(path, data, t[name]).astype(np.float64)
        vec = lambda name: dequant(data, t[name]).astype(np.float64).reshape(-1)
        self.n_phys = g("block_count")
        self.dim = g("embedding_length")
        per = lambda v, i: v[i] if isinstance(v, list) else v
        self.eps = g("attention.layer_norm_rms_epsilon")
        self.qk_clip = g("attention.qk_clip")
        self.n_rel = g("attention.relative_length")
        self.extent = g("attention.relative_extent")
        self.rel_clip = g("attention.relative_clip")
        self.floor = g("attention.log_scale_floor")
        self.alpha = g("attention.log_scale_alpha")
        self.swa_n = g("attention.sliding_window")
        self.block = g("attn_res.block_size")
        self.n_conv = g("shortconv.l_cache")
        self.beta = g("activation.situ_beta")
        self.lbeta = g("activation.situ_linear_beta")
        self.scale = g("expert_weights_scale", 0.0)
        self.cap = g("final_logit_softcapping", 0.0)
        self.vocab = g("vocab_size_unpadded")
        pat = g("attention.sliding_window_pattern")
        self.used = g("expert_used_count")
        self.n_exp = g("expert_count")
        self.L = []
        for i in range(self.n_phys):
            p = f"blk.{i}"
            o = lambda n: get(f"{p}.{n}.weight") if f"{p}.{n}.weight" in t else None
            L = {k: o(n) for k, n in (
                ("q", "attn_q"), ("k", "attn_k"), ("v", "attn_v"), ("o", "attn_output"), ("gate", "attn_gate"),
                ("qclip", "attn_q_clip"), ("sink", "attn_sink_proj"), ("rel", "attn_rel"), ("relb", "attn_rel_bias"),
                ("relclip", "attn_rel_clip"), ("kconv", "attn_k_conv"), ("vconv", "attn_v_conv"),
                ("aconv", "attn_post_conv"), ("fconv", "ffn_post_conv"), ("an", "attn_norm"),
                ("qn", "attn_q_inp_norm"), ("kn", "attn_k_inp_norm"), ("vn", "attn_v_inp_norm"),
                ("kcp", "attn_k_conv_proj"), ("vcp", "attn_v_conv_proj"), ("aq", "attn_res_query"),
                ("fq", "ffn_res_query"), ("fn", "ffn_norm"), ("router", "ffn_gate_inp"),
                ("mq", "loop_msg_query"))}
            L["probs_b"] = vec(f"{p}.exp_probs_b.bias") if f"{p}.exp_probs_b.bias" in t else None
            L["gu"], L["down"] = t[f"{p}.ffn_gate_up_exps.weight"], t[f"{p}.ffn_down_exps.weight"]
            L["ctrl"] = None
            if L["mq"] is not None:
                L["ctrl"] = [[get(f"{p}.loop_{c}_ctrl_{w}.weight") for w in ("down", "gain", "forget")]
                             for c in ("q", "k", "v", "ffn")]
            L["swa"] = bool(pat[i])
            L["nh"], L["nkv"] = per(g("attention.head_count"), i), per(g("attention.head_count_kv"), i)
            L["hd"] = g("attention.key_length")
            L["ffn"] = per(g("expert_feed_forward_length"), i)
            L["cache"] = {}
            self.L.append(L)
        self.loop = arch == "inkling2_loop"
        if self.loop:
            self.start, self.end, self.passes = g("loop.start"), g("loop.end"), g("loop.count")
            if g("loop.varying", False):
                raise SystemExit("inkling2_loop: varying loops are not in this reference")
        # Cache slots: each pass of the loop core has its own keys, values and convolution states.
        self.n_slots = self.n_phys + ((self.passes - 1) * (self.end - self.start) if self.loop else 0)
        self.embed_t = t["token_embd.weight"]
        self.tok_norm = vec("token_embd_norm.weight")
        self.out_norm = vec("output_norm.weight")
        self.out_q = vec("output_res_query.weight")
        self.head = get("output.weight")
        self.K = [[] for _ in range(self.n_slots)]
        self.V = [[] for _ in range(self.n_slots)]
        # Each slot's convolution inputs so far: keys, values, attention output, MLP output.
        self.H = [[[], [], [], []] for _ in range(self.n_slots)]
        self.cfg = {"eos_token_id": stop_ids(meta)}

    def rms(self, x, w=None, eps=None):
        y = x / np.sqrt(np.mean(x * x) + (self.eps if eps is None else eps))
        return y if w is None else y * w

    def clip(self, x, scale, th):
        if scale is not None:
            x = x * scale
        return np.stack([r * th / max(np.sqrt(np.sum(r * r)), th) for r in x])

    def mix(self, blocks, cur, query):
        """Attention over depth: a softmax of the RMS-normed states (blocks, then cur) against each
        query, over sqrt(dim); the normed states mixed by it."""
        S = np.stack([self.rms(b, eps=1e-6) for b in blocks] + [self.rms(cur, eps=1e-6)])
        Q = query.reshape(-1, self.dim)
        out = []
        for q in Q:
            sc = S @ q / np.sqrt(self.dim)
            e = np.exp(sc - sc.max())
            out.append((e / e.sum()) @ S)
        return out

    def conv(self, hist, x, w, dyn, nheads):
        """Causal short convolution of `x` with the earlier inputs `hist` (zeros before the first),
        plus input-dependent taps a head; then the input added and the sum scaled."""
        n = self.n_conv
        past = hist[-(n - 1):] if hist else []
        rows = [np.zeros_like(x)] * (n - 1 - len(past)) + past + [x]
        X = np.stack(rows)  # [n, ch], the last the current input
        out = np.einsum("jc,cj->c", X, w)
        if dyn is not None:
            taps = dyn.reshape(nheads, n)
            per = len(x) // nheads
            for lag in range(n):
                out = out + np.repeat(taps[:, lag], per) * X[n - 1 - lag]
        hist.append(x)
        return (x + out) / np.sqrt((2 if dyn is not None else 1) * n + 1)

    def control(self, cur, msg, ctrl):
        down, gain, forget = ctrl
        gt = down @ np.concatenate([self.rms(cur, eps=1e-6), self.rms(msg, eps=1e-6)])
        return cur - np.tanh(forget @ gt) * cur + np.tanh(gain @ gt) * msg

    def moe(self, L, x):
        lg = L["router"] @ x
        probs = 1.0 / (1.0 + np.exp(-lg))
        sel = probs + L["probs_b"] if L["probs_b"] is not None else probs
        ids = sorted(range(len(sel)), key=lambda e: (-sel[e], e))[:self.used]
        w = np.array([probs[e] for e in ids])
        w = w / max(w.sum(), 1e-20)
        if self.scale:
            w = w * self.scale
        ffn, out = L["ffn"], np.zeros(self.dim)
        for j, e in enumerate(ids):
            if e not in L["cache"]:
                L["cache"][e] = (dequant_rows(self.data, L["gu"], e * 2 * ffn, (e + 1) * 2 * ffn).astype(np.float64),
                                 dequant_rows(self.data, L["down"], e * self.dim, (e + 1) * self.dim).astype(np.float64))
            gu, dn = L["cache"][e]
            a = gu @ x
            gt, u = a[:ffn], a[ffn:]
            act = self.beta * np.tanh(gt / self.beta) / (1.0 + np.exp(-gt))
            if self.lbeta > 0.0:
                u = self.lbeta * np.tanh(u / self.lbeta)
            out = out + (dn @ (act * u)) * w[j]
        return out

    def layer(self, s, L, ip, cur, blocks, pos, tau, msgs=None):
        nh, nkv, hd = L["nh"], L["nkv"], L["hd"]
        H = self.H[s]
        inp_sa = cur
        ins = [cur, cur, cur]
        if L["aq"] is not None:
            mixed = self.mix(blocks, cur, L["aq"])
            ins = [mixed[0 if L["swa"] else j] for j in range(3)]
        if msgs is not None:
            ins = [self.control(ins[j], msgs[j], L["ctrl"][j]) for j in range(3)]
        if L["swa"]:
            ins = [self.rms(v, L["an"]) for v in ins]
        else:
            ins = [self.rms(ins[0], L["qn"]), self.rms(ins[1], L["kn"]), self.rms(ins[2], L["vn"])]
        q = L["q"] @ ins[0]
        k = self.conv(H[0], L["k"] @ ins[1], L["kconv"], None if L["swa"] else L["kcp"] @ ins[1], nkv)
        v = self.conv(H[1], L["v"] @ ins[2], L["vconv"], None if L["swa"] else L["vcp"] @ ins[2], nkv)
        r = L["rel"] @ ins[0]
        q = self.clip(q.reshape(nh, hd), L["qclip"], self.qk_clip)
        k = self.clip(k.reshape(nkv, hd), None, self.qk_clip)
        v = np.stack([self.rms(x) for x in v.reshape(nkv, hd)])
        r = self.clip(r.reshape(nh, self.n_rel), L["relclip"], self.rel_clip)
        if not L["swa"]:
            q, r = q * tau, r * tau
        sinks = L["sink"] @ ins[0]
        self.K[s].append(k)
        self.V[s].append(v)
        K, V = np.stack(self.K[s]), np.stack(self.V[s])
        extent = self.swa_n if L["swa"] else self.extent
        start = max(0, pos + 1 - self.swa_n) if L["swa"] else 0
        d = pos - np.arange(start, pos + 1)
        rep = nh // nkv
        out = np.empty((nh, hd))
        for h in range(nh):
            b = np.append(L["relb"] @ r[h], 0.0)  # the bias of each distance, 0 past the extent
            sc = K[start:, h // rep] @ q[h] / np.sqrt(hd) + b[np.minimum(d, extent)] - sinks[h]
            mx = max(sc.max(), 0.0)
            e = np.exp(sc - mx)
            out[h] = (e @ V[start:, h // rep]) / (e.sum() + np.exp(-mx))
        att = out.reshape(-1) / (1.0 + np.exp(-(L["gate"] @ ins[0])))
        cur = self.conv(H[2], L["o"] @ att, L["aconv"], None, 1)
        if ip % self.block == 0:
            blocks.append(inp_sa)
        else:
            cur = inp_sa + cur
        ffn_inp = cur
        x = self.mix(blocks, cur, L["fq"])[0]
        if msgs is not None:
            x = self.control(x, msgs[3], L["ctrl"][3])
        x = self.rms(x, L["fn"])
        y = self.conv(H[3], self.moe(L, x), L["fconv"], None, 1)
        return ffn_inp + y

    def step(self, tok, pos):
        cur = self.rms(dequant_rows(self.data, self.embed_t, tok, tok + 1)[0].astype(np.float64), self.tok_norm)
        tau = 1.0 + self.alpha * np.log(max(1.0, (pos + 1.0) / self.floor))
        blocks = []
        if not self.loop:
            for i, L in enumerate(self.L):
                cur = self.layer(i, L, i, cur, blocks, pos, tau)
        else:
            for i in range(self.start):
                cur = self.layer(i, self.L[i], i, cur, blocks, pos, tau)
            prelude, pre_blocks = cur, list(blocks)
            for p in range(self.passes):
                msgs_bank = None
                if p > 0:
                    msgs_bank = (blocks[len(pre_blocks) + 1:], cur)
                    cur, blocks = prelude, list(pre_blocks)
                for ip in range(self.start, self.end):
                    s = ip if p == 0 else self.n_phys + (p - 1) * (self.end - self.start) + (ip - self.start)
                    L = self.L[ip]
                    msgs = None if msgs_bank is None else self.mix(msgs_bank[0], msgs_bank[1], L["mq"])
                    cur = self.layer(s, L, ip, cur, blocks, pos, tau, msgs)
            for i in range(self.end, self.n_phys):
                cur = self.layer(i, self.L[i], i, cur, blocks, pos, tau)
        x = self.rms(self.mix(blocks, cur, self.out_q)[0], self.out_norm)
        y = np.concatenate([self.head[r:r + 16384] @ x for r in range(0, self.head.shape[0], 16384)])
        if self.cap:
            y = self.cap * np.tanh(y / self.cap)
        return y[:self.vocab]
