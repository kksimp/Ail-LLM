"""Olala 1.0 (olala) in float64, one token at a time, as the model's own code computes it
(modeling_olala.py). The reference for src/llm/olala.ail.

A layer is a mixer, then experts in a latent width; each writes the state by a turn on its sphere:
x cos a + t |x| sin a, with t the unit part of the output across x and a its angle |g_t| / |x| (at
most pi / 4), times `geo_*_scale` plus `geo_*_bias`, over the layer's number (at most pi / 4 again).
Nothing is normed on the way in, and the last state goes to the head as it is.

`M` layers are Mamba-3 with `mamba_mimo_dim` (R) inputs and outputs a head, per head
h = a h + b sum_r x'_r k'_r + g sum_r x_r k_r with a = exp(A dt), b = (1 - trap) dt a, g = trap dt and
' the token before; k and q (`ssm_in_dyn`, normed, plus a bias a head) are turned by angles that add
up tanh(angle) dt pi. `V` layers are attention with keys and values sum_r A[h, r] B[r] / R, each mixed
with the token before's (`attn_shift_*`), queries scaled by s ln(position + 1), scores / head width
softcapped, and of each four heads the first three less sigmoid(lambda) times the fourth."""
import numpy as np

from gguf_ref import GModel, dequant, dequant_rows, read_gguf, stop_ids

sig = lambda v: 1.0 / (1.0 + np.exp(-v))
sp = lambda v: np.logaddexp(0.0, v)
silu = lambda v: v * sig(v)
A_FLOOR = 1e-4


def rms(x, w, eps):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w


def turn(x, cos, sin):
    """Features i and i + half of each row turned for the first len(cos) i."""
    n, half = cos.shape[-1], x.shape[-1] // 2
    y = x.copy()
    y[..., :n] = x[..., :n] * cos - x[..., half:half + n] * sin
    y[..., half:half + n] = x[..., :n] * sin + x[..., half:half + n] * cos
    return y


class OlalaModel:
    def __init__(self, path):
        data, meta, t = read_gguf(path)
        self.data, self.t = data, t
        g = lambda k, d=None: meta.get(f"olala.{k}", d)
        get = lambda name: GModel.cached(path, data, t[name])
        vec = lambda name: dequant(data, t[name]).astype(np.float64).reshape(-1)
        self.eps, self.cap = g("attention.layer_norm_rms_epsilon"), g("attn_logit_softcapping")
        self.win, self.nh, self.nkv = (g(f"attention.{k}") for k in ("sliding_window", "head_count", "head_count_kv"))
        self.hd, self.sigh, self.rk = g("attention.key_length"), g("num_signal_heads"), g("tpa_rank")
        self.R, self.P, self.N, self.A = g("mamba_mimo_dim"), g("mamba_headdim"), g("ssm.state_size"), g("num_rope_angles")
        self.H, self.used = g("ssm.inner_size") // self.P, g("expert_used_count")
        self.scale, self.gb = g("expert_weights_scale"), g("gate_bias")
        self.head = get("output.weight")
        self.cfg = {"eos_token_id": stop_ids(meta)}
        self.L = []
        for i, kind in enumerate(g("layer_types")):
            p = f"blk.{i}."
            L = {"kind": kind, "out": get(p + "attn_output.weight"), "bias": vec(p + "exp_probs_b")}
            for n in ("gate_inp", "latent_down", "latent_up", "up_shexp", "down_shexp"):
                L[n] = get(f"{p}ffn_{n}.weight")
            for n in ("up_exps", "down_exps"):
                w = GModel.cached(path, data, t[f"{p}ffn_{n}.weight"])
                L[n] = w if w.ndim == 2 else w.reshape(-1, w.shape[-1])
            L["geo"] = [[vec(f"{p}geo_{s}_{k}")[0] for k in ("scale", "bias")] for s in ("mixer", "mlp")]
            if kind == "M":
                L["in"], L["dyn"] = get(p + "ssm_in.weight"), get(p + "ssm_in_dyn.weight")
                L["kb"], L["qb"] = (vec(f"{p}ssm_{c}_bias").reshape(self.H, self.R, self.N) for c in "bc")
                L["kn"], L["qn"] = vec(p + "ssm_b_norm.weight"), vec(p + "ssm_c_norm.weight")
                L["mx"], L["mz"], L["mo"] = (vec(f"{p}ssm_mimo_{c}").reshape(self.H, self.R, self.P) for c in "xzo")
                L["D"], L["dtb"] = vec(p + "ssm_d"), vec(p + "ssm_dt_bias")
                L["ang"], L["h"] = np.zeros((self.H, self.A)), np.zeros((self.H, self.P, self.N))
                L["k1"], L["x1"] = np.zeros((self.H, self.R, self.N)), np.zeros((self.H, self.P))
            else:
                for n in ("q", "gate", "lambda", "wa_k", "wa_v", "wb_k", "wb_v", "shift_k", "shift_v"):
                    L[n] = get(f"{p}attn_{n}.weight")
                L["qn"], L["kn"] = vec(p + "attn_q_norm.weight"), vec(p + "attn_k_norm.weight")
                L["ss"] = vec(p + "attn_softmax_scaler")
                L["keys"], L["vals"], L["last"] = [], [], {}
            self.L.append(L)

    def mamba(self, L, x):
        H, R, P, N = self.H, self.R, self.P, self.N
        u = (L["in"] @ x).reshape(H, 2 * P + 3)
        z, v, dt, A, trap = u[:, :P], u[:, P:2 * P], sp(u[:, -3] + L["dtb"]), u[:, -2], sig(u[:, -1])
        d = L["dyn"] @ x
        k = rms(d[:R * N].reshape(R, N), L["kn"], self.eps)[None] + L["kb"]
        q = rms(d[R * N:2 * R * N].reshape(R, N), L["qn"], self.eps)[None] + L["qb"]
        L["ang"] = L["ang"] + np.tanh(d[2 * R * N:])[None] * dt[:, None] * np.pi
        cos, sin = np.cos(L["ang"])[:, None], np.sin(L["ang"])[:, None]
        k, q = turn(k, cos, sin), turn(q, cos, sin)
        a = np.exp(np.minimum(-sp(A), -A_FLOOR) * dt)
        xr, x1 = v[:, None] * L["mx"], L["x1"][:, None] * L["mx"]
        L["h"] = (L["h"] * a[:, None, None]
                  + np.einsum("hrp,hrn->hpn", xr, k) * (trap * dt)[:, None, None]
                  + np.einsum("hrp,hrn->hpn", x1, L["k1"]) * ((1 - trap) * dt * a)[:, None, None])
        L["k1"], L["x1"] = k, v
        o = np.einsum("hpn,hrn->hrp", L["h"], q) + L["D"][:, None, None] * xr
        return np.sum(o * silu(z[:, None] * L["mz"]) * L["mo"], 1).reshape(-1)

    def attention(self, L, x, pos):
        nkv, hd, rk = self.nkv, self.hd, self.rk
        kv = []
        for c in "kv":
            raw = (L["wa_" + c] @ x).reshape(nkv, rk) @ (L["wb_" + c] @ x).reshape(rk, hd) / rk
            al = sig(L["shift_" + c] @ x)[:, None] if pos else 0.0
            kv.append(al * L["last"].get(c, 0.0) + (1.0 - al) * raw)
            L["last"][c] = raw
        L["keys"].append(rms(kv[0], L["kn"], self.eps))
        L["vals"].append(kv[1])
        q = rms((L["q"] @ x).reshape(self.nh, hd), L["qn"], self.eps)
        q = q * (L["ss"] * np.log(min(pos + 1.0, self.win)))[:, None]
        lo, per = max(0, pos - self.win), self.nh // nkv
        q = q.reshape(nkv, per, hd)
        sc = np.einsum("hjd,thd->hjt", q, np.array(L["keys"][lo:])) / hd
        sc = self.cap * np.tanh(sc / self.cap)
        p = np.exp(sc - sc.max(-1, keepdims=True))
        o = np.einsum("hjt,thd->hjd", p / p.sum(-1, keepdims=True), np.array(L["vals"][lo:]))
        o = o[:, :per - 1] - sig(L["lambda"] @ x)[:, None, None] * o[:, per - 1:]
        return o.reshape(-1) * silu(L["gate"] @ x + self.gb)

    def experts(self, L, x):
        act = lambda u: np.maximum(u, 0.0) ** 2
        p = sig(L["gate_inp"] @ x)
        ids = np.argsort(-(p + L["bias"]), kind="stable")[:self.used]
        w = p[ids] / (p[ids].sum() + 1e-20) * self.scale
        lat = L["latent_down"] @ x
        n, dim, ffn = len(p), len(lat), len(L["up_exps"]) // len(p)
        y = sum(wi * (L["down_exps"][e * dim:(e + 1) * dim] @ act(L["up_exps"][e * ffn:(e + 1) * ffn] @ lat))
                for wi, e in zip(w, ids))
        return L["latent_up"] @ y + L["down_shexp"] @ act(L["up_shexp"] @ x)

    @staticmethod
    def move(x, g, geo, li):
        t = g - (x @ g) / max(x @ x, 1e-12) * x
        tn, r = max(np.linalg.norm(t), 1e-8), max(np.linalg.norm(x), 1e-6)
        a = min((min(tn / r, np.pi / 4) * geo[0] + geo[1]) / (li + 1), np.pi / 4)
        return x * np.cos(a) + t / tn * r * np.sin(a)

    def step(self, tok, pos):
        x = dequant_rows(self.data, self.t["token_embd.weight"], tok, tok + 1).astype(np.float64).reshape(-1)
        x = x / max(np.linalg.norm(x), 1e-12)
        for i, L in enumerate(self.L):
            y = self.mamba(L, x) if L["kind"] == "M" else self.attention(L, x, pos)
            x = self.move(x, L["out"] @ y, L["geo"][0], i)
            x = self.move(x, self.experts(L, x), L["geo"][1], i)
        return np.concatenate([self.head[r:r + 16384] @ x for r in range(0, self.head.shape[0], 16384)])
