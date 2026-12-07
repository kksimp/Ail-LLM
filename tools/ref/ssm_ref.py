"""State-space layers for the GGUF reference (gguf_ref.py), in float64, as llama.cpp's
`build_mamba_layer` and `build_mamba2_layer` (src/models/mamba-base.cpp) compute them with
ggml's `ssm_conv` and `ssm_scan`: a causal depthwise convolution over the last `d_conv`
inputs, then the selective scan, one token at a time. Each layer's state is the last
`d_conv - 1` inputs of the convolution and the scan's state."""
import numpy as np


def softplus(x):
    return np.where(x > 20.0, x, np.log1p(np.exp(np.minimum(x, 20.0))))


def silu(x):
    return x / (1.0 + np.exp(-x))


def load(meta, arch, t, get, i):
    """Layer `i`'s mixer, or None where the layer has none (an attention layer)."""
    p = f"blk.{i}"
    if f"{p}.ssm_in.weight" not in t:
        return None
    g = lambda k, d=None: meta.get(f"{arch}.{k}", d)
    S = {
        "d_conv": g("ssm.conv_kernel"), "d_inner": g("ssm.inner_size"), "d_state": g("ssm.state_size"),
        "rank": g("ssm.time_step_rank"), "n_group": g("ssm.group_count", 1) or 1,
        "dt_b_c_rms": bool(g("ssm.dt_b_c_rms", False)), "norm_eps": g("ssm.norm_epsilon", 0.0),
        "in": get(f"{p}.ssm_in.weight"),
        "conv": get(f"{p}.ssm_conv1d.weight").astype(np.float64).reshape(-1, g("ssm.conv_kernel")),
        "conv_b": get(f"{p}.ssm_conv1d.bias").astype(np.float64),
        "dt_b": get(f"{p}.ssm_dt.bias").astype(np.float64),
        "A": get(f"{p}.ssm_a").astype(np.float64),
        "D": get(f"{p}.ssm_d").astype(np.float64).reshape(-1),
        "out": get(f"{p}.ssm_out.weight"),
    }
    S["v2"] = f"{p}.ssm_x.weight" not in t
    if not S["v2"]:
        S["x"] = get(f"{p}.ssm_x.weight")
        S["dt"] = get(f"{p}.ssm_dt.weight")
        S["A"] = S["A"].reshape(S["d_inner"], S["d_state"])
        for n in ("dt", "b", "c"):
            S[n + "_norm"] = get(f"{p}.ssm_{n}_norm.weight").astype(np.float64) if f"{p}.ssm_{n}_norm.weight" in t else None
    else:
        S["A"] = S["A"].reshape(-1)
        S["norm"] = get(f"{p}.ssm_norm.weight").astype(np.float64).reshape(-1) if f"{p}.ssm_norm.weight" in t else None
    return S


def new_state(S):
    ch = S["d_inner"] + (2 * S["n_group"] * S["d_state"] if S["v2"] else 0)
    if S["v2"]:
        nh = S["rank"]
        s = np.zeros((nh, S["d_inner"] // nh, S["d_state"]))
    else:
        s = np.zeros((S["d_inner"], S["d_state"]))
    return {"conv": np.zeros((S["d_conv"] - 1, ch)), "s": s}


def conv(S, st, xin):
    """ggml_ssm_conv for one token, then the bias and SiLU; the state keeps the last inputs."""
    cx = np.concatenate([st["conv"], xin[None, :]], axis=0)  # (d_conv, ch)
    st["conv"] = cx[1:]
    y = (cx.T * S["conv"]).sum(axis=1) + S["conv_b"]
    return silu(y)


def rms(x, w, eps):
    y = x / np.sqrt(np.mean(x * x) + eps)
    return y * w if w is not None else y


def mamba1(S, st, h, eps):
    di, ds, r = S["d_inner"], S["d_state"], S["rank"]
    xz = S["in"] @ h
    x, z = xz[:di], xz[di:2 * di]
    x = conv(S, st, x)
    xdb = S["x"] @ x
    dt, B, C = xdb[:r], xdb[r:r + ds], xdb[r + ds:r + 2 * ds]
    if S["dt_b_c_rms"] or (S["dt_norm"] is not None and S["b_norm"] is not None and S["c_norm"] is not None):
        dt, B, C = rms(dt, S["dt_norm"], eps), rms(B, S["b_norm"], eps), rms(C, S["c_norm"], eps)
    dt = S["dt"] @ dt + S["dt_b"]
    sp = softplus(dt)
    s = st["s"] * np.exp(sp[:, None] * S["A"]) + B[None, :] * (x * sp)[:, None]
    st["s"] = s
    y = s @ C + x * S["D"]
    return S["out"] @ (silu(z) * y)


def mamba2(S, st, h, eps):
    di, ds, ng, nh = S["d_inner"], S["d_state"], S["n_group"], S["rank"]
    hd = di // nh
    zxbcdt = S["in"] @ h
    z = zxbcdt[:di]
    xbc = conv(S, st, zxbcdt[di:2 * di + 2 * ng * ds])
    dt = zxbcdt[2 * di + 2 * ng * ds:2 * di + 2 * ng * ds + nh] + S["dt_b"]
    x = xbc[:di].reshape(nh, hd)
    B = xbc[di:di + ng * ds].reshape(ng, ds)
    C = xbc[di + ng * ds:di + 2 * ng * ds].reshape(ng, ds)
    sp = softplus(dt)
    dA = np.exp(sp * S["A"])
    grp = np.arange(nh) // (nh // ng)
    s = st["s"] * dA[:, None, None] + B[grp][:, None, :] * (x * sp[:, None])[:, :, None]
    st["s"] = s
    y = np.einsum("hps,hs->hp", s, C[grp]) + x * S["D"][:, None]
    y = silu(z) * y.reshape(-1)
    if S["norm"] is not None:
        e = S["norm_eps"] or eps
        y = np.concatenate([rms(part, None, e) for part in y.reshape(ng, -1)]) * S["norm"]
    return S["out"] @ y


def forward(S, st, h, eps):
    return mamba2(S, st, h, eps) if S["v2"] else mamba1(S, st, h, eps)
