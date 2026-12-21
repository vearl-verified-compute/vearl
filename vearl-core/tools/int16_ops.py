#!/usr/bin/env python3
"""The 16-bit integer operations for large models (draft specification: docs/23): two implementations that must agree bit for bit.

* `ref_*`: the REFERENCE, in numpy 64-bit integers, written to be read. A judge recomputes one output with exactly these formulas.
* `fast_*`: the same functions on a GPU (torch). Matrix products are split into byte-sized pieces so that every partial sum of the
  32-bit floating-point hardware is an integer below 2^24, hence exact; everything else is 64-bit integer arithmetic.

Conventions: activations are int16 in [-32767, 32767], weights int8 in [-127, 127]; a tensor is (..., tokens, features).
Every rounding is "half up": rhu(v, s) = floor((v + 2^(s-1)) / 2^s). No floating-point value ever takes part in a result.
"""
import numpy as np

LIM = 32767
# EXP2_Q30[f] = round(2^30 * 2^(-f/256)), f = 0..255: computed once with exact decimal arithmetic.
def _exp2_table():
    from decimal import Decimal, getcontext
    getcontext().prec = 50
    ln2 = Decimal(2).ln()
    return np.array([int((Decimal(2 ** 30) * (-ln2 * f / 256).exp()).to_integral_value()) for f in range(256)], dtype=np.int64)


EXP2_Q30 = _exp2_table()
EXP_CUT = 24 * 256  # 2^-24 of the largest probability and below counts as 0


# ---------------------------------------------------------------------------------------------------------------- reference (numpy)
def ref_rhu(v, s):
    s = np.asarray(s, dtype=np.int64)
    return (v + (np.int64(1) << (s - 1))) >> s


def ref_sat(v):
    return np.clip(v, -LIM, LIM)


def ref_rdiv(a, r):
    """Nearest integer of a / r (halves upward), r > 0."""
    return (2 * a + r) // (2 * r)


def ref_isqrt(n):
    """Integer square root (floor) of a non-negative int64 array."""
    r = np.sqrt(n.astype(np.float64)).astype(np.int64)  # first guess only: corrected below with integers
    r = np.where(r * r > n, r - 1, r)
    r = np.where(r * r > n, r - 1, r)
    r = np.where((r + 1) * (r + 1) <= n, r + 1, r)
    r = np.where((r + 1) * (r + 1) <= n, r + 1, r)
    return r


def ref_linear(x, w, m, s):
    """y[..t, i] = sat(rhu(m[i] * sum_k w[i,k] x[..t,k], s[i])): product with a weight matrix and its per-row requantisation."""
    z = x.astype(np.int64) @ w.astype(np.int64).T
    return ref_sat(ref_rhu(z * m, s))


def ref_matmul(a, b, m, s):
    """y = sat(rhu(m * (a @ b), s)): product of two activation tensors (attention)."""
    z = a.astype(np.int64) @ b.astype(np.int64)
    return ref_sat(ref_rhu(z * m, s))


def ref_rmsnorm(x, group, gain):
    """Per token, in consecutive groups of `group` features: r = max(1, isqrt(floor(sum v^2 * 65536 / group))) (the rms with
    8 fractional bits); y_i = sat(nearest(v_i * gain_i / r)). `gain` (int64, one per feature of the group or broadcastable)
    carries the learned gain, the factor 256 of the root and the output scale."""
    shape = x.shape
    v = x.astype(np.int64).reshape(shape[:-1] + (shape[-1] // group, group))
    sq = (v * v).sum(-1, keepdims=True)
    r = np.maximum(ref_isqrt((sq << 16) // group), 1)
    return ref_sat(ref_rdiv(v * gain, r)).reshape(shape)


def ref_rope(x, cos, sin):
    """Rotary position embedding over heads of size hd = x.shape[-1]; cos, sin: (tokens, hd/2) in units of 2^-14.
    first half: y_i = a_i cos_i - b_i sin_i; second half: y = b_i cos_i + a_i sin_i (a, b = the two halves of x)."""
    half = x.shape[-1] // 2
    a, b = x[..., :half].astype(np.int64), x[..., half:].astype(np.int64)
    c, d = cos.astype(np.int64), sin.astype(np.int64)
    return np.concatenate([ref_sat(ref_rhu(a * c - b * d, 14)), ref_sat(ref_rhu(b * c + a * d, 14))], -1)


def ref_softmax(scores, m, s, causal):
    """Integer softmax of each row (the keys of one query). d = max - v; idx = rhu(d * m, s) in 1/256 of an octave;
    e = EXP2_Q30[idx mod 256] >> (idx / 256), 0 from 24 octaves; p = nearest(e * 32767 / sum e). With `causal`, row q
    only sees the keys 0..q (the others give 0)."""
    v = scores.astype(np.int64)
    queries, keys = v.shape[-2], v.shape[-1]
    seen = np.arange(keys)[None, :] <= (np.arange(queries)[:, None] if causal else keys)
    top = np.where(seen, v, -(1 << 40)).max(-1, keepdims=True)
    idx = ref_rhu((top - v) * m, s)
    e = np.where(seen & (idx < EXP_CUT), EXP2_Q30[np.where(idx < EXP_CUT, idx, 0) & 255] >> np.minimum(idx >> 8, 62), 0)
    return ref_rdiv(e * LIM, e.sum(-1, keepdims=True))


def ref_lut(x, table):
    """y = table[x + 32768]: any activation function, tabulated off chain and committed with the weights (65,536 entries)."""
    return table[x.astype(np.int64) + 32768].astype(np.int64)


def ref_mul(a, b, m, s):
    """Cell by cell product of two activations: y = sat(rhu(a * b * m, s))."""
    return ref_sat(ref_rhu(a.astype(np.int64) * b.astype(np.int64) * m, s))


def ref_add(a, b, ma, mb, s):
    """Sum of two activations of different scales: y = sat(rhu(a * ma + b * mb, s))."""
    return ref_sat(ref_rhu(a.astype(np.int64) * ma + b.astype(np.int64) * mb, s))


# ---------------------------------------------------------------------------------------------------------------- fast (torch)
CHUNK = 1024  # longest run of products summed in float32: 1024 * 128 * 128 = 2^24, still exact


def _torch():
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False  # reduced-precision products would not be exact
    return torch


def fast_rhu(v, s):
    torch = _torch()
    if isinstance(s, int):
        return (v + (1 << (s - 1))) >> s
    return torch.bitwise_right_shift(v + torch.bitwise_left_shift(torch.ones_like(s), s - 1), s)


def fast_sat(v):
    return v.clamp(-LIM, LIM)


def fast_rdiv(a, r):
    torch = _torch()
    return torch.div(2 * a + r, 2 * r, rounding_mode="floor")


def _split(x):
    """x = 256 hi + lo with hi, lo in [-128, 128]."""
    hi = (x + 128) >> 8
    return hi, x - (hi << 8)


def fast_wsum(x, w):
    """sum_k w[i,k] x[..,k] exactly: x int (|x| <= 32767), w int8 (|w| <= 127). 127 * 128 * 1024 < 2^24."""
    torch = _torch()
    hi, lo = _split(x)
    out = torch.zeros(x.shape[:-1] + (w.shape[0],), dtype=torch.int64, device=x.device)
    for k in range(0, w.shape[1], CHUNK):
        wt = w[:, k:k + CHUNK].to(torch.float32).T
        out += (hi[..., k:k + CHUNK].to(torch.float32) @ wt).to(torch.int64) << 8
        out += (lo[..., k:k + CHUNK].to(torch.float32) @ wt).to(torch.int64)
    return out


def fast_asum(a, b):
    """a @ b exactly for two int16 tensors: four products of bytes."""
    torch = _torch()
    ah, al = _split(a)
    bh, bl = _split(b)
    out = None
    for k in range(0, a.shape[-1], CHUNK):
        x_h, x_l = ah[..., k:k + CHUNK].to(torch.float32), al[..., k:k + CHUNK].to(torch.float32)
        y_h, y_l = bh[..., k:k + CHUNK, :].to(torch.float32), bl[..., k:k + CHUNK, :].to(torch.float32)
        part = ((x_h @ y_h).to(torch.int64) << 16) + (((x_h @ y_l).to(torch.int64) + (x_l @ y_h).to(torch.int64)) << 8) + (x_l @ y_l).to(torch.int64)
        out = part if out is None else out + part
    return out


def fast_linear(x, w, m, s):
    return fast_sat(fast_rhu(fast_wsum(x, w) * m, s))


def fast_matmul(a, b, m, s):
    return fast_sat(fast_rhu(fast_asum(a, b) * m, s))


def fast_isqrt(n):
    torch = _torch()
    r = n.to(torch.float64).sqrt().to(torch.int64)
    for _ in range(2):
        r = torch.where(r * r > n, r - 1, r)
    for _ in range(2):
        r = torch.where((r + 1) * (r + 1) <= n, r + 1, r)
    return r


def fast_rmsnorm(x, group, gain):
    torch = _torch()
    shape = x.shape
    v = x.reshape(shape[:-1] + (shape[-1] // group, group))
    sq = (v * v).sum(-1, keepdim=True)
    r = fast_isqrt(torch.div(sq << 16, group, rounding_mode="floor")).clamp_min(1)
    return fast_sat(fast_rdiv(v * gain, r)).reshape(shape)


def fast_rope(x, cos, sin):
    torch = _torch()
    half = x.shape[-1] // 2
    a, b = x[..., :half], x[..., half:]
    return torch.cat([fast_sat(fast_rhu(a * cos - b * sin, 14)), fast_sat(fast_rhu(b * cos + a * sin, 14))], -1)


def fast_softmax(scores, m, s, causal, table):
    torch = _torch()
    queries, keys = scores.shape[-2], scores.shape[-1]
    if causal:
        seen = torch.arange(keys, device=scores.device)[None, :] <= torch.arange(queries, device=scores.device)[:, None]
    else:
        seen = torch.ones(queries, keys, dtype=torch.bool, device=scores.device)
    top = torch.where(seen, scores, torch.full_like(scores, -(1 << 40))).amax(-1, keepdim=True)
    idx = fast_rhu((top - scores) * m, s)
    live = seen & (idx < EXP_CUT)
    e = torch.where(live, table[torch.where(live, idx, 0) & 255] >> (idx >> 8).clamp(0, 62), 0)
    return fast_rdiv(e * LIM, e.sum(-1, keepdim=True))


def fast_lut(x, table):
    return table[x + 32768]


def fast_mul(a, b, m, s):
    return fast_sat(fast_rhu(a * b * m, s))


def fast_add(a, b, ma, mb, s):
    return fast_sat(fast_rhu(a * ma + b * mb, s))
