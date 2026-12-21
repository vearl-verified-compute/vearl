#!/usr/bin/env python3
"""Writes tests/vectors/int16.json: inputs and outputs of every 16-bit operation computed by the numpy REFERENCE of int16_ops.py,
random and extreme cases, with a fixed seed. tests/int16.rs recomputes them with the Rust judge."""
import json
import os

import numpy as np

import int16_ops as I

rng = np.random.default_rng(2026)
L = I.LIM


def act(n, extreme=False):
    if extreme:
        return rng.choice(np.array([-L, L], dtype=np.int64), size=n)
    return rng.integers(-L, L + 1, size=n, dtype=np.int64)


def ints(a):
    return [int(v) for v in np.asarray(a).ravel()]


cases = []
for n, extreme in ((1, False), (17, False), (128, False), (1024, True), (3000, False), (9728, True)):
    x, w = act(n, extreme), np.full(n, 127, dtype=np.int64) if extreme else rng.integers(-127, 128, size=n)
    m, s = int(rng.integers(16384, 32768)), int(rng.integers(18, 36))
    cases.append({"op": "linear", "w": ints(w), "x": ints(x), "m": m, "s": s, "out": ints(I.ref_linear(x[None, :], w[None, :], np.array([m]), np.array([s])))})
for n, extreme in ((1, False), (128, False), (2048, True), (65536, True)):
    a, b = (np.full(n, L), np.full(n, L)) if extreme else (act(n), act(n))
    m, s = (32767, 46) if extreme else (int(rng.integers(16384, 32768)), int(rng.integers(25, 45)))
    cases.append({"op": "matmul", "a": ints(a), "b": ints(b), "m": m, "s": s, "out": ints(I.ref_matmul(a[None, :], b[:, None], m, s))})
for n, extreme, single in ((128, False, False), (2560, True, True), (1, False, True), (64, False, False)):
    v = act(n, extreme)
    gain = rng.integers(1, 3_000_000, size=1 if single else n)
    cases.append({"op": "rmsnorm", "v": ints(v), "gain": ints(gain), "out": ints(I.ref_rmsnorm(v[None, :], n, gain))})
cases.append({"op": "rmsnorm", "v": [0] * 32, "gain": [1_000_000], "out": [0] * 32})
for hd, extreme in ((8, False), (128, False), (128, True)):
    x = act(hd, extreme)
    angle = rng.uniform(0, 6.3, hd // 2)
    cos, sin = np.round(np.cos(angle) * 16384).astype(np.int64), np.round(np.sin(angle) * 16384).astype(np.int64)
    cases.append({"op": "rope", "x": ints(x), "cos": ints(cos), "sin": ints(sin), "out": ints(I.ref_rope(x, cos, sin))})
for n, m, s in ((1, 20000, 14), (9, 31000, 18), (300, 23000, 22), (7, 16384, 30), (5, 32767, 1), (64, 0, 1)):
    v = act(n, n == 5)
    cases.append({"op": "softmax", "scores": ints(v), "m": m, "s": s, "out": ints(I.ref_softmax(v[None, :], m, s, False))})
for _ in range(40):
    a, b, c = (int(v) for v in act(3))
    m, s = int(rng.integers(1, 32768)), int(rng.integers(1, 40))
    cases.append({"op": "mul", "a": a, "b": b, "m": m, "s": s, "out": int(I.ref_mul(np.array(a), np.array(b), m, s))})
    mb = int(rng.integers(0, 32768))
    s2 = int(rng.integers(1, 20))
    cases.append({"op": "add", "a": a, "b": c, "ma": m, "mb": mb, "s": s2, "out": int(I.ref_add(np.array(a), np.array(c), m, mb, s2))})

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests", "vectors", "int16.json")
with open(out, "w", newline="\n") as f:
    json.dump({"exp2_q30": ints(I.EXP2_Q30), "cases": cases}, f, separators=(",", ":"))
    f.write("\n")
print(len(cases), "cases,", os.path.getsize(out), "bytes")
