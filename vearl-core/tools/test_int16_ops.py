#!/usr/bin/env python3
"""The reference and the GPU implementation of every 16-bit operation give identical results, including at the extreme values; the
reference is also checked against plain Python integers. Needs torch; runs on the GPU when there is one."""
import math
import unittest

try:
    import numpy as np
    import torch
except ImportError:  # the CI image has neither: this test needs torch (and a GPU or a patient CPU)
    raise unittest.SkipTest("numpy and torch are needed")

import int16_ops as I

DEV = "cuda" if torch.cuda.is_available() else "cpu"
rng = np.random.default_rng(1)


def t(a):
    return torch.from_numpy(np.asarray(a, dtype=np.int64)).to(DEV)


def act(shape, extreme=False):
    if extreme:  # only the largest magnitudes: the worst case for the exactness of the partial sums
        return rng.choice(np.array([-I.LIM, I.LIM], dtype=np.int64), size=shape)
    return rng.integers(-I.LIM, I.LIM + 1, size=shape, dtype=np.int64)


class Ops(unittest.TestCase):
    def same(self, a, b):
        self.assertTrue(np.array_equal(np.asarray(a), b.cpu().numpy()), "reference and GPU differ")

    def test_linear(self):
        for K, extreme in ((7, False), (1024, True), (3000, False), (9728, True)):
            x = act((3, K), extreme)
            w = np.full((5, K), 127, dtype=np.int64) if extreme else rng.integers(-127, 128, size=(5, K))
            m = rng.integers(16384, 32768, size=5)
            s = rng.integers(20, 40, size=5)
            self.same(I.ref_linear(x, w, m, s), I.fast_linear(t(x), t(w), t(m), t(s)))
            exact = [[sum(int(a) * int(b) for a, b in zip(x[r], w[i])) for i in range(5)] for r in range(1)]
            self.assertEqual(I.fast_wsum(t(x[:1]), t(w)).tolist(), exact)

    def test_matmul(self):
        for K, extreme in ((13, False), (1024, True), (2500, True), (2500, False)):
            a, b = act((2, 4, K), extreme), act((2, K, 3), extreme)
            if extreme:
                a[:], b[:] = I.LIM, I.LIM
            self.same(I.ref_matmul(a, b, 23170, 44), I.fast_matmul(t(a), t(b), 23170, 44))
            self.assertEqual(int(I.fast_asum(t(a), t(b))[0, 0, 0]), sum(int(p) * int(q) for p, q in zip(a[0, 0], b[0, :, 0])))

    def test_isqrt(self):
        n = np.concatenate([np.arange(0, 2000), rng.integers(0, 1 << 58, 3000), [(k * k) + d for k in (1, 3, 46341, 1 << 28) for d in (-1, 0, 1)]]).astype(np.int64)
        want = np.array([math.isqrt(int(v)) for v in n])
        self.assertTrue(np.array_equal(I.ref_isqrt(n), want))
        self.same(want, I.fast_isqrt(t(n)))

    def test_rmsnorm(self):
        for F, group, extreme in ((256, 128, False), (2560, 2560, True), (4096, 128, False)):
            x = act((5, F), extreme)
            x[0] = 0  # an all-zero token gives zeros
            gain = rng.integers(1, 4_000_000, size=group)
            r = I.ref_rmsnorm(x, group, gain)
            self.same(r, I.fast_rmsnorm(t(x), group, t(gain)))
            self.assertTrue((r[0] == 0).all())
            v = [int(a) for a in x[1][:group]]
            root = max(1, math.isqrt((sum(a * a for a in v) << 16) // group))
            self.assertEqual(r[1][:4].tolist(), [max(-I.LIM, min(I.LIM, (2 * a * int(g) + root) // (2 * root))) for a, g in zip(v[:4], gain[:4])])

    def test_rope(self):
        x = act((2, 9, 4, 128))
        pos = np.arange(9)[:, None] * 0.37 * np.ones((1, 64))
        cos, sin = np.round(np.cos(pos) * 16384).astype(np.int64)[:, None, :], np.round(np.sin(pos) * 16384).astype(np.int64)[:, None, :]
        self.same(I.ref_rope(x, cos, sin), I.fast_rope(t(x), t(cos), t(sin)))

    def test_softmax(self):
        table = t(I.EXP2_Q30)
        self.assertEqual(int(I.EXP2_Q30[0]), 1 << 30)
        for L, causal, m, s in ((9, True, 20000, 14), (300, True, 31000, 22), (17, False, 16384, 30), (5, True, 32767, 1)):
            x = act((2, 3, L, L), L == 5)
            r = I.ref_softmax(x, m, s, causal)
            self.same(r, I.fast_softmax(t(x), m, s, causal, table))
            self.assertTrue((r >= 0).all() and (r <= I.LIM).all())
            self.assertTrue((np.abs(r.sum(-1) - I.LIM) <= L).all())  # each probability is rounded by at most half a unit
            if causal:
                self.assertTrue((np.triu(r, 1) == 0).all())

    def test_lut_mul_add(self):
        table = np.concatenate([[0], np.arange(-I.LIM, I.LIM + 1)[::-1]]).astype(np.int64)
        a, b = act((4, 50)), act((4, 50))
        self.same(I.ref_lut(a, table), I.fast_lut(t(a), t(table)))
        self.same(I.ref_mul(a, b, 29000, 30), I.fast_mul(t(a), t(b), 29000, 30))
        self.same(I.ref_add(a, b, 31000, 17000, 15), I.fast_add(t(a), t(b), 31000, 17000, 15))
        e = np.array([I.LIM, -I.LIM], dtype=np.int64)
        self.same(I.ref_add(e, e, 32767, 32767, 1), I.fast_add(t(e), t(e), 32767, 32767, 1))


if __name__ == "__main__":
    unittest.main()
