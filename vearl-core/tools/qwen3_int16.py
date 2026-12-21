#!/usr/bin/env python3
"""A Qwen3 embedding model run entirely with the 16-bit integer operations of `int16_ops` (draft specification: docs/23).

`build` turns the published weights into integers: int8 matrices with one scale per output row, the multipliers and shifts of every
operation, the tables of SiLU, of the rotary embedding and of the words. Floating point is used HERE ONLY, off chain; the resulting
integers are what a model registry would commit. `Engine.forward` then computes with integers alone, on the GPU or with the numpy
reference, and both must give the same bits.

    qwen3_int16.py MODEL_DIR --sts test.jsonl.gz --sts-calib validation.jsonl.gz [--margin M] [--ref-check] [--speed] [--json OUT]
"""
import argparse, gzip, json, math, os, sys, time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import int16_ops as I
import sim_qwen3_int as S
from sim_texts import EVAL, CALIB

DEV = "cuda"
MAXLEN = 8192
LIM = I.LIM


def mantissa(ratio):
    """ratio = m * 2^-s with m in [16384, 32767] (0 if the ratio is negligible)."""
    r = np.atleast_1d(np.asarray(ratio, dtype=np.float64))
    f, e = np.frexp(r)
    m = np.round(f * 32768).astype(np.int64)
    e = e + (m == 32768)
    m = np.where(m == 32768, 16384, m)
    s = 15 - e.astype(np.int64)
    if (s < 1).any():
        raise SystemExit(f"a scale ratio is too large for the format: {r.max():.3g}")
    m = np.where((r <= 0) | (s > 62), 0, m)
    s = np.where((r <= 0) | (s > 62), 1, s)
    return m, s


class Build:
    """Integer description of the model, held as numpy arrays (the content of a registry entry)."""

    def __init__(self, m, calib_ids, margin):
        cfg = S.CONFIGS["w8c_a16"]
        wts, act = S.Weights(m, cfg), S.Act(LIM, margin)
        act.mode = "calib"
        for ids in calib_ids:
            S.forward(m, wts, act, [ids])
        top = act.max
        self.m, self.rot = m, wts.rot
        self.nl, self.d, self.nh, self.nkv, self.hd = m.nl, m.d, m.nh, m.nkv, m.hd
        scale = lambda *sites: max(max(top[s] for s in sites) * margin, 1e-9) / LIM
        E = m.W["embed_tokens.weight"]
        emax = max(float((E[i:i + 8192].float() @ wts.rot).abs().max()) for i in range(0, E.shape[0], 8192))
        s_x = emax / LIM
        self.embed = np.concatenate([torch.round((E[i:i + 8192].float() @ wts.rot) / s_x).to(torch.int16).cpu().numpy() for i in range(0, E.shape[0], 8192)])
        self.layers = []
        for l in range(m.nl):
            p, pre, c = f"l{l}.", f"layers.{l}.", {}
            s = {k: scale(p + k) for k in ("a_in", "qraw", "kraw", "v", "score", "ctx", "o", "res1", "m_in", "gate", "up", "silu", "swi", "down", "res2")}
            s["q"] = scale(p + "qn", p + "q")  # the rotation keeps the scale: both sides of it share one
            s["k"] = scale(p + "kn", p + "k")

            def linear(name, weight, s_in, s_out):
                wts.get(l, weight)
                codes, s_w = wts.cache.pop((l, weight))
                c[name] = (codes.cpu().numpy(), *mantissa(s_w[:, 0].double().cpu().numpy() * s_in / s_out))

            linear("q", "self_attn.q_proj", s["a_in"], s["qraw"])
            linear("k", "self_attn.k_proj", s["a_in"], s["kraw"])
            linear("v", "self_attn.v_proj", s["a_in"], s["v"])
            linear("o", "self_attn.o_proj", s["ctx"], s["o"])
            linear("gate", "mlp.gate_proj", s["m_in"], s["gate"])
            linear("up", "mlp.up_proj", s["m_in"], s["up"])
            linear("down", "mlp.down_proj", s["swi"], s["down"])
            gain = lambda w, s_out: np.round(w.double().cpu().numpy() * 256.0 / s_out).astype(np.int64)
            one = torch.ones(1)
            c["norm_a"], c["norm_m"] = gain(one, s["a_in"]), gain(one, s["m_in"])
            c["norm_q"] = gain(m.w(pre + "self_attn.q_norm.weight"), s["q"])
            c["norm_k"] = gain(m.w(pre + "self_attn.k_norm.weight"), s["k"])
            c["score"] = mantissa(s["q"] * s["k"] / math.sqrt(m.hd) / s["score"])
            c["softmax"] = mantissa(s["score"] * 256.0 / math.log(2.0))
            c["ctx"] = mantissa(s["v"] / LIM / s["ctx"])
            c["add1"] = self._add(s_x, s["o"], s["res1"])
            grid = np.arange(-LIM - 1, LIM + 1, dtype=np.float64) * s["gate"]
            silu = grid / (1.0 + np.exp(-np.clip(grid, -60, 60)))
            c["silu"] = np.clip(np.round(silu / s["silu"]), -LIM, LIM).astype(np.int16)
            c["mul"] = mantissa(s["silu"] * s["up"] / s["swi"])
            c["add2"] = self._add(s["res1"], s["down"], s["res2"])
            self.layers.append(c)
            s_x = s["res2"]
        self.out_scale = s_x
        inv = 1.0 / (m.theta ** (np.arange(0, m.hd, 2) / m.hd))
        ang = np.outer(np.arange(MAXLEN), inv)
        self.cos, self.sin = np.round(np.cos(ang) * 16384).astype(np.int64), np.round(np.sin(ang) * 16384).astype(np.int64)

    @staticmethod
    def _add(sa, sb, sy):
        """Two multipliers with a common shift."""
        _, s = mantissa(max(sa, sb) / sy)
        s = int(s[0])
        return int(round(sa / sy * 2 ** s)), int(round(sb / sy * 2 ** s)), s

    def finish(self, state):
        """The client side of an embedding: from the verified integer state of the last token to the usual unit vector (public, floating point)."""
        z = torch.as_tensor(np.asarray(state), device=DEV).float() * self.out_scale
        z = S.rms(z, self.m.eps) @ self.rot.T
        return torch.nn.functional.normalize(z * self.m.w("norm.weight"), dim=-1)

    def bytes(self):
        n = self.embed.nbytes + self.cos.size * 2 + self.sin.size * 2
        for c in self.layers:
            n += sum(c[k][0].nbytes for k in ("q", "k", "v", "o", "gate", "up", "down")) + c["silu"].nbytes
        return n


class Engine:
    """The forward pass in integers. backend "gpu" (torch) or "ref" (numpy, the reference)."""

    def __init__(self, b, backend):
        self.b, self.gpu = b, backend == "gpu"
        self.arr = (lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(DEV)) if self.gpu else (lambda a: np.asarray(a))
        wide = lambda a: self.arr(np.asarray(a, dtype=np.int64))
        self.layers = []
        for c in b.layers:
            d = {k: (self.arr(c[k][0]), wide(c[k][1]), wide(c[k][2])) for k in ("q", "k", "v", "o", "gate", "up", "down")}
            d.update({k: wide(c[k]) for k in ("norm_a", "norm_m", "norm_q", "norm_k", "silu")})
            d.update({k: (int(c[k][0][0]), int(c[k][1][0])) for k in ("score", "softmax", "ctx", "mul")})
            d.update({k: c[k] for k in ("add1", "add2")})
            self.layers.append(d)
        self.embed = self.arr(b.embed)
        self.cos, self.sin = wide(b.cos), wide(b.sin)
        self.exp2 = wide(I.EXP2_Q30)
        self.clipped, self.total = {}, {}
        self.count_clips = False

    def _clip(self, site, y):
        if self.count_clips:
            self.clipped[site] = self.clipped.get(site, 0) + int((abs(y) == LIM).sum())
            self.total[site] = self.total.get(site, 0) + int(np.prod(y.shape))
        return y

    def forward(self, ids, full=False):
        """ids: list of token lists. Returns the int64 state of the last token of every sequence (B, features)."""
        b, gpu, K = self.b, self.gpu, self._clip
        B, L = len(ids), max(len(i) for i in ids)
        tok = self.arr(np.array([i + [0] * (L - len(i)) for i in ids], dtype=np.int64))
        linear = I.fast_linear if gpu else I.ref_linear
        matmul = I.fast_matmul if gpu else I.ref_matmul
        norm = I.fast_rmsnorm if gpu else I.ref_rmsnorm
        rope = I.fast_rope if gpu else I.ref_rope
        add = I.fast_add if gpu else I.ref_add
        mul = I.fast_mul if gpu else I.ref_mul
        softmax = (lambda v, m, s: I.fast_softmax(v, m, s, True, self.exp2)) if gpu else (lambda v, m, s: I.ref_softmax(v, m, s, True))
        long = (lambda a: a.long()) if gpu else (lambda a: a.astype(np.int64))
        repeat = (lambda a: a.repeat_interleave(b.nh // b.nkv, 2)) if gpu else (lambda a: np.repeat(a, b.nh // b.nkv, 2))
        cos, sin = self.cos[:L].reshape(1, L, 1, b.hd // 2), self.sin[:L].reshape(1, L, 1, b.hd // 2)
        x = long(self.embed[tok])
        for l, c in enumerate(self.layers):
            h = K("a_in", norm(x, b.d, c["norm_a"]))
            q = K("qraw", linear(h, *c["q"])).reshape(B, L, b.nh, b.hd)
            k = K("kraw", linear(h, *c["k"])).reshape(B, L, b.nkv, b.hd)
            v = K("v", linear(h, *c["v"])).reshape(B, L, b.nkv, b.hd)
            q = K("q", rope(K("qn", norm(q, b.hd, c["norm_q"])), cos, sin))
            k = K("k", rope(K("kn", norm(k, b.hd, c["norm_k"])), cos, sin))
            q, k, v = q.swapaxes(1, 2), repeat(k).swapaxes(1, 2), repeat(v).swapaxes(1, 2)
            score = K("score", matmul(q, k.swapaxes(2, 3), *c["score"]))
            p = softmax(score, *c["softmax"])
            ctx = K("ctx", matmul(p, v, *c["ctx"])).swapaxes(1, 2).reshape(B, L, b.nh * b.hd)
            x = K("res1", add(x, K("o", linear(ctx, *c["o"])), *c["add1"]))
            h = K("m_in", norm(x, b.d, c["norm_m"]))
            gate = K("gate", linear(h, *c["gate"]))
            up = K("up", linear(h, *c["up"]))
            swi = K("swi", mul((I.fast_lut if gpu else I.ref_lut)(gate, c["silu"]), up, *c["mul"]))
            x = K("res2", add(x, K("down", linear(swi, *c["down"])), *c["add2"]))
        if full:
            return x
        if gpu:
            return x[torch.arange(B, device=DEV), torch.tensor([len(i) - 1 for i in ids], device=DEV)]
        return x[np.arange(B), [len(i) - 1 for i in ids]]


def embed_int(b, engine, ids, batch):
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    out = [None] * len(ids)
    for s in range(0, len(order), batch):
        part = order[s:s + batch]
        for i, e in zip(part, b.finish(engine.forward([ids[i] for i in part]).cpu().numpy())):
            out[i] = e
    return torch.stack(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--sts", required=True)
    ap.add_argument("--sts-calib", required=True)
    ap.add_argument("--calib-pairs", type=int, default=100)
    ap.add_argument("--margin", type=float, default=1.5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--ref-check", action="store_true")
    ap.add_argument("--speed", action="store_true")
    ap.add_argument("--json")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained(a.model)
    enc = lambda t: tk(t)["input_ids"]
    pairs = lambda f: [json.loads(l) for l in gzip.open(f, "rt", encoding="utf-8")]
    calib = [enc(t) for t in CALIB]
    cal_rows = pairs(a.sts_calib)[:a.calib_pairs]
    calib += [enc(r["sentence1"]) for r in cal_rows]
    # a few long calibration texts: sentences of the calibration pairs put end to end
    calib += [enc(" ".join(r["sentence2"] for r in cal_rows[i:i + 25])) for i in range(0, 100, 25)]

    labels = np.array([k for k, v in EVAL.items() for _ in v])
    eval_ids = [enc(t) for v in EVAL.values() for t in v]
    long_ids = [enc(" ".join(v)) for v in EVAL.values()]  # one document of a few hundred tokens per topic
    rows = pairs(a.sts)
    s1, s2, gold = [enc(r["sentence1"]) for r in rows], [enc(r["sentence2"]) for r in rows], np.array([float(r["score"]) for r in rows])

    m = S.Model(a.model)
    res = {"layers": m.nl, "features": m.d, "calibration_texts": len(calib), "margin": a.margin}
    fcfg = S.CONFIGS["float"]
    fw, fa = S.Weights(m, fcfg), S.Act(0)
    ref = {n: S.embed_all(m, fw, fa, ids, a.batch if n != "long" else 4) for n, ids in (("eval", eval_ids), ("long", long_ids), ("s1", s1), ("s2", s2))}
    del fw
    torch.cuda.empty_cache()

    t0 = time.time()
    b = Build(m, calib, a.margin)
    res["build_seconds"], res["integer_model_gib"] = round(time.time() - t0, 1), round(b.bytes() / 2 ** 30, 2)
    print(f"integer model built in {res['build_seconds']} s: {res['integer_model_gib']} GiB (weights, tables, words)", flush=True)
    for k in [k for k in m.W if k.endswith("_proj.weight")]:
        del m.W[k]  # the floating-point matrices are no longer needed
    torch.cuda.empty_cache()
    eng = Engine(b, "gpu")

    torch.cuda.reset_peak_memory_stats()
    eng.count_clips = True
    got = {"eval": embed_int(b, eng, eval_ids, a.batch), "long": embed_int(b, eng, long_ids, 4)}
    eng.count_clips = False
    got["s1"], got["s2"] = embed_int(b, eng, s1, a.batch), embed_int(b, eng, s2, a.batch)

    def nn_acc(E):
        M = E @ E.T
        M.fill_diagonal_(-2)
        return float((labels[M.argmax(1).cpu().numpy()] == labels).mean())

    for n in ("eval", "long", "s1"):
        c = (got[n] * ref[n]).sum(1)
        res[f"cos_{n}_mean"], res[f"cos_{n}_min"] = float(c.mean()), float(c.min())
    res["topic_1nn_float"], res["topic_1nn_int"] = nn_acc(ref["eval"]), nn_acc(got["eval"])
    res["sts_float"] = S.spearman((ref["s1"] * ref["s2"]).sum(1).cpu().numpy(), gold)
    res["sts_int"] = S.spearman((got["s1"] * got["s2"]).sum(1).cpu().numpy(), gold)
    clip = {k: eng.clipped[k] / eng.total[k] for k in eng.total}
    res["clipped_worst"] = sorted(((round(v, 7), k) for k, v in clip.items()), reverse=True)[:4]
    res["peak_gpu_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
    print(f"cosine to the float model: sentences {res['cos_eval_mean']:.5f} (min {res['cos_eval_min']:.4f}) | long documents "
          f"({min(map(len, long_ids))}-{max(map(len, long_ids))} tokens) {res['cos_long_mean']:.5f} (min {res['cos_long_min']:.4f}) | "
          f"{len(s1)} benchmark sentences {res['cos_s1_mean']:.5f} (min {res['cos_s1_min']:.4f})", flush=True)
    print(f"STS-B: float {res['sts_float']:.4f}, integer {res['sts_int']:.4f} | topic 1-NN: float {res['topic_1nn_float'] * 100:.1f} %, "
          f"integer {res['topic_1nn_int'] * 100:.1f} %", flush=True)
    print(f"saturated values (worst sites): {res['clipped_worst']}", flush=True)

    # the result must not depend on how the texts are grouped
    sample = eval_ids[:12]
    one = torch.cat([eng.forward([i]) for i in sample])
    together = eng.forward(sample)
    res["same_bits_batched_or_alone"] = bool(torch.equal(one, together))
    print(f"12 texts alone or in one batch, same integers: {res['same_bits_batched_or_alone']}", flush=True)

    if a.speed:
        speed = {}
        for B, L in ((1, 64), (1, 512), (16, 128), (1, 2048)):
            ids = [[1000 + (7 * i + j) % 5000 for j in range(L)] for i in range(B)]
            eng.forward([ids[0][:8]])
            torch.cuda.synchronize()
            t0 = time.time()
            eng.forward(ids)
            torch.cuda.synchronize()
            dt = time.time() - t0
            speed[f"{B}x{L}"] = {"seconds": round(dt, 3), "tokens_per_second": round(B * L / dt)}
            print(f"speed: {B} text(s) of {L} tokens in {dt:.2f} s = {B * L / dt:,.0f} tokens/s", flush=True)
        res["speed"] = speed
        res["peak_gpu_gib_speed"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)

    if a.ref_check:
        short = enc("A short text.")
        gpu_state = eng.forward([short])[0].cpu().numpy()
        t0 = time.time()
        ref_state = Engine(b, "ref").forward([short])[0]
        res["reference_equals_gpu"] = bool(np.array_equal(gpu_state, ref_state))
        res["reference_seconds"] = round(time.time() - t0, 1)
        print(f"numpy reference vs GPU on the whole model ({len(short)} tokens, {res['reference_seconds']} s): identical = {res['reference_equals_gpu']}", flush=True)
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
