#!/usr/bin/env python3
"""Quality of a Qwen3 embedding model in integer arithmetic, measured before any protocol work.

The forward pass is our own (checked against `transformers`); every tensor an on-chain operation would produce is rounded to an
integer with a static scale chosen on calibration texts, and every weight matrix to integers with one scale per output channel or
per matrix. This is a SIMULATION in floating point ("fake quantisation"): it measures what the number format costs, not the exact
rounding of the future operations.

    sim_qwen3_int.py MODEL_DIR [--sts test.jsonl.gz] [--sts-max N] [--configs a,b,...] [--check-transformers N] [--json OUT]
"""
import argparse, gzip, json, math, os, sys, time

import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim_texts import EVAL, CALIB

DEV = "cuda"


class Model:
    def __init__(self, path):
        c = json.load(open(os.path.join(path, "config.json")))
        self.d, self.ff, self.nh, self.nkv = c["hidden_size"], c["intermediate_size"], c["num_attention_heads"], c["num_key_value_heads"]
        self.hd = c.get("head_dim") or self.d // self.nh
        self.nl, self.eps = c["num_hidden_layers"], c["rms_norm_eps"]
        self.theta = c.get("rope_theta") or c["rope_parameters"]["rope_theta"]
        self.path = path
        self.W = {}
        for f in sorted(os.listdir(path)):
            if not f.endswith(".safetensors"):
                continue
            with safe_open(os.path.join(path, f), framework="pt", device=DEV) as s:
                for k in s.keys():
                    self.W[k.removeprefix("model.")] = s.get_tensor(k)  # kept in the precision of the checkpoint

    def w(self, name):
        return self.W[name].float()


def rms(x, eps, gain=None):
    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return y if gain is None else y * gain


class Weights:
    """The matrices as the forward pass reads them: norm gains folded in, residual stream rotated (both exact), then quantised."""

    def __init__(self, m, cfg):
        self.m = m
        self.fold, self.levels, self.per_channel = cfg["fold"], cfg["wlevels"], cfg["wchannel"]
        self.rot = None
        if cfg["fold"] and cfg["rotate"]:
            g = torch.Generator().manual_seed(0)
            q, r = torch.linalg.qr(torch.randn(m.d, m.d, generator=g, dtype=torch.float64))
            self.rot = (q * torch.sign(torch.diagonal(r))[None, :]).float().to(DEV)
        self.cache = {}

    def get(self, layer, name):
        key = (layer, name)
        if key not in self.cache:
            m, pre = self.m, f"layers.{layer}."
            w = m.w(pre + name + ".weight")
            attn_in, mlp_in = name.endswith(("q_proj", "k_proj", "v_proj")), name.endswith(("gate_proj", "up_proj"))
            if self.fold and (attn_in or mlp_in):
                w = w * m.w(pre + ("input_layernorm" if attn_in else "post_attention_layernorm") + ".weight")[None, :]
            if self.rot is not None:
                if attn_in or mlp_in:
                    w = w @ self.rot
                else:  # o_proj, down_proj write into the residual stream
                    w = self.rot.T @ w
            if self.levels:
                s = w.abs().amax(1, keepdim=True) if self.per_channel else w.abs().max()
                s = (s / self.levels).clamp_min(1e-12)
                codes = torch.round(w / s).to(torch.int16 if self.levels > 127 else torch.int8)
                self.cache[key] = (codes, s)
            else:
                self.cache[key] = (w.half() if m.d > 1500 else w, None)
        codes, s = self.cache[key]
        return codes.float() if s is None else codes.float() * s


class Act:
    """Static per-tensor activation quantiser: `calib` records the largest magnitude of every site, `apply` rounds to +-levels."""

    def __init__(self, levels, margin=1.25, sink=False):
        self.levels, self.margin, self.sink = levels, margin, sink
        self.mode, self.max = "off", {}

    def __call__(self, site, x, seq_dim=1):
        if self.mode == "off" or not self.levels:
            return x
        if self.sink and site.endswith(("res1", "res2", "embed")):  # the first token of the residual stream is its own tensor
            return torch.cat([self._one(site + "#0", x[:, :1]), self._one(site, x[:, 1:])], 1)
        return self._one(site, x)

    def _one(self, site, x):
        if self.mode == "calib":
            v = float(x.abs().max()) if x.numel() else 0.0
            self.max[site] = max(self.max.get(site, 0.0), v)
            return x
        s = max(self.max[site] * self.margin, 1e-9) / self.levels
        return torch.clamp(torch.round(x / s), -self.levels, self.levels) * s


@torch.no_grad()
def forward(m, wts, act, ids):
    """ids: list of token lists. Returns the L2-normalised state of the last token of every sequence, in the original basis."""
    B, L = len(ids), max(len(i) for i in ids)
    last = torch.tensor([len(i) - 1 for i in ids], device=DEV)
    tok = torch.tensor([i + [0] * (L - len(i)) for i in ids], device=DEV)  # right padding: invisible through causal attention
    x = m.W["embed_tokens.weight"][tok].float()
    if wts.rot is not None:
        x = x @ wts.rot
    x = act("embed", x)
    inv = 1.0 / (m.theta ** (torch.arange(0, m.hd, 2, device=DEV).float() / m.hd))
    f = torch.outer(torch.arange(L, device=DEV).float(), inv)
    f = torch.cat([f, f], -1)
    cos, sin = f.cos()[None, :, None, :], f.sin()[None, :, None, :]
    half = m.hd // 2
    rot_half = lambda t: torch.cat([-t[..., half:], t[..., :half]], -1)
    mask = torch.full((L, L), float("-inf"), device=DEV).triu(1)
    for l in range(m.nl):
        pre, p = f"layers.{l}.", f"l{l}."
        g1 = None if wts.fold else m.w(pre + "input_layernorm.weight")
        g2 = None if wts.fold else m.w(pre + "post_attention_layernorm.weight")
        h = act(p + "a_in", rms(x, m.eps, g1))
        q = act(p + "qraw", h @ wts.get(l, "self_attn.q_proj").T).view(B, L, m.nh, m.hd)
        k = act(p + "kraw", h @ wts.get(l, "self_attn.k_proj").T).view(B, L, m.nkv, m.hd)
        v = act(p + "v", h @ wts.get(l, "self_attn.v_proj").T).view(B, L, m.nkv, m.hd)
        q = act(p + "qn", rms(q, m.eps, m.w(pre + "self_attn.q_norm.weight")))
        k = act(p + "kn", rms(k, m.eps, m.w(pre + "self_attn.k_norm.weight")))
        q = act(p + "q", q * cos + rot_half(q) * sin)
        k = act(p + "k", k * cos + rot_half(k) * sin)
        k = k.repeat_interleave(m.nh // m.nkv, 2).transpose(1, 2)
        v = v.repeat_interleave(m.nh // m.nkv, 2).transpose(1, 2)
        sc = q.transpose(1, 2) @ k.transpose(2, 3) / math.sqrt(m.hd)
        sc = act(p + "score", sc)
        pr = torch.softmax(sc + mask, -1)
        if act.levels and act.mode == "apply":
            pr = torch.round(pr * act.levels) / act.levels
        ctx = act(p + "ctx", (pr @ v).transpose(1, 2).reshape(B, L, m.nh * m.hd))
        x = act(p + "res1", x + act(p + "o", ctx @ wts.get(l, "self_attn.o_proj").T))
        h = act(p + "m_in", rms(x, m.eps, g2))
        gate = act(p + "gate", h @ wts.get(l, "mlp.gate_proj").T)
        up = act(p + "up", h @ wts.get(l, "mlp.up_proj").T)
        swi = act(p + "swi", act(p + "silu", torch.nn.functional.silu(gate)) * up)
        x = act(p + "res2", x + act(p + "down", swi @ wts.get(l, "mlp.down_proj").T))
    z = rms(x[torch.arange(B, device=DEV), last], m.eps)
    if wts.rot is not None:
        z = z @ wts.rot.T
    return torch.nn.functional.normalize(z * m.w("norm.weight"), dim=-1)


def embed_all(m, wts, act, ids, batch):
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    out = [None] * len(ids)
    for s in range(0, len(order), batch):
        part = order[s:s + batch]
        for i, e in zip(part, forward(m, wts, act, [ids[i] for i in part])):
            out[i] = e
    return torch.stack(out)


def ranks(a):
    a = np.asarray(a, dtype=np.float64)
    order = np.argsort(a, kind="stable")
    r = np.empty(len(a))
    r[order] = np.arange(len(a))
    _, inv = np.unique(a, return_inverse=True)
    total = np.bincount(inv, r)
    return (total / np.bincount(inv))[inv]


def spearman(a, b):
    return float(np.corrcoef(ranks(a), ranks(b))[0, 1])


# fold/rotate: exact rewrites of the weights; wlevels: 0 = float weights, 127 = int8, 32767 = int16; alevels: 0 = float activations
BASE = dict(fold=True, rotate=True, wlevels=127, wchannel=True, alevels=32767, sink=False)
CONFIGS = {
    "float": dict(BASE, fold=False, rotate=False, wlevels=0, alevels=0),
    "w8c": dict(BASE, alevels=0),
    "w8t": dict(BASE, alevels=0, wchannel=False),
    "w8c_a16_plain": dict(BASE, fold=False, rotate=False),
    "w8c_a16": dict(BASE),
    "w8c_a16_sink": dict(BASE, sink=True),
    "w8t_a16": dict(BASE, wchannel=False),
    "w8c_a12": dict(BASE, alevels=2047),
    "w8c_a8": dict(BASE, alevels=127),
    "w16c_a16": dict(BASE, wlevels=32767),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--sts")
    ap.add_argument("--sts-max", type=int, default=0)
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--check-transformers", type=int, default=0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--margin", type=float, default=1.25)
    ap.add_argument("--json")
    a = ap.parse_args()

    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained(a.model)
    labels = np.array([k for k, v in EVAL.items() for _ in v])
    eval_ids = [tk(t)["input_ids"] for v in EVAL.values() for t in v]
    cal_ids = [tk(t)["input_ids"] for t in CALIB]
    reference = None
    if a.check_transformers:
        from transformers import AutoModel
        hf = AutoModel.from_pretrained(a.model, dtype=torch.float32).to(DEV).eval()
        with torch.no_grad():
            reference = torch.stack([torch.nn.functional.normalize(hf(torch.tensor([i], device=DEV)).last_hidden_state[0, -1], dim=0) for i in eval_ids[:a.check_transformers]])
        del hf
        torch.cuda.empty_cache()
    sts = None
    if a.sts:
        rows = [json.loads(l) for l in gzip.open(a.sts, "rt", encoding="utf-8")]
        rows = rows[:a.sts_max] if a.sts_max else rows
        sts = ([tk(r["sentence1"])["input_ids"] for r in rows], [tk(r["sentence2"])["input_ids"] for r in rows], np.array([float(r["score"]) for r in rows]))

    m = Model(a.model)
    print(f"model: {m.nl} layers, {m.d} features, FFN {m.ff}, heads {m.nh}/{m.nkv} of {m.hd}; {len(eval_ids)} topic sentences, {len(cal_ids)} calibration, "
          f"{len(sts[2]) if sts else 0} STS pairs", flush=True)
    ref_eval, results = None, {}
    names = a.configs.split(",")
    if "float" not in names:
        names = ["float"] + names
    for name in names:
        cfg, t0 = CONFIGS[name], time.time()
        torch.cuda.empty_cache()
        wts, act = Weights(m, cfg), Act(cfg["alevels"], a.margin, cfg["sink"])
        if cfg["alevels"]:
            act.mode = "calib"
            for ids in cal_ids:
                forward(m, wts, act, [ids])
            act.mode = "apply"
        E = embed_all(m, wts, act, eval_ids, a.batch)
        if ref_eval is None:
            ref_eval = E
            if reference is not None:
                c = (E[:len(reference)] * reference).sum(1)
                print(f"check against transformers on {len(reference)} sentences: cosine min {float(c.min()):.6f}", flush=True)
        c = (E * ref_eval).sum(1)
        S = E @ E.T
        S.fill_diagonal_(-2)
        res = {"cos_mean": float(c.mean()), "cos_min": float(c.min()), "topic_1nn": float((labels[S.argmax(1).cpu().numpy()] == labels).mean())}
        if sts:
            e1, e2 = embed_all(m, wts, act, sts[0], a.batch), embed_all(m, wts, act, sts[1], a.batch)
            res["sts_spearman"] = spearman((e1 * e2).sum(1).cpu().numpy(), sts[2])
        res["seconds"] = round(time.time() - t0, 1)
        results[name] = res
        print(f"{name:16s} cos {res['cos_mean']:.5f} (min {res['cos_min']:.4f}) | topic 1-NN {res['topic_1nn'] * 100:5.1f} % | "
              f"STS {res.get('sts_spearman', float('nan')):.4f} | {res['seconds']:.0f} s", flush=True)
        del wts, act
        if a.json:
            json.dump(results, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
