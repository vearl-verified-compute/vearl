#!/usr/bin/env python3
"""ESMC (EvolutionaryScale / biohub protein language model, 80 layers, 2,560 features) in the integer format of docs/23 (draft).

Differences with Qwen3, all handled by exact rewrites of the weights OFF CHAIN (floating point is used here only):
  * LayerNorm instead of RMSNorm: the residual stream is kept mean-free (embedding rows and every matrix that writes into the stream are
    centered), so LayerNorm = RMSNorm; the learned gain is folded into the matrices that follow it, the learned bias too (as a `Bias` operation
    after each of them); q_norm / k_norm are LayerNorms over the whole 2,560-feature query / key: the matrices that make q and k are centered
    and the norm becomes an RMSNorm with a gain per feature (group = the whole row);
  * residual contributions are divided by sqrt(layers / 36) (folded into o_proj and down_proj);
  * bidirectional attention, 40 heads of 64 without key sharing.

    esmc_int16.py MODEL_DIR OUT_DIR --fasta proteins.fasta [--margin 1.5] [--max-seq 1024] [--json OUT]
"""
import argparse, json, math, os, sys, time

import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import export_qwen3_model as X
import int16_ops as I
import qwen3_int16 as Q
import sim_qwen3_int as S

DEV = "cuda"
LIM = I.LIM


def read_fasta(path, n, lo=40, hi=400, skip=997):
    seqs, cur = [], []
    for line in open(path):
        if line.startswith(">"):
            if cur:
                seqs.append("".join(cur))
            cur = []
        else:
            cur.append(line.strip())
        if len(seqs) > n * skip:
            break
    seqs = [s for s in seqs[::skip] if lo <= len(s) <= hi and set(s) <= set("ACDEFGHIKLMNPQRSTVWY")]
    return seqs[:n]


class Esmc:
    """The checkpoint on the GPU in half precision (matmuls are done in float32)."""

    def __init__(self, path):
        c = json.load(open(os.path.join(path, "config.json")))
        self.d, self.ff, self.nh, self.hd, self.nl = c["hidden_size"], c["intermediate_size"], c["num_attention_heads"], c["head_dim"], c["num_hidden_layers"]
        self.theta = c["rope_parameters"]["rope_theta"]
        self.sf = math.sqrt(self.nl / 36)
        self.W = {}
        for f in sorted(os.listdir(path)):
            if f.endswith(".safetensors"):
                with safe_open(os.path.join(path, f), framework="pt", device="cpu") as s:
                    for k in s.keys():
                        self.W[k.removeprefix("esmc.")] = s.get_tensor(k).half().to(DEV)

    def w(self, name):
        return self.W[name].float()


def rotation(d):
    g = torch.Generator().manual_seed(0)
    q, r = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=torch.float64))
    return (q * torch.sign(torch.diagonal(r))[None, :]).float().to(DEV)


def center_rows(w):  # subtract, from every column, its mean over the output features: output has zero mean
    return w - w.mean(0, keepdim=True)


class Folded:
    """The rewritten matrices (float32), computed on demand from the half precision checkpoint."""

    def __init__(self, m, rot):
        self.m, self.rot = m, rot

    def reader(self, l, name, norm, center):
        """Matrix reading a normalised stream: gain folded, optional output centering, stream rotation; and the bias that comes with the norm."""
        m, pre = self.m, f"layers.{l}."
        w, g, b = m.w(pre + name + ".weight"), m.w(pre + norm + ".weight"), m.w(pre + norm + ".bias")
        bias = w @ b
        w = w * g[None, :]
        if center:
            w, bias = center_rows(w), bias - bias.mean()
        return w @ self.rot, bias

    def writer(self, l, name):
        w = center_rows(self.m.w(f"layers.{l}.{name}.weight")) / self.m.sf
        return self.rot.T @ w


def rms(x, group=None):
    if group is None:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True).clamp_min(1e-20))
    y = x.reshape(*x.shape[:-1], x.shape[-1] // group, group)
    return (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True).clamp_min(1e-20))).reshape(x.shape)


@torch.no_grad()
def forward(m, fw, act, ids):
    """One sequence (list of ids), the folded float model with the activation sites of the integer program. Returns the final stream."""
    L = len(ids)
    E = m.W["embed_tokens.weight"][torch.tensor(ids, device=DEV)].float()
    x = act("embed", (E - E.mean(-1, keepdim=True)) @ fw.rot)
    inv = 1.0 / (m.theta ** (torch.arange(0, m.hd, 2, device=DEV).float() / m.hd))
    f = torch.outer(torch.arange(L, device=DEV).float(), inv)
    cos, sin = torch.cat([f, f], -1).cos()[:, None, :], torch.cat([f, f], -1).sin()[:, None, :]
    half = m.hd // 2
    rot_half = lambda t: torch.cat([-t[..., half:], t[..., :half]], -1)
    for l in range(m.nl):
        p, pre = f"l{l}.", f"layers.{l}."
        h = act(p + "a_in", rms(x))
        wq, bq = fw.reader(l, "self_attn.q_proj", "input_layernorm", True)
        wk, bk = fw.reader(l, "self_attn.k_proj", "input_layernorm", True)
        wv, bv = fw.reader(l, "self_attn.v_proj", "input_layernorm", False)
        q = act(p + "qraw", h @ wq.T + bq)
        k = act(p + "kraw", h @ wk.T + bk)
        v = act(p + "v", h @ wv.T + bv)
        q = act(p + "qn", rms(q) * m.w(pre + "self_attn.q_norm.weight"))
        k = act(p + "kn", rms(k) * m.w(pre + "self_attn.k_norm.weight"))
        q, k, v = (t.view(L, m.nh, m.hd) for t in (q, k, v))
        q = act(p + "q", q * cos + rot_half(q) * sin)
        k = act(p + "k", k * cos + rot_half(k) * sin)
        sc = act(p + "score", torch.einsum("ihd,jhd->hij", q, k) / math.sqrt(m.hd))
        pr = torch.softmax(sc, -1)
        ctx = act(p + "ctx", torch.einsum("hij,jhd->ihd", pr, v).reshape(L, m.nh * m.hd))
        x = act(p + "res1", x + act(p + "o", ctx @ fw.writer(l, "self_attn.o_proj").T))
        h = act(p + "m_in", rms(x))
        wg, bg = fw.reader(l, "mlp.gate_proj", "post_attention_layernorm", False)
        wu, bu = fw.reader(l, "mlp.up_proj", "post_attention_layernorm", False)
        gate = act(p + "gate", h @ wg.T + bg)
        up = act(p + "up", h @ wu.T + bu)
        swi = act(p + "swi", act(p + "silu", torch.nn.functional.silu(gate)) * up)
        x = act(p + "res2", x + act(p + "down", swi @ fw.writer(l, "mlp.down_proj").T))
    return x


def finish(m, rot, out_scale, state):
    """The public tail: from the integer stream of every residue to the final LayerNorm output."""
    z = torch.as_tensor(np.asarray(state)).to(DEV).float() * out_scale
    return (rms(z) @ rot.T) * m.w("norm.weight")


class Build:
    def __init__(self, m, calib, margin):
        self.m, self.rot = m, rotation(m.d)
        fw = Folded(m, self.rot)
        act = S.Act(LIM, margin)
        act.mode = "calib"
        for ids in calib:
            forward(m, fw, act, ids)
        top = act.max
        self.nl, self.d, self.nh, self.nkv, self.hd = m.nl, m.d, m.nh, m.nh, m.hd
        scale = lambda *sites: max(max(top[s] for s in sites) * margin, 1e-9) / LIM
        E = m.W["embed_tokens.weight"].float()
        Ec = (E - E.mean(-1, keepdim=True)) @ self.rot
        s_x = float(Ec.abs().max()) / LIM
        self.embed = torch.round(Ec / s_x).to(torch.int16).cpu().numpy()
        self.layers = []
        for l in range(m.nl):
            p, pre, c = f"l{l}.", f"layers.{l}.", {}
            s = {k: scale(p + k) for k in ("a_in", "qraw", "kraw", "v", "score", "ctx", "o", "res1", "m_in", "gate", "up", "silu", "swi", "down", "res2")}
            s["q"] = scale(p + "qn", p + "q")
            s["k"] = scale(p + "kn", p + "k")

            def linear(name, w, s_in, s_out, bias=None):
                s_w = (w.abs().amax(1, keepdim=True) / 127).clamp_min(1e-12)
                codes = torch.round(w / s_w).to(torch.int8).cpu().numpy()
                c[name] = (codes, *Q.mantissa(s_w[:, 0].double().cpu().numpy() * s_in / s_out))
                if bias is not None:
                    c["bias_" + name] = torch.clamp(torch.round(bias / s_out), -LIM, LIM).to(torch.int16).cpu().numpy()

            wq, bq = fw.reader(l, "self_attn.q_proj", "input_layernorm", True)
            wk, bk = fw.reader(l, "self_attn.k_proj", "input_layernorm", True)
            wv, bv = fw.reader(l, "self_attn.v_proj", "input_layernorm", False)
            linear("q", wq, s["a_in"], s["qraw"], bq)
            linear("k", wk, s["a_in"], s["kraw"], bk)
            linear("v", wv, s["a_in"], s["v"], bv)
            linear("o", fw.writer(l, "self_attn.o_proj"), s["ctx"], s["o"])
            wg, bg = fw.reader(l, "mlp.gate_proj", "post_attention_layernorm", False)
            wu, bu = fw.reader(l, "mlp.up_proj", "post_attention_layernorm", False)
            linear("gate", wg, s["m_in"], s["gate"], bg)
            linear("up", wu, s["m_in"], s["up"], bu)
            linear("down", fw.writer(l, "mlp.down_proj"), s["swi"], s["down"])
            one = np.array([1.0])
            gain = lambda w, s_out: np.round(np.asarray(w, dtype=np.float64) * 256.0 / s_out).astype(np.int64)
            c["norm_a"], c["norm_m"] = gain(one, s["a_in"]), gain(one, s["m_in"])
            c["norm_q"] = gain(m.w(pre + "self_attn.q_norm.weight").cpu().numpy(), s["q"])
            c["norm_k"] = gain(m.w(pre + "self_attn.k_norm.weight").cpu().numpy(), s["k"])
            c["score"] = Q.mantissa(s["q"] * s["k"] / math.sqrt(m.hd) / s["score"])
            c["softmax"] = Q.mantissa(s["score"] * 256.0 / math.log(2.0))
            c["ctx"] = Q.mantissa(s["v"] / LIM / s["ctx"])
            c["add1"] = Q.Build._add(s_x, s["o"], s["res1"])
            grid = np.arange(-LIM - 1, LIM + 1, dtype=np.float64) * s["gate"]
            silu = grid / (1.0 + np.exp(-np.clip(grid, -60, 60)))
            c["silu"] = np.clip(np.round(silu / s["silu"]), -LIM, LIM).astype(np.int16)
            c["mul"] = Q.mantissa(s["silu"] * s["up"] / s["swi"])
            c["add2"] = Q.Build._add(s["res1"], s["down"], s["res2"])
            self.layers.append(c)
            s_x = s["res2"]
        self.out_scale = s_x
        inv = 1.0 / (m.theta ** (np.arange(0, m.hd, 2) / m.hd))
        ang = np.outer(np.arange(2048), inv)
        self.cos, self.sin = np.round(np.cos(ang) * 16384).astype(np.int64), np.round(np.sin(ang) * 16384).astype(np.int64)


class Engine:
    """The forward pass in integers on the GPU (the same operations as the verified program)."""

    def __init__(self, b):
        self.b = b
        arr = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(DEV)
        wide = lambda a: arr(np.asarray(a, dtype=np.int64))
        self.layers = []
        for c in b.layers:
            d = {k: (arr(c[k][0]), wide(c[k][1]), wide(c[k][2])) for k in ("q", "k", "v", "o", "gate", "up", "down")}
            d.update({"bias_" + k: wide(c["bias_" + k]) for k in ("q", "k", "v", "gate", "up")})
            d.update({k: wide(c[k]) for k in ("norm_a", "norm_m", "norm_q", "norm_k", "silu")})
            d.update({k: (int(c[k][0][0]), int(c[k][1][0])) for k in ("score", "softmax", "ctx", "mul")})
            d.update({k: c[k] for k in ("add1", "add2")})
            self.layers.append(d)
        self.embed = arr(b.embed)
        self.cos, self.sin = wide(b.cos), wide(b.sin)
        self.exp2 = wide(I.EXP2_Q30)

    def forward(self, ids):
        """One sequence; returns the int64 stream (L, d)."""
        b = self.b
        L = len(ids)
        cos, sin = self.cos[:L].reshape(1, L, 1, b.hd // 2), self.sin[:L].reshape(1, L, 1, b.hd // 2)
        x = self.embed[torch.tensor(ids, device=DEV)].long()[None]  # (1, L, d)
        bias = lambda v, bb: (v + bb).clamp(-LIM, LIM)
        for c in self.layers:
            h = I.fast_rmsnorm(x, b.d, c["norm_a"])
            q = bias(I.fast_linear(h, *c["q"]), c["bias_q"])
            k = bias(I.fast_linear(h, *c["k"]), c["bias_k"])
            v = bias(I.fast_linear(h, *c["v"]), c["bias_v"])
            q = I.fast_rmsnorm(q, b.d, c["norm_q"]).reshape(1, L, b.nh, b.hd)
            k = I.fast_rmsnorm(k, b.d, c["norm_k"]).reshape(1, L, b.nh, b.hd)
            v = v.reshape(1, L, b.nh, b.hd)
            q, k = I.fast_rope(q, cos, sin), I.fast_rope(k, cos, sin)
            q, k, v = q.swapaxes(1, 2), k.swapaxes(1, 2), v.swapaxes(1, 2)
            p = I.fast_softmax(I.fast_matmul(q, k.swapaxes(2, 3), *c["score"]), *c["softmax"], False, self.exp2)
            ctx = I.fast_matmul(p, v, *c["ctx"]).swapaxes(1, 2).reshape(1, L, b.nh * b.hd)
            x = I.fast_add(x, I.fast_linear(ctx, *c["o"]), *c["add1"])
            h = I.fast_rmsnorm(x, b.d, c["norm_m"])
            gate = bias(I.fast_linear(h, *c["gate"]), c["bias_gate"])
            up = bias(I.fast_linear(h, *c["up"]), c["bias_up"])
            swi = I.fast_mul(I.fast_lut(gate, c["silu"]), up, *c["mul"])
            x = I.fast_add(x, I.fast_linear(swi, *c["down"]), *c["add2"])
        return x[0]


def write_export(b, m, outdir, max_seq):
    os.makedirs(outdir, exist_ok=True)
    half = b.hd // 2
    X.dump(outdir, "embed.i16", b.embed, "<i2")
    X.dump(outdir, "cos.i16", b.cos[:max_seq, :half], "<i2")
    X.dump(outdir, "sin.i16", b.sin[:max_seq, :half], "<i2")
    layers = []
    for l, c in enumerate(b.layers):
        for k in ("q", "k", "v", "o", "gate", "up", "down"):
            X.dump_matrix(outdir, f"l{l}.{k}", *c[k])
        for k in ("q", "k", "v", "gate", "up"):
            X.dump(outdir, f"l{l}.bias_{k}.i16", c["bias_" + k], "<i2")
        X.dump(outdir, f"l{l}.silu.i16", c["silu"], "<i2")
        layers.append({
            "score": [int(c["score"][0][0]), int(c["score"][1][0])], "softmax": [int(c["softmax"][0][0]), int(c["softmax"][1][0])],
            "ctx": [int(c["ctx"][0][0]), int(c["ctx"][1][0])], "mul": [int(c["mul"][0][0]), int(c["mul"][1][0])],
            "add1": [int(v) for v in c["add1"]], "add2": [int(v) for v in c["add2"]],
            "norm_a": [int(v) for v in c["norm_a"]], "norm_m": [int(v) for v in c["norm_m"]],
            "norm_q": [int(v) for v in c["norm_q"]], "norm_k": [int(v) for v in c["norm_k"]],
        })
    meta = {"d": b.d, "nh": b.nh, "nkv": b.nkv, "hd": b.hd, "nl": b.nl, "vocab": int(b.embed.shape[0]), "max_seq": max_seq, "out_scale": float(b.out_scale),
            "qk_group": b.d, "causal": False, "bias": True, "layers": layers}
    json.dump(meta, open(os.path.join(outdir, "meta.json"), "w"))
    np.savez(os.path.join(outdir, "finish.npz"), rot=b.rot.float().cpu().numpy(), norm=m.w("norm.weight").cpu().numpy(), out_scale=np.array(b.out_scale))
    X.write_finish(outdir, b.rot.float().cpu().numpy(), m.w("norm.weight").cpu().numpy(), b.out_scale, 1e-5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--fasta", required=True)
    ap.add_argument("--margin", type=float, default=1.5)
    ap.add_argument("--max-seq", type=int, default=1024)
    ap.add_argument("--calib", type=int, default=60)
    ap.add_argument("--json")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained(a.model)
    enc = lambda s: tk(s)["input_ids"]
    seqs = read_fasta(a.fasta, a.calib + 12)
    calib, evals = seqs[:a.calib], seqs[a.calib:a.calib + 12]
    print(f"{len(calib)} calibration and {len(evals)} evaluation proteins, {min(map(len, seqs))}-{max(map(len, seqs))} residues", flush=True)

    t0 = time.time()
    m = Esmc(a.model)
    print(f"model on the GPU in {time.time() - t0:.0f} s", flush=True)
    rot = rotation(m.d)
    fw = Folded(m, rot)

    # 1. float model of the same checkpoint (own forward, folded) against the original recipe: here against plain LayerNorm math
    def plain(ids):
        x = m.W["embed_tokens.weight"][torch.tensor(ids, device=DEV)].float()
        L = len(ids)
        inv = 1.0 / (m.theta ** (torch.arange(0, m.hd, 2, device=DEV).float() / m.hd))
        f = torch.outer(torch.arange(L, device=DEV).float(), inv)
        cos, sin = torch.cat([f, f], -1).cos()[:, None, :], torch.cat([f, f], -1).sin()[:, None, :]
        half = m.hd // 2
        rh = lambda t: torch.cat([-t[..., half:], t[..., :half]], -1)
        ln = lambda v, w, bb=None: torch.nn.functional.layer_norm(v, (m.d,), w, bb, 1e-5)
        with torch.no_grad():
            for l in range(m.nl):
                pre = f"layers.{l}."
                h = ln(x, m.w(pre + "input_layernorm.weight"), m.w(pre + "input_layernorm.bias"))
                q = ln(h @ m.w(pre + "self_attn.q_proj.weight").T, m.w(pre + "self_attn.q_norm.weight")).view(L, m.nh, m.hd)
                k = ln(h @ m.w(pre + "self_attn.k_proj.weight").T, m.w(pre + "self_attn.k_norm.weight")).view(L, m.nh, m.hd)
                v = (h @ m.w(pre + "self_attn.v_proj.weight").T).view(L, m.nh, m.hd)
                q, k = q * cos + rh(q) * sin, k * cos + rh(k) * sin
                pr = torch.softmax(torch.einsum("ihd,jhd->hij", q, k) / math.sqrt(m.hd), -1)
                ctx = torch.einsum("hij,jhd->ihd", pr, v).reshape(L, -1)
                x = x + (ctx @ m.w(pre + "self_attn.o_proj.weight").T) / m.sf
                h = ln(x, m.w(pre + "post_attention_layernorm.weight"), m.w(pre + "post_attention_layernorm.bias"))
                g, u = h @ m.w(pre + "mlp.gate_proj.weight").T, h @ m.w(pre + "mlp.up_proj.weight").T
                x = x + ((torch.nn.functional.silu(g) * u) @ m.w(pre + "mlp.down_proj.weight").T) / m.sf
            return ln(x, m.w("norm.weight"))

    ref = [plain(enc(s)).cpu() for s in evals]
    nofold = S.Act(0)
    chk = []
    for s, r in zip(evals[:4], ref):
        z = finish(m, rot, 1.0, forward(m, fw, nofold, enc(s)).cpu().numpy()).cpu()  # out_scale 1: the float stream itself
        chk.append(float(torch.nn.functional.cosine_similarity(z, r, dim=-1).min()))
    print(f"folded float model against the plain LayerNorm model: worst residue cosine {min(chk):.6f}", flush=True)

    # 2. integers
    b = Build(m, [enc(s) for s in calib], a.margin)
    print(f"integer model built in {time.time() - t0:.0f} s", flush=True)
    del fw
    write_export(b, m, a.out, a.max_seq)
    eng = Engine(b)
    res = {"proteins": len(evals)}
    cos_all, cos_pool = [], []
    for s, r in zip(evals, ref):
        z = finish(m, rot, b.out_scale, eng.forward(enc(s)).cpu().numpy()).cpu()
        cos_all.append(torch.nn.functional.cosine_similarity(z, r, dim=-1))
        cos_pool.append(float(torch.nn.functional.cosine_similarity(z.mean(0), r.mean(0), dim=0)))
    ca = torch.cat(cos_all)
    res.update(residue_cos_mean=float(ca.mean()), residue_cos_min=float(ca.min()), pooled_cos_mean=float(np.mean(cos_pool)), pooled_cos_min=float(np.min(cos_pool)))
    print(f"integer vs float: residue cosine mean {res['residue_cos_mean']:.5f} (min {res['residue_cos_min']:.4f}); mean-pooled embedding cosine mean {res['pooled_cos_mean']:.5f} (min {res['pooled_cos_min']:.4f})", flush=True)
    refs = []
    for s in [calib[0], evals[0], evals[1]]:
        ids = enc(s)
        refs.append({"text": s[:20], "tokens": ids, "last_row": [int(v) for v in eng.forward(ids)[-1].cpu().numpy()]})
    json.dump(refs, open(os.path.join(a.out, "reference.json"), "w"))
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)
    print("exported", flush=True)


if __name__ == "__main__":
    main()
