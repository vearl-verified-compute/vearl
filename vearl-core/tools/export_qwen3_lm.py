#!/usr/bin/env python3
"""Exports a Qwen3 language model (Qwen3-4B, Pythagoras-Prover-4B ...) in the integer format of docs/23, with a head that gives the integer
logits of the NEXT token from the state of the last token (final norm folded into the head, logits on an int16 scale chosen on the
calibration texts), measures what the integers cost against the floating-point model, and writes the export directory that
`vearl-infermodel build` turns into a model file (docs/24).

    export_qwen3_lm.py MODEL_DIR OUT_DIR --sts-calib validation.jsonl.gz [--margin 1.5] [--max-seq 2048] [--json OUT.json]
"""
import argparse, json, math, os, sys, time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import export_qwen3_model as X
import int16_ops as I
import qwen3_int16 as Q
import sim_qwen3_int as S
from sim_texts import EVAL

DEV = "cuda"


def chunks(n, size):
    return [(i, min(i + size, n)) for i in range(0, n, size)]


def lm_rows(m, i, j, rot):
    """Rows i..j of the output matrix as the integer model reads them: final-norm gain folded in, residual stream rotated."""
    lm = m.W.get("lm_head.weight", m.W["embed_tokens.weight"])
    return (lm[i:j].float() * m.w("norm.weight")[None, :]) @ rot


@torch.no_grad()
def build_head(b, m, calib_ids, margin):
    eng = Q.Engine(b, "gpu")
    xs, top_h = [], 0.0
    for ids in calib_ids:
        x = eng.forward([ids], full=True)[0].float() * b.out_scale
        xh = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True).clamp_min(1e-12))
        top_h = max(top_h, float(xh.abs().max()))
        xs.append(xh)
    xh_all = torch.cat(xs)
    s_h = top_h * margin / Q.LIM
    vocab, top_l = m.W.get("lm_head.weight", m.W["embed_tokens.weight"]).shape[0], 0.0
    for i, j in chunks(vocab, 8192):
        top_l = max(top_l, float((xh_all @ lm_rows(m, i, j, b.rot).T).abs().max()))
    s_logit = top_l * margin / Q.LIM
    codes, ms, ss = [], [], []
    for i, j in chunks(vocab, 8192):
        w = lm_rows(m, i, j, b.rot)
        s_w = (w.abs().amax(1, keepdim=True) / 127).clamp_min(1e-12)
        codes.append(torch.round(w / s_w).to(torch.int8).cpu().numpy())
        mm, s = Q.mantissa(s_w[:, 0].double().cpu().numpy() * s_h / s_logit)
        ms.append(mm)
        ss.append(s)
    print(f"head: |x_hat| max {top_h:.2f} (scale {s_h:.3g}), |logit| max {top_l:.2f} (scale {s_logit:.3g}), {vocab} words", flush=True)
    return {"codes": np.concatenate(codes), "m": np.concatenate(ms), "s": np.concatenate(ss), "norm_f": np.round(np.array([256.0 / s_h])).astype(np.int64), "s_logit": s_logit}


class LM:
    """Integer logits of every position (or the last one) with the GPU engine."""

    def __init__(self, b, head):
        self.b, self.eng, self.h = b, Q.Engine(b, "gpu"), head
        self.codes = torch.from_numpy(head["codes"]).to(DEV)
        self.m = torch.from_numpy(head["m"].astype(np.int64)).to(DEV)
        self.s = torch.from_numpy(head["s"].astype(np.int64)).to(DEV)
        self.gain = torch.from_numpy(head["norm_f"]).to(DEV)

    def logits(self, ids, all_positions=True):
        x = self.eng.forward([ids], full=True)  # (1, L, d)
        if not all_positions:
            x = x[:, -1:]
        h = I.fast_rmsnorm(x, self.b.d, self.gain)
        return I.fast_linear(h, self.codes, self.m, self.s)[0]  # (L or 1, vocab) int64

    def floats(self, ids):
        return self.logits(ids).float() * self.h["s_logit"]


@torch.no_grad()
def float_reference(path, docs, prompts, tk):
    from transformers import AutoModelForCausalLM
    hf = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).to(DEV).eval()
    ref = [hf(torch.tensor([d], device=DEV)).logits[0].float().cpu() for d in docs]
    greedy = []
    for p in prompts:
        out = hf.generate(torch.tensor([p], device=DEV), max_new_tokens=24, do_sample=False)
        greedy.append(out[0, len(p):].tolist())
    del hf
    torch.cuda.empty_cache()
    return ref, greedy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--sts-calib", required=True)
    ap.add_argument("--margin", type=float, default=1.5)
    ap.add_argument("--max-seq", type=int, default=2048)
    ap.add_argument("--json")
    ap.add_argument("--prompt", action="append", default=[], help="extra prompt for the greedy comparison (repeatable)")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained(a.model)
    enc = lambda t: tk(t)["input_ids"]
    docs = [enc(" ".join(v)) for v in EVAL.values()]
    docs = [d[:400] for d in docs]
    prompts = [enc("The capital of France is"), enc("def fibonacci(n):\n    "), enc("Verified computation means")]
    prompts += [enc(p) for p in a.prompt]
    t0 = time.time()
    ref, greedy_f = float_reference(a.model, docs, prompts, tk)
    print(f"float reference {time.time() - t0:.0f} s", flush=True)

    calib = X.calibration_ids(enc, a.sts_calib)
    m = S.Model(a.model)
    b = Q.Build(m, calib, a.margin)
    head = build_head(b, m, calib, a.margin)
    lm = LM(b, head)

    res = {"documents": len(docs), "tokens": sum(len(d) for d in docs) - len(docs)}
    nll_f = nll_i = kl = agree = n = 0
    for d, r in zip(docs, ref):
        li = lm.floats(d).cpu()
        lf = r
        pf, pi = torch.log_softmax(lf[:-1], -1), torch.log_softmax(li[:-1], -1)
        tgt = torch.tensor(d[1:])
        nll_f += float(-pf[torch.arange(len(tgt)), tgt].sum())
        nll_i += float(-pi[torch.arange(len(tgt)), tgt].sum())
        kl += float((pf.exp() * (pf - pi)).sum())
        agree += int((pf.argmax(-1) == pi.argmax(-1)).sum())
        n += len(tgt)
    res.update(ppl_float=math.exp(nll_f / n), ppl_int=math.exp(nll_i / n), kl_mean=kl / n, top1_agreement=agree / n)
    print(f"perplexity float {res['ppl_float']:.3f}, integer {res['ppl_int']:.3f}; mean KL {res['kl_mean']:.5f}; same top-1 word at {res['top1_agreement'] * 100:.1f} % of {n} positions", flush=True)

    greedy_i = []
    for p in prompts:
        ids, new = list(p), []
        for _ in range(24):
            t = int(lm.logits(ids, all_positions=False)[-1].argmax())
            new.append(t)
            ids.append(t)
        greedy_i.append(new)
    for p, gf, gi in zip(prompts, greedy_f, greedy_i):
        same = next((k for k, (x, y) in enumerate(zip(gf, gi)) if x != y), len(gf))
        print(f"greedy from {tk.decode(p)!r}: identical for {same}/24 words\n  float  : {tk.decode(gf)!r}\n  integer: {tk.decode(gi)!r}", flush=True)
    res["greedy_identical_prefix"] = [next((k for k, (x, y) in enumerate(zip(gf, gi)) if x != y), len(gf)) for gf, gi in zip(greedy_f, greedy_i)]

    X.write_export(b, m, a.out, a.max_seq, head)
    ref_out = []
    for t in X.REF_TEXTS:
        ids = enc(t)
        ref_out.append({"text": t, "tokens": ids, "last_row": [int(v) for v in lm.logits(ids, all_positions=False)[-1].cpu().numpy()]})
    json.dump(ref_out, open(os.path.join(a.out, "reference.json"), "w"))
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)
    print(f"exported to {a.out}", flush=True)


if __name__ == "__main__":
    main()
