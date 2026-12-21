#!/usr/bin/env python3
"""Quality of the integer model on Lean text: perplexity float vs integer, top-1 agreement, greedy completions of Lean prompts.
   lean_quality.py MODEL_DIR --sts-calib F --lean F1 F2 ... [--lean-calib]   (--lean-calib: add Lean chunks to the calibration)"""
import argparse, math, sys, os, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import export_qwen3_lm as E
import export_qwen3_model as X
import qwen3_int16 as Q
import sim_qwen3_int as S

PROMPTS = [
 "import Mathlib\n\ntheorem add_comm_example (a b : ℕ) : a + b = b + a := by\n  ",
 "import Mathlib\n\ntheorem sq_nonneg_example (x : ℝ) : 0 ≤ x ^ 2 := by\n  ",
 "import Mathlib\n\ntheorem mul_self_eq_zero_example {a : ℤ} (h : a * a = 0) : a = 0 := by\n  ",
 "import Mathlib\n\ntheorem list_length_append (l₁ l₂ : List α) : (l₁ ++ l₂).length = l₁.length + l₂.length := by\n  ",
]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model"); ap.add_argument("--sts-calib", required=True)
    ap.add_argument("--lean", nargs="+", required=True)
    ap.add_argument("--lean-calib", action="store_true")
    ap.add_argument("--margin", type=float, default=1.5)
    ap.add_argument("--new", type=int, default=64)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained(a.model)
    enc = lambda t: tk(t)["input_ids"]
    ev, cal = [], []
    for p in a.lean:
        ids = enc(open(p, encoding="utf8").read()[3000:])
        chunks = [ids[i:i + 400] for i in range(0, len(ids) - 400, 400)]
        ev += chunks[:5]            # evaluation chunks
        cal += chunks[8:12]         # disjoint calibration chunks
    prompts = [enc(t) for t in PROMPTS]
    ref, gf = E.float_reference(a.model, ev, prompts, tk)
    calib = X.calibration_ids(enc, a.sts_calib)
    if a.lean_calib:
        calib = list(calib) + cal
    m = S.Model(a.model)
    b = Q.Build(m, calib, a.margin)
    head = E.build_head(b, m, calib, a.margin)
    lm = E.LM(b, head)
    nf = ni = kl = ag = n = 0
    for d, r in zip(ev, ref):
        li = lm.floats(d).cpu()
        pf, pi = torch.log_softmax(r[:-1], -1), torch.log_softmax(li[:-1], -1)
        t = torch.tensor(d[1:])
        nf += float(-pf[torch.arange(len(t)), t].sum()); ni += float(-pi[torch.arange(len(t)), t].sum())
        kl += float((pf.exp() * (pf - pi)).sum()); ag += int((pf.argmax(-1) == pi.argmax(-1)).sum()); n += len(t)
    print(f"RESULT lean_calib={a.lean_calib} docs={len(ev)} tokens={n} ppl_float={math.exp(nf/n):.3f} ppl_int={math.exp(ni/n):.3f} kl={kl/n:.5f} top1={ag/n*100:.1f}%", flush=True)
    for p, g in zip(prompts, gf):
        # reference greedy was 24 tokens only; extend both to a.new with float-free comparison of the integer path
        ids, new = list(p), []
        for _ in range(a.new):
            t = int(lm.logits(ids, all_positions=False)[-1].argmax()); new.append(t); ids.append(t)
        same = next((k for k, (x, y) in enumerate(zip(g, new)) if x != y), len(g))
        print(f"GREEDY same_prefix={same}/{len(g)}\n  float  : {tk.decode(g)!r}\n  integer: {tk.decode(new)!r}", flush=True)

if __name__ == "__main__":
    main()
