#!/usr/bin/env python3
"""Exports the integer Qwen3 embedding model of `qwen3_int16.py` as a directory of raw arrays that `vearl-infermodel build` turns into
a model file for verified inference jobs (docs/24; layout: src/infermodel.rs). Also writes the integer states the GPU engine computes
for a few token lists (`reference.json`), which the Rust reference execution must reproduce bit for bit, and the public floating-point
tail the client applies to the verified state of the last token (`finish.npz`).

    export_qwen3_model.py MODEL_DIR OUT_DIR --sts-calib validation.jsonl.gz [--margin 1.5] [--max-seq 2048]
"""
import argparse, gzip, json, os, sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qwen3_int16 as Q
import sim_qwen3_int as S
from sim_texts import CALIB

REF_TEXTS = ["A short text.", "The quick brown fox jumps over the lazy dog.", "Verified computation does not need trust: anyone can check it."]


def calibration_ids(enc, sts_calib, pairs=100):
    rows = [json.loads(l) for l in gzip.open(sts_calib, "rt", encoding="utf-8")][:pairs]
    calib = [enc(t) for t in CALIB] + [enc(r["sentence1"]) for r in rows]
    calib += [enc(" ".join(r["sentence2"] for r in rows[i:i + 25])) for i in range(0, 100, 25)]
    return calib


def dump(outdir, name, arr, dt):
    np.ascontiguousarray(np.asarray(arr).astype(dt)).tofile(os.path.join(outdir, name))


def dump_matrix(outdir, name, codes, mm, ss):
    assert codes.dtype == np.int8 and int(codes.min()) >= -127 and 0 <= int(mm.max()) <= 32767 and 1 <= int(ss.min()) and int(ss.max()) <= 62
    dump(outdir, f"{name}.w", codes, "i1")
    dump(outdir, f"{name}.m", mm, "<u2")
    dump(outdir, f"{name}.s", ss, "u1")


def write_finish(outdir, rot, norm, out_scale, eps):
    """finish.bin, read by `vearl-infermodel finish`: the public float tail of the model (final norm and unrotation)."""
    import struct
    d = len(norm)
    with open(os.path.join(outdir, "finish.bin"), "wb") as f:
        f.write(b"VFIN0001" + struct.pack("<Idd", d, float(out_scale), float(eps)))
        f.write(np.asarray(norm, dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(rot, dtype="<f4").tobytes())


def write_export(b, m, outdir, max_seq, head=None):
    """`head`: optional dict {codes, m, s, norm_f, s_logit} of a language-model head on the last token."""
    os.makedirs(outdir, exist_ok=True)
    half = b.hd // 2
    dump(outdir, "embed.i16", b.embed, "<i2")
    dump(outdir, "cos.i16", b.cos[:max_seq, :half], "<i2")
    dump(outdir, "sin.i16", b.sin[:max_seq, :half], "<i2")
    layers = []
    for l, c in enumerate(b.layers):
        for k in ("q", "k", "v", "o", "gate", "up", "down"):
            dump_matrix(outdir, f"l{l}.{k}", *c[k])
        dump(outdir, f"l{l}.silu.i16", c["silu"], "<i2")
        layers.append({
            "score": [int(c["score"][0][0]), int(c["score"][1][0])],
            "softmax": [int(c["softmax"][0][0]), int(c["softmax"][1][0])],
            "ctx": [int(c["ctx"][0][0]), int(c["ctx"][1][0])],
            "mul": [int(c["mul"][0][0]), int(c["mul"][1][0])],
            "add1": [int(v) for v in c["add1"]], "add2": [int(v) for v in c["add2"]],
            "norm_a": [int(v) for v in c["norm_a"]], "norm_m": [int(v) for v in c["norm_m"]],
            "norm_q": [int(v) for v in c["norm_q"]], "norm_k": [int(v) for v in c["norm_k"]],
        })
    meta = {"d": b.d, "nh": b.nh, "nkv": b.nkv, "hd": b.hd, "nl": b.nl, "vocab": int(b.embed.shape[0]), "max_seq": max_seq, "out_scale": float(b.out_scale), "layers": layers}
    if head is not None:
        dump_matrix(outdir, "head", head["codes"], head["m"], head["s"])
        meta["head"] = {"norm_f": [int(v) for v in head["norm_f"]], "s_logit": float(head["s_logit"])}
    json.dump(meta, open(os.path.join(outdir, "meta.json"), "w"))
    np.savez(os.path.join(outdir, "finish.npz"), rot=b.rot.float().cpu().numpy(), norm=m.w("norm.weight").float().cpu().numpy(), out_scale=np.array(b.out_scale), eps=np.array(m.eps))
    write_finish(outdir, b.rot.float().cpu().numpy(), m.w("norm.weight").float().cpu().numpy(), b.out_scale, m.eps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--sts-calib", required=True)
    ap.add_argument("--margin", type=float, default=1.5)
    ap.add_argument("--max-seq", type=int, default=2048)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained(a.model)
    enc = lambda t: tk(t)["input_ids"]
    m = S.Model(a.model)
    b = Q.Build(m, calibration_ids(enc, a.sts_calib), a.margin)
    write_export(b, m, a.out, a.max_seq)
    eng = Q.Engine(b, "gpu")
    ref = []
    for t in REF_TEXTS:
        ids = enc(t)
        ref.append({"text": t, "tokens": ids, "last_row": [int(v) for v in eng.forward([ids])[0].cpu().numpy()]})
    json.dump(ref, open(os.path.join(a.out, "reference.json"), "w"))
    print(f"exported {b.nl} layers, d={b.d}, vocab={b.embed.shape[0]} to {a.out}; reference states for {len(ref)} texts", flush=True)


if __name__ == "__main__":
    main()
