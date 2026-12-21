#!/usr/bin/env python3
"""Write finish.bin from the finish.npz of an existing export (no re-export, so the model id is untouched).

usage: finish_from_npz.py EXPORT_DIR [--eps 1e-5]
The eps argument is used only when finish.npz has none (the ESMC export predates it; ESMC uses 1e-5).
"""
import argparse, os, struct
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--eps", type=float, default=None)
    a = ap.parse_args()
    z = np.load(os.path.join(a.dir, "finish.npz"))
    norm, rot, out_scale = z["norm"], z["rot"], float(z["out_scale"])
    if "eps" in z.files:
        eps = float(z["eps"])
    elif a.eps is not None:
        eps = a.eps
    else:
        raise SystemExit("finish.npz has no eps: pass --eps")
    d = len(norm)
    assert rot.shape == (d, d)
    with open(os.path.join(a.dir, "finish.bin"), "wb") as f:
        f.write(b"VFIN0001" + struct.pack("<Idd", d, out_scale, eps))
        f.write(np.asarray(norm, dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(rot, dtype="<f4").tobytes())
    print(a.dir, "d", d, "out_scale", out_scale, "eps", eps)


main()
