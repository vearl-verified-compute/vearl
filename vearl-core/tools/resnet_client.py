#!/usr/bin/env python3
"""Client of verified small-image CLASSIFICATION (ResNet-20 on CIFAR-10, tools/qat_graph.py resnet).

A photo is cut to 32 x 32 pixels; its three colour planes are the rows 0-2 of the input matrix, one column per pixel (32 x 32 = 1,024 = n), values
round(64 x) in 0..64. The worker executes the 76 operations (22 mined 1024^3 GEMMs); the client verifies EVERY operation before paying.

    c = ResnetClient("/tmp/resnet-qat.json", node, worker)
    logits = c.classify_arrays([np_array_32x32x3_in_0_1, ...])      # (N, 10) int8 scores
    c.top(logits[0])                                                  # [(index, name, prob), ...]
"""
import copy
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vearl_ref as R

CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
# softmax temperature of the integer scores (calibrated on 300 unseen CIFAR-10 test images: minimum log-loss at T = 2, 88.7 % top-1): probability = softmax(score / T)
TEMPERATURE = 2.0


class ResnetClient:
    def __init__(self, model_path, node, worker, key="seed:4", escrow_per_gemm=1, cli=None, inflight=4):
        m = json.load(open(model_path))
        m["samples"] = []
        self.m = m
        self.n = m["n"]
        self.node, self.worker, self.key, self.esc, self.inflight = node, worker, key, escrow_per_gemm, inflight
        self.cli = cli or os.path.join(os.environ.get("B", "target/release"), "vearl-cli")
        self.logs = []
        R.N = self.n

    def x0_of(self, arr):
        """arr: (32, 32, 3) floats in [0, 1] -> the n x n input matrix."""
        a = np.clip(np.asarray(arr, dtype=np.float64), 0.0, 1.0)
        assert a.shape == (32, 32, 3), a.shape
        x0 = np.zeros((self.n, self.n), np.int64)
        x0[:3, :1024] = np.rint(a.transpose(2, 0, 1).reshape(3, 1024) * 64.0).astype(np.int64)
        return x0

    @staticmethod
    def prepare(img):
        """A PIL image -> (32, 32, 3) floats in [0, 1] (centre square, then 32 x 32)."""
        from PIL import Image
        im = img.convert("RGB")
        w, h = im.size
        s = min(w, h)
        im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((32, 32), Image.LANCZOS)
        return np.asarray(im, dtype=np.float64) / 255.0

    def classify_arrays(self, arrs):
        m = copy.copy(self.m)
        m["samples"] = [{"x0": R.enc(self.x0_of(a)), "labels": [0]} for a in arrs]
        with tempfile.TemporaryDirectory() as d:
            mp, op = f"{d}/m.json", f"{d}/o.i8"
            json.dump(m, open(mp, "w"))
            r = subprocess.run([self.cli, "infer", self.node, self.worker, self.key, str(self.esc), mp, "0", str(len(arrs) - 1), op, str(self.inflight)],
                               capture_output=True, text=True, timeout=3600)
            log = r.stdout + r.stderr
            self.logs.append(log)
            if r.returncode != 0 or not os.path.exists(op) or "0 refused" not in log:
                raise RuntimeError("inference refused or fraud detected:\n" + log[-1500:])
            return np.fromfile(op, dtype=np.int8).reshape(len(arrs), self.m["classes"])

    def classify(self, paths):
        from PIL import Image
        arrs = [self.prepare(Image.open(p)) for p in paths]
        return [self.top(row) for row in self.classify_arrays(arrs)]

    @staticmethod
    def top(logits, k=3):
        z = logits.astype(np.float64) / TEMPERATURE
        z -= z.max()
        p = np.exp(z)
        p /= p.sum()
        order = np.argsort(-logits, kind="stable")[:k]
        return [(int(i), CLASSES[int(i)], float(p[i]), int(logits[i])) for i in order]

    def expected(self, arr):
        """The output of the INDEPENDENT reference engine (no network), to compare bit for bit."""
        W = [R.dec(w, self.n).astype(np.int64) for w in self.m["weights"]]
        T, _ = R.run_program(self.x0_of(arr), W, self.m["ops"])
        return T[-1][: self.m["classes"], 0].astype(np.int8)
