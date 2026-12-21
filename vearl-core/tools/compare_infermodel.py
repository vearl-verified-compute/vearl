#!/usr/bin/env python3
"""Runs `vearl-infermodel run` on the reference token lists written by export_qwen3_model.py and compares the integer state of the last
token with the one the GPU engine computed: they must be identical bit for bit.
    compare_infermodel.py VEARL_INFERMODEL MODEL.vmodel EXPORT_DIR"""
import json, subprocess, sys

tool, model, export = sys.argv[1:4]
ok = True
for r in json.load(open(f"{export}/reference.json")):
    out = subprocess.run([tool, "run", model, ",".join(map(str, r["tokens"]))], capture_output=True, text=True)
    if out.returncode:
        print(out.stderr[-500:])
        sys.exit(1)
    j = json.loads(out.stdout)
    same = j["last_row"] == r["last_row"]
    ok &= same
    print(f"{r['text'][:34]!r:38} {j['tokens']:3d} tokens  {'IDENTICAL' if same else 'DIFFERENT'}  run {j['seconds_run']} s, hashing {j['seconds_hash']} s, trace root {j['trace_root'][:16]}")
    if not same:
        d = [i for i, (a, b) in enumerate(zip(j["last_row"], r["last_row"])) if a != b]
        print("   differing values:", len(d), "of", len(r["last_row"]), "first indices", d[:5])
sys.exit(0 if ok else 2)
