#!/usr/bin/env python3
"""The same model in bf16 with PyTorch and transformers, on the same card: the cost of ordinary inference, nothing verified. One line of JSON per case.
    float_reference.py MODEL_DIR [--prompt 512] [--new 128] [--seqs 1,8,32]
The first token is timed apart (prefill), then `new - 1` steps with the cache; `eager` Python loop with SDPA attention, no server. An optimised server (vLLM, TensorRT-LLM) is faster than this."""
import argparse
import json
import time

import torch
from transformers import AutoModelForCausalLM

a = argparse.ArgumentParser()
a.add_argument("model"), a.add_argument("--prompt", type=int, default=512), a.add_argument("--new", type=int, default=128), a.add_argument("--seqs", default="1,8,32")
a = a.parse_args()
m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
g = torch.Generator().manual_seed(1)


@torch.inference_mode()
def run(n):
    ids = torch.randint(1000, 100000, (n, a.prompt), generator=g).cuda()
    torch.cuda.synchronize()
    t = time.perf_counter()
    o = m(ids, use_cache=True, logits_to_keep=1)
    tok = o.logits[:, -1].argmax(-1, keepdim=True)
    torch.cuda.synchronize()
    first = time.perf_counter() - t
    steps = []
    for _ in range(a.new - 1):
        t = time.perf_counter()
        o = m(tok, past_key_values=o.past_key_values, use_cache=True)
        tok = o.logits[:, -1].argmax(-1, keepdim=True)
        torch.cuda.synchronize()
        steps.append(time.perf_counter() - t)
    return first, sorted(steps)


run(1)
for n in map(int, a.seqs.split(",")):
    try:
        f, s = run(n)
        print(json.dumps({"engine": "torch bf16", "prompt": a.prompt, "new": a.new, "sequences": n, "first_s": round(f, 4), "step_ms_p50": round(1000 * s[len(s) // 2], 2), "tokens_per_s_steps": round(n * len(s) / sum(s), 1),
                          "tokens_per_s_all": round(n * a.new / (f + sum(s)), 1), "peak_mib": torch.cuda.max_memory_allocated() >> 20}), flush=True)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        print(json.dumps({"sequences": n, "error": "out of memory"}), flush=True)
