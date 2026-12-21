#!/usr/bin/env python3
"""How long is a Pythagoras-Prover answer? Greedy float generation on miniF2F-style statements with the model's own prompt."""
import sys, time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
mid = sys.argv[1]; maxnew = int(sys.argv[2])
tk = AutoTokenizer.from_pretrained(mid)
m = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16).cuda().eval()
HEAD = "import Mathlib\nimport Aesop\n\nset_option maxHeartbeats 400000\n\nopen BigOperators Real Nat Topology Rat\n\n"
STATS = [
 "theorem mathd_algebra_478 (b h v : ℝ) (h₀ : 0 < b ∧ 0 < h ∧ 0 < v) (h₁ : v = 1 / 3 * (b * h))\n(h₂ : b = 30) (h₃ : h = 13 / 2) : v = 65 := by\n  sorry\n",
 "theorem easy_add (a b : ℕ) (h : a = 3) (hb : b = 4) : a + b = 7 := by\n  sorry\n",
 "theorem easy_sq (x : ℝ) : 0 ≤ x ^ 2 := by\n  sorry\n",
 "theorem mathd_numbertheory_3 : (∑ x in Finset.range 10, (x + 1) ^ 2) % 10 = 5 := by\n  sorry\n",
]
P = "Complete the following Lean 4 code:\n\n```lean4\n{}```\n\nBefore producing the Lean 4 code to formally prove the given theorem, provide a detailed proof plan outlining the main proof steps and strategies.\nThe plan should highlight key ideas, intermediate lemmas, and proof structures that will guide the construction of the final formal proof."
for s in STATS:
    ids = tk.apply_chat_template([{"role": "user", "content": P.format(HEAD + s)}], tokenize=True, add_generation_prompt=True, return_tensors="pt", return_dict=True)["input_ids"].cuda()
    t = time.time()
    out = m.generate(ids, max_new_tokens=maxnew, do_sample=False)
    n = out.shape[1] - ids.shape[1]
    txt = tk.decode(out[0, ids.shape[1]:])
    print(f"LEN prompt={ids.shape[1]} new={n} ended={'yes' if n < maxnew else 'NO (cut)'} {time.time()-t:.0f}s thinking={'<think>' in txt or '</think>' in txt}", flush=True)
    print("   tail:", repr(txt[-300:]), flush=True)
