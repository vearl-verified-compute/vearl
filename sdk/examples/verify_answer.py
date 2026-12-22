"""Checks an answer without trusting the service: your own `vearl-engine`, with the same model, computes it again. Then shows that a changed answer is caught.
VEARL_URL=... VEARL_KEY=... VEARL_ENGINE=http://127.0.0.1:8700 python3 verify_answer.py"""
import copy
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
from vearl import NotVerified, Vearl  # noqa: E402

v, engine = Vearl(os.environ["VEARL_URL"], os.environ["VEARL_KEY"]), os.environ["VEARL_ENGINE"]
t = time.time()
a = v.chat("qwen3-4b", "Explain in five sentences what a Merkle tree is.", max_tokens=300, check=True)
made = time.time() - t
t = time.time()
v.check(a, engine=engine)
print(f"{a.text}\n\n{len(a.tokens)} tokens made in {made:.2f} s, checked by {engine} in {time.time() - t:.2f} s: every token is the one the model gives")
lie = copy.deepcopy(a)
lie.tokens[len(lie.tokens) // 2] += 1
try:
    v.check(lie, engine=engine)
    sys.exit("a changed answer was accepted")
except NotVerified as e:
    print(f"the same answer with one token changed is refused: {e}")
