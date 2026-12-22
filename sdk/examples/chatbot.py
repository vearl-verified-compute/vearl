"""A chat in the terminal, streamed: VEARL_URL=http://127.0.0.1:8080 VEARL_KEY=vk-... python3 chatbot.py [MODEL]"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
from vearl import Vearl, VearlError  # noqa: E402

v, model, talk = Vearl(os.environ["VEARL_URL"], os.environ["VEARL_KEY"]), (sys.argv[1:] or ["qwen3-4b"])[0], []
for line in iter(lambda: input("\n> "), ""):
    talk.append({"role": "user", "content": line})
    try:
        s = v.chat(model, talk, stream=True, max_tokens=500)
        for piece in s:
            print(piece, end="", flush=True)
        talk.append({"role": "assistant", "content": s.answer.text})
        print(f"\n[{s.answer.state}, {len(s.answer.tokens)} tokens, receipt {s.answer.receipt['root'][:16]}]")
    except VearlError as e:
        talk.pop()
        print(f"\n[{e}]")
