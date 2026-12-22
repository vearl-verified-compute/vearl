"""Questions about your own files: finds the passages that share the rarest words with the question (BM25, no other model needed), and asks the model to answer from them only.
VEARL_URL=... VEARL_KEY=... python3 rag.py "How long is the challenge window?" ../../docs/*.md"""
import collections
import math
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
from vearl import Vearl  # noqa: E402


def words(t):
    return re.findall(r"\w+", t.lower())


def passages(files, size=900):
    for f in files:
        part = ""
        with open(f, encoding="utf-8") as h:
            for p in h.read().split("\n\n"):
                if part and len(part) + len(p) > size:
                    yield os.path.basename(f), part[: 2 * size]
                    part = ""
                part += p + "\n\n"
        if part.strip():
            yield os.path.basename(f), part[: 2 * size]


def search(question, docs, n=5):
    bags = [collections.Counter(words(t)) for _, t in docs]
    df, mean = collections.Counter(w for b in bags for w in b), sum(sum(b.values()) for b in bags) / len(bags)

    def score(b):
        return sum(math.log(1 + (len(docs) - df[w] + 0.5) / (df[w] + 0.5)) * b[w] * 2.5 / (b[w] + 1.5 * (0.25 + 0.75 * sum(b.values()) / mean)) for w in set(words(question)) if b[w])
    return [docs[i] for i in sorted(range(len(docs)), key=lambda i: -score(bags[i]))[:n]]


if __name__ == "__main__":
    question, found = sys.argv[1], search(sys.argv[1], list(passages(sys.argv[2:])))
    text = "\n\n".join(f"[{i + 1}] ({f})\n{t}" for i, (f, t) in enumerate(found))
    v = Vearl(os.environ["VEARL_URL"], os.environ["VEARL_KEY"])
    a = v.chat("qwen3-4b", [{"role": "system", "content": "Answer from the numbered passages only, and give their numbers in brackets. If they do not hold the answer, say so."}, {"role": "user", "content": f"{text}\n\nQuestion: {question}"}], max_tokens=300)
    print(a.text, "\n\nPassages:", *(f"[{i + 1}] {f}" for i, (f, _) in enumerate(found)), f"\nReceipt: {a.receipt['root']} ({a.state})")
