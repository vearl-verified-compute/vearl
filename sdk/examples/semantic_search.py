"""Search by meaning in your own files, and check one of the vectors on your own engine.
VEARL_URL=... VEARL_KEY=... python3 semantic_search.py "who loses its stake?" ../../docs/*.md      (VEARL_ENGINE=http://127.0.0.1:8701 for the check)"""
import os
import sys

sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"), os.path.dirname(os.path.abspath(__file__))]
from rag import passages  # noqa: E402
from vearl import Vearl  # noqa: E402

MODEL = os.environ.get("VEARL_EMBED_MODEL", "qwen3-embedding-4b")
TASK = "Instruct: Given a question, find the passages that answer it\nQuery: "  # the form this family of models expects for the question (not for the passages)

if __name__ == "__main__":
    v, docs = Vearl(os.environ["VEARL_URL"], os.environ["VEARL_KEY"]), list(passages(sys.argv[2:]))
    vectors = [x for i in range(0, len(docs), 64) for x in v.embed(MODEL, [t for _, t in docs[i:i + 64]], dimensions=512)]
    q = v.embed(MODEL, TASK + sys.argv[1], dimensions=512, check=True)[0]
    score = [sum(a * b for a, b in zip(q["embedding"], x)) for x in vectors]
    for i in sorted(range(len(docs)), key=lambda i: -score[i])[:5]:
        print(f"{score[i]:.3f}  {docs[i][0]}: {' '.join(docs[i][1].split())[:150]}")
    print(f"{len(docs)} passages. Root of the question: {q['vearl']['receipt']['root']}")
    if os.environ.get("VEARL_ENGINE"):
        v.check_embedding(q, os.environ["VEARL_ENGINE"])
        print("computed again on your engine: same root")
