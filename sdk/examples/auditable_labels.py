"""Labels for a study that a reviewer can compute again: every line of a text file gets one of your labels, and the root of the computation that gave it.
VEARL_URL=... VEARL_KEY=... python3 auditable_labels.py sentences.txt labels.csv positive,negative,neutral
The reviewer, with the same model on their own engine and nobody to trust: python3 auditable_labels.py --check labels.csv http://127.0.0.1:8700
The root shows that the model gave this label to this text. It does not show that the label is right."""
import csv
import json
import os
import sys
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
from vearl import Vearl  # noqa: E402

FIELDS = ["text", "label", "model", "root", "prompt_tokens", "tokens"]


def label(v, name, text, labels):
    a = v.chat(name, [{"role": "system", "content": f"Classify the text. Answer with exactly one of these words: {', '.join(labels)}."}, {"role": "user", "content": text}], max_tokens=12, check=True)
    said = a.text.strip().strip(".").lower()
    return {"text": text, "label": said if said in labels else "", "model": a.receipt["model"], "root": a.receipt["root"], "prompt_tokens": json.dumps(a.prompt_token_ids), "tokens": json.dumps(a.tokens)}


def check(path, engine):
    bad = n = 0
    for n, r in enumerate(csv.DictReader(open(path, encoding="utf-8", newline="")), 1):
        q = {"tokens": json.loads(r["prompt_tokens"]), "generated": json.loads(r["tokens"]), "root": r["root"]}
        with urllib.request.urlopen(urllib.request.Request(engine.rstrip("/") + "/verify", json.dumps(q).encode())) as h:
            a = json.loads(h.read())
        if not a["ok"] or a["receipt"]["model"] != r["model"]:
            bad += 1
            print(f"line {n}: {a['why'] or 'another model'}")
    print(f"{n} lines computed again, {bad} different")
    return bad


if __name__ == "__main__":
    if sys.argv[1] == "--check":
        sys.exit(1 if check(sys.argv[2], sys.argv[3]) else 0)
    v, labels = Vearl(os.environ["VEARL_URL"], os.environ["VEARL_KEY"]), [x.strip().lower() for x in sys.argv[3].split(",")]
    with open(sys.argv[1], encoding="utf-8") as f, open(sys.argv[2], "w", encoding="utf-8", newline="") as out:
        w = csv.DictWriter(out, FIELDS)
        w.writeheader()
        for line in filter(None, map(str.strip, f)):
            row = label(v, os.environ.get("VEARL_MODEL", "qwen3-4b"), line, labels)
            w.writerow(row)
            print(row["label"] or "(no label)", "|", line[:80])
