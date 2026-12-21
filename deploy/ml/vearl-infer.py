#!/usr/bin/env python3
"""Client of the verified-inference models of testnet 2 (docs/24): Qwen3-Embedding-4B, Qwen3-4B, Pythagoras-Prover-4B, ESMC-6B.

It turns a text or a protein into token ids, submits the job with `vearl-cli`, waits until the result may be used (docs/24 section 17),
reads it from an executor, checks it against the agreed root (that is what `vearl-cli infer-result` and `infer-generated` do) and prints JSON.
No weight goes through here: the miners hold the models (`vearl-miner infer-models`).

    vearl-infer.py --cli vearl-cli --node HOST:PORT --key seed:100 --models-json models.json embed  "a sentence"
    vearl-infer.py ...                                                                              chat   "Why is the sky blue?" --new 120
    vearl-infer.py ...                                                                              prove  "theorem ... := by" --new 400
    vearl-infer.py ...                                                                              protein MSLEQKKGADIISKILQIQN

`models.json` maps a kind to its files: {"embed": {"model": "q4b.vmodel", "finish": "q4b/finish.bin", "tokenizer": "Qwen/Qwen3-Embedding-4B"},
"chat": {"model": "lm4b.vmodel", "tokenizer": "Qwen/Qwen3-4B"}, "prove": {...}, "protein": {"model": "esmc.vmodel", "finish": "esmc/finish.bin"}}.
Qwen tokenizers need the `transformers` package; the protein alphabet is built in. `--dry-run` prints the token ids and the price only.
"""
import argparse
import json
import os
import re
import subprocess
import sys

# the ESM alphabet (ESMC): the token id is the position in this list
ESM_ALPHABET = ["<cls>", "<pad>", "<eos>", "<unk>", "L", "A", "G", "V", "S", "E", "R", "T", "I", "D", "P", "K", "Q", "N", "F", "Y", "M", "H", "W", "C", "X", "B", "U", "Z", "O", ".", "-", "|", "<mask>"]
MAX_SEQ = 1024


def protein_tokens(seq):
    seq = seq.strip().upper()
    if not seq or not re.fullmatch(r"[A-Z]+", seq):
        raise SystemExit("a protein is a string of letters (one per residue)")
    ids = [0]
    for ch in seq:
        ids.append(ESM_ALPHABET.index(ch) if ch in ESM_ALPHABET[4:29] else 3)
    ids.append(2)
    return ids


def text_tokens(spec, text, chat):
    try:
        from transformers import AutoTokenizer
    except ImportError:
        raise SystemExit("this kind needs the `transformers` package for its tokenizer")
    tk = AutoTokenizer.from_pretrained(spec["tokenizer"])
    if chat:
        text = tk.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True, enable_thinking=bool(spec.get("thinking", False)))
    return tk(text)["input_ids"], tk


class Cli:
    def __init__(self, a):
        self.a = a

    def run(self, *args, timeout=120):
        r = subprocess.run([self.a.cli, *map(str, args)], capture_output=True, text=True, timeout=timeout)
        if r.returncode != 0:
            raise SystemExit(f"vearl-cli {args[0]} failed: {r.stdout.strip()} {r.stderr.strip()}")
        return r.stdout

    def model_id(self, path):
        info = subprocess.run([self.a.infermodel, "info", path], capture_output=True, text=True, timeout=600).stdout
        m = re.search(r"model id (\S+)", info)
        if not m:
            raise SystemExit("cannot read the model id of " + path)
        return m.group(1)

    def wait(self, job, until):
        r = subprocess.run([self.a.cli, "infer-wait", self.a.node, job, until, str(self.a.timeout)], capture_output=True, text=True)
        if r.returncode != 0:
            raise SystemExit(f"the job did not finish ({'failed or expired' if r.returncode == 2 else 'timeout'})")


def price(cli, spec, kind, ntok, new, k):
    if kind in ("chat", "prove"):
        out = cli.run("infer-price-gen", "-", spec["model"], ntok, new, k)
    else:
        out = cli.run("infer-price", "-", spec["model"], ntok, k)
    m = re.search(r"floor price ([0-9.]+) VRL", out)
    return float(m.group(1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cli", default="vearl-cli")
    p.add_argument("--infermodel", default="vearl-infermodel")
    p.add_argument("--node", required=True)
    p.add_argument("--executor", help="node to read the result from (default: --node)")
    p.add_argument("--key", required=True, help="seed:N or the key file of the paying account")
    p.add_argument("--models-json", required=True)
    p.add_argument("--new", type=int, default=64, help="most tokens to generate (chat, prove)")
    p.add_argument("--k", type=int, default=0, help="executors: 2 or 3 (default: the advice for the escrow)")
    p.add_argument("--escrow", type=float, default=0, help="VRL (default: the floor price with 25 %% margin)")
    p.add_argument("--timeout", type=int, default=3600)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("kind", choices=["embed", "chat", "prove", "protein"])
    p.add_argument("text")
    a = p.parse_args()

    spec = json.load(open(a.models_json))[a.kind]
    cli = Cli(a)
    tk = None
    if a.kind == "protein":
        ids = protein_tokens(a.text)
    else:
        ids, tk = text_tokens(spec, a.text, chat=a.kind in ("chat", "prove"))
    gen = a.kind in ("chat", "prove")
    if len(ids) + (a.new if gen else 0) > MAX_SEQ:
        raise SystemExit(f"too long: the prompt and the generated tokens must fit in {MAX_SEQ} tokens")
    k = a.k or 2
    floor = price(cli, spec, a.kind, len(ids), a.new, k)
    escrow = a.escrow or round(floor * 1.25 + 0.005, 4)
    if not a.k:
        k = 3 if escrow >= 20 else 2
        if k == 3:
            floor = price(cli, spec, a.kind, len(ids), a.new, k)
            escrow = a.escrow or round(floor * 1.25 + 0.005, 4)
    if a.dry_run:
        print(json.dumps({"tokens": ids, "k": k, "floor_vrl": floor, "escrow_vrl": escrow}))
        return
    mid = cli.model_id(spec["model"])
    if gen:
        eos = str(spec.get("eos", "-"))
        out = cli.run("infer-submit-gen", a.node, a.key, mid, ",".join(map(str, ids)), a.new, eos, k, escrow)
    else:
        out = cli.run("infer-submit", a.node, a.key, mid, ",".join(map(str, ids)), k, escrow)
    job = re.search(r"job_id = ([0-9a-f]{64})", out).group(1)
    until = "agreed" if escrow < 20 else "settled"
    cli.wait(job, until)
    ex = a.executor or a.node
    if gen:
        out = cli.run("infer-generated", a.node, ex, job)
        m = re.search(r'\{"generated":\[([0-9, ]*)\]\}', out)
        if not m:
            raise SystemExit(out.strip())
        toks = [int(t) for t in m.group(1).split(",") if t.strip()]
        print(json.dumps({"job": job, "k": k, "tokens": toks, "text": tk.decode(toks, skip_special_tokens=True)}))
    else:
        state = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"vearl-infer-{job[:12]}.i16")
        cli.run("infer-result", a.node, ex, job, spec["model"], state, "all" if a.kind == "protein" else "")
        fin = subprocess.run([a.infermodel, "finish", spec["finish"], state] + (["--mean"] if a.kind == "protein" else []), capture_output=True, text=True, timeout=600)
        os.remove(state)
        if fin.returncode != 0:
            raise SystemExit(fin.stderr.strip())
        print(json.dumps({"job": job, "k": k, "vector": json.loads(fin.stdout)}))


if __name__ == "__main__":
    main()
