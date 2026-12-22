"""Tests of the API with a pretended engine and a pretended chain (`python3 test_api.py`). The real engine is tested by `vearl-core/tests/engine.rs`."""
import concurrent.futures as cf, pathlib
import base64
import hashlib
import http.client
import json
import os
import stat
import struct
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import vearl_api as V
from tokenizers import Tokenizer, decoders, models, pre_tokenizers

TEXT = "Bonjour, l'été arrive 🙂 STOP et la suite"
SEEN = []
MODE = {"cut": False, "delay": 0}


def make_tokenizer(d):
    letters = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {c: i for i, c in enumerate(letters)}
    t = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    t.pre_tokenizer, t.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    t.add_special_tokens(["<|im_end|>", "<|endoftext|>"])
    t.save(os.path.join(d, "tokenizer.json"))
    chat = "{% for m in messages %}[{{ m.role }}]{{ m.content }}\n{% endfor %}{% if add_generation_prompt %}[assistant]{% endif %}"
    json.dump({"chat_template": chat}, open(os.path.join(d, "tokenizer_config.json"), "w"))
    return t


def V_read(p):
    with open(p, "rb") as f:
        return f.read()


class FakeEngine(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, status, *lines):
        self.send_response(status)
        self.end_headers()
        for l in lines:
            self.wfile.write((json.dumps(l) + "\n").encode())
            self.wfile.flush()

    def do_GET(self):
        self.send(200, {"model": "ab" * 32})

    def do_POST(self):
        q = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SEEN.append((self.path, q))
        rec = lambda n: {"model": "ab" * 32, "root": hashlib.sha256(json.dumps([q["tokens"], n]).encode()).hexdigest(), "generated_tokens": n}
        if self.path == "/verify":
            r = rec(len(q["generated"]))
            return self.send(200, {"ok": r["root"] == q["root"], "why": "", "receipt": r})
        if self.path == "/embed":
            n = len(q["tokens"])  # a vector of length 1 whose first value is n times the third
            return self.send(200, {"embedding": [n / (n * n + 1) ** 0.5, 0.0, 1 / (n * n + 1) ** 0.5, 0.0], "state": [1, 2], "receipt": rec(0)})
        time.sleep(MODE["delay"])
        ids = TOK.encode(TEXT).ids[:q["max_new"]]
        lines = [{"t": i} for i in ids]
        if MODE["cut"]:
            return self.send(200, *lines[:5])
        self.send(200, *lines, {"done": True, "finish": "length", "receipt": rec(len(ids))})


class Case(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global TOK
        cls.d = tempfile.mkdtemp()
        TOK = make_tokenizer(cls.d)
        e = ThreadingHTTPServer(("127.0.0.1", 0), FakeEngine)
        threading.Thread(target=e.serve_forever, daemon=True).start()
        cls.chain, cls.quote = os.path.join(cls.d, "chain.json"), os.path.join(cls.d, "quote.json")
        pathlib.Path(cls.quote).write_text('{"floor": 0.5, "most": 5}')
        cli = os.path.join(cls.d, "cli.py")
        open(cli, "w").write(f"#!{sys.executable}\nimport sys,json\nif sys.argv[1]=='infer-json': print(open({cls.chain!r}).read())\nelif sys.argv[1]=='infer-quote': print(open({cls.quote!r}).read())\nelse: print('Submit: Ack {{ ok: true }}'); print('job_id = '+'cd'*32)\n")
        os.chmod(cli, os.stat(cli).st_mode | stat.S_IXUSR)
        conf = {"database": os.path.join(cls.d, "api.db"), "chain": {"cli": cli, "node": "x", "key": "x", "max_escrow": 1, "poll": 0.1},
                "models": {"m": {"engines": [f"127.0.0.1:{e.server_address[1]}"], "tokenizer": cls.d, "logit_scale": 0.00167, "max_tokens": 200, "price": {"currency": "EUR", "input_per_million": 1, "output_per_million": 2}},
                           "e": {"kind": "embedding", "engines": [f"127.0.0.1:{e.server_address[1]}"], "tokenizer": cls.d, "max_tokens": 200}}}
        cls.api = V.Api(conf)
        s = ThreadingHTTPServer(("127.0.0.1", 0), V.handler(cls.api))
        threading.Thread(target=s.serve_forever, daemon=True).start()
        cls.port = s.server_address[1]

    def setUp(self):
        SEEN.clear()
        MODE.update(cut=False, delay=0)
        self.kid, self.k = self.api.store.new_key("t", 1000, 100000)

    def call(self, path, body=None, key=None, headers=None, raw=None):
        h = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        data = raw if raw is not None else None if body is None else json.dumps(body)
        h.request("GET" if data is None else "POST", path, data, {"Authorization": f"Bearer {key or self.k}", **(headers or {})})
        r = h.getresponse()
        b = r.read().decode()
        self.head = dict(r.getheaders())
        h.close()
        return r.status, (json.loads(b) if b.startswith("{") else b)

    def chat(self, **k):
        return self.call("/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": "salut"}], "max_tokens": 100, **k})

    def test_answer_and_receipt(self):
        s, r = self.chat(vearl={"return_prompt_tokens": True})
        self.assertEqual(r["vearl"]["prompt_token_ids"], SEEN[0][1]["tokens"])
        self.assertEqual((s, r["choices"][0]["message"]["content"], r["choices"][0]["finish_reason"]), (200, TEXT, "length"))
        self.assertEqual(r["usage"]["completion_tokens"], len(r["vearl"]["tokens"]))
        self.assertEqual(TOK.decode(SEEN[0][1]["tokens"]), "[user]salut\n[assistant]")
        self.assertEqual(r["vearl"]["state"], "provisional")
        self.assertEqual(self.call("/v1/vearl/receipts/" + r["vearl"]["id"])[1]["receipt"], r["vearl"]["receipt"])
        other = self.api.store.new_key("o", 10, 1000)[1]
        self.assertEqual(self.call("/v1/vearl/receipts/" + r["vearl"]["id"], key=other)[0], 404)
        v = {"model": "m", "prompt_tokens": SEEN[0][1]["tokens"], "tokens": r["vearl"]["tokens"], "root": r["vearl"]["receipt"]["root"]}
        self.assertTrue(self.call("/v1/vearl/verify", v)[1]["ok"])
        self.assertFalse(self.call("/v1/vearl/verify", {**v, "root": "00" * 32})[1]["ok"])

    def test_stream(self):
        s, b = self.chat(stream=True, stream_options={"include_usage": True})
        ev = [l[6:] for l in b.split("\n") if l.startswith("data: ")]
        self.assertEqual(ev[-1], "[DONE]")
        ev = [json.loads(x) for x in ev[:-1]]
        self.assertEqual("".join(e["choices"][0]["delta"].get("content", "") for e in ev if e["choices"]), TEXT)
        self.assertNotIn("\ufffd", b)
        self.assertIn("usage", ev[-1])
        self.assertIn("receipt", ev[-2]["vearl"])
        MODE["cut"] = True
        b = self.chat(stream=True)[1]
        self.assertIn('"error"', b)
        self.assertNotIn("[DONE]", b)
        self.assertEqual(self.chat()[0], 502)

    def test_stop_text(self):
        for stream in (False, True):
            r = self.chat(stop=["STOP"], stream=stream)[1]
            if stream:
                self.assertNotIn("STO", r)
            else:
                self.assertEqual((r["choices"][0]["message"]["content"], r["choices"][0]["finish_reason"]), (TEXT.split("STOP")[0], "stop"))
                self.assertEqual(r["vearl"]["receipt"]["generated_tokens"], len(r["vearl"]["tokens"]))

    def test_refusals(self):
        self.assertEqual(self.call("/v1/models", key="vk-no")[0], 401)
        for k in ({"tools": [{}]}, {"n": 2}, {"top_p": 0.5}, {"temperature": 9}, {"temperature": True}, {"max_tokens": 0}, {"max_tokens": 5000}, {"messages": []}, {"messages": [{"role": "x", "content": "a"}]}, {"messages": ["a"]},
                  {"messages": [{"role": "user", "content": [{"type": "image_url"}]}]}, {"stop": [""]}, {"vearl": 3}, {"vearl": {"settle": True}}, {"vearl": {"webhook": "https://example.com"}},
                  *({"vearl": {"settle": True, "publish_prompt": True, "webhook": u}} for u in ("http://example.com/", "https://127.0.0.1/", "https://10.0.0.1/", "https://169.254.169.254/", "https://[::1]/", "https://[::ffff:127.0.0.1]/", "https://localhost/", 3))):
            s, r = self.chat(**k)
            self.assertEqual(s, 400, (k, r))
        self.assertEqual(self.chat(model="z")[0], 404)
        self.assertEqual(self.call("/v1/chat/completions", raw="[1]")[0], 400)
        self.assertEqual(self.call("/v1/chat/completions", raw="[" * 100000)[0], 400)
        self.assertEqual(self.call("/v1/chat/completions", raw="{}", headers={"Content-Length": str(3 << 20)})[0], 413)
        self.assertEqual(SEEN, [])

    def test_limits(self):
        k = self.api.store.new_key("slow", 3, 100000)[1]
        self.assertEqual([self.call("/v1/completions", {"model": "m", "prompt": "a", "max_tokens": 1}, key=k)[0] for _ in range(4)], [200, 200, 200, 429])
        self.assertIn("Retry-After", self.head)
        # 10 requests at the same time cannot pass the daily limit together
        MODE["delay"] = 0.3
        kid, k = self.api.store.new_key("small", 1000, 100)
        with cf.ThreadPoolExecutor(10) as p:
            st = list(p.map(lambda _: Case.one(self.port, k), range(10)))
        self.assertEqual((st.count(200), st.count(429)), (3, 7))
        self.assertLessEqual(self.api.store.used_today(kid), 100)
        self.api.store.run("UPDATE keys SET revoked=1 WHERE id=?", kid)
        self.assertEqual(self.call("/v1/models", key=k)[0], 401)

    @staticmethod
    def one(port, k):
        h = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
        h.request("POST", "/v1/completions", json.dumps({"model": "m", "prompt": "a", "max_tokens": 30}), {"Authorization": "Bearer " + k})
        return h.getresponse().status

    def test_same_request_twice(self):
        h = {"Idempotency-Key": "k1"}
        b = {"model": "m", "prompt": "a", "max_tokens": 4}
        MODE["delay"] = 0.2
        with cf.ThreadPoolExecutor(4) as p:
            ids = {Case.idem(self.port, self.k, b) for _ in p.map(lambda _: 0, range(1))} | set(p.map(lambda _: Case.idem(self.port, self.k, b), range(4)))
        self.assertEqual((len(ids), len(SEEN)), (1, 1))
        self.call("/v1/completions", {**b, "max_tokens": 5}, headers=h)
        self.assertEqual(len(SEEN), 2)

    @staticmethod
    def idem(port, k, b):
        h = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
        h.request("POST", "/v1/completions", json.dumps(b), {"Authorization": "Bearer " + k, "Idempotency-Key": "k1"})
        return json.loads(h.getresponse().read())["id"]

    def test_scopes_do_not_mix_clients(self):
        self.chat()
        self.chat(user="u")
        self.call("/v1/completions", {"model": "m", "prompt": "a", "max_tokens": 1}, key=self.api.store.new_key("b", 10, 1000)[1])
        self.assertEqual(len({q["scope"] for _, q in SEEN}), 3)

    def test_chain(self):
        real = V.send_hook
        got = []
        V.send_hook = lambda url, secret, e: got.append(e)
        try:
            for end, want in ((None, "settled"), ("00" * 32, "failed")):
                json.dump({"status": "committing", "root": None}, open(self.chain, "w"))
                s, r = self.chat(vearl={"settle": True, "publish_prompt": True, "webhook": "https://1.1.1.1/x"})
                self.assertEqual((s, r["vearl"]["state"], r["vearl"]["job"]), (200, "submitted", "cd" * 32))
                time.sleep(0.4)
                look = lambda: self.call("/v1/vearl/receipts/" + r["vearl"]["id"])[1]["state"]
                self.assertEqual(look(), "submitted")
                json.dump({"status": "settled", "root": end or r["vearl"]["receipt"]["root"]}, open(self.chain, "w"))
                t = time.time()
                while look() == "submitted" and time.time() - t < 10:
                    time.sleep(0.1)
                self.assertEqual(look(), want)
            self.assertEqual([e["state"] for e in got], ["settled", "failed"])
        finally:
            V.send_hook = real

    def test_the_price_is_asked_before_the_answer_is_computed(self):
        good = pathlib.Path(self.quote).read_text()
        try:
            for q, want in (({"floor": 0.5, "most": 0}, 503), ({"floor": 0.5, "most": 0.4}, 503), ({"floor": 1.01, "most": 5}, 400), ({"error": "unknown model"}, 502), ("", 502)):
                pathlib.Path(self.quote).write_text(json.dumps(q) if q else "")
                SEEN.clear()
                s, r = self.chat(vearl={"settle": True, "publish_prompt": True})
                self.assertEqual((s, len(SEEN)), (want, 0), (q, r))
            for q, want in (({"floor": 0.5, "most": 5}, 0.6), ({"floor": 0.9, "most": 5}, 1), ({"floor": 0.5, "most": 0.55}, 0.55)):
                pathlib.Path(self.quote).write_text(json.dumps(q))
                self.assertAlmostEqual(self.api.chain.escrow("m", 5, 5), want)
        finally:
            pathlib.Path(self.quote).write_text(good)

    def test_embeddings(self):
        ask = lambda **k: self.call("/v1/embeddings", {"model": "e", **k})
        s, r = ask(input=["abc", "de", [5, 6, 7, 8]])
        self.assertEqual((s, [d["index"] for d in r["data"]], [round(d["embedding"][0] / d["embedding"][2]) for d in r["data"]], r["usage"]["total_tokens"]), (200, [0, 1, 2], [3, 2, 4], 9))
        self.assertEqual(len({d["vearl"]["receipt"]["root"] for d in r["data"]}), 3)
        self.assertEqual(ask(input="abc", dimensions=2)[1]["data"][0]["embedding"], [1, 0])
        b = ask(input="abc", encoding_format="base64")[1]["data"][0]["embedding"]
        x = struct.unpack("<4f", base64.b64decode(b))
        self.assertAlmostEqual(x[0] / x[2], 3, 5)
        for bad in ({"input": []}, {"input": ""}, {"input": ["a", 3]}, {"input": "a", "dimensions": 9}, {"input": "a", "dimensions": 0}, {"input": "a", "encoding_format": "x"}, {"input": ["a"] * 257}, {}):
            self.assertEqual(ask(**bad)[0], 400, bad)
        self.assertEqual(self.call("/v1/embeddings", {"model": "m", "input": "a"})[0], 400)
        self.assertEqual(self.call("/v1/chat/completions", {"model": "e", "messages": [{"role": "user", "content": "a"}]})[0], 400)

    def test_nothing_of_the_texts_is_kept(self):
        self.chat(messages=[{"role": "user", "content": "SECRETMARK"}])
        for f in os.listdir(self.d):
            self.assertNotIn(b"SECRETMARK", V_read(os.path.join(self.d, f)), f)
            self.assertNotIn(self.k.encode(), V_read(os.path.join(self.d, f)), f)

    def test_estimate(self):
        r = self.call("/v1/vearl/estimate", {"model": "m", "prompt": "abcd", "max_tokens": 10})[1]
        self.assertEqual((r["prompt_tokens"], r["cost"]["at_most"]), (4, 24e-6))
        self.assertEqual(SEEN, [])


if __name__ == "__main__":
    unittest.main()
