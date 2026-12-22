"""The Python client against the real API server with its pretended engine (`python3 test_sdk.py`)."""
import json
import os
import sys
import time
import unittest

here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(here, ".."), os.path.join(here, "..", "..", "..", "gateway")]
import test_api as T  # noqa: E402
import vearl_api as V  # noqa: E402
from vearl import NotVerified, Vearl, VearlError, webhook_is_genuine  # noqa: E402


class Sdk(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        T.Case.setUpClass()
        cls.t = T.Case

    def setUp(self):
        T.MODE.update(cut=False, delay=0)
        T.SEEN.clear()
        self.v = Vearl(f"http://127.0.0.1:{self.t.port}", self.t.api.store.new_key("s", 1000, 100000)[1], retries=2)

    def test_embeddings(self):
        self.assertEqual([round(x[0] / x[2]) for x in self.v.embed("e", ["abc", "d"])], [3, 1])
        one = self.v.embed("e", "abc", check=True)[0]
        engine = "http://" + self.t.api.models["e"].engines[0]
        self.v.check_embedding(one, engine)
        self.v.check_embedding(self.v.embed("e", "abc", check=True, dimensions=3)[0], engine)
        one["embedding"].reverse()
        self.assertRaises(NotVerified, self.v.check_embedding, one, engine)
        one["embedding"].reverse()
        one["vearl"]["receipt"]["root"] = "00" * 32
        self.assertRaises(NotVerified, self.v.check_embedding, one, engine)

    def test_chat_stream_check(self):
        a = self.v.chat("m", "salut", max_tokens=100, check=True)
        self.assertEqual((a.text, a.state, a.finish_reason), (T.TEXT, "provisional", "length"))
        engine = "http://" + self.t.api.models["m"].engines[0]
        self.assertTrue(self.v.check(a)["ok"])
        self.assertTrue(self.v.check(a, engine=engine)["ok"])
        a.receipt["root"] = "00" * 32
        self.assertRaises(NotVerified, self.v.check, a, engine)
        a.receipt["model"] = "00" * 32
        self.assertRaisesRegex(VearlError, "another model", self.v.check, a, engine)
        self.assertRaises(VearlError, self.v.check, self.v.chat("m", "x", max_tokens=2))
        s = self.v.chat("m", "salut", stream=True, max_tokens=100)
        self.assertEqual("".join(s), T.TEXT)
        self.assertEqual((s.answer.text, s.answer.usage["completion_tokens"]), (T.TEXT, len(s.answer.tokens)))
        self.assertEqual(self.v.receipt(s.answer)["state"], "provisional")

    def test_errors(self):
        T.MODE["cut"] = True
        with self.assertRaises(VearlError):
            list(self.v.chat("m", "salut", stream=True, max_tokens=100))
        T.MODE["cut"] = False
        for f, st in ((lambda: self.v.chat("z", "a"), 404), (lambda: self.v.chat("m", "a", tools=[{}]), 400), (lambda: Vearl(self.v.url, "vk-no").models(), 401), (lambda: self.v.chat("m", "a", settle=True), 400)):
            with self.assertRaises(VearlError) as e:
                f()
            self.assertEqual(e.exception.status, st)
        t = time.time()
        self.assertRaisesRegex(VearlError, "does not answer", Vearl("http://127.0.0.1:9", "k", retries=1).models)
        self.assertGreater(time.time() - t, 0.3)

    def test_chain(self):
        json.dump({"status": "committing", "root": None}, open(self.t.chain, "w"))
        a = self.v.chat("m", "public", max_tokens=9, settle=True, publish_prompt=True)
        self.assertEqual(a.state, "submitted")
        self.assertRaisesRegex(VearlError, "still submitted", self.v.wait, a, timeout=0.3, poll=0.1)
        json.dump({"status": "agreed", "root": a.receipt["root"]}, open(self.t.chain, "w"))
        self.assertEqual(self.v.wait(a, until="agreed", timeout=9, poll=0.1)["state"], "agreed")
        self.assertRaises(VearlError, self.v.wait, a, timeout=0.3, poll=0.1)
        json.dump({"status": "settled", "root": "00" * 32}, open(self.t.chain, "w"))
        self.assertRaises(NotVerified, self.v.wait, a, timeout=9, poll=0.1)

    def test_webhook(self):
        s, b, now = self.v.webhook_secret(), b'{"state":"settled"}', str(int(time.time()))
        h = {"Vearl-Timestamp": now, "Vearl-Signature": V.signature(s, now, b)}
        self.assertTrue(webhook_is_genuine(s, h, b))
        self.assertFalse(webhook_is_genuine(s, h, b + b" "))
        old = str(int(time.time()) - 1000)
        self.assertFalse(webhook_is_genuine(s, {"Vearl-Timestamp": old, "Vearl-Signature": V.signature(s, old, b)}, b))
        self.assertFalse(webhook_is_genuine(s, {}, b))


if __name__ == "__main__":
    unittest.main()
