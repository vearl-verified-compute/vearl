"""Client of the Vearl inference API. Standard library only.

    from vearl import Vearl
    v = Vearl("https://...", "vk-...")
    a = v.chat("qwen3-4b", "What is a Merkle tree?")
    print(a.text, a.state)                      # "provisional": ONE executor computed it
    v.check(a, engine="http://127.0.0.1:8700")  # your own engine computes it again: this check depends on nobody
"""
import hashlib
import hmac
import json
import random
import time
import urllib.error
import urllib.request
import uuid

__all__ = ["Vearl", "Answer", "VearlError", "NotVerified", "webhook_is_genuine"]
__version__ = "0.1.0"


class VearlError(Exception):
    def __init__(self, message, status=None, code=None):
        super().__init__(message)
        self.status, self.code = status, code


class NotVerified(VearlError):
    """The answer is not what the model gives, or the chain agreed on another one: do not use it."""


class Answer:
    """`text`, `finish_reason`, `state` (provisional, submitted, agreed, settled, failed), `receipt`, `tokens`, `usage`; `raw` is the whole reply."""

    def __init__(self, raw, text):
        self.raw, self.text = raw, text
        v = raw.get("vearl") or {}
        self.id, self.state, self.job, self.receipt, self.tokens = v.get("id"), v.get("state"), v.get("job"), v.get("receipt"), v.get("tokens")
        self.prompt_token_ids, self.usage = v.get("prompt_token_ids"), raw.get("usage")
        self.finish_reason = next((c.get("finish_reason") for c in raw.get("choices", [])), None)

    def __repr__(self):
        return f"<Answer {self.state} {self.text[:40]!r}>"


class Stream:
    """Iterate over it to get the pieces of text; `.answer` is there at the end. A stream that is cut raises: half an answer is never taken for a whole one."""

    def __init__(self, response):
        self._r, self.answer = response, None

    def __iter__(self):
        text, last, usage = "", None, None
        with self._r as r:
            for line in r:
                if not line.startswith(b"data: "):
                    continue
                if line[6:].strip() == b"[DONE]":
                    if last is None:
                        break
                    self.answer = Answer({**last, "usage": usage}, text)
                    return
                d = json.loads(line[6:])
                if "error" in d:
                    raise VearlError(d["error"]["message"], code=d["error"].get("code"))
                usage = d.get("usage") or usage
                if d["choices"]:
                    c = d["choices"][0]
                    piece = (c.get("delta") or {}).get("content", "") if "delta" in c else c.get("text", "")
                    last = d if c.get("finish_reason") else last
                    if piece:
                        text += piece
                        yield piece
        raise VearlError("the stream was cut before the end of the answer")


class Vearl:
    def __init__(self, url, key, retries=4, timeout=300):
        self.url, self._key, self.retries, self.timeout = url.rstrip("/"), key, retries, timeout

    def _open(self, path, body=None, base=None, again=True):
        """A request is sent again only when it cannot count twice: the service recognises the idempotency key of a repeated one."""
        head = {"Content-Type": "application/json"}
        if base is None:
            head["Authorization"] = "Bearer " + self._key
        if body is not None:
            head["Idempotency-Key"] = uuid.uuid4().hex
        data = None if body is None else json.dumps(body).encode()
        for n in range(self.retries + 1):
            wait = min(30, 0.5 * 2**n) * random.uniform(0.7, 1.3)
            try:
                return urllib.request.urlopen(urllib.request.Request((base or self.url) + path, data, head), timeout=self.timeout)
            except urllib.error.HTTPError as e:
                try:
                    d = json.loads(e.read())["error"]
                    msg, code = (d["message"], d.get("code")) if isinstance(d, dict) else (str(d), None)
                except (ValueError, KeyError):
                    msg, code = f"HTTP {e.code}", None
                if e.code not in (429, 502, 503) or code == "insufficient_quota" or n == self.retries or not again:
                    raise VearlError(msg, e.code, code) from None
                try:
                    wait = max(wait, min(60, float(e.headers.get("Retry-After", 0))))
                except ValueError:
                    pass
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                if n == self.retries or not again:
                    raise VearlError(f"the service does not answer: {e}") from None
            time.sleep(wait)

    def _json(self, *a, **k):
        with self._open(*a, **k) as r:
            return json.loads(r.read())

    def models(self):
        return self._json("/v1/models")["data"]

    def chat(self, model, messages, stream=False, settle=False, publish_prompt=False, webhook=None, check=False, **options):
        """`messages`: a text or a list of {"role", "content"}. `settle=True` makes a job of the chain of it: the prompt becomes PUBLIC, hence `publish_prompt=True`."""
        messages = [{"role": "user", "content": messages}] if isinstance(messages, str) else messages
        return self._ask("/v1/chat/completions", {"model": model, "messages": messages, **options}, stream, settle, publish_prompt, webhook, check)

    def complete(self, model, prompt, stream=False, settle=False, publish_prompt=False, webhook=None, check=False, **options):
        return self._ask("/v1/completions", {"model": model, "prompt": prompt, **options}, stream, settle, publish_prompt, webhook, check)

    def _ask(self, path, body, stream, settle, publish, webhook, check):
        ext = {k: v for k, v in (("settle", settle), ("publish_prompt", publish), ("webhook", webhook), ("return_prompt_tokens", check)) if v}
        if ext:
            body["vearl"] = {**body.get("vearl", {}), **ext}
        if stream:
            body.update(stream=True, stream_options={"include_usage": True})
            return Stream(self._open(path, body, again=not settle))
        r = self._json(path, body)
        c = r["choices"][0]
        return Answer(r, c["message"]["content"] if "message" in c else c["text"])

    def embed(self, model, texts, dimensions=None, check=False):
        """The vectors of a list of texts (length 1: their products are cosines), in order; `check=True` returns [{"embedding", "vearl": {"receipt", ..}}] for `check_embedding`."""
        body = {"model": model, "input": [texts] if isinstance(texts, str) else list(texts)}
        if dimensions:
            body["dimensions"] = dimensions
        if check:
            body["vearl"] = {"return_prompt_tokens": True}
        d = sorted(self._json("/v1/embeddings", body)["data"], key=lambda x: x["index"])
        return d if check else [x["embedding"] for x in d]

    def check_embedding(self, item, engine):
        """The computation again on YOUR `vearl-engine --finish` holding the same model: the roots must be equal, and the vector is then the one of your engine."""
        rec = item["vearl"]["receipt"]
        r = self._json("/embed", {"tokens": item["vearl"]["prompt_token_ids"]}, base=engine.rstrip("/"))
        if r["receipt"]["model"] != rec["model"]:
            raise VearlError("your engine holds another model than the one of the receipt")
        n = len(item["embedding"])
        mine = r["embedding"][:n]
        size = sum(x * x for x in mine) ** 0.5 or 1
        if r["receipt"]["root"] != rec["root"] or max(abs(a / size - b) for a, b in zip(mine, item["embedding"])) > 1e-5:
            raise NotVerified("another result")
        return r

    def estimate(self, model, messages, **options):
        messages = [{"role": "user", "content": messages}] if isinstance(messages, str) else messages
        return self._json("/v1/vearl/estimate", {"model": model, "messages": messages, **options})

    def receipt(self, answer):
        return self._json("/v1/vearl/receipts/" + (answer if isinstance(answer, str) else answer.id))

    def usage(self):
        return self._json("/v1/vearl/usage")

    def wait(self, answer, until="settled", timeout=1800, poll=5):
        """Waits for the chain: `agreed` (the drawn executors found the same result, still open to a challenge) or `settled` (the window is over)."""
        if until not in ("agreed", "settled"):
            raise ValueError("until: 'agreed' or 'settled'")
        end = time.monotonic() + timeout
        while True:
            r = self.receipt(answer)
            if r["state"] == "failed":
                raise NotVerified(r.get("note") or "the job failed")
            if r["state"] == "provisional":
                raise VearlError("this answer is not a job of the chain: ask with settle=True")
            if r["state"] == "settled" or r["state"] == until:
                if not isinstance(answer, str):
                    answer.state = r["state"]
                return r
            if time.monotonic() > end:
                raise VearlError(f"still {r['state']} after {timeout} s")
            time.sleep(poll)

    def check(self, answer, engine=None):
        """The whole computation again. With `engine` (the address of YOUR `vearl-engine` holding the same model) nobody has to be trusted; without it, it is the service checking itself.
        The answer must have been asked with `check=True`, so that it holds the token ids of the prompt."""
        if not answer.prompt_token_ids:
            raise VearlError("ask with check=True to be able to check the answer")
        rec, q = answer.receipt, {"root": answer.receipt["root"]}
        if rec.get("sampling"):
            q["sampling"] = rec["sampling"]
        if engine:
            health = self._json("/health", base=engine.rstrip("/"))
            if health["model"] != rec["model"]:
                raise VearlError("your engine holds another model than the one of the receipt")
            r = self._json("/verify", {**q, "tokens": answer.prompt_token_ids, "generated": answer.tokens}, base=engine.rstrip("/"))
        else:
            r = self._json("/v1/vearl/verify", {**q, "model": answer.raw["model"], "prompt_tokens": answer.prompt_token_ids, "tokens": answer.tokens})
        if not r["ok"]:
            raise NotVerified(r.get("why") or "another result")
        return r

    def webhook_secret(self):
        return self._json("/v1/vearl/webhook-secret")["secret"]


def webhook_is_genuine(secret, headers, body, tolerance=300):
    """`headers`: those of the request received (any case), `body`: its raw bytes. False when it was not sent by the service, or is too old (a replay)."""
    h = {k.lower(): v for k, v in dict(headers).items()}
    stamp, sig = h.get("vearl-timestamp", ""), h.get("vearl-signature", "")
    if not stamp.isdigit() or abs(time.time() - int(stamp)) > tolerance:
        return False
    return hmac.compare_digest(hmac.new(bytes.fromhex(secret), f"{stamp}.".encode() + body, hashlib.sha256).hexdigest(), sig)
