#!/usr/bin/env python3
"""Inference API with receipts, with the usual chat and completion endpoints (docs/29).

    vearl_api.py --config api.json serve
    vearl_api.py --config api.json key create NAME [--rpm 60] [--daily-tokens 1000000]      prints the key ONCE; only its hash is stored
    vearl_api.py --config api.json key list | key revoke ID

It turns texts into token ids and back, checks keys and limits, and drives one or several local engines (`vearl-engine`). Every answer carries a receipt: the commitment to the whole
computation. The state of an answer is always one of
    provisional   one executor computed it; anybody holding the model can check the receipt, nobody has to have done it
    submitted     the same request is a job of the chain (only when the client asks, because the prompt becomes public)
    agreed        the executors drawn by the chain found the same root; it can still be challenged
    settled       the challenge window is over
    failed        the job did not end, or ended on another root: the answer must not be relied on
Texts are never written to disk nor to the logs. Needs `tokenizers` and `jinja2`; everything else is the standard library. Listens on loopback: put a TLS proxy in front.
"""
import argparse
import base64
import collections
import concurrent.futures as cf
import hashlib
import hmac
import http.client
import ipaddress
import json
import math
import os
import re
import secrets
import socket
import sqlite3
import ssl
import struct
import subprocess
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MAX_BODY = 2 << 20
STATES = ("provisional", "submitted", "agreed", "settled", "failed")
REFUSED = {  # what is not done is refused, never ignored in silence: (field, accepted values)
    "n": (None, 1), "best_of": (None, 1), "top_p": (None, 1, 1.0), "presence_penalty": (None, 0, 0.0), "frequency_penalty": (None, 0, 0.0), "logprobs": (None, False), "top_logprobs": (None, 0),
    "logit_bias": (None, {}), "tools": (None, []), "tool_choice": (None, "none", "auto"), "functions": (None, []), "suffix": (None, ""), "echo": (None, False),
    "response_format": (None, {"type": "text"}), "modalities": (None, ["text"]), "store": (None, False),
}


class ApiError(Exception):
    def __init__(self, status, message, code=None, headers=None):
        super().__init__(message)
        self.status, self.code, self.headers = status, code, headers or {}


# ---------------------------------------------------------------- what is kept: keys, counters, receipts (never a text)
class Store:
    def __init__(self, path):
        self.lock = threading.Lock()
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.executescript("""PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS keys(id TEXT PRIMARY KEY, hash TEXT UNIQUE, name TEXT, rpm INTEGER, daily INTEGER, created INTEGER, revoked INTEGER, hook_secret TEXT);
            CREATE TABLE IF NOT EXISTS usage(key TEXT, day INTEGER, requests INTEGER, tokens_in INTEGER, tokens_out INTEGER, PRIMARY KEY(key, day));
            CREATE TABLE IF NOT EXISTS receipts(id TEXT PRIMARY KEY, key TEXT, created INTEGER, model TEXT, state TEXT, receipt TEXT, job TEXT, webhook TEXT, note TEXT);
            CREATE INDEX IF NOT EXISTS open_jobs ON receipts(state);""")
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass

    def run(self, q, *a):
        with self.lock, self.db:
            return self.db.execute(q, a).fetchall()

    def new_key(self, name, rpm, daily):
        key, kid = "vk-" + secrets.token_urlsafe(32), secrets.token_hex(6)
        self.run("INSERT INTO keys VALUES(?,?,?,?,?,?,NULL,?)", kid, hashlib.sha256(key.encode()).hexdigest(), name, rpm, daily, int(time.time()), secrets.token_hex(32))
        return kid, key

    def key(self, key):
        r = self.run("SELECT id,name,rpm,daily,hook_secret FROM keys WHERE hash=? AND revoked IS NULL", hashlib.sha256(key.encode()).hexdigest())
        return dict(zip(("id", "name", "rpm", "daily", "hook_secret"), r[0])) if r else None

    def used_today(self, kid):
        r = self.run("SELECT tokens_in+tokens_out FROM usage WHERE key=? AND day=?", kid, int(time.time()) // 86400)
        return r[0][0] if r else 0

    def count(self, kid, tin, tout):
        self.run("INSERT INTO usage VALUES(?,?,1,?,?) ON CONFLICT(key,day) DO UPDATE SET requests=requests+1,tokens_in=tokens_in+excluded.tokens_in,tokens_out=tokens_out+excluded.tokens_out", kid, int(time.time()) // 86400, tin, tout)


class Limiter:
    """Requests per minute of each key (a bucket that refills), and the tokens of the requests in progress, so that parallel requests cannot go over the daily limit together."""

    def __init__(self, store):
        self.store, self.lock = store, threading.Lock()
        self.bucket, self.held = {}, collections.Counter()

    def take(self, key, tokens):
        with self.lock:
            now = time.monotonic()
            left, at = self.bucket.get(key["id"], (key["rpm"], now))
            left = min(key["rpm"], left + (now - at) * key["rpm"] / 60)
            if left < 1:
                wait = math.ceil((1 - left) * 60 / key["rpm"])
                raise ApiError(429, f"more than {key['rpm']} requests per minute", "rate_limit_exceeded", {"Retry-After": str(wait)})
            if self.store.used_today(key["id"]) + self.held[key["id"]] + tokens > key["daily"]:
                raise ApiError(429, f"this request could go over the limit of {key['daily']} tokens per day of this key", "insufficient_quota")
            self.bucket[key["id"]] = (left - 1, now)
            self.held[key["id"]] += tokens

    def give_back(self, key, tokens):
        with self.lock:
            self.held[key["id"]] -= tokens


# ---------------------------------------------------------------- one model: its texts, its engines
class ModelEntry:
    def __init__(self, name, c):
        from tokenizers import Tokenizer
        self.name, self.c = name, c
        self.tok = Tokenizer.from_file(os.path.join(c["tokenizer"], "tokenizer.json"))
        tc = json.load(open(os.path.join(c["tokenizer"], "tokenizer_config.json"), encoding="utf-8"))
        chat = tc.get("chat_template")
        side = os.path.join(c["tokenizer"], "chat_template.jinja")
        if not chat and os.path.exists(side):
            chat = open(side, encoding="utf-8").read()
        self.chat = None
        if chat:
            from jinja2.sandbox import ImmutableSandboxedEnvironment
            env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
            env.filters["tojson"] = lambda x, **k: json.dumps(x, ensure_ascii=False, **k)

            def refuse(m):
                raise ApiError(400, m)
            env.globals["raise_exception"] = refuse
            self.chat = env.from_string(chat)
        self.stops = [i for i in (self.tok.token_to_id(t) for t in c.get("stop_tokens", ["<|im_end|>", "<|endoftext|>"])) if i is not None]
        self.engines, self.turn = list(c["engines"]), 0
        self.health = self.ask_health()

    def ask_health(self):
        for e in self.engines:
            try:
                h = http.client.HTTPConnection(e, timeout=5)
                h.request("GET", "/health")
                return json.loads(h.getresponse().read())
            except (OSError, ValueError):
                continue
        return None

    def encode_chat(self, messages, options):
        if self.chat is None:
            raise ApiError(400, "this model has no chat format: use /v1/completions")
        clean = []
        if not isinstance(messages, list) or not messages:
            raise ApiError(400, "'messages': a list of messages")
        for m in messages:
            c = m.get("content") if isinstance(m, dict) else None
            if isinstance(c, list):
                if any(p.get("type") != "text" for p in c if isinstance(p, dict)) or not all(isinstance(p, dict) and isinstance(p.get("text"), str) for p in c):
                    raise ApiError(400, "only text is accepted in 'content'")
                c = "".join(p["text"] for p in c)
            if not isinstance(c, str) or m.get("role") not in ("system", "developer", "user", "assistant"):
                raise ApiError(400, "each message needs a 'role' (system, user, assistant) and a text 'content'")
            clean.append({"role": "system" if m["role"] == "developer" else m["role"], "content": c})
        opts = {"enable_thinking": bool(options.get("thinking", False))}
        return self.tok.encode(self.chat.render(messages=clean, add_generation_prompt=True, **opts), add_special_tokens=False).ids

    def sampling(self, body):
        t = body.get("temperature", 0 if self.c.get("greedy_by_default", True) else 1)
        if not isinstance(t, (int, float)) or isinstance(t, bool) or not 0 <= t <= 2:
            raise ApiError(400, "'temperature': 0 to 2")
        if t == 0:
            return None
        seed = body.get("seed")
        seed = secrets.token_bytes(32) if seed is None else hashlib.sha256(f"vearl/api/seed/{seed}".encode()).digest()
        unit = max(1, min(65535, round(t * math.log(2) / (16 * self.c["logit_scale"]))))
        return {"top_k": int(self.c.get("top_k", 64)), "unit": unit, "seed": seed.hex()}

    def open(self, path, body):
        """A request to an engine that has room: (connection, response). Tries the others before the client sees anything."""
        last = "no engine answers"
        self.turn += 1
        data = json.dumps(body)
        for i in range(2 * len(self.engines)):
            e = self.engines[(self.turn + i) % len(self.engines)]
            h = http.client.HTTPConnection(e, timeout=float(self.c.get("timeout", 300)))
            try:
                h.request("POST", path, data, {"Content-Type": "application/json"})
                r = h.getresponse()
                if r.status == 200:
                    return h, r
                last = json.loads(r.read()).get("error", "error")
                h.close()
                if r.status == 400:
                    raise ApiError(400, last)
            except (OSError, ValueError, http.client.HTTPException) as x:
                h.close()
                last = type(x).__name__
            time.sleep(0.2 * i)
        raise ApiError(503, f"the engines are busy or away ({last})", "overloaded", {"Retry-After": "2"})

    def call(self, path, body):
        h, r = self.open(path, body)
        try:
            return json.loads(r.read())
        finally:
            h.close()


class Text:
    """Token ids to text as they come: a character cut between two tokens waits for its end."""

    def __init__(self, tok, stops):
        self.tok, self.stops, self.ids, self.sent, self.full = tok, stops, [], 0, ""

    def add(self, i, last=False):
        self.ids.append(i)
        return self.flush(last)

    def flush(self, last):
        """(new text, a stop string was met)"""
        t = self.tok.decode(self.ids, skip_special_tokens=True)
        for s in self.stops:
            k = t.find(s)
            if k >= 0:
                out, self.sent, self.full = t[self.sent:k], k, t[:k]
                return out, True
        end = len(t)
        if not last:
            while end > 0 and t[end - 1] == "\ufffd":
                end -= 1
            for s in self.stops:  # the beginning of a stop string is not shown before we know
                for n in range(min(len(s) - 1, end), 0, -1):
                    if t[:end].endswith(s[:n]):
                        end -= n
                        break
        out, self.sent, self.full = t[self.sent:max(end, self.sent)], max(end, self.sent), t
        return out, False


# ---------------------------------------------------------------- jobs of the chain
class Chain:
    """Submits the request of an answer as a job (`vearl-cli`) and follows it. The key is a funded wallet of the service: each job is limited by `max_escrow`."""

    def __init__(self, c, store):
        self.c, self.store = c, store
        threading.Thread(target=self.follow, daemon=True).start()

    def cli(self, *a):
        return subprocess.run([self.c["cli"], *a], capture_output=True, text=True, timeout=60)

    def escrow(self, model_id, prompt, new):
        """What to offer for a job, asked BEFORE the answer is computed: 20 % above the least the chain takes, never more than `max_escrow` nor than what the executors have at stake
        (a job that offers more than their stakes waits for others until its deadline)."""
        r = self.cli("infer-quote", self.c["node"], model_id, str(prompt), str(new), str(self.c.get("executions", 2)))
        try:
            q = json.loads(r.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            raise ApiError(502, "the chain does not answer")
        if "error" in q:
            raise ApiError(502, f"the chain does not take this job: {q['error']}")
        if q["floor"] > self.c["max_escrow"]:
            raise ApiError(400, "this request costs more on the chain than this service allows for one job", "settlement_too_expensive")
        if q["floor"] > q["most"]:
            raise ApiError(503, "not enough executors of this model on the chain at the moment", "settlement_unavailable")
        return min(1.2 * q["floor"], self.c["max_escrow"], q["most"])

    def submit(self, model_id, prompt, new, eos, escrow):
        r = self.cli("infer-submit-gen", self.c["node"], self.c["key"], model_id, ",".join(map(str, prompt)), str(new), "-" if eos is None else str(eos), str(self.c.get("executions", 2)), f"{escrow:.8f}")
        job = re.search(r"job_id = ([0-9a-f]{64})", r.stdout)
        if not job or "ok: true" not in r.stdout:
            raise ApiError(502, "the chain did not take the job")
        return job.group(1)

    def state(self, job):
        r = self.cli("infer-json", self.c["node"], job)
        return json.loads(r.stdout.strip().splitlines()[-1])

    def follow(self):
        while True:
            for rid, key, job, state, receipt, hook, created in self.store.run("SELECT id,key,job,state,receipt,webhook,created FROM receipts WHERE state IN ('submitted','agreed') AND job IS NOT NULL"):
                try:
                    s = self.state(job)
                    new, note = state, None
                    if s.get("root") and s["root"] != json.loads(receipt)["root"]:
                        new, note = "failed", "the executors of the chain agreed on another result"
                    elif s["status"] in ("agreed", "settled"):
                        new = s["status"]
                    elif s["status"] in ("failed", "expired", "unknown") and time.time() - created > 120:
                        new, note = "failed", f"the job is {s['status']}"
                    if new != state:
                        self.store.run("UPDATE receipts SET state=?,note=? WHERE id=?", new, note, rid)
                        if hook:
                            secret = self.store.run("SELECT hook_secret FROM keys WHERE id=?", key)
                            threading.Thread(target=send_hook, args=(hook, secret[0][0], {"id": rid, "state": new, "job": job, "note": note}), daemon=True).start()
                except (OSError, ValueError, KeyError, IndexError, subprocess.SubprocessError) as x:
                    print(f"[api] job {job[:12]}: {type(x).__name__}", file=sys.stderr, flush=True)
            time.sleep(self.c.get("poll", 5))


def public_address(host, port):
    """The address to call for a webhook: only a public one, and the one that was checked is the one that is called (a name can change between the two)."""
    for *_, sa in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM):
        ip = ipaddress.ip_address(sa[0])
        if getattr(ip, "ipv4_mapped", None):
            ip = ip.ipv4_mapped
        if not ip.is_global or ip.is_multicast:
            raise ApiError(400, "'webhook' must be a public https address")
        return sa[0]
    raise ApiError(400, "'webhook': unknown host")


def check_hook(url):
    u = urllib.parse.urlsplit(url if isinstance(url, str) else "")
    if u.scheme != "https" or not u.hostname or u.username or len(url) > 500:
        raise ApiError(400, "'webhook' must be a public https address")
    try:
        public_address(u.hostname, u.port or 443)
    except OSError:
        raise ApiError(400, "'webhook': unknown host")
    return url


def signature(secret, stamp, body):
    return hmac.new(bytes.fromhex(secret), f"{stamp}.".encode() + body, hashlib.sha256).hexdigest()


def send_hook(url, secret, event):
    body = json.dumps(event).encode()
    u = urllib.parse.urlsplit(url)
    for wait in (0, 5, 30, 120):
        time.sleep(wait)
        try:
            ip = public_address(u.hostname, u.port or 443)
            stamp = str(int(time.time()))
            s = ssl.create_default_context().wrap_socket(socket.create_connection((ip, u.port or 443), 10), server_hostname=u.hostname)
            h = http.client.HTTPSConnection(u.hostname, u.port or 443, timeout=10)
            h.sock = s
            h.request("POST", (u.path or "/") + ("?" + u.query if u.query else ""), body, {"Content-Type": "application/json", "Vearl-Timestamp": stamp, "Vearl-Signature": signature(secret, stamp, body)})
            ok = h.getresponse().status < 300  # (a redirection is not followed)
            h.close()
            if ok:
                return
        except (OSError, ApiError, http.client.HTTPException):
            continue


# ---------------------------------------------------------------- the service
class Api:
    def __init__(self, c):
        self.c, self.store = c, Store(c.get("database", "api.db"))
        self.limits = Limiter(self.store)
        self.models = {n: ModelEntry(n, m) for n, m in c["models"].items()}
        self.chain = Chain(c["chain"], self.store) if c.get("chain") else None
        self.stats, self.lock = collections.Counter(), threading.Lock()
        self.first = collections.deque(maxlen=2000)
        self.replies = collections.OrderedDict()  # Idempotency-Key -> reply, in memory only

    def note(self, **k):
        with self.lock:
            self.stats.update(k)

    def model(self, body):
        m = self.models.get(body.get("model"))
        if m is None:
            raise ApiError(404, f"unknown model; this service has: {', '.join(self.models)}", "model_not_found")
        return m

    def prepare(self, body, chat):
        for f, ok in REFUSED.items():
            if f in body and body[f] not in ok:
                raise ApiError(400, f"'{f}' = {json.dumps(body[f])[:80]} is not supported by this service", "unsupported_parameter")
        m, ext = self.model(body), body.get("vearl") or {}
        if m.c.get("kind") == "embedding":
            raise ApiError(400, "this model gives embeddings: use /v1/embeddings")
        if not isinstance(ext, dict):
            raise ApiError(400, "'vearl' must be an object")
        if chat:
            ids = m.encode_chat(body.get("messages"), ext)
        else:
            p = body.get("prompt")
            if isinstance(p, str):
                ids = m.tok.encode(p, add_special_tokens=False).ids
            elif isinstance(p, list) and p and all(isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in p):
                ids = p
            else:
                raise ApiError(400, "'prompt': one text or one list of token ids")
        if not ids:
            raise ApiError(400, "the prompt is empty")
        new = body.get("max_completion_tokens", body.get("max_tokens"))
        limit = m.c.get("max_tokens", 8192)
        new = min(512, max(1, limit - len(ids))) if new is None else new
        if not isinstance(new, int) or isinstance(new, bool) or new < 1:
            raise ApiError(400, "'max_tokens': a positive number")
        if len(ids) + new > limit:
            raise ApiError(400, f"{len(ids)} tokens in the prompt and {new} to generate: this model takes {limit} together", "context_length_exceeded")
        stop = body.get("stop") or []
        stop = [stop] if isinstance(stop, str) else stop
        if not isinstance(stop, list) or len(stop) > 4 or not all(isinstance(s, str) and 0 < len(s) <= 100 for s in stop):
            raise ApiError(400, "'stop': at most 4 texts of 100 characters")
        sampling = m.sampling(body)
        settle = ext.get("settle", False)
        if settle:
            if self.chain is None:
                raise ApiError(400, "this service is not connected to the chain", "settlement_unavailable")
            if ext.get("publish_prompt") is not True:
                raise ApiError(400, "a job of the chain is public: its prompt can be read by everybody, for ever. Confirm with \"publish_prompt\": true", "confirmation_required")
            if sampling:
                raise ApiError(400, "only an answer at temperature 0 can be a job of the chain here (the chain chooses its own seed)")
            if stop:
                raise ApiError(400, "'stop' texts cannot be part of a job of the chain")
        hook = check_hook(ext["webhook"]) if ext.get("webhook") else None
        if hook and not settle:
            raise ApiError(400, "'webhook' follows a job of the chain: it goes with \"settle\": true")
        return m, ids, new, stop, sampling, settle, hook

    def run(self, key, body, chat, emit):
        """Computes an answer; `emit(text)` receives it as it comes. Returns everything the reply needs."""
        m, ids, new, stop, sampling, settle, hook = self.prepare(body, chat)
        self.limits.take(key, len(ids) + new)
        t0, out, got, first = time.monotonic(), Text(m.tok, stop), [], None
        try:
            # one eos for a job of the chain; every stop token of the model otherwise
            stops = m.stops[:1] if settle else m.stops
            scope = f"{key['id']}/{body.get('user', '')}"  # beginnings are reused inside one client (and one of its users) only
            q = {"tokens": ids, "max_new": new, "stop": stops, "scope": scope}
            if sampling:
                q["sampling"] = sampling
            escrow = self.chain.escrow((m.health or m.ask_health() or {}).get("model", ""), len(ids), new) if settle else None
            h, r = m.open("/generate", q)
            end = None
            try:
                for line in r:
                    d = json.loads(line)
                    if "error" in d:
                        raise ApiError(502, "the engine stopped before the end", "engine_error")
                    if "t" in d:
                        first = first or time.monotonic() - t0
                        got.append(d["t"])
                        text, cut = out.add(d["t"])
                        if text:
                            emit(text)
                        if cut:
                            end = {"finish": "stop", "receipt": None}
                            break
                    elif d.get("done"):
                        end = d
            finally:
                h.close()
            if end is None:
                raise ApiError(502, "the engine stopped before the end", "engine_error")
            if end["receipt"] is None:  # cut by a stop text: the commitment to the tokens up to there is computed apart
                end["receipt"] = m.call("/verify", {"tokens": ids, "generated": got, "root": "", **({"sampling": sampling} if sampling else {})})["receipt"]
            else:
                text, _ = out.flush(True)
                if text:
                    emit(text)
            rec = dict(end["receipt"])
            if sampling:
                rec["sampling"] = sampling
            rid, state, job = "vr-" + secrets.token_hex(12), "provisional", None
            if settle:
                job = self.chain.submit(rec["model"], ids, new, stops[0] if stops else None, escrow)
                state = "submitted"
            self.store.run("INSERT INTO receipts VALUES(?,?,?,?,?,?,?,?,NULL)", rid, key["id"], int(time.time()), m.name, state, json.dumps(rec), job, hook)
            self.note(answers=1)
            self.first.append(first or 0)
            return {"model": m.name, "text": out.full, "finish": end["finish"], "tokens": got, "in": len(ids), "vearl": {"id": rid, "state": state, "job": job, "receipt": rec, "tokens": got, **({"prompt_token_ids": ids} if (body.get("vearl") or {}).get("return_prompt_tokens") else {})}}
        finally:
            self.limits.give_back(key, len(ids) + new)
            self.store.count(key["id"], len(ids) if got else 0, len(got))
            self.note(requests=1, tokens_in=len(ids) if got else 0, tokens_out=len(got))

    def embed(self, key, body):
        """Each text is one computation with its own receipt; the engine groups those that arrive together."""
        m, x, form, dims = self.model(body), body.get("input"), body.get("encoding_format", "float"), body.get("dimensions")
        if m.c.get("kind") != "embedding":
            raise ApiError(400, "this model generates text: ask an embedding model")
        good = lambda l: isinstance(l, list) and l and all(isinstance(i, int) and not isinstance(i, bool) and i >= 0 for i in l)
        x = [x] if isinstance(x, str) or good(x) else x
        if not isinstance(x, list) or not 0 < len(x) <= 256 or not all((isinstance(t, str) and t) or good(t) for t in x):
            raise ApiError(400, "'input': a text, a list of token ids, or a list of at most 256 of them")
        if form not in ("float", "base64"):
            raise ApiError(400, "'encoding_format': float or base64")
        if dims is not None and (not isinstance(dims, int) or isinstance(dims, bool) or dims < 1):
            raise ApiError(400, "'dimensions': a positive number")
        ids = [m.tok.encode(t, add_special_tokens=True).ids if isinstance(t, str) else t for t in x]
        limit, total = m.c.get("max_tokens", 8192), sum(map(len, ids))
        if max(map(len, ids)) >= limit:
            raise ApiError(400, f"a text is longer than the {limit - 1} tokens this model takes", "context_length_exceeded")
        self.limits.take(key, total)
        done = 0
        try:
            with cf.ThreadPoolExecutor(min(len(ids), int(m.c.get("parallel", 8)))) as pool:
                out = list(pool.map(lambda t: m.call("/embed", {"tokens": t}), ids))
            done = total
        finally:
            self.limits.give_back(key, total)
            self.store.count(key["id"], done, 0)
            self.note(requests=1, tokens_in=done)
        data = []
        for i, o in enumerate(out):
            v = o["embedding"]
            if dims is not None:  # the first values of the vector, back to length 1 (for models trained for it)
                if dims > len(v):
                    raise ApiError(400, f"'dimensions': at most {len(v)}")
                n = math.sqrt(sum(a * a for a in v[:dims])) or 1
                v = [a / n for a in v[:dims]]
            if form == "base64":
                v = base64.b64encode(struct.pack(f"<{len(v)}f", *v)).decode()
            data.append({"object": "embedding", "index": i, "embedding": v, "vearl": {"state": "provisional", "receipt": o["receipt"], **({"prompt_token_ids": ids[i]} if (body.get("vearl") or {}).get("return_prompt_tokens") else {})}})
        return {"object": "list", "model": m.name, "data": data, "usage": {"prompt_tokens": total, "total_tokens": total}}

    def estimate(self, body):
        m, ids, new, *_ = self.prepare(body, "messages" in body)
        p = m.c.get("price")
        cost = None if not p else {"currency": p["currency"], "at_most": round((len(ids) * p["input_per_million"] + new * p["output_per_million"]) / 1e6, 9)}
        return {"model": m.name, "prompt_tokens": len(ids), "max_new_tokens": new, "cost": cost, "note": None if cost else "this service has not set a price"}

    def verify(self, key, body):
        m = self.model(body)
        if m.c.get("kind") == "embedding":
            raise ApiError(400, "to check an embedding, ask for it again (or ask your own engine) and compare the roots")
        ids, gen = body.get("prompt_tokens"), body.get("tokens")
        good = lambda l: isinstance(l, list) and l and all(isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in l)
        if not good(ids) or not good(gen) or not isinstance(body.get("root"), str):
            raise ApiError(400, "'prompt_tokens', 'tokens' (lists of token ids) and 'root' are needed")
        n = len(ids) + len(gen)
        self.limits.take(key, n)
        try:
            r = m.call("/verify", {"tokens": ids, "generated": gen, "root": body["root"], **({"sampling": body["sampling"]} if body.get("sampling") else {})})
        finally:
            self.limits.give_back(key, n)
            self.store.count(key["id"], n, 0)
        return {**r, "note": "computed again by an engine of this service: run your own engine for a check that does not depend on it"}

    def receipt(self, key, rid):
        r = self.store.run("SELECT created,model,state,receipt,job,note FROM receipts WHERE id=? AND key=?", rid, key["id"])
        if not r:
            raise ApiError(404, "unknown receipt")
        c, m, s, rec, job, note = r[0]
        return {"id": rid, "created": c, "model": m, "state": s, "job": job, "receipt": json.loads(rec), "note": note}

    def metrics(self):
        with self.lock:
            s, f = dict(self.stats), sorted(self.first)
        q = lambda p: f[min(len(f) - 1, int(p * len(f)))] if f else 0
        lines = [f"vearl_api_{k}_total {s.get(k, 0)}" for k in ("requests", "answers", "errors", "tokens_in", "tokens_out")]
        lines += [f'vearl_api_first_token_seconds{{quantile="{p}"}} {q(p):.4f}' for p in (0.5, 0.95, 0.99)]
        return "\n".join(lines) + "\n"


def handler(api):
    class H(BaseHTTPRequestHandler):
        server_version, sys_version, protocol_version, timeout = "vearl-api", "", "HTTP/1.1", 30

        def log_message(self, *a):
            pass

        def reply(self, status, v, headers=None, kind="application/json"):
            b = v.encode() if isinstance(v, str) else json.dumps(v, ensure_ascii=False).encode()
            self.send_response(status)
            for k, x in {"Content-Type": kind, "Content-Length": str(len(b)), "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff", **(headers or {})}.items():
                self.send_header(k, x)
            self.end_headers()
            self.wfile.write(b)

        def fail(self, e):
            api.note(errors=1)
            kind = {401: "authentication_error", 404: "not_found_error", 429: "rate_limit_error"}.get(e.status, "invalid_request_error" if e.status < 500 else "server_error")
            self.reply(e.status, {"error": {"message": str(e), "type": kind, "code": e.code, "param": None}}, e.headers)

        def key(self):
            a = self.headers.get("Authorization", "")
            k = api.store.key(a[7:].strip()) if a.startswith("Bearer ") else None
            if k is None:
                raise ApiError(401, "a valid key is needed: Authorization: Bearer vk-...", "invalid_api_key")
            return k

        def do_GET(self):
            try:
                path = self.path.split("?")[0]
                if path == "/healthz":
                    up = {n: m.ask_health() is not None for n, m in api.models.items()}
                    return self.reply(200 if all(up.values()) else 503, {"models": up})
                if path == "/metrics" and self.client_address[0] in ("127.0.0.1", "::1") and not self.headers.get("X-Forwarded-For"):
                    return self.reply(200, api.metrics(), kind="text/plain")
                k = self.key()
                if path == "/v1/models":
                    return self.reply(200, {"object": "list", "data": [{"id": n, "object": "model", "created": 0, "owned_by": "vearl", "vearl": {"model_id": (m.health or {}).get("model"), "max_tokens": m.c.get("max_tokens", 8192), "price": m.c.get("price")}} for n, m in api.models.items()]})
                if path == "/v1/vearl/usage":
                    r = api.store.run("SELECT day,requests,tokens_in,tokens_out FROM usage WHERE key=? ORDER BY day DESC LIMIT 31", k["id"])
                    return self.reply(200, {"daily_limit": k["daily"], "days": [{"date": time.strftime("%Y-%m-%d", time.gmtime(d * 86400)), "requests": n, "tokens_in": i, "tokens_out": o} for d, n, i, o in r]})
                if path == "/v1/vearl/webhook-secret":
                    return self.reply(200, {"secret": k["hook_secret"]})
                if path.startswith("/v1/vearl/receipts/"):
                    return self.reply(200, api.receipt(k, path.rsplit("/", 1)[1]))
                raise ApiError(404, "unknown path")
            except ApiError as e:
                self.fail(e)
            except OSError:
                self.close_connection = True

        def do_POST(self):
            try:
                try:
                    n = int(self.headers.get("Content-Length", ""))
                except ValueError:
                    n = -1
                if not 0 <= n <= MAX_BODY:
                    self.close_connection = True
                    raise ApiError(413 if n > MAX_BODY else 411, "a body of at most 2 MiB with its Content-Length is expected")
                raw = self.rfile.read(n)
                key = self.key()
                try:
                    body = json.loads(raw)
                    assert isinstance(body, dict)
                except (ValueError, AssertionError, RecursionError):
                    raise ApiError(400, "a JSON object is expected")
                path = self.path.split("?")[0]
                if path == "/v1/vearl/estimate":
                    return self.reply(200, api.estimate(body))
                if path == "/v1/vearl/verify":
                    return self.reply(200, api.verify(key, body))
                if path == "/v1/embeddings":
                    return self.reply(200, api.embed(key, body))
                if path in ("/v1/chat/completions", "/v1/completions"):
                    return self.answer(key, body, path.startswith("/v1/chat"), raw)
                raise ApiError(404, "unknown path")
            except ApiError as e:
                self.fail(e)
            except OSError:
                self.close_connection = True
            except Exception as e:  # never the content of a request in the logs
                print(f"[api] internal error: {type(e).__name__} at line {e.__traceback__.tb_lineno}", file=sys.stderr, flush=True)
                try:
                    self.fail(ApiError(500, "internal error"))
                except OSError:
                    pass

        def answer(self, key, body, chat, raw):
            rid, now = ("chatcmpl-" if chat else "cmpl-") + secrets.token_hex(12), int(time.time())
            base = {"id": rid, "created": now, "model": body.get("model")}
            use = lambda r: {"prompt_tokens": r["in"], "completion_tokens": len(r["tokens"]), "total_tokens": r["in"] + len(r["tokens"])}
            if not body.get("stream"):
                ik = self.headers.get("Idempotency-Key")
                slot = (key["id"], self.path, ik, hashlib.sha256(raw).hexdigest()) if ik else None
                if slot:
                    with api.lock:
                        old = api.replies.get(slot)
                        if old is None:
                            api.replies[slot] = old = {"t": time.monotonic(), "done": threading.Event(), "v": None}
                            mine = True
                            while api.replies and (len(api.replies) > 1000 or next(iter(api.replies.values()))["t"] < time.monotonic() - 600):
                                api.replies.popitem(last=False)
                        else:
                            mine = False
                    if not mine:  # the same request again: the same reply, computed (and counted) once
                        old["done"].wait(300)
                        if old["v"] is None:
                            raise ApiError(409, "the first request with this key did not succeed: use another one")
                        return self.reply(200, old["v"], {"Idempotent-Replay": "true"})
                try:
                    r = api.run(key, body, chat, lambda t: None)
                    one = {"index": 0, "finish_reason": r["finish"], "logprobs": None, **({"message": {"role": "assistant", "content": r["text"]}} if chat else {"text": r["text"]})}
                    v = {**base, "object": "chat.completion" if chat else "text_completion", "choices": [one], "usage": use(r), "vearl": r["vearl"]}
                    if slot:
                        old["v"] = v
                finally:
                    if slot:
                        old["done"].set()
                        if old["v"] is None:
                            with api.lock:
                                api.replies.pop(slot, None)
                return self.reply(200, v)
            started = []

            def send(v):
                if not started:
                    started.append(1)
                    self.close_connection = True
                    self.send_response(200)
                    for k, x in {"Content-Type": "text/event-stream; charset=utf-8", "Cache-Control": "no-store", "Connection": "close", "X-Accel-Buffering": "no"}.items():
                        self.send_header(k, x)
                    self.end_headers()
                    if chat:
                        send(piece({"role": "assistant", "content": ""}))
                self.wfile.write(f"data: {v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)}\n\n".encode())
                self.wfile.flush()

            def piece(d, finish=None, **more):
                one = {"index": 0, "finish_reason": finish, **({"delta": d} if chat else {"text": d.get("content", "")})}
                return {**base, "object": "chat.completion.chunk" if chat else "text_completion", "choices": [one], **more}
            try:
                r = api.run(key, body, chat, lambda t: send(piece({"content": t})))
                send(piece({}, r["finish"], vearl=r["vearl"]))
                if (body.get("stream_options") or {}).get("include_usage"):
                    send({**base, "object": "chat.completion.chunk" if chat else "text_completion", "choices": [], "usage": use(r)})
                send("[DONE]")
            except ApiError as e:
                if not started:
                    raise
                api.note(errors=1)
                send({"error": {"message": str(e), "type": "server_error", "code": e.code}})  # and no [DONE]: the answer is not whole
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("serve")
    k = sub.add_parser("key").add_subparsers(dest="what", required=True)
    c = k.add_parser("create")
    c.add_argument("name")
    c.add_argument("--rpm", type=int, default=60)
    c.add_argument("--daily-tokens", type=int, default=1_000_000)
    k.add_parser("list")
    k.add_parser("revoke").add_argument("id")
    a = ap.parse_args()
    conf = json.load(open(a.config, encoding="utf-8"))
    if a.cmd == "key":
        s = Store(conf.get("database", "api.db"))
        if a.what == "create":
            kid, key = s.new_key(a.name, a.rpm, a.daily_tokens)
            print(f"{kid} {a.name}\n{key}\nKeep it: it is not stored and cannot be shown again.")
        elif a.what == "list":
            for r in s.run("SELECT id,name,rpm,daily,created,revoked FROM keys ORDER BY created"):
                print(r[0], r[1], f"{r[2]}/min {r[3]}/day", "revoked" if r[5] else "active")
        else:
            s.run("UPDATE keys SET revoked=? WHERE id=?", int(time.time()), a.id)
        return
    host, port = conf.get("listen", "127.0.0.1:8080").rsplit(":", 1)
    api = Api(conf)
    ThreadingHTTPServer.daemon_threads = True
    ThreadingHTTPServer.request_queue_size = 128
    srv = ThreadingHTTPServer((host, int(port)), handler(api))
    print(f"[api] http://{host}:{srv.server_address[1]} models: {', '.join(api.models)}", file=sys.stderr, flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
