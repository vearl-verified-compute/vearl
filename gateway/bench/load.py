#!/usr/bin/env python3
"""Load test of the API: `load.py URL KEYFILE MODEL [--clients 1,8,32] [--prompt 512] [--new 128] [--rounds 2]`. Every client sends a DIFFERENT prompt (nothing is shared between them, so that the
reuse of common beginnings does not make the figures better than they are) and streams its answer. Prints one line of JSON per number of clients. Standard library only."""
import argparse
import http.client
import json
import random
import subprocess
import threading
import time
import urllib.parse

a = argparse.ArgumentParser()
a.add_argument("url"), a.add_argument("keyfile"), a.add_argument("model")
a.add_argument("--clients", default="1,8,32"), a.add_argument("--prompt", type=int, default=512), a.add_argument("--new", type=int, default=128), a.add_argument("--rounds", type=int, default=2)
a = a.parse_args()
u, key = urllib.parse.urlsplit(a.url), open(a.keyfile).read().strip()


def one(seed, out):
    r = random.Random(seed)
    body = {"model": a.model, "prompt": [r.randrange(1000, 100000) for _ in range(a.prompt)], "max_tokens": a.new, "stream": True}
    t0, first, last, gaps, end = time.perf_counter(), None, None, [], None
    try:
        h = http.client.HTTPConnection(u.hostname, u.port, timeout=300)
        h.request("POST", "/v1/completions", json.dumps(body), {"Authorization": "Bearer " + key})
        s = h.getresponse()
        if s.status != 200:
            return out.append({"error": s.status})
        for l in s:
            if l.startswith(b"data: {"):
                now, d = time.perf_counter(), json.loads(l[6:])
                if "error" in d:
                    return out.append({"error": d["error"]["message"]})
                if d["choices"] and d["choices"][0]["finish_reason"]:
                    end = d
                elif first is None:
                    first = last = now
                else:
                    gaps.append(now - last)
                    last = now
        out.append({"ttft": first - t0, "total": time.perf_counter() - t0, "gaps": gaps, "tokens": len(end["vearl"]["tokens"])})
    except Exception as e:
        out.append({"error": type(e).__name__})


def q(v, p):
    v = sorted(v)
    return round(1000 * v[min(len(v) - 1, int(p * len(v)))], 1) if v else None


def power(stop, w):
    while not stop.is_set():
        try:
            w.append([float(x) for x in subprocess.run(["nvidia-smi", "--query-gpu=power.draw,memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout.split("\n")[0].split(",")])
        except Exception:
            return
        stop.wait(0.2)


for n in map(int, a.clients.split(",")):
    out, stop, w = [], threading.Event(), []
    m = threading.Thread(target=power, args=(stop, w))
    m.start()
    t = time.perf_counter()

    def client(i):
        for k in range(a.rounds):
            one(f"{n}/{i}/{k}/{time.time()}", out)
    ts = [threading.Thread(target=client, args=(i,)) for i in range(n)]
    [x.start() for x in ts], [x.join() for x in ts]
    dt = time.perf_counter() - t
    stop.set(), m.join()
    ok = [o for o in out if "error" not in o]
    tok = sum(o["tokens"] for o in ok)
    watts = sum(x[0] for x in w) / len(w) if w else None
    print(json.dumps({"clients": n, "answers": len(ok), "errors": [o["error"] for o in out if "error" in o][:3], "prompt": a.prompt, "new": a.new, "tokens_per_s": round(tok / dt, 1),
                      "ttft_ms": {p: q([o["ttft"] for o in ok], v) for p, v in (("p50", .5), ("p95", .95), ("p99", .99))}, "between_pieces_ms": {p: q([g for o in ok for g in o["gaps"]], v) for p, v in (("p50", .5), ("p95", .95), ("p99", .99))},
                      "answer_ms": {p: q([o["total"] for o in ok], v) for p, v in (("p50", .5), ("p95", .95))}, "watts": watts and round(watts), "joules_per_token": watts and round(watts * dt / max(1, tok), 2), "card_mib": w and max(x[1] for x in w)}), flush=True)
