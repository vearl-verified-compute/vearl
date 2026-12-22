#!/usr/bin/env python3
"""The whole path on a private network of this machine: a client asks the API for an answer with `settle`, two executors compute it again blindly, the chain settles it, the receipt follows.

    B=target/release python e2e_settle.py MODEL.vmodel TOKENIZER_DIR [GENESIS_ENTRY.json]

Starts 3 real nodes (2 executors that hold the model, 1 miner), an engine and the API; stops them all at the end. A model of 4B needs a 24 GB card (three copies of the weights).
SECOND=away: the second executor is a node of another machine, started by hand with `<folder>/genesis.json`, `--mine-seed 2 --insecure-devnet-keys --worker --infer-model MODEL --peer ...:9703`.
Public test keys, a chain that nobody else has: nothing here can touch a real network."""
import json, os, signal, subprocess, sys, tempfile, time, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE + "/../vearl-core/tools")
from netlab import addr

B = os.environ["B"]
model, tok = sys.argv[1:3]
d = tempfile.mkdtemp(prefix="vearl-settle-")
ps = []


def start(name, *cmd):
    p = subprocess.Popen(cmd, stdout=open(f"{d}/{name}.log", "w"), stderr=subprocess.STDOUT, env=dict(os.environ, VEARL_TEST_FLAGS="1"))
    ps.append(p)
    return p


def cli(*a):
    return subprocess.run([f"{B}/vearl-cli", *a], capture_output=True, text=True).stdout


def until(what, secs, f):
    t = time.time()
    while time.time() - t < secs:
        try:
            v = f()
        except Exception:
            v = None
        if v:
            print(f"  {what}: {time.time() - t:.1f} s", flush=True)
            return v
        time.sleep(0.3)
    raise SystemExit(f"timeout: {what}\n" + "\n".join(f"--- {f}\n" + open(f"{d}/{f}").read()[-1500:] for f in sorted(os.listdir(d)) if f.endswith(".log")))


def api(path, body=None, method=None):
    r = urllib.request.Request("http://127.0.0.1:8780" + path, None if body is None else json.dumps(body).encode(), {"Authorization": "Bearer " + key, "Content-Type": "application/json"}, method=method)
    return json.load(urllib.request.urlopen(r, timeout=120))


try:
    entry = sys.argv[3] if len(sys.argv) > 3 else f"{d}/entry.json"
    if len(sys.argv) <= 3:
        subprocess.run([f"{B}/vearl-infermodel", "genesis-entry", model, entry], check=True)
    g = json.loads(subprocess.run([f"{B}/vearl-genesis", "--network", "settle", "--faucet", addr(7), "--retarget", "AsertRelative", "--target-divisor", os.environ.get("DIV", "20000"), "--model-entry", entry,
                                   *sum((["--alloc", f"{addr(s)}=200000"] for s in (1, 2, 3, 4)), [])], capture_output=True, text=True, check=True).stdout)
    g["timing"] = {"challenge_secs": 60, "serve_secs": 15}
    json.dump(g, open(f"{d}/genesis.json", "w"))
    node = lambda i, *x: start(f"node{i}", f"{B}/node", "--genesis", f"{d}/genesis.json", "--listen", f"127.0.0.1:{9700 + i}", "--data-dir", f"{d}/{i}", "--mine-seed", str(i), "--insecure-devnet-keys", *x)
    node(3, "--api", "127.0.0.1:9790")
    away = os.environ.get("SECOND") == "away"
    if away:
        print("genesis:", f"{d}/genesis.json", flush=True)
    for i in (1,) if away else (1, 2):
        node(i, "--worker", "--infer-model", model, "--peer", "127.0.0.1:9703")
    start("engine", f"{B}/vearl-engine", model, "--listen", "127.0.0.1:8790", "--active", "2", "--max-tokens", "2048")
    json.dump({"listen": "127.0.0.1:8780", "database": f"{d}/api.db", "chain": {"cli": f"{B}/vearl-cli", "node": "127.0.0.1:9703", "key": "seed:4", "max_escrow": 50, "poll": 1},
               "models": {"m": {"engines": ["127.0.0.1:8790"], "tokenizer": tok, "stop_tokens": ["<|im_end|>", "<|endoftext|>"], "logit_scale": 0.0016693, "max_tokens": 2048}}}, open(f"{d}/api.json", "w"))
    A = [sys.executable, f"{HERE}/vearl_api.py", "--config", f"{d}/api.json"]
    key = subprocess.run([*A, "key", "create", "e2e"], capture_output=True, text=True, check=True).stdout.split()
    key = next(w for w in key if w.startswith("vk") or len(w) > 30)
    until("the engine is ready", 240, lambda: json.load(urllib.request.urlopen("http://127.0.0.1:8790/health", timeout=2)))
    start("api", *A, "serve")
    mid = until("the API is ready", 60, lambda: api("/v1/models")["data"])[0]
    ask = lambda: api("/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": "In one sentence: why is the sky blue? /no_think"}], "max_tokens": 48, "vearl": {"settle": True, "publish_prompt": True}})
    # refused as long as the two executors have not deposited their stakes for this model
    r = until("the chain takes the job (two executors have declared the model)", 300, ask)
    t = time.time()
    print(f"answer: {r['choices'][0]['message']['content'][:160]!r}\n  {json.dumps(r['vearl'])[:400]}", flush=True)
    rid = r["vearl"]["id"]
    seen, raw = [], []

    def state():
        c = cli("infer-json", "127.0.0.1:9703", r["vearl"]["job"]).strip()
        if c not in raw:
            raw.append(c)
            print(f"  {time.time() - t:6.1f} s  height {json.load(urllib.request.urlopen('http://127.0.0.1:9790/api/status', timeout=5))['height']}  chain: {json.loads(c)["status"]}", flush=True)
        s = api(f"/v1/vearl/receipts/{rid}")
        if s["state"] not in seen:
            seen.append(s["state"])
            print(f"  {time.time() - t:6.1f} s  {s['state']}", flush=True)
        if s["state"] == "failed":
            raise SystemExit(f"failed: {s}")
        return s["state"] == "settled" and s
    s = until("settled", int(os.environ.get("LIMIT", "900")), state)
    print(json.dumps(s, indent=1)[:900])
    print("OK")
finally:
    for p in reversed(ps):
        p.send_signal(signal.SIGTERM)
    time.sleep(1)
    for p in ps:
        p.poll() is None and p.kill()
    print("logs in", d)
