#!/usr/bin/env python3
"""How long a block takes to reach everybody, and how many blocks are lost to it.

    python3 tools/scale_net.py sim [--runs N]                 # model: 10, 100, 1,000 nodes; standard library only, about 40 s
    sudo ip netns exec NS python3 tools/scale_net.py real N   # N real `node` processes on a loopback interface slowed down by netem (see below)

The model follows the node (net.rs): a block is sent to every peer once it is validated, whole or "light" (header and identifiers, every transaction being known already); 6 outgoing connections, 24 incoming at most; the sending of a node shares its upload between
its peers. Latency between two nodes: 10 to 150 ms one way, drawn per connection; upload 10 to 100 Mbit/s; a lost packet costs one round trip more. NOT modelled: attacks, nodes that leave.

Slow network for `real`:  ip netns add NS; ip netns exec NS sh -c "ip link set lo up; tc qdisc add dev lo root netem delay 50ms 20ms loss 1%"
"""
import heapq
import json
import math
import os
import random
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request

T = 10  # seconds between blocks


def graph(n, rng, out=6, cap=24):
    peers, inc = [set() for _ in range(n)], [0] * n
    for a in range(1, n):
        for _ in range(50):
            if len([b for b in peers[a] if b < a]) >= min(out, a):
                break
            b = rng.randrange(a)
            if b not in peers[a] and inc[b] < cap:
                peers[a].add(b), peers[b].add(a)
                inc[b] += 1
    return peers


def spread(n, size, valid, loss, rng, peers, lat, up):
    """Times at which each node has validated a block found by a random one."""
    done, q, seen = [None] * n, [(0.0, rng.randrange(n))], {}
    while q:
        t, a = heapq.heappop(q)
        if done[a] is not None:
            continue
        done[a] = t
        others = [b for b in peers[a] if done[b] is None]
        for b in others:
            l = lat[a, b] if a < b else lat[b, a]
            send = size * 8 * len(others) / up[a]
            rounds = max(1, math.ceil(math.log2(size / 14600 + 1)))  # TCP opens its window from 10 packets
            lost = sum(rng.random() < loss for _ in range(min(200, size // 1460 + 1)))
            at = t + l + max(send, (rounds - 1) * 2 * l) + min(lost, 5) * 2 * l + valid
            if at < seen.get(b, 1e9):
                seen[b] = at
                heapq.heappush(q, (at, b))
    return sorted(x for x in done if x is not None)


def sim(runs):
    rng = random.Random(7)
    print("Block validated by half of the nodes / 99 % of them, in ms; share of the blocks lost because another one was found meanwhile")
    out = {}
    for name, size, valid in (("empty block, whole 44 kB", 44_000, 0.004), ("empty block, light 0.5 kB", 500, 0.004), ("256 transfers, whole 100 kB", 100_000, 0.06), ("256 transfers, light 9 kB", 8_700, 0.06),
                              ("largest block, whole 4 MB", 4_194_304, 0.4), ("largest block, light 9 kB", 8_700, 0.4)):
        for loss in (0.0, 0.02):
            row = []
            for n in (10, 100, 1000):
                half, most, orph = [], [], []
                for _ in range(max(3, runs * 10 // n)):
                    peers = graph(n, rng)
                    lat = {(a, b): rng.uniform(0.01, 0.15) for a in range(n) for b in peers[a] if a < b}
                    up = [rng.choice((10e6, 20e6, 50e6, 100e6)) for _ in range(n)]
                    for _ in range(5):
                        d = spread(n, size, valid, loss, rng, peers, lat, up)
                        half.append(d[len(d) // 2]), most.append(d[int(0.99 * (len(d) - 1))])
                        orph.append(1 - math.exp(-sum(d) / len(d) / T))
                h, m, o = 1000 * statistics.mean(half), 1000 * statistics.mean(most), 100 * statistics.mean(orph)
                out[name, loss, n] = (h, m, o)
                row.append(f"{n:>5} nodes: {h:6.0f} / {m:6.0f} ms, {o:4.1f} %")
            print(f"  {name:28} loss {100 * loss:.0f} %   " + "   ".join(row))
    assert out["empty block, light 0.5 kB", 0.0, 1000][2] < out["empty block, whole 44 kB", 0.0, 1000][2]
    print("(blocks of 10 s; the lost share is for equal miners. A model: see `real` for a check with real nodes.)")


def real(n):
    B = os.environ.get("B", "target/release")
    d = tempfile.mkdtemp(prefix="vearl-scale-")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from netlab import addr
    g = json.loads(subprocess.run([f"{B}/vearl-genesis", "--network", "scale", "--faucet", addr(7), "--retarget", "Fixed", "--target-divisor", os.environ.get("DIV", "3000"), "--alloc", f"{addr(1)}=1000"], capture_output=True, text=True).stdout)
    json.dump(g, open(f"{d}/g.json", "w"))
    rng, ps = random.Random(3), []
    try:
        for i in range(n):
            cmd = [f"{B}/node", "--genesis", f"{d}/g.json", "--listen", f"127.0.0.1:{21000 + i}", "--api", f"127.0.0.1:{22000 + i}", "--data-dir", f"{d}/{i}"]
            if i % max(1, n // 4) == 1:
                cmd += ["--mine-seed", str(1 + i % 6), "--insecure-devnet-keys"]
            for p in rng.sample(range(i), min(i, 4)):
                cmd += ["--peer", f"127.0.0.1:{21000 + p}"]
            ps.append(subprocess.Popen(cmd, stdout=open(f"{d}/{i}.log", "w"), stderr=subprocess.STDOUT))
            time.sleep(0.05)
        heights, first, t0 = {}, {}, time.time()
        secs = int(os.environ.get("SECS", "60"))
        from concurrent.futures import ThreadPoolExecutor

        def look(i):
            try:
                return i, json.load(urllib.request.urlopen(f"http://127.0.0.1:{22000 + i}/api/status", timeout=8)), time.time()
            except Exception:
                return i, None, time.time()
        with ThreadPoolExecutor(n) as pool:
            while time.time() - t0 < secs:
                for i, s, t in pool.map(look, range(n)):
                    if s:
                        h, last = s["height"], heights.get(i, s["height"])
                        for x in range(last + 1, h + 1):
                            first.setdefault(x, {})[i] = t
                        heights[i] = h
        lag = [sorted(t - min(v.values()) for t in v.values()) for v in first.values() if len(v) == n]
        re = sum(open(f"{d}/{i}.log").read().count("reorganisation") for i in range(n))
        print(json.dumps({"nodes": n, "answering": len(heights), "heights": [min(heights.values()), max(heights.values())], "blocks_seen_by_all": len(lag), "reorganisations_all_nodes": re,
                          "half_ms": round(1000 * statistics.mean(l[n // 2] for l in lag)) if lag else None, "last_ms": round(1000 * statistics.mean(l[-1] for l in lag)) if lag else None}))
    finally:
        for p in ps:
            p.terminate()


if __name__ == "__main__":
    if sys.argv[1:2] == ["real"]:
        real(int(sys.argv[2]))
    else:
        sim(int(sys.argv[sys.argv.index("--runs") + 1]) if "--runs" in sys.argv else 20)
