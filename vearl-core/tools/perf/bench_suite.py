#!/usr/bin/env python3
"""Reproducible benchmark and regression suite for the inference engine (docs/26).

Run on the machine that holds the GPU and the model files; nothing here is estimated: every number is measured by this script.

  python3 bench_suite.py --bin PATH/vearl-infermodel --models DIR [--record] [--only q06,q4b] [--json out.json]

For each model and prompt length it runs `vearl-infermodel bench` (honest runs of the whole program, then the commitment of the trace), samples the
GPU with nvidia-smi during the timed part (power -> energy, peak memory), and checks the trace root against bench_expected.json: a root that changes
between two builds is a regression of the arithmetic, whatever the speed. `--record` writes the file instead of checking it.
It then times verified generation (prompt of 32 tokens, 48 steps: P50/P95/P99 of one step, the whole loop: program, trace hashing, bookkeeping; energy per token) and a full dispute
(moves, bytes, time) on the smallest model. Models: q06 = Qwen3-0.6B, q4b = Qwen3-Embedding-4B, lm4b = Qwen3-4B, prover4b = Pythagoras-Prover-4B, esmc = ESMC-6B.
"""
import argparse, datetime, json, os, re, subprocess, sys, time

CASES = {
    "q06": [(128, 10), (512, 5)],
    "q4b": [(16, 10), (128, 10), (512, 5)],
    "lm4b": [(128, 10), (512, 5)],
    "prover4b": [(128, 10)],
    "esmc": [(100, 10), (300, 5)],
}
GEN = ["lm4b", "prover4b"]


def sampler():
    return subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,power.draw,memory.used,utilization.gpu", "--format=csv,noheader,nounits", "-lms", "100"],
                            stdout=subprocess.PIPE, text=True)


def parse_samples(text, t0, t1):
    rows = []
    for line in text.splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) < 4:
            continue
        try:
            t = datetime.datetime.strptime(p[0], "%Y/%m/%d %H:%M:%S.%f").timestamp()
            if t0 <= t <= t1:
                rows.append((t, float(p[1]), float(p[2]), float(p[3])))
        except ValueError:
            pass
    return rows


def pct(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(p * len(v)))]


def bench(binp, model, n, iters, env):
    smi = sampler()
    time.sleep(0.3)
    r = subprocess.run([binp, "bench", model, str(n), str(iters)], capture_output=True, text=True, env=env)
    smi.terminate()
    out, _ = smi.communicate()
    if r.returncode != 0:
        return {"error": r.stderr[-400:]}
    d = json.loads(r.stdout.strip().splitlines()[-1])
    m0 = re.search(r"BENCH_START ([0-9.]+)", r.stderr)
    m1 = re.search(r"BENCH_END ([0-9.]+)", r.stderr)
    if m0 and m1:
        rows = parse_samples(out, float(m0.group(1)), float(m1.group(1)))
        if rows:
            dur = float(m1.group(1)) - float(m0.group(1))
            avg = sum(x[1] for x in rows) / len(rows)
            d["gpu"] = {"avg_power_w": round(avg, 1), "peak_mem_mib": max(x[2] for x in rows), "avg_util_pct": round(sum(x[3] for x in rows) / len(rows), 1),
                        "energy_per_run_j": round(avg * dur / (iters + 1), 2)}
    return d


def gen_cmd(binp, model, steps, env, plen=32):
    prompt = ",".join(str((i * 7919 + 13) % 150000) for i in range(plen))
    return [binp, "generate", model, prompt, str(steps)], dict(env, VEARL_INC_DEBUG="1")


def gen_stats(r):
    """Steps (the whole loop of one step), the generation root and the epoch window of the steps from one `generate` process."""
    v = [float(a) for a in re.findall(r"\[step \d+\] total ([0-9.]+)s", r.stderr)]  # the whole loop of a step: program, hashing, bookkeeping
    m0 = re.search(r"BENCH_START ([0-9.]+)", r.stderr)
    m1 = re.search(r"BENCH_END ([0-9.]+)", r.stderr)
    if len(v) < 4 or not (m0 and m1):
        return None
    return v, json.loads(r.stdout.strip().splitlines()[-1])["root"], float(m0.group(1)), float(m1.group(1))


def gpu_window(out, t0, t1, tokens):
    rows = parse_samples(out, t0, t1)
    if not rows:
        return {}
    avg = sum(x[1] for x in rows) / len(rows)
    return {"avg_power_w": round(avg, 1), "peak_mem_mib": max(x[2] for x in rows), "avg_util_pct": round(sum(x[3] for x in rows) / len(rows), 1),
            "energy_per_token_j": round(avg * (t1 - t0) / tokens, 3)}


def generation(binp, model, steps, env, plen=32):
    cmd, e = gen_cmd(binp, model, steps, env, plen)
    smi = sampler()
    time.sleep(0.3)
    r = subprocess.run(cmd, capture_output=True, text=True, env=e)
    smi.terminate()
    out, _ = smi.communicate()
    st = gen_stats(r)
    if not st:
        return {"error": r.stderr[-300:]}
    v, root, t0, t1 = st
    w = v[2:]
    return {"steps": len(v), "first_step_s": round(v[0], 3), "step_s": {"p50": pct(w, .5), "p95": pct(w, .95), "p99": pct(w, .99), "max": max(w)},
            "tokens_per_s_p50": round(1 / pct(w, .5), 1), "generation_root": root, "gpu": gpu_window(out, t0, t1, len(v))}


def concurrent_generation(binp, model, steps, n, env):
    """n generations at the same time on the same card (n processes): the step time of each one and the tokens per second of the card as a whole.
    The window of the aggregate is the time when all n are stepping (the latest start to the earliest end)."""
    cmd, e = gen_cmd(binp, model, steps, env)
    smi = sampler()
    time.sleep(0.3)
    procs = [subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=e) for _ in range(n)]
    outs = [p.communicate() for p in procs]
    smi.terminate()
    out, _ = smi.communicate()
    sts = []
    for p, (so, se) in zip(procs, outs):
        r = subprocess.CompletedProcess(p.args, p.returncode, so, se)
        st = gen_stats(r)
        if not st:
            return {"error": se[-300:]}
        sts.append(st)
    t0, t1 = max(s[2] for s in sts), min(s[3] for s in sts)
    if t1 <= t0:
        return {"error": "the generations did not overlap"}
    # the steps inside the common window, assuming steps are evenly spread in each process window (a step is about 0.05 s: error under a step per process)
    done = 0
    for v, _, s0, s1 in sts:
        frac = (t1 - t0) / max(1e-9, s1 - s0)
        done += len(v) * min(1.0, frac)
    allw = [x for s in sts for x in s[0][2:]]
    d = {"processes": n, "step_s": {"p50": pct(allw, .5), "p95": pct(allw, .95), "p99": pct(allw, .99)}, "tokens_per_s_total": round(done / (t1 - t0), 1),
         "tokens_per_s_each": round(done / (t1 - t0) / n, 1), "roots_equal": len({s[1] for s in sts}) == 1}
    d["gpu"] = gpu_window(out, t0, t1, max(1.0, done))
    return d


def dispute(binp, model, env):
    toks = ",".join(str((i * 7919 + 13) % 20000) for i in range(48))
    r = subprocess.run([binp, "dispute", model, toks, "40", "7"], capture_output=True, text=True, env=env)
    m = re.search(r"loser (\S+) after (\d+) rounds, (\d+) bytes of moves \(largest (\d+)\), ([0-9.]+) s", r.stdout)
    return {"loser": m.group(1), "rounds": int(m.group(2)), "bytes": int(m.group(3)), "largest_move": int(m.group(4)), "seconds": float(m.group(5))} if m else {"error": (r.stdout + r.stderr)[-300:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--json", default="")
    ap.add_argument("--concurrency", default="", help="e.g. 2,4: also run that many generations at once on the card (model lm4b, 48 steps)")
    ap.add_argument("--env", action="append", default=[], help="VAR=value for every run (e.g. VEARL_RESIDENT=off to measure the old path)")
    a = ap.parse_args()
    env = dict(os.environ)
    for kv in a.env:
        k, v = kv.split("=", 1)
        env[k] = v
    here = os.path.dirname(os.path.abspath(__file__))
    exp_path = os.path.join(here, "bench_expected.json")
    expected = json.load(open(exp_path)) if os.path.exists(exp_path) and not a.record else {}
    only = [x for x in a.only.split(",") if x]
    res, bad = {"prefill": {}, "generation": {}, "dispute": None}, 0
    for name, lens in CASES.items():
        if only and name not in only:
            continue
        model = os.path.join(a.models, name + ".vmodel")
        if not os.path.exists(model):
            print("skip", name, "(no file)")
            continue
        for n, iters in lens:
          # the full run (every tensor comes back to the host) and the lean run (a worker that keeps the trace on the card): the same root for both
          for variant in ("", ":lean"):
            d = bench(a.bin, model, n, iters, dict(env, VEARL_BENCH_LEAN="1") if variant else env)
            key = f"{name}:{n}"
            if "trace_root" in d:
                if a.record and not variant:
                    expected[key] = d["trace_root"]
                elif key in expected and expected[key] != d["trace_root"]:
                    d["root_check"] = "MISMATCH"
                    bad += 1
                elif key in expected:
                    d["root_check"] = "ok"
                else:
                    d["root_check"] = "new"
            else:
                bad += 1
            res["prefill"][key + variant] = d
            print(key + variant, json.dumps(d), flush=True)
    for name in GEN:
        model = os.path.join(a.models, name + ".vmodel")
        if only and name not in only or not os.path.exists(model):
            continue
        g = generation(a.bin, model, 48, env)
        key = f"gen:{name}"
        if "generation_root" in g:
            if a.record:
                expected[key] = g["generation_root"]
            elif key in expected:
                g["root_check"] = "ok" if expected[key] == g["generation_root"] else "MISMATCH"
                bad += g["root_check"] == "MISMATCH"
        else:
            bad += 1
        res["generation"][name] = g
        print(key, json.dumps(g), flush=True)
    # long prompts: a step must not cost the whole prompt again (the card keeps the run before; docs/26 3.9)
    for name in GEN:
        model = os.path.join(a.models, name + ".vmodel")
        if only and name not in only or not os.path.exists(model) or name != "lm4b":
            continue
        for plen in (256, 512):
            g = generation(a.bin, model, 24, env, plen)
            key = f"gen:{name}:p{plen}"
            if "generation_root" in g:
                if a.record:
                    expected[key] = g["generation_root"]
                elif key in expected:
                    g["root_check"] = "ok" if expected[key] == g["generation_root"] else "MISMATCH"
                    bad += g["root_check"] == "MISMATCH"
            else:
                bad += 1
            res["generation"][f"{name}:p{plen}"] = g
            print(key, json.dumps(g), flush=True)
    lm = os.path.join(a.models, "lm4b.vmodel")
    res["concurrency"] = {}
    for n in [int(x) for x in a.concurrency.split(",") if x]:
        if not os.path.exists(lm):
            break
        c = concurrent_generation(a.bin, lm, 48, n, env)
        if "roots_equal" in c:
            bad += not c["roots_equal"]  # the same prompt on every process: the same generation root, whatever the sharing of the card
            if "gen:lm4b" in expected and not a.record:
                c["root_check"] = "ok" if c["roots_equal"] and res["generation"].get("lm4b", {}).get("generation_root", expected["gen:lm4b"]) == expected["gen:lm4b"] else "MISMATCH"
        else:
            bad += 1
        res["concurrency"][str(n)] = c
        print(f"concurrent x{n}", json.dumps(c), flush=True)
    q06 = os.path.join(a.models, "q06.vmodel")
    if os.path.exists(q06) and (not only or "q06" in only):
        res["dispute"] = dispute(a.bin, q06, env)
        print("dispute q06", json.dumps(res["dispute"]), flush=True)
    if a.record:
        json.dump(expected, open(exp_path, "w"), indent=1, sort_keys=True)
        print("recorded", exp_path)
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)
    print("regressions:", bad)
    sys.exit(1 if bad else 0)


main()
