#!/usr/bin/env python3
"""Attacks on the verification of large-model jobs (docs/24, docs/28), in figures. Standard library only; fixed seed; about 20 s.

    python3 tools/adversary_sim.py [default|draw|watch|stamps|all] [--runs N]

A. `default` : an executor that cheats and controls a share p of the mining power never lets the answer of its opponent enter a block, until the opponent has lost "by default".
               It builds a private branch that starts with its own move, and publishes it when the branch holds the Close transaction and has more work than the public one.
B. `draw`    : the k executors of a job are drawn by stake; probability that all of them belong to one owner of a share s of the stake, when this owner may also throw away the block
               that draws them (share p of the mining power) to be drawn again.
C. `watch`   : how often agreed results must be computed again by somebody honest for a lie to cost more than it brings.
D. `stamps`  : a miner that dates its blocks as far ahead as the rules allow.

MODELS, not proofs: exponential solve times, no latency (favours the defender a little), no MESS (it would only slow the attacker down), an attacker that never makes a mistake.
"""
import random
import sys

T = 10            # seconds per block (state.rs)
MAX_FUTURE = 60   # a block may be dated that far ahead (chain.rs)


def default_once(p, blocks, secs, rng, give_up=8):
    """One attempt. The private branch starts with the attacker's move (1 block). Needed: `blocks` more blocks, then the one that holds Close, dated `secs` after the move:
    the date can be MAX_FUTURE ahead of the clock, and the move's own date can be the parent's, so `secs - MAX_FUTURE` of real time."""
    t, mine, theirs = 0.0, 1, 0
    while True:
        t += rng.expovariate(1 / T)
        if rng.random() < p:
            mine += 1
        else:
            theirs += 1
        if mine >= blocks + 2 and t >= secs - MAX_FUTURE and mine > theirs:
            return True
        if theirs - mine >= give_up:
            return False


def attempts(p, blocks, secs, runs, rng):
    return sum(default_once(p, blocks, secs, rng) for _ in range(runs)) / runs


def part_default(runs, rng):
    print("A. Winning a dispute by keeping the opponent's answer out of the chain (moves of 120 s, 25 answers in a dispute of a 4B model)")
    print(f"   {'share of mining':>16} | " + " | ".join(f"{b:>2} blocks: one answer, dispute" for b in (3, 12, 18, 30)))
    res = {}
    for p in (0.05, 0.10, 0.20, 0.30, 0.40):
        row = []
        for b in (3, 12, 18, 30):
            q = attempts(p, b, max(120, b * T), runs, rng)
            res[p, b] = q
            row.append(f"{100 * q:>17.3f} % {100 * (1 - (1 - q) ** 25):>7.2f} %")
        print(f"   {100 * p:>14.0f} % | " + " | ".join(row))
    n = max(2000, runs // 4)
    for p in (0.10, 0.20, 0.30, 0.40, 0.45):
        c = sum(clock_dispute(p, rng) for _ in range(n)) / n
        res["clock", p] = c
        print(f"   one clock of 180 blocks for the whole dispute (version 2), {100 * p:.0f} % of the mining: {100 * c:.2f} % of the disputes ({n} played)")
    print(f"   ({runs} attempts per figure: 0.000 % means fewer than about {300 / runs:.3f} %)")
    return res


def clock_dispute(p, rng, answers=25, clock=180, floor=12, secs=120):
    """A whole dispute with the clock of version 2 (inferjob.rs). For every answer the attacker starts a private branch; it wins if the branch holds more blocks than the time left of its
    opponent, and otherwise publishes it just before it is caught up, to burn as much of that time as it can."""
    spent = 0
    for _ in range(answers):
        left = max(clock - spent, floor)
        mine, theirs, burnt, t = 1, 0, 1, 0.0
        while mine > theirs:
            burnt = mine
            if mine >= left + 2 and t >= secs - MAX_FUTURE:
                return True
            t += rng.expovariate(1 / T)
            if rng.random() < p:
                mine += 1
            else:
                theirs += 1
        spent += burnt
    return False


def stamps(p, policy, n, rng):
    """Share of the blocks of a miner that dates each of its blocks MAX_FUTURE ahead. `stop` = the honest nodes stopped until the next date was 5 s inside the limit (before 2026-12-22);
    `hold` = they go on, and publish what they find 2 s inside the limit. The attacker publishes at the limit itself."""
    t, tip, mine, total = 0.0, 0.0, 0, 0
    while total < n:
        # when each side can publish its next block, dated one second after the last one at least
        free_h = tip + 1 - (MAX_FUTURE - (5 if policy == "stop" else 2))
        free_a = tip + 1 - MAX_FUTURE
        a = max(t + rng.expovariate(p / T), free_a)
        h = max(t, free_h) + rng.expovariate((1 - p) / T) if policy == "stop" else max(t + rng.expovariate((1 - p) / T), free_h)
        t = min(a, h)
        tip = t + MAX_FUTURE if a < h else max(t, tip + 1)
        mine += a < h
        total += 1
    return mine / total


def part_stamps(runs, rng):
    print("D. Share of the blocks (and of the rewards) of a miner that dates its blocks one minute ahead")
    res = {}
    for p in (0.10, 0.20, 0.30, 0.40, 0.45):
        old, new = stamps(p, "stop", runs * 5, rng), stamps(p, "hold", runs * 5, rng)
        res[p] = (old, new)
        print(f"   {100 * p:.0f} % of the mining power: {100 * old:.1f} % of the blocks before the fix, {100 * new:.1f} % after")
    return res


def drawn(stakes, k, rng):
    c, out = list(stakes), []
    for _ in range(k):
        x = rng.random() * sum(s for s, _ in c)
        for i, (s, bad) in enumerate(c):
            x -= s
            if x < 0:
                break
        out.append(c.pop(i)[1])
    return all(out)


def part_draw(runs, rng):
    print("B. All the executors of a job belong to the attacker (100 holders; the attacker splits its stake in many small ones, which is its best choice)")
    res = {}
    for k in (2, 3):
        for s in (0.05, 0.10, 0.20, 0.33):
            n = 100
            stakes = [((1 - s) / 60, False)] * 60 + [(s / (n - 60), True)] * (n - 60)
            c = sum(drawn(stakes, k, rng) for _ in range(runs)) / runs
            row = [c / (1 - p * (1 - c)) for p in (0, 0.1, 0.3)]  # each block the attacker finds and throws away gives one more draw
            res[k, s] = row
            print(f"   k = {k}, {100 * s:>3.0f} % of the stake: {100 * c:6.3f} %  (s^k = {100 * s**k:.3f} %); throwing blocks away with 10 % of the mining: {100 * row[1]:.3f} %, with 30 %: {100 * row[2]:.3f} %")
    return res


def part_watch():
    print("C. Share of the agreed results that somebody honest must compute again, so that a lie loses money on average")
    print("   (a lie found loses the stake of the k executors, a lie not found brings G; stake per executor = the escrow E, the rule of the chain)")
    res = {}
    for g in (1, 10, 100, 1000):
        r = [g / (g + k) for k in (2, 3)]
        res[g] = r
        print(f"   gain {g:>4} E: k = 2: {100 * r[0]:5.1f} %   k = 3: {100 * r[1]:5.1f} %")
    print("   A client whose loss can be many times the escrow must not count on the watchers: it computes the answer again itself, or waits for `settled` with a larger escrow.")
    return res


def main():
    runs = int(sys.argv[sys.argv.index("--runs") + 1]) if "--runs" in sys.argv else 20000
    what = next((a for a in sys.argv[1:] if a in ("default", "draw", "watch", "stamps")), "all")
    rng = random.Random(20270112)
    if what in ("default", "all"):
        r = part_default(runs, rng)
        assert r[0.30, 18] < r[0.30, 3], "a longer window must help"
        assert r["clock", 0.30] < 0.005 < r[0.10, 3] * 25
    if what in ("draw", "all"):
        r = part_draw(max(2000, runs), rng)
        assert abs(r[2, 0.33][0] - 0.33**2) < 0.02
    if what in ("stamps", "all"):
        r = part_stamps(runs, rng)
        assert r[0.40][0] > 0.44 and r[0.40][1] < 0.42
    if what in ("watch", "all"):
        part_watch()


if __name__ == "__main__":
    main()
