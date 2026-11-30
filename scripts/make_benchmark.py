"""Build the grading set: random reachable positions + exact per-move solver scores.

Each line of results/benchmark.jsonl: {"moves": "4453...", "scores": [s0..s6]}
(1-indexed column string, scores from the mover's view, -1000 = illegal).
"""
import argparse
import json
import multiprocessing as mp
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from az import solver  # noqa: E402
from az.game import State  # noqa: E402


def sample(rng, lo, hi):
    while True:
        s, seq = State(), ""
        n = rng.randint(lo, hi)
        for _ in range(n):
            c = rng.choice(s.legal())
            s, seq = s.play(c), seq + str(c + 1)
            if s.terminal:
                break
        if s.terminal:
            continue
        # skip positions where a one-move win exists: they test nothing
        if any(s.play(c).last_won for c in s.legal()):
            continue
        return seq


def work(args):
    seed, lo, hi = args
    rng = random.Random(seed)
    while True:
        seq = sample(rng, lo, hi)
        t = time.time()
        # cap search effort so a handful of very early positions can't stall the run;
        # skipped positions are redrawn (this slightly under-samples the hardest openings)
        scores = solver.analyze(State.from_moves(seq), node_limit=40_000_000)
        if scores is not None:
            break
    return {"moves": seq, "scores": scores, "secs": round(time.time() - t, 3)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--lo", type=int, default=8)
    ap.add_argument("--hi", type=int, default=28)
    ap.add_argument("--out", default="results/benchmark.jsonl")
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    seen, rows = set(), []
    with mp.Pool(a.procs) as pool:
        for r in pool.imap_unordered(work, [(i, a.lo, a.hi) for i in range(a.n * 2)]):
            if r["moves"] in seen:
                continue
            seen.add(r["moves"])
            rows.append(r)
            if len(rows) % 50 == 0:
                print(len(rows), "positions", flush=True)
            if len(rows) >= a.n:
                pool.terminate()
                break
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print("wrote", len(rows), "to", a.out)
