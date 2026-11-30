"""Grade checkpoints against the perfect solver and produce the report figures.

Outputs (results/):
  summary.json            all numbers below
  learning_curve.png      accuracy vs. self-play compute (training-time scaling)
  test_time_scaling.png   accuracy vs. MCTS simulations at decision time
"""
import argparse
import glob
import json
import math
import os
import random
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from az import bench  # noqa: E402
from az.game import State  # noqa: E402
from az.model import load  # noqa: E402

torch.set_num_threads(4)


def random_baseline(rows):
    """Exact expected accuracy of a uniformly random legal move."""
    acc = []
    for r in rows:
        legal = [s for s in r["scores"] if s != bench.ILLEGAL]
        acc.append(sum(s == max(legal) for s in legal) / len(legal))
    return float(np.mean(acc))


def rollout(s, rng):
    sign = 1.0
    while not s.terminal:
        s = s.play(rng.choice(s.legal()))
        sign = -sign
    # value for the player to move at the start: terminal_value is for the side to move at the end
    return s.terminal_value() * sign


def uct_move(state, sims, rng, c=1.4):
    """Classic MCTS with uniformly random rollouts (no neural net) — the pre-AlphaZero baseline."""
    stats = {}  # key -> [N, W] per (state key)

    def key(s):
        return (s.cur, s.mask)

    def search(s):
        if s.terminal:
            return s.terminal_value()
        k = key(s)
        if k not in stats:
            stats[k] = [np.zeros(7), np.zeros(7)]
            return rollout(s, rng)
        N, W = stats[k]
        legal = s.legal()
        tot = N[legal].sum()
        best, bv = None, -1e9
        for a in legal:
            v = 1e9 if N[a] == 0 else W[a] / N[a] + c * math.sqrt(math.log(tot + 1) / N[a])
            if v > bv:
                best, bv = a, v
        v = -search(s.play(best))
        N[best] += 1
        W[best] += v
        return v

    for _ in range(sims):
        search(state)
    N, _ = stats[key(state)]
    return int(N.argmax())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/main")
    ap.add_argument("--every", type=int, default=10, help="grade every k-th checkpoint")
    ap.add_argument("--curve-sims", type=int, default=64)
    ap.add_argument("--uct-n", type=int, default=2000, help="positions for the pure-MCTS baseline")
    a = ap.parse_args()
    rows = bench.load()
    out = {"n_positions": len(rows)}

    out["baseline_random"] = random_baseline(rows)
    rng = random.Random(0)
    sub = rows[: a.uct_n]
    for sims in (200, 1000, 5000):
        mv = [uct_move(State.from_moves(r["moves"]), sims, rng) for r in sub]
        out[f"baseline_uct_rollout_{sims}"] = bench.grade(sub, mv)
        print("uct", sims, out[f"baseline_uct_rollout_{sims}"]["perfect_move_acc"], flush=True)

    ckpts = sorted(glob.glob(os.path.join(a.run, "ckpt_*.pt")))
    chosen = ckpts[:: a.every]
    if ckpts[-1] not in chosen:
        chosen.append(ckpts[-1])
    curve = []
    for p in chosen:
        net, ck = load(p)
        pol = bench.grade(rows, bench.policy_moves(net, rows))
        mc = bench.grade(rows, bench.mcts_moves(net, rows, a.curve_sims))
        rec = {"ckpt": os.path.basename(p), "net_evals": ck["evals"], "games": ck["games"], "hours": ck["secs"] / 3600,
               "policy_acc": pol["perfect_move_acc"], f"mcts{a.curve_sims}_acc": mc["perfect_move_acc"]}
        curve.append(rec)
        print(json.dumps(rec), flush=True)
    out["learning_curve"] = curve

    net, ck = load(ckpts[-1])
    tts = []
    for sims in (0, 8, 32, 128, 512):
        mv = bench.policy_moves(net, rows) if sims == 0 else bench.mcts_moves(net, rows, sims)
        g = bench.grade(rows, mv)
        tts.append({"sims": sims, **g})
        print("tts", sims, g["perfect_move_acc"], g["outcome_preserving_acc"], flush=True)
    out["test_time_scaling"] = tts
    out["final_ckpt"] = os.path.basename(ckpts[-1])
    json.dump(out, open("results/summary.json", "w"), indent=1)
    plot(out, a.curve_sims)


def plot(out, curve_sims):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    c = [r for r in out["learning_curve"] if r["net_evals"] > 0]  # the random init is shown as its own line
    x = [r["net_evals"] for r in c]
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
    ax.plot(x, [r["policy_acc"] for r in c], "o-", label="raw policy (no search)")
    ax.plot(x, [r[f"mcts{curve_sims}_acc"] for r in c], "s-", label=f"policy + MCTS ({curve_sims} sims)")
    ax.axhline(out["baseline_random"], ls=":", c="gray", label="random legal move")
    ax.axhline(out["baseline_uct_rollout_5000"]["perfect_move_acc"], ls="--", c="gray", label="classic MCTS, 5000 random rollouts")
    init = out["learning_curve"][0]
    ax.axhline(init[f"mcts{curve_sims}_acc"], ls="-.", c="tab:orange", alpha=.4, lw=1, label=f"untrained net + MCTS ({curve_sims} sims)")
    ax.set_xscale("log")
    ax.set_xlabel("self-play compute (network evaluations)")
    ax.set_ylabel("perfect-move accuracy")
    ax.set_title(f"Learning from zero: graded on {out['n_positions']} solver-labeled positions")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("results/learning_curve.png")

    t = out["test_time_scaling"]
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
    xs = [max(r["sims"], 1) for r in t]
    ax.plot(xs, [r["perfect_move_acc"] for r in t], "o-", label="perfect move")
    ax.plot(xs, [r["outcome_preserving_acc"] for r in t], "s-", label="outcome-preserving move")
    ax.set_xscale("log", base=2)
    ax.set_xticks(xs, ["0 (policy)" if r["sims"] == 0 else str(r["sims"]) for r in t])
    ax.set_xlabel("MCTS simulations per move at test time")
    ax.set_ylabel("accuracy vs. perfect solver")
    ax.set_title("Test-time compute scaling (final network)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("results/test_time_scaling.png")


if __name__ == "__main__":
    if sys.argv[1:] == ["--plot-only"]:
        plot(json.load(open("results/summary.json")), 64)
    else:
        main()
