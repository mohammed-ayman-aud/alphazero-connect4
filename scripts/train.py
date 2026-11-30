"""AlphaZero self-play training loop for Connect Four (CPU friendly).

Every iteration: play `--games` self-play games in parallel with MCTS,
add (state, visit-distribution, outcome) to a replay buffer, take
`--steps` SGD steps, checkpoint, and log compute + a quick solver grade.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from az import bench, mcts  # noqa: E402
from az.game import State  # noqa: E402
from az.model import Net, save  # noqa: E402


def self_play(net, games, sims, temp_moves, rng):
    net.eval()
    roots = [mcts.Node(State()) for _ in range(games)]
    hist = [[] for _ in range(games)]
    outcome = [None] * games
    live = list(range(games))
    evals = 0
    while live:
        mcts.run(net, [roots[g] for g in live], sims, dirichlet=1.0, rng=rng)
        evals += sims * len(live)
        nxt = []
        for g in live:
            r = roots[g]
            pi = r.N / r.N.sum()
            hist[g].append((r.state.encode(), pi, r.state.moves))
            if r.state.moves < temp_moves:
                a = int(rng.choice(7, p=pi))
            else:
                a = int(r.N.argmax())
            child = r.children.get(a) or mcts.Node(r.state.play(a))
            if child.state.terminal:
                # value for the player who just moved: +1 win, 0 draw
                outcome[g] = (child.state.moves, 1.0 if child.state.last_won else 0.0)
            else:
                roots[g] = child  # reuse subtree
                nxt.append(g)
        live = nxt
    data = []
    for g in range(games):
        last_moves, z_last = outcome[g]
        for x, pi, mv in hist[g]:
            # the player who made the final move moved at parity (last_moves-1)
            z = z_last if (mv % 2) == ((last_moves - 1) % 2) else -z_last
            data.append((x, pi, z))
    lengths = [outcome[g][0] for g in range(games)]
    return data, evals, lengths


def augment(x, pi):
    if np.random.rand() < 0.5:
        return x[:, :, ::-1].copy(), pi[::-1].copy()
    return x, pi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--games", type=int, default=128)
    ap.add_argument("--sims", type=int, default=100)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--buffer", type=int, default=150_000)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--channels", type=int, default=64)
    ap.add_argument("--blocks", type=int, default=6)
    ap.add_argument("--temp-moves", type=int, default=12)
    ap.add_argument("--out", default="runs/main")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-hours", type=float, default=100)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    os.makedirs(a.out, exist_ok=True)
    net = Net(a.channels, a.blocks)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    rows = bench.load()[:500]  # quick in-loop grade; full grade in evaluate.py
    buf_x, buf_pi, buf_z = [], [], []
    total_evals = total_games = 0
    t0 = time.time()
    log = open(os.path.join(a.out, "log.jsonl"), "a")
    json.dump(vars(a), open(os.path.join(a.out, "config.json"), "w"), indent=1)
    save(net, os.path.join(a.out, "ckpt_0000.pt"), evals=0, games=0, secs=0)

    for it in range(1, a.iters + 1):
        ts = time.time()
        data, evals, lengths = self_play(net, a.games, a.sims, a.temp_moves, rng)
        total_evals += evals
        total_games += a.games
        for x, pi, z in data:
            buf_x.append(x); buf_pi.append(pi); buf_z.append(z)
        buf_x, buf_pi, buf_z = buf_x[-a.buffer:], buf_pi[-a.buffer:], buf_z[-a.buffer:]
        t_sp = time.time() - ts

        net.train()
        n = len(buf_x)
        lp = lv = 0.0
        for _ in range(a.steps):
            idx = np.random.randint(0, n, a.batch)
            xs, ps = zip(*(augment(buf_x[i], buf_pi[i]) for i in idx))
            x = torch.from_numpy(np.stack(xs))
            pi = torch.from_numpy(np.stack(ps)).float()
            z = torch.tensor([buf_z[i] for i in idx], dtype=torch.float32)
            logits, v = net(x)
            loss_p = -(pi * F.log_softmax(logits, 1)).sum(1).mean()
            loss_v = F.mse_loss(v, z)
            opt.zero_grad()
            (loss_p + loss_v).backward()
            opt.step()
            lp += loss_p.item(); lv += loss_v.item()
        net.eval()
        secs = time.time() - t0
        g = bench.grade(rows, bench.policy_moves(net, rows))
        rec = {"iter": it, "games": total_games, "net_evals": total_evals, "secs": round(secs, 1),
               "selfplay_secs": round(t_sp, 1), "buffer": n, "loss_p": lp / a.steps,
               "loss_v": lv / a.steps, "mean_len": float(np.mean(lengths)),
               "first_player_win_frac": float(np.mean([l % 2 == 1 and l < 42 for l in lengths])),
               "policy_perfect_acc_500": g["perfect_move_acc"]}
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n"); log.flush()
        save(net, os.path.join(a.out, f"ckpt_{it:04d}.pt"), evals=total_evals, games=total_games, secs=secs)
        if secs > a.max_hours * 3600:
            break


if __name__ == "__main__":
    main()
