"""Grade a player against the perfect solver's benchmark set."""
import json

import numpy as np

from . import mcts
from .game import State
from .model import infer

ILLEGAL = -1000


def load(path="results/benchmark.jsonl"):
    return [json.loads(l) for l in open(path)]


def grade(rows, moves):
    """moves[i] = column chosen in rows[i]. Returns dict of accuracies."""
    perfect = outcome = 0
    by_stage = {"early (8-12)": [0, 0], "mid (13-20)": [0, 0], "late (21-28)": [0, 0]}
    for r, m in zip(rows, moves):
        s = r["scores"]
        best = max(x for x in s if x != ILLEGAL)
        ok = s[m] == best
        perfect += ok
        outcome += np.sign(s[m]) == np.sign(best)
        n = len(r["moves"])
        k = "early (8-12)" if n <= 12 else "mid (13-20)" if n <= 20 else "late (21-28)"
        by_stage[k][0] += ok
        by_stage[k][1] += 1
    n = len(rows)
    return {"perfect_move_acc": perfect / n, "outcome_preserving_acc": outcome / n,
            "by_stage": {k: (a / b if b else None) for k, (a, b) in by_stage.items()}, "n": n}


def policy_moves(net, rows):
    states = [State.from_moves(r["moves"]) for r in rows]
    x = np.stack([s.encode() for s in states])
    legal = np.stack([s.legal_mask() for s in states])
    p, _ = infer(net, x, legal)
    return list(p.argmax(1))


def mcts_moves(net, rows, sims, chunk=500):
    out = []
    for i in range(0, len(rows), chunk):
        roots = [mcts.Node(State.from_moves(r["moves"])) for r in rows[i:i + chunk]]
        mcts.run(net, roots, sims)
        out += [int(r.N.argmax()) for r in roots]
    return out
