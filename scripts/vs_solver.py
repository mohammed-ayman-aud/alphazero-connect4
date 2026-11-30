"""The acid test: the network plays first against the perfect solver.

Connect Four is a first-player win, but only with perfect play: one inaccurate
move and the solver (as second player) converts. The solver plays the move with
the best exact score (longest resistance when losing), ties broken toward the center.
Also records whether each network move kept the theoretical win.
"""
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from az import mcts, solver  # noqa: E402
from az.game import State  # noqa: E402
from az.model import load  # noqa: E402

torch.set_num_threads(2)
ckpt = sys.argv[1]
sims = int(sys.argv[2]) if len(sys.argv) > 2 else 800
net, _ = load(ckpt)
s, seq, log = State(), "", []
center = [3, 2, 4, 1, 5, 0, 6]
while not s.terminal:
    t = time.time()
    if s.moves % 2 == 0:
        root = mcts.run(net, [mcts.Node(s)], sims)[0]
        a = int(root.N.argmax())
        scores = solver.analyze(s)
        best = max(x for x in scores if x != solver.ILLEGAL)
        rec = {"ply": s.moves + 1, "who": "network", "col": a + 1, "score": scores[a], "best": best,
               "kept_win": scores[a] > 0, "perfect": scores[a] == best}
    else:
        scores = solver.analyze(s)
        best = max(x for x in scores if x != solver.ILLEGAL)
        a = next(c for c in center if scores[c] == best)
        rec = {"ply": s.moves + 1, "who": "solver", "col": a + 1, "score": scores[a]}
    rec["secs"] = round(time.time() - t, 1)
    print(json.dumps(rec), flush=True)
    log.append(rec)
    s, seq = s.play(a), seq + str(a + 1)
result = "network wins" if s.last_won and s.moves % 2 == 1 else "solver wins" if s.last_won else "draw"
out = {"ckpt": os.path.basename(ckpt), "sims": sims, "moves": seq, "result": result, "log": log, "board": s.render()}
json.dump(out, open("results/vs_solver.json", "w"), indent=1)
print(result)
print(s.render())
