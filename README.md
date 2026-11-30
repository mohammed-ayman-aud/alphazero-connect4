# AlphaZero from scratch, graded against a perfect solver

This AI learned to play Connect Four without human games, an opening book or manually coded rules. It only played against itself, using the same search and learning loop as AlphaZero. It did so on 4 CPU cores for 2.5 hours.

I chose Connect Four as it is a solved game, so I did not need to subjectively assess the AI's quality. I wrote a perfect solver in C which knows the exact value of every move, and I then graded my neural network against it.

**[Play it in your browser →](https://mohammed-ayman-aud.github.io/alphazero-connect4/)**
Both the neural network and the search are implemented in JavaScript within a Web Worker. They match the PyTorch results to within 2e-6.

## Key results

| | |
|---|---|
| **Full game vs the perfect solver** (network plays first, 800 simulations per move) | **It won, and all 21 of its moves were perfect.** The first player can only win with perfect play, so a single error would have thrown away the guaranteed win. ([log](results/vs_solver.json)) |
| Moves that preserve the win/draw (512 simulations), 2,000 graded positions | **94.8%**, vs 93.0% for classic MCTS with 5,000 random rollouts |
| Choosing the exact optimal move with **no search** (pure policy) | **68.8%**, vs 28.3% for a random legal move |
| Training compute | 14,208 self-play games, 48M network evaluations, 2.5 hours on 4 CPU cores |

![learning curve](results/learning_curve.png)
![test-time scaling](results/test_time_scaling.png)

## Analysis of results

* **Further self-play continued to be beneficial.** The policy's accuracy improved from 27% at random initialization to 69%, and it had not clearly leveled off by the end of the 2.5 hours (left plot). With 64-simulation search on top, accuracy rose from 52% to 74%.
* **Search and learning are complementary.** At test time, every 4x increase in simulations added roughly 3 points of perfect-move accuracy (right plot).
* **Where the network is stronger.** On the moves that effectively decide the game, my network with 512 simulations outperforms classic MCTS running 10x more simulations, each one a complete random rollout (5,000 per move). In the opening (8 to 12 pieces on the board) they are essentially equal on exact moves (73.3% vs 73.2%).
* **Where the network is weaker, and why.** Later in the game (21 to 28 pieces), classic MCTS is better at identifying the quickest route to victory (94.8% vs 87.5% exact). Towards the end of the game, random rollouts are almost perfectly accurate, and my network was never trained to favor quick wins, as its value target is simply +1/0/-1.
* **A complication in benchmarking.** The benchmark positions come from random play and are therefore very unlike the positions seen during self-play training. Thus the full game against the perfect solver is likely a fairer test of the network's true strength.

## How it works

```
az/game.py      bitboard Connect Four (7x6), win check with 4 shifts
az/model.py     6-block residual CNN, 64 channels, policy + value heads (~0.45M params)
az/mcts.py      PUCT search batched across many game trees, so one network call evaluates
                a leaf from every game at once (keeps a CPU-only model busy)
az/solver.py    ctypes wrapper for solver/solver.c
solver/solver.c perfect solver: negamax + alpha-beta, null-window search, transposition table,
                threat-based move ordering (as outlined by Pascal Pons). Only used for grading.
scripts/        make_benchmark, train, evaluate, vs_solver, export_web, build_web
web/            net.js (JS inference + MCTS), template.html, parity_test.js
docs/           the built browser game, hosted on GitHub Pages
```

**Training loop** (`scripts/train.py`), repeated each iteration:

1. Run 128 self-play games in parallel. Each move is searched using 100 PUCT simulations, with Dirichlet noise at the root. For the first 12 moves, the move is sampled in proportion to the visit counts. After this, the most-visited move is played.
2. Store the board, the visit distribution and the final outcome in a 150k-position replay buffer, along with the board's mirror image.
3. Train the network for 150 AdamW steps (batch size 256). The loss is the policy cross-entropy plus the value mean squared error.

**Validation methods:**

* `solver.c` was compared against brute-force minimax on 150 late-game positions. No discrepancies were found.
* Positions with an immediate win are excluded from the benchmark, as they do not test anything.
* `web/parity_test.js` validates that the JavaScript forward pass matches PyTorch on fixed positions.

## Reproduction

```bash
pip install -r requirements.txt                  # torch, numpy, matplotlib; gcc for the solver
python3 scripts/make_benchmark.py --n 2000       # ~10 min, 4 processes
python3 scripts/train.py --max-hours 2.5         # writes runs/main/ckpt_*.pt + log.jsonl
python3 scripts/evaluate.py                      # results/summary.json + plots
python3 scripts/vs_solver.py runs/main/ckpt_0111.pt 800
python3 scripts/export_web.py models/final.pt && node web/parity_test.js && python3 scripts/build_web.py
```

The trained network is in `models/final.pt`, and the full training log is in `results/train_log.jsonl`.

## Next steps

* **Encourage faster wins.** Include the move count in the value target so that quicker wins are favored. This should reduce the late-game gap with rollout MCTS.
* **Train on more challenging positions.** Either begin some self-play games from random openings to better match the benchmark, or add solver-labeled positions in a separate, clearly labeled training run.
* **Scaling investigation.** Train three network sizes with the same compute and assess how accuracy scales with compute for each.
* **A different game.** As the code works for any small perfect-information game, it could be adapted for a game that has not yet been solved.

I am interested to see whether encouraging faster wins alone is sufficient to overcome rollout MCTS in the late game.
