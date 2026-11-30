"""Batched PUCT Monte Carlo Tree Search.

Many independent trees (one per game/position) advance in lock-step: each
simulation step selects one leaf per tree, all leaves are evaluated by the
network in a single batch, then values are backed up. This keeps a CPU-only
PyTorch model busy instead of evaluating one position at a time.
"""
from __future__ import annotations

import math

import numpy as np

from .game import W, State
from .model import infer


class Node:
    __slots__ = ("state", "P", "N", "Wsum", "children", "expanded")

    def __init__(self, state: State):
        self.state = state
        self.P = None
        self.N = np.zeros(W, dtype=np.float32)
        self.Wsum = np.zeros(W, dtype=np.float32)
        self.children: dict[int, Node] = {}
        self.expanded = False


def _select(node: Node, c_puct: float) -> int:
    total = node.N.sum()
    q = np.where(node.N > 0, node.Wsum / np.maximum(node.N, 1), 0.0)
    u = c_puct * node.P * math.sqrt(total + 1) / (1 + node.N)
    score = q + u
    score[node.P == 0] = -1e9
    return int(score.argmax())


def run(net, roots: list[Node], sims: int, c_puct: float = 1.5,
        dirichlet: float | None = None, eps: float = 0.25, rng=None):
    """Run `sims` simulations on every root. Returns the roots (visit counts in root.N)."""
    rng = rng or np.random.default_rng()
    _expand(net, [r for r in roots if not r.expanded])
    if dirichlet:
        for r in roots:
            legal = r.P > 0
            noise = rng.dirichlet([dirichlet] * int(legal.sum()))
            r.P = r.P.copy()
            r.P[legal] = (1 - eps) * r.P[legal] + eps * noise
    for _ in range(sims):
        leaves, paths, values = [], [], []
        for r in roots:
            node, path = r, []
            while True:
                a = _select(node, c_puct)
                path.append((node, a))
                child = node.children.get(a)
                if child is None:
                    child = Node(node.state.play(a))
                    node.children[a] = child
                if child.state.terminal:
                    values.append(child.state.terminal_value())
                    leaves.append(None)
                    break
                if not child.expanded:
                    values.append(None)
                    leaves.append(child)
                    break
                node = child
            paths.append(path)
        pending = [l for l in leaves if l is not None]
        vals = _expand(net, pending)
        it = iter(vals)
        for leaf, path, v in zip(leaves, paths, values):
            if leaf is not None:
                v = next(it)
            # v is from the perspective of the player to move at the leaf
            for node, a in reversed(path):
                v = -v
                node.N[a] += 1
                node.Wsum[a] += v
    return roots


def _expand(net, nodes: list[Node]):
    if not nodes:
        return []
    x = np.stack([n.state.encode() for n in nodes])
    legal = np.stack([n.state.legal_mask() for n in nodes])
    p, v = infer(net, x, legal)
    for n, pi in zip(nodes, p):
        n.P = pi
        n.expanded = True
    return list(v)
