"""Connect Four on 7x6 bitboards.

Column c occupies bits c*7 .. c*7+5 (bit c*7+6 is a sentinel row).
`cur` holds the stones of the side to move, `mask` all stones.
"""
from __future__ import annotations

import numpy as np

W, H = 7, 6
BOTTOM = sum(1 << (c * (H + 1)) for c in range(W))
BOARD = BOTTOM * ((1 << H) - 1)
COL_MASK = [((1 << H) - 1) << (c * (H + 1)) for c in range(W)]
TOP = [1 << (H - 1 + c * (H + 1)) for c in range(W)]


def _aligned(p: int) -> bool:
    for s in (1, H, H + 1, H + 2):
        m = p & (p >> s)
        if m & (m >> 2 * s):
            return True
    return False


class State:
    __slots__ = ("cur", "mask", "moves", "last_won")

    def __init__(self, cur: int = 0, mask: int = 0, moves: int = 0, last_won: bool = False):
        self.cur, self.mask, self.moves, self.last_won = cur, mask, moves, last_won

    @classmethod
    def from_moves(cls, seq: str) -> "State":
        """Build from a 1-indexed column string such as '4453' (solver convention)."""
        s = cls()
        for ch in seq:
            s = s.play(int(ch) - 1)
        return s

    def legal(self) -> list[int]:
        return [c for c in range(W) if not (self.mask & TOP[c])]

    def legal_mask(self) -> np.ndarray:
        return np.array([not (self.mask & TOP[c]) for c in range(W)], dtype=bool)

    def play(self, c: int) -> "State":
        move = (self.mask + (1 << (c * (H + 1)))) & COL_MASK[c]
        mover = self.cur | move
        new_mask = self.mask | move
        return State(mover ^ new_mask, new_mask, self.moves + 1, _aligned(mover))

    @property
    def terminal(self) -> bool:
        return self.last_won or self.moves == W * H

    def terminal_value(self) -> float:
        """Value for the side to move at a terminal state (the previous mover just won => -1)."""
        return -1.0 if self.last_won else 0.0

    def encode(self) -> np.ndarray:
        """2x6x7 planes: [side-to-move stones, opponent stones], row 0 = bottom."""
        x = np.zeros((2, H, W), dtype=np.float32)
        opp = self.cur ^ self.mask
        for c in range(W):
            for r in range(H):
                b = 1 << (c * (H + 1) + r)
                if self.cur & b:
                    x[0, r, c] = 1
                elif opp & b:
                    x[1, r, c] = 1
        return x

    def render(self) -> str:
        # player-to-move = 'x' if even moves else 'o'
        me, them = ("x", "o") if self.moves % 2 == 0 else ("o", "x")
        opp = self.cur ^ self.mask
        rows = []
        for r in reversed(range(H)):
            row = ""
            for c in range(W):
                b = 1 << (c * (H + 1) + r)
                row += me if self.cur & b else them if opp & b else "."
            rows.append(row)
        return "\n".join(rows) + "\n1234567"
