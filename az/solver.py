"""ctypes wrapper around the C perfect solver (used for grading only)."""
import ctypes
import os
import subprocess

_DIR = os.path.join(os.path.dirname(__file__), "..", "solver")
_SO = os.path.join(_DIR, "libc4solver.so")
if not os.path.exists(_SO):
    subprocess.check_call(["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-o", _SO,
                           os.path.join(_DIR, "solver.c")])
_lib = ctypes.CDLL(_SO)
_lib.c4_solve.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int]
_lib.c4_solve.restype = ctypes.c_int
_lib.c4_analyze.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
_lib.c4_analyze.restype = ctypes.c_ulonglong
_lib.c4_reset.argtypes = []
_lib.c4_set_node_limit.argtypes = [ctypes.c_ulonglong]

ILLEGAL = -1000


def solve(state) -> int:
    return _lib.c4_solve(state.cur, state.mask, state.moves)


def analyze(state, node_limit: int = 0):
    """Exact score of each column from the mover's view (ILLEGAL for full columns).
    Returns None if `node_limit` (0 = unlimited) was exceeded."""
    out = (ctypes.c_int * 7)()
    _lib.c4_set_node_limit(node_limit)
    n = _lib.c4_analyze(state.cur, state.mask, state.moves, out)
    return None if n == 2**64 - 1 else list(out)


def reset():
    _lib.c4_reset()
