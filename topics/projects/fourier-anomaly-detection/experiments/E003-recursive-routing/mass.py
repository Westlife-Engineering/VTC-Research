"""R25 greedy routing by uncovered distance, group size, or maximum distance."""

import ctypes
from functools import cache
import operator

import numpy as np

from control import R


SO = R / "build/mass_v1.so"
_MODES = {"mass": 0, "max": 1, "count": 2, "frozen": 3}


class _Stats(ctypes.Structure):
    _fields_ = [
        ("last_score", ctypes.c_double), ("last_mass", ctypes.c_double),
        ("last_distance", ctypes.c_float), ("last_owner", ctypes.c_int32),
        ("last_size", ctypes.c_int32), ("reassignments", ctypes.c_int32),
        ("split_steps", ctypes.c_int32), ("nonmax_steps", ctypes.c_int32),
    ]


@cache
def native():
    """Load only the precompiled R25 library."""
    lib = ctypes.CDLL(str(SO))
    lib.mass_select.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_int,
                               ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                               ctypes.POINTER(_Stats))
    lib.mass_select.restype = ctypes.c_int
    return lib


def select(a, gram, k, mode, inspect=False):
    """Return int64 decision order and optional diagnostics for 1..576 rows."""
    if isinstance(k, (bool, np.bool_)):
        raise ValueError("invalid budget")
    k = operator.index(k)
    x, g = np.asarray(a), np.asarray(gram)
    n = x.size
    if x.shape != (n,) or g.shape != (n, n) or x.dtype != np.float32 or g.dtype != np.float32:
        raise ValueError("expected float32 a[n], gram[n,n]")
    if not 1 <= k <= n <= 576 or mode not in _MODES:
        raise ValueError("invalid budget, row count or mode")
    if not (x.min() >= 0 and x.max() <= 2 and np.isfinite(g).all()):
        raise ValueError("expected finite Gram and anomaly distances in [0,2]")
    x = np.require(x, requirements=("C", "A"))
    g = np.require(g, requirements=("C", "A"))
    order = np.empty(k, dtype=np.int64)
    stats = _Stats() if inspect else None
    status = native().mass_select(n, k, _MODES[mode], x.ctypes.data, g.ctypes.data,
                                  order.ctypes.data, stats)
    if status:
        raise RuntimeError(f"mass selector failed ({status})")
    if stats is None:
        return order, {}
    return order, dict(
        first_score=float(x[order[0]]),
        last_score=stats.last_score if k > 1 else None,
        last_mass=stats.last_mass if k > 1 else None,
        last_distance=stats.last_distance if k > 1 else None,
        last_owner=stats.last_owner if k > 1 else None,
        last_size=stats.last_size if k > 1 else None,
        reassignments=stats.reassignments, split_steps=stats.split_steps,
        nonmax_steps=stats.nonmax_steps,
    )
