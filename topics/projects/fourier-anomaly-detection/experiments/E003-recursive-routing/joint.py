"""Parameter-free E003 R12 selectors over an FP32 merger anomaly map and Gram."""

import ctypes
from functools import cache
import operator

import numpy as np

from control import R


SO = R / "build/joint_v1.so"
_CELLS = 576
_MODES = {"joint": 0, "frozen": 1, "diverse": 2}


class _Stats(ctypes.Structure):
    _fields_ = [
        ("lt", ctypes.c_int32), ("eq", ctypes.c_int32), ("gt", ctypes.c_int32),
        ("monotone", ctypes.c_int32), ("last", ctypes.c_float),
    ]


@cache
def native():
    """Load the isolated, precompiled CPU kernel once per worker."""
    lib = ctypes.CDLL(str(SO))
    lib.joint_select.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                                ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(_Stats))
    lib.joint_select.restype = ctypes.c_int
    return lib


def _array(value, shape, name):
    x = np.asarray(value)
    if x.shape != shape or x.dtype != np.float32:
        raise ValueError(f"{name} must be float32 with shape {shape}")
    return np.require(x, requirements=("C", "A"))


def select(a, gram, k, mode, inspect=False):
    """Return (int64 decision order, optional summary). Rows are zero-based."""
    if isinstance(k, (bool, np.bool_)):
        raise ValueError("invalid budget")
    k = operator.index(k)
    if not 1 <= k <= _CELLS or mode not in _MODES:
        raise ValueError("invalid budget or selector mode")
    x = _array(a, (_CELLS,), "a")
    g = _array(gram, (_CELLS, _CELLS), "gram")
    if not (x.min() >= 0 and x.max() <= 2 and np.isfinite(g).all()):
        raise ValueError("expected finite Gram and anomaly distances in [0,2]")
    order = np.empty(k, dtype=np.int64)
    stats = _Stats() if inspect else None
    status = native().joint_select(k, _MODES[mode], x.ctypes.data, g.ctypes.data,
                                   order.ctypes.data, stats)
    if status != 0:
        raise RuntimeError(f"joint selector failed ({status})")
    if stats is None:
        return order, {}
    return order, dict(
        a_lt_d=stats.lt, a_eq_d=stats.eq, a_gt_d=stats.gt,
        first_score=float(x[order[0]]), last_score=stats.last if k > 1 else None,
        nonincreasing=bool(stats.monotone),
    )
