"""R57 low action. Only the ordinary and residual distance updates can be frozen."""
import ctypes
from functools import cache
import operator

import numpy as np

from control import R


SO = R / "build/frozen_lf_v1.so"
_N = 24 * 24


@cache
def native():
    """Load the prebuilt selector without compiling or modifying bank.native."""
    lib = ctypes.CDLL(str(SO))
    lib.frozen_lf_select.argtypes = [ctypes.c_int] * 4 + [ctypes.c_void_p] * 5
    lib.frozen_lf_select.restype = ctypes.c_int
    return lib


def _input(source, dims, name):
    arr = source() if callable(source) else source
    if (not isinstance(arr, np.ndarray) or arr.shape != dims or arr.dtype != np.float32
            or not arr.flags.c_contiguous or not arr.flags.aligned or not np.isfinite(arr).all()):
        raise ValueError(f"expected finite contiguous FP32 {name} of shape {dims}")
    return arr


def select(gram, anomaly, residual, *, freeze_base, freeze_rank, cover, k=192):
    """Return a zero-based int64 decision order. Gather LM input by sorted index.

    gram and residual are similarity matrices. Each frozen distance field is
    captured after the first selection. The normal LF remapping and tie rules
    are re-applied to surviving rows at every step, even with both fields frozen.
    """
    if any(type(x) is not bool for x in (freeze_base, freeze_rank, cover)):
        raise ValueError("freeze_base, freeze_rank and cover must be bool")
    if isinstance(k, (bool, np.bool_)):
        raise ValueError("invalid row count")
    k = operator.index(k)
    if not 1 <= k <= _N:
        raise ValueError("invalid row count")
    g = _input(gram, (_N, _N), "gram")
    a = _input(anomaly, (_N,), "anomaly")
    r = _input(residual, (_N, _N), "residual")
    d = np.float32(1) - g
    rd = np.float32(1) - r
    order = np.empty(k, dtype=np.int64)
    status = native().frozen_lf_select(k, freeze_base, freeze_rank, cover,
                                        d.ctypes.data, g.ctypes.data, a.ctypes.data,
                                        rd.ctypes.data, order.ctypes.data)
    if status != 0:
        raise RuntimeError(f"frozen LF selector failed ({status})")
    if order.min() < 0 or order.max() >= _N or np.unique(order).size != k:
        raise RuntimeError("invalid frozen LF order")
    return order
