"""E003 R67. Forward gains and reverse deletion losses on all demand rows."""

import ctypes
from functools import cache
import operator

import numpy as np

from control import R


SO = R / "build/facility_v1.so"
# ABI order in facility.cpp
ARMS = ("reverse_all_a", "reverse_own_a", "reverse_all_2", "reverse_own_2",
        "forward_a", "forward_2", "frozen_forward_a")


class _Stats(ctypes.Structure):
    _fields_ = [
        ("phi_initial", ctypes.c_double), ("phi_final", ctypes.c_double),
        ("disagreements", ctypes.c_int32), ("strict_disagreements", ctypes.c_int32),
        ("cap_strict", ctypes.c_int32), ("cap_equal", ctypes.c_int32),
    ]


@cache
def native():
    """Load the separately built CPU kernel without changing any files."""
    lib = ctypes.CDLL(str(SO))
    lib.facility_select.argtypes = ([ctypes.c_int] * 3 + [ctypes.c_void_p] * 5 +
                                    [ctypes.POINTER(_Stats)])
    lib.facility_select.restype = ctypes.c_int
    return lib


def select(a, gram, arm, k=192):
    """Return (int64 order, JSON-safe trace). For LM input sort the order.

    Production uses n=576. Tiny cases support independent exhaustive checks.
    Reverse order lists survivors ascending. trace['steps'] lists deletions
    for reverse arms or insertions for forward arms, in exact decision order.
    """
    a, gram = np.asarray(a), np.asarray(gram)
    n = a.size
    if (a.dtype != np.float32 or gram.dtype != np.float32 or not 1 <= n <= 576
            or a.shape != (n,) or gram.shape != (n, n)):
        raise ValueError("expected float32 a[n], gram[n,n] with 1 <= n <= 576")
    if not (a.min() >= 0 and a.max() <= 2 and np.isfinite(gram).all()):
        raise ValueError("expected finite Gram and A in [0,2]")
    if type(arm) is not str or arm not in ARMS:
        raise ValueError("unknown facility arm")
    if isinstance(k, (bool, np.bool_)):
        raise ValueError("invalid budget")
    k = operator.index(k)
    if not 1 <= k <= n:
        raise ValueError("invalid budget")
    a = np.require(a, requirements=("C", "A"))
    gram = np.require(gram, requirements=("C", "A"))
    reverse = arm.startswith("reverse_")
    count = n - k if reverse else k
    steps = np.empty(max(1, count), dtype=np.int64)
    costs = np.empty_like(steps, dtype=np.float64)
    scores = np.empty_like(costs)
    stats = _Stats()
    status = native().facility_select(n, k, ARMS.index(arm), a.ctypes.data, gram.ctypes.data,
                                      steps.ctypes.data, costs.ctypes.data, scores.ctypes.data,
                                      ctypes.byref(stats))
    if status:
        raise RuntimeError(f"facility selector failed ({status})")
    steps = steps[:count]
    if count and (steps.min() < 0 or steps.max() >= n or np.unique(steps).size != count):
        raise RuntimeError("invalid facility decision sequence")
    if reverse:
        alive = np.ones(n, dtype=bool)
        alive[steps] = False
        order = np.flatnonzero(alive).astype(np.int64, copy=False)
    else:
        order = steps
    trace = dict(
        arm=arm, n=n, k=k, steps=steps.tolist(), costs=costs[:count].tolist(),
        scores=scores[:count].tolist(), phi_initial=stats.phi_initial, phi_final=stats.phi_final,
        own_disagreements=stats.disagreements if reverse else None,
        own_strict_disagreements=stats.strict_disagreements if reverse else None,
        cap_strict=stats.cap_strict, cap_equal=stats.cap_equal, cap_n=n - k,
        cap_fraction=stats.cap_strict / (n - k) if k < n else None,
    )
    return order, trace
