"""E003 PLAN §2. CPU-only selection, with indices returned in decision order."""

import ctypes
from fractions import Fraction
from functools import cache
import operator
import os
from pathlib import Path

import numpy as np


_DEFAULT = Path.home() / "vtc-runs/fourier-anomaly-detection/E003-recursive-routing/build/minimal.so"
_MODES = {"update": 0, "frozen": 1, "mean": 2}


def _vector(values, name):
    x = np.require(values, dtype=np.float32, requirements=("C", "A"))
    if x.ndim != 1 or x.size < 2 or not np.isfinite(x).all():
        raise ValueError(f"{name} must be a finite vector with at least two entries")
    return x


def risk(A, distribution):
    """Mid-percentile of the second-largest cell vs same-product LOO maxima #2."""
    x = _vector(A, "A")
    ref = _vector(distribution, "distribution")
    value = np.partition(x, -2)[-2]
    return (np.count_nonzero(ref < value) + np.count_nonzero(ref <= value)) / (2 * len(ref))


def fixed_r(distribution):
    """Median support risk, preserving multiplicity and taking the median before division."""
    ref = np.sort(_vector(distribution, "distribution"))
    middle = ref[[(len(ref) - 1) // 2, len(ref) // 2]]
    ranks = ref.searchsorted(middle, "left") + ref.searchsorted(middle, "right")
    return int(ranks.sum()) / (4 * len(ref))


def shuffled_r(risks, seed=42):
    """Permute a single product and split's risks in caller-defined stable ID order."""
    values = np.asarray(risks, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or not ((values >= 0) & (values <= 1)).all():
        raise ValueError("risks must be a nonempty vector of values in [0,1]")
    return np.random.Generator(np.random.PCG64(seed)).permutation(values)


def _weights(r, n):
    # Score order can change only at rational ties of denominator <= 4n.
    # Represent a tie exactly. Otherwise move from the closest such rational
    # p/q toward r by 1/(q*(4n+1)), strictly short of any other possible tie.
    r = float(r)
    if not 0 <= r <= 1:
        raise ValueError("r must be finite and in [0,1]")
    nearest = Fraction(r).limit_denominator(4 * n)
    p, q = nearest.numerator, nearest.denominator
    if float(nearest) != r:
        p = p * (4 * n + 1) + (1 if r > float(nearest) else -1)
        q *= 4 * n + 1
    if q * 2 * n >= 2**63:
        raise OverflowError("rank scores would exceed int64")
    return p, q - p


@cache
def native():
    """Load the prebuilt library once per worker. No compilation at inference time."""
    lib = ctypes.CDLL(os.environ.get("E003_MINIMAL_SO", str(_DEFAULT)))
    integer, weight, ptr = ctypes.c_int, ctypes.c_int64, ctypes.c_void_p
    lib.minimal_select.argtypes = (integer, integer, integer, weight, weight, ptr, ptr, ptr)
    lib.minimal_select.restype = integer
    return lib


def select(A, distance, r, k=192, mode="update"):
    """Return int64 selection order. Sort a copy before gathering rows for the LLM."""
    x = _vector(A, "A")
    n = x.size
    k = operator.index(k)
    if mode not in _MODES or not 1 <= k <= n:
        raise ValueError("unknown selector mode or invalid row budget")
    d = np.require(distance, dtype=np.float32, requirements=("C", "A"))
    if d.shape != (n, n) or not (d.min() >= 0 and d.max() <= 2):
        raise ValueError("expected finite [N,N] clamped cosine distances in [0,2]")
    wa, wd = _weights(r, n)
    out = np.empty(k, dtype=np.int64)
    status = native().minimal_select(n, k, _MODES[mode], wa, wd,
                                     x.ctypes.data, d.ctypes.data, out.ctypes.data)
    if status != 0:
        raise RuntimeError(f"native selector failed ({status})")
    return out
