"""Blind row and column contrasts on the E002 primary candidate grid."""
from __future__ import annotations

from math import isqrt
from operator import index

import numpy as np


def _shape(w: int, h: int) -> tuple[int, int]:
    # signalops.windows.grid(w, h, 10) appends a flush-to-edge start when
    # needed. Count starts here so this CPU readout does not import torch.
    if min(w, h) <= 0:
        raise ValueError("image dimensions must be positive")
    side = min(isqrt(w*h//20), w, h, max(w, h)//2)
    if side < 1:
        raise ValueError("image too small for two primary windows")
    step = max(1, side//8)
    return (h-side+step-1)//step+1, (w-side+step-1)//step+1


def _squares(x: np.ndarray) -> int:
    # Python integers keep both large squared sums and tiny differences exact.
    return sum(v*v for v in x.ravel().tolist())


def scores(w: int, h: int, values: np.ndarray) -> tuple[dict[str, np.ndarray], dict]:
    """Score every square, in original raster order, in units of m*n times mass.

    Input is the exact 1% hotspot numerator for every 10% grid start.
    Apply pair feasibility only during selection. See AXES.md for bounds.
    """
    w, h = index(w), index(h)
    m, n = _shape(w, h)
    size = m*n
    if not isinstance(values, np.ndarray) or values.dtype != np.int64:
        raise TypeError("expected an int64 array of window numerators")
    if values.shape != (size,):
        raise ValueError("expected one entry per primary grid start")
    low, high = int(values.min()), int(values.max())
    if low < 0:
        raise ValueError("hotspot mass must be nonnegative")
    if high > 10*(w*h)**2:
        raise OverflowError("numerator exceeds the 1% hotspot mass bound")
    # Bound all products, signed subtractions, re-centering, and two-score sums
    # in Python integers before performing any NumPy int64 arithmetic.
    if 3*size*(high-low) >= 2**62:
        raise OverflowError("cannot guarantee exact signed int64 pair totals")

    c = values.reshape(m, n) - low
    row = c.sum(axis=1, keepdims=True)
    col = c.sum(axis=0, keepdims=True)
    total = int(row.sum())
    base = size*c
    r, k = m*row, n*col

    def translate(v):
        # Omit spatially constant terms such as the grand mean. Translating
        # every candidate preserves all pair differences, including ties.
        return (v - v.min()).ravel()

    maps = {
        "Axes": translate(base - r - k),
        "Rows": translate(base - r),
        "Columns": translate(base - k),
        "Shift": translate(base - np.roll(r, m//2, axis=0) - np.roll(k, n//2, axis=1)),
    }
    ss = size*_squares(c) - total**2
    rows = m*_squares(row) - total**2
    cols = n*_squares(col) - total**2
    residual = ss - rows - cols
    assert min(rows, cols, residual) >= 0
    return maps, dict(constant=int(ss == 0), axes_constant=int(residual == 0),
                      rows_fraction=rows/ss if ss else 0.,
                      columns_fraction=cols/ss if ss else 0.,
                      residual_fraction=residual/ss if ss else 0.)
