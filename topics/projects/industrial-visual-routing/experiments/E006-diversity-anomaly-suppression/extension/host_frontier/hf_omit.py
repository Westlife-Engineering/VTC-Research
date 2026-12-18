"""Re-evaluate passing P26 cells with each product omitted on both sides."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "gate_limits"))
import switch_kernel as sk

# Bound the native result allocation and the gathered rows independently.
_NATIVE_BYTES = 32 * 2**20
_GATHER_ROWS = 2**16


def _accumulate(args, lo, hi, shared, states, order, bounds, totals, contributions):
    zc, zt, _, _, _ = args
    bytes_per_pair = (len(zc) + len(zt) + 1) * len(sk.COLUMNS) * np.dtype(np.float64).itemsize
    pair_limit = max(1, _NATIVE_BYTES // bytes_per_pair)
    for first in range(0, len(lo), pair_limit):
        last = min(first + pair_limit, len(lo))
        right, values = sk.sweep(*args, lo[first:last], hi[first:last])
        if first == 0:
            # Each direction in this product has the same right-closed axis.
            local_states = np.searchsorted(right, shared, side="left")
        for start in range(bounds[first], bounds[last], _GATHER_ROWS):
            end = min(start + _GATHER_ROWS, bounds[last])
            rows = order[start:end]
            pairs = np.searchsorted(bounds[first + 1:last], np.arange(start, end), side="right")
            selected = values[pairs, local_states[states[rows]], 1:7]
            totals[rows] += selected
            contributions[rows] = selected[:, (0, 1, 3)]
        del values


def _omit(totals, margins, controls):
    n_products = len(controls)
    remaining = controls.sum(axis=0) - controls
    for candidate, control in zip(margins.swapaxes(0, 1), remaining, strict=True):
        # Use sums before dividing so both macro AUROCs use the same denominator.
        np.subtract(totals[:, 0], candidate[:, 0], out=candidate[:, 0])
        candidate[:, 0] -= control[:, 0].max()
        np.subtract(candidate[:, 1], totals[:, 1], out=candidate[:, 1])
        candidate[:, 1] += control[:, 1].min()
        if n_products > 1:
            np.subtract(totals[:, 3], candidate[:, 2], out=candidate[:, 2])
            candidate[:, 2] /= n_products - 1
            candidate[:, 2] -= (control[:, 2] / (n_products - 1)).max()
        else:
            candidate[:, 2] = np.nan


def evaluate(products, lo, hi, sig, shared, line, states, control_products):
    """Return FP64 totals and symmetric product-omission margins for one library.

    Products follow the ascending insertion order used by `control_products`.
    Each value is the P23 tuple `(a, b, y, cal, test, t, i, j)`, where `a`
    and `b` give five calibration and test risk signals and `cal` and
    `test` give all endpoint scores. `sig` selects the risk column.
    The matching integer arrays `line` and `states` index the int32
    endpoint arrays `lo` and `hi` and the shared right-closed axis ending
    in positive infinity. Their order and duplicates are preserved.

    Totals have shape `(len(line), 6)` and columns micro TP, FP, TP,
    macro AUROC, macro AP and micro recall at 5% FPR. Margins have shape
    `(len(line), len(products), 3)` and columns micro TP increase, FP
    decrease and macro AUROC increase after omitting the same product
    from the candidate and all 24 controls. Every margin uses the most
    demanding remaining control for its column. The control array has
    shape `(len(products), 24, 3)` and columns micro TP, FP and AUROC.

    Empty requests return empty arrays. Macro AUROC after omitting a sole
    product and micro recall in a library without micro positives are NaN.
    """
    line, states = np.asarray(line), np.asarray(states)
    if line.ndim != 1 or states.shape != line.shape:
        raise ValueError("line and states must be matching one-dimensional arrays")
    n_products = len(products)
    controls = np.asarray(control_products, dtype=np.float64)
    if controls.shape != (n_products, 24, 3) or not np.isfinite(controls).all():
        raise ValueError("control_products must contain 24 finite triples per product")
    totals = np.zeros((len(line), 6), dtype=np.float64)
    margins = np.empty((len(line), n_products, 3), dtype=np.float64)
    if not len(line):
        return totals, margins

    lo, hi = np.asarray(lo), np.asarray(hi)
    shared = np.asarray(shared, dtype=np.float64)
    if not n_products:
        raise ValueError("nonempty requests require at least one product")
    if lo.ndim != 1 or hi.shape != lo.shape or lo.dtype != np.int32 or hi.dtype != np.int32:
        raise ValueError("lo and hi must be matching one-dimensional int32 arrays")
    if not isinstance(sig, (int, np.integer)) or not 0 <= sig < 5:
        raise ValueError("sig must select one of the five risk columns")
    if (shared.ndim != 1 or not len(shared) or shared[-1] != np.inf
            or not np.isfinite(shared[:-1]).all() or not np.all(shared[1:] > shared[:-1])):
        raise ValueError("shared must be a strictly increasing axis ending in positive infinity")
    for name, indices, size in (("line", line, len(lo)), ("states", states, len(shared))):
        if indices.dtype.kind not in "iu" or np.any(indices < 0) or np.any(indices >= size):
            raise ValueError(f"{name} must contain zero-based integer indices")

    order = np.argsort(line, kind="stable")
    directions, starts = np.unique(line[order], return_index=True)
    bounds = np.r_[starts, len(line)]
    selected_lo, selected_hi = lo[directions], hi[directions]
    micro = 0
    for product, contributions in zip(products.values(), margins.swapaxes(0, 1), strict=True):
        a, b, y, cal, test, _, _, _ = product
        micro += np.count_nonzero(y == 1)
        args = (a[:, sig], b[:, sig], y, cal, test)
        _accumulate(args, selected_lo, selected_hi, shared, states, order, bounds, totals, contributions)

    _omit(totals, margins, controls)
    totals[:, 3:5] /= n_products
    if micro:
        totals[:, 5] /= micro
    else:
        totals[:, 5] = np.nan
    return totals, margins
