"""Nested normal support sets for E003. No calibration/test inputs."""

import hashlib
import json
import operator

import numpy as np


def _pairs(loo_pairs):
    """Copy to avoid mutating caller storage. A self-edge can never lower a cost."""
    d = np.array(loo_pairs, dtype=np.float32, order="C", copy=True)
    if d.ndim != 3 or d.shape[0] != d.shape[1] or d.shape[0] < 2 or d.shape[2] != 576:
        raise ValueError("expected [n,n,576] distances with at least two support images")
    ii = np.arange(len(d))
    d[ii, ii, :] = 2
    if not (d.min() >= 0 and d.max() <= 2):
        raise ValueError("off-diagonal distances must be finite and in [0,2]")
    return d


def sizes(n):
    """Distinct ascending budgets including the full support bank."""
    n = operator.index(n)
    if n < 2:
        raise ValueError("leave-one-image-out requires at least two support images")
    return tuple(sorted({min(k, n) for k in (4, 8, 16, n)}))


def plan(loo_pairs, ids, method, seed=42):
    """Return a complete permutation of original row indices, in selection order.

    ids must be globally unique image identifiers in the original product bank order.
    Pair [i,j,g] is the distance of cell g of query image i to image j's nearest cell.
    """
    d = _pairs(loo_pairs)
    n = len(d)
    ids = [str(x) for x in ids]
    if len(ids) != n or not all(ids) or len(set(ids)) != n:
        raise ValueError("expected one distinct image ID per bank row")
    if method == "random":
        payload = json.dumps([operator.index(seed), ids], ensure_ascii=False, separators=(",", ":"))
        entropy = int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest(), "big")
        return np.random.Generator(np.random.PCG64(entropy)).permutation(n).astype(np.int64)
    if method != "cover":
        raise ValueError("method must be 'random' or 'cover'")

    # Evaluate the same full population after each possible addition. The empty
    # cost 2 makes the first candidate's own image a constant across candidates.
    current = np.full((n, 576), 2, dtype=np.float32)
    order = np.empty(n, dtype=np.int64)
    for step in range(n):
        costs = np.minimum(current[:, None, :], d).sum(axis=(0, 2), dtype=np.float64)
        costs[order[:step]] = np.inf
        j = int(costs.argmin())  # original bank order breaks exact ties
        order[step] = j
        np.minimum(current, d[:, j, :], out=current)
    return order


def _indices(n, order, size):
    order = np.asarray(order)
    if (order.ndim != 1 or order.dtype.kind not in "iu"
            or not np.array_equal(np.sort(order), np.arange(n))):
        raise ValueError("expected a complete permutation of original row indices")
    size = operator.index(size)
    if size < 2:
        raise ValueError("a singleton subset has no leave-one-out bank")
    return np.sort(order[:min(size, n)]).astype(np.int64)


def subset(loo_pairs, order, size):
    """Return indices and FP32 LOO maps of selected images, both in original bank order."""
    d = _pairs(loo_pairs)
    indices = _indices(len(d), order, size)
    return indices, d[np.ix_(indices, indices)].min(axis=1)


def coverage(loo_pairs, order, size):
    """JSON-ready support diagnostics, always comparing the same queries with the full bank."""
    d = _pairs(loo_pairs)
    n = len(d)
    indices = _indices(n, order, size)
    costs = d[:, indices, :].min(axis=1)
    full = d.min(axis=1)
    gap = costs.astype(np.float64) - full
    second = np.partition(costs, -2, axis=1)[:, -2].astype(np.float64)
    second_gap = second - np.partition(full, -2, axis=1)[:, -2]
    selected = np.zeros(n, dtype=bool)
    selected[indices] = True

    def stats(mask):
        if not mask.any():
            return None
        return dict(images=int(mask.sum()), cells=int(gap[mask].size),
                    mean_residual=float(costs[mask].mean(dtype=np.float64)),
                    full_mean_residual=float(full[mask].mean(dtype=np.float64)),
                    missed_cells=int(np.count_nonzero(gap[mask] > 0)),
                    mean_excess=float(gap[mask].mean()),
                    p95_excess=float(np.percentile(gap[mask], 95)),
                    mean_second_excess=float(second_gap[mask].mean()))

    # Even maximal distances can tie. A masked self-edge is never a real nearest neighbor.
    nearest = d == full[:, None, :]
    nearest[np.arange(n), np.arange(n), :] = False
    unique = nearest & (nearest.sum(axis=1, keepdims=True) == 1)
    standalone = (d.sum(axis=(0, 2), dtype=np.float64) - 2 * 576) / ((n - 1) * 576)
    return dict(indices=indices.tolist(), all=stats(np.ones(n, dtype=bool)),
                selected=stats(selected), omitted=stats(~selected),
                by_reference=dict(singleton_mean=standalone.tolist(),
                                  unique_best_cells=unique.sum(axis=(0, 2)).tolist()),
                by_query=dict(missed_cells=(gap > 0).sum(axis=1).tolist(),
                              mean_excess=gap.mean(axis=1).tolist(),
                              second_excess=second_gap.tolist()))
