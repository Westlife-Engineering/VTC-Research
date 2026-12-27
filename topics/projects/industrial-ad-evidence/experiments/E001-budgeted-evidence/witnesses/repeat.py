"""Enumerate halves. All tie choices are averaged before using held-out observations."""

from itertools import combinations
import numpy as np


def halves(n):
    assert n % 2 == 0
    x = np.asarray(list(combinations(range(n), n // 2)))
    y = np.zeros((len(x), n), np.float64)
    y[np.arange(len(x))[:, None], x] = 1
    assert np.array_equal(y, 1 - y[::-1])
    return y


def evaluate_half(lift, options):
    """Exact mean over folds, including dependence of the complementary fold."""
    n = lift.shape[1]
    masks = halves(n)
    result = {}
    for method, feature in options.items():
        assert feature.shape == lift.shape
        mode = method == "max"
        ids = np.flatnonzero(feature.max(1) > 0)
        if len(ids) == 0 or np.sum(feature.max(0) == 0) >= n // 2:
            ids = np.arange(len(feature))
        z = np.ascontiguousarray(feature[ids].T.astype(np.float64))
        delta = lift[ids]
        full = np.zeros(len(feature))
        v = z.max(0) if mode else z.sum(0)
        if v.max() == 0:
            full[:] = 1 / len(full)
        else:
            full[ids[v == v.max()]] = 1 / (v == v.max()).sum()
        weight = np.zeros(len(feature))
        stats = np.zeros(5)
        for first in range(0, len(masks), 512):
            x = masks[first : first + 512]
            if mode:
                candidate = z[None] * x[:, :, None]
                v = candidate.max(1)
            else:
                v = x @ z
            row, col = np.nonzero(v == v.max(1, keepdims=True))
            chance = 1 / np.bincount(row)[row] / len(masks)
            weight += np.bincount(ids[col], weights=chance, minlength=len(weight))
            if len(row) > 200000:
                raise RuntimeError("all-location tie explosion")
            u = x[row]
            t = delta[col]
            stats += (
                np.stack(
                    [
                        np.sum(t * u, axis=1) * 2 / n,
                        np.sum(t * (1 - u), axis=1) * 2 / n,
                        np.max(t * u, axis=1),
                        np.max(t * (1 - u), axis=1),
                        np.sum((t > 0) * (1 - u), axis=1) * 2 / n,
                    ]
                )
                @ chance
            )
        assert abs(weight.sum() - 1) < 1e-9
        result[method] = dict(
            weight=weight,
            full=full,
            train_mean=stats[0],
            held_mean=stats[1],
            train_max=stats[2],
            held_max=stats[3],
            held_nonzero=stats[4],
        )
    return result
