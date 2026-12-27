"""Joint costs over references. Each within-view patch position is freely chosen."""

import numpy as np


def mapping(low, high, flip=False):
    y = ((2 * np.arange(high) + 1) * low) // (2 * high)
    if flip:
        y = low - 1 - y
    return (y[:, None] * low + y[None, :]).ravel()


def views(x, y):
    """Explicit floating point input arrays (query, reference, position)."""
    if x.shape != y.shape or x.ndim != 3 or x.dtype != y.dtype:
        raise ValueError("two aligned views with identical distance types required")
    free = (x.min(1) + y.min(1)) * 0.5
    same = (x + y).min(1) * 0.5
    assert np.all(same >= free)
    return free, same


def wrong(x, y, k):
    """Distance to nearest aligned pair after a cyclic permutation, without copying both inputs."""
    if not 0 < k < x.shape[1]:
        raise ValueError("non-trivial rotation required")
    a = (x[:, :-k] + y[:, k:]).min(1)
    b = (x[:, -k:] + y[:, :k]).min(1)
    return np.minimum(a, b) * 0.5
