"""Exact nearest pixels under a union of oriented 2:1 ellipses or circles."""

from math import gcd
import numpy as np

BUDGET = (512, 2048, 8192)
K = max(BUDGET)
AXES = ("circle", "axis", "normal", "horizontal", "vertical", "donor")
EXTRA = ("third", "mirror", "misplaced", "delay512", "delay2048", "axis512")


def tangent(pair, n):
    v = np.array(divmod(int(pair[1]), n)) - np.array(divmod(int(pair[0]), n))
    g = gcd(*v)
    return tuple(v // g) if g else (0, 1)


def normal(axis):
    return -axis[1], axis[0]


def first(ids, scores, k=K):
    """Unsorted intermediate lattice, including ties on the last score."""
    cut = np.partition(scores, k - 1)[k - 1]
    eligible = np.flatnonzero(scores <= cut)
    order = np.lexsort((ids[eligible], scores[eligible]))[:k]
    ix = eligible[order]
    return ids[ix], scores[ix]


def single(point, n, axis=None, half=0):
    # Common denominator 4*(axis dot axis)*(2*n)^2. A circle uses axis norm one.
    y, x = divmod(int(point), n)
    assert 0 <= y < n and 0 <= x < n <= 840
    u, v = axis if axis is not None else (0, 1)
    scale = int(u * u + v * v)
    assert 1 <= scale <= 2 * 839**2
    for radius in ((86, 128) if axis is None else (104, 160, 232)):
        cy = (2 * y + 1) * 1024
        cx = (2 * x + 1) * 1024
        y0 = cy // (2 * n)
        x0 = cx // (2 * n)
        yy = np.arange(max(0, y0 - radius), min(1024, y0 + radius + 1), dtype=np.int64)[:, None]
        xx = np.arange(max(0, x0 - radius), min(1024, x0 + radius + 1), dtype=np.int64)
        dy = (2 * yy + 1) * n - cy
        dx = (2 * xx + 1) * n - cx
        # Worst magnitude <= 8 * (2*839^2) * (2*840*233)^2 < 2^63.
        val = (dy**2 + dx**2) * (4 * scale)
        if axis is not None:
            projected = dy * u + dx * v
            if half:
                projected = np.maximum(0, half * projected)
            val -= 3 * projected**2
        if val.size < K:
            continue
        lower = scale * (2 * n * radius) ** 2 * (4 if axis is None else 1)
        if np.partition(val.ravel(), K - 1)[K - 1] < lower:
            return first((yy * 1024 + xx).ravel(), val.ravel())
    raise AssertionError("exterior score bound not reached")


def merge(left, right, delay=0):
    """Both tuples sorted using the same unit. Delay preserves a prefix of the left."""
    a, x = left
    b, y = right
    if delay:
        y = y + x[delay - 1] + 1
    # At most the first K from either input are necessary for the union's first K.
    ids = np.r_[a, b]
    score = np.r_[x, y]
    order = ids.argsort(kind="stable")
    ids = ids[order]
    start = np.r_[0, np.flatnonzero(ids[:-1] != ids[1:]) + 1]
    q = first(ids[start], np.minimum.reduceat(score[order], start))
    if delay:
        np.testing.assert_array_equal(q[0][:delay], a[:delay])
    return q


def trio(main, third, delay, scale=1):
    return merge(main, (third[0], third[1] * scale), delay)


def generate(pair, n, donor, old=None, wrong=None):
    axis = tangent(pair, n)
    choices = [None, axis, normal(axis), (0, 1), (1, 0), donor]
    order = {}
    seen = {}

    def items(k, angle=None):
        key = int(k), angle
        if key not in seen:
            seen[key] = single(k, n, angle)
        return seen[key]

    for name, q in zip(AXES, choices, strict=True):
        order[name] = merge(items(pair[0], q), items(pair[1], q))
    if old is not None:
        y, x = np.divmod([pair[0], old], n)
        v = np.clip([2 * y[0] - y[1], 2 * x[0] - x[1]], 0, n - 1)
        mirror = v[0] * n + v[1]
        for name, j, d in [
            ("third", old, 0),
            ("mirror", mirror, 0),
            ("misplaced", wrong, 0),
            ("delay512", old, 512),
            ("delay2048", old, 2048),
        ]:
            order[name] = trio(order["circle"], items(j), d)
        order["axis512"] = trio(order["axis"], items(old), 512, int(np.dot(axis, axis)))
    return {k: v[0].astype(np.int32) for k, v in order.items()}
