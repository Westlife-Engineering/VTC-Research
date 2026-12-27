"""Exact low-FPR ranking under a uniform, within-product budget shuffle."""
from functools import lru_cache
from math import comb
import numpy as np


@lru_cache(maxsize=65536)
def probability(n, normals, m, budget, trigger, shared, head, tail):
    """Joint probability of an action for the positive and beating m normals.

    Rank against a uniformly drawn subset of m out of the normals. Uniformly
    distribute exactly budget second reads among all n items, without using
    labels. For this positive score, h of the m chosen negatives must receive
    the head and t must receive the tail. Others can take either computation.
    Each qualifying assignment is counted once. Comparisons are strict.
    """
    assert 0 <= trigger <= 1 and m <= normals < n and 0 <= budget <= n
    total = 0
    for h in range(min(head, m) + 1):
        for t in range(max(0, m - h - shared), min(m - h, tail) + 1):
            k = budget - trigger - t
            remaining = n - 1 - h - t
            if 0 <= k <= remaining:
                total += (comb(head, h) * comb(tail, t) * comb(shared, m - h - t)
                          * comb(remaining, k))
    return total / (comb(n, budget) * comb(normals, m))


def shuffled(matrix, n, negatives, positives, budget, m=14):
    """For each positive, two joint probabilities indexed by actual action."""
    assert matrix.ndim == 2 and matrix.shape[1] == 2 and len(matrix) >= n
    assert np.isfinite(matrix).all() and 0 <= budget <= n
    assert not set(negatives) & set(positives)
    assert min(negatives) >= 0 and max(negatives) < n
    assert min(positives) >= 0 and max(positives) < n
    beats = matrix[positives, :, None, None] > matrix[negatives]
    left, right = beats[..., 0], beats[..., 1]
    shared = (left & right).sum(-1)
    head = left.sum(-1) - shared
    tail = right.sum(-1) - shared
    p = np.empty_like(head, dtype=float)
    for i, a in np.ndindex(p.shape):
        p[i, a] = probability(n, len(negatives), m, int(budget), a,
                              int(shared[i, a]), int(head[i, a]), int(tail[i, a]))
    assert np.all(p >= 0) and np.all(p <= np.array([1-budget/n, budget/n])+1.e-12)
    return p
