"""Paired normal-sample transitions under one-bank-entry perturbations."""

from math import comb
import numpy as np


def probability(count, n, m=14):
    if not 1 <= m <= n:
        raise ValueError("m must fit the normal pool")
    return np.array([comb(i, m) / comb(n, m) for i in range(n + 1)])[count]


def change(old, new, m=14):
    """Paired probabilities and a symmetric split among pivotal normals per change."""
    assert old.shape == new.shape and old.dtype == new.dtype == bool
    n = old.shape[-1]
    mass = lambda a: probability(a.sum(-1), n, m)
    common = mass(old & new)
    gain = mass(new) - common
    loss = mass(old) - common

    def assign(idx, e):
        return idx * (e / np.maximum(idx.sum(-1), 1))[..., None]

    witness = assign(new & ~old, gain) - assign(old & ~new, loss)
    np.testing.assert_allclose(witness.sum(-1), gain - loss, atol=1e-12)
    return gain, loss, witness


def edges(k, kind):
    """Add or replace a single witness. Directed swaps pair both orientations."""
    if not 1 <= k <= 7 or kind not in ("add", "swap"):
        raise ValueError("k from 1 to 7, add or swap")
    out = []
    for a in range(1, 256):
        if a.bit_count() != k:
            continue
        for j in range(8):
            if a & (1 << j):
                continue
            b = a | (1 << j)
            if kind == "add":
                out.append((a - 1, b - 1, j))
            else:
                for t in range(8):
                    if a & (1 << t):
                        out.append((a - 1, (b ^ (1 << t)) - 1, j))
    assert len(out) == comb(8, k) * (8 - k) * (k if kind == "swap" else 1)
    return np.asarray(out).T
