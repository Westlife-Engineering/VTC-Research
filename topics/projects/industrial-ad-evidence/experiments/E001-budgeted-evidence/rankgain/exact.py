"""Expectations of strict high-tail ranks and the signed marginal of each request."""

from functools import lru_cache
from math import comb
import numpy as np


def marginal(scores, y, p, m=14):
    """Mean exceedance, gradient, per-positive probability by own action.

    Each workpiece receives its own independent Bernoulli decision. A set
    of controls is sampled without replacement. F is affine in each p_i
    separately, so dF/dp_i equals the exact change from off to on.
    """
    s = np.asarray(scores)
    p = np.broadcast_to(np.asarray(p, dtype=float), (len(s),))
    pos = np.flatnonzero(y)
    neg = np.flatnonzero(~y)
    assert y.dtype == bool and len(pos) > 0 and len(neg) >= m > 0 and s.shape == (len(y), 2)
    assert np.all((p >= 0) & (p <= 1)) and np.isfinite(s).all()
    beats = (s[pos, :, None, None] > s[neg]).astype(float)
    diff = beats[..., 1] - beats[..., 0]
    prob = beats[..., 0] + diff * p[neg]
    # Coefficients in product_j (1 + q_j * t), through order m.
    state = np.zeros((len(neg) + 1, len(pos), 2, m + 1))
    state[0, :, :, 0] = 1.0
    for j, q in enumerate(np.moveaxis(prob, 2, 0)):
        state[j + 1] = state[j]
        state[j + 1, :, :, 1:] += state[j, :, :, :-1] * q[:, :, None]
    den = comb(len(neg), m)
    both = state[-1, :, :, m] / den
    grad = np.zeros(len(s))
    grad[pos] = (both[:, 1] - both[:, 0]) / len(pos)
    weight = np.column_stack((1 - p[pos], p[pos])) / len(pos)
    adj = np.zeros_like(state[-1])
    adj[:, :, m] = weight / den
    for j in range(len(neg) - 1, -1, -1):
        grad[neg[j]] = (np.sum(adj[:, :, 1:] * state[j, :, :, :-1], 2) * diff[:, :, j]).sum()
        adj[:, :, :-1] += adj[:, :, 1:] * prob[:, :, j, None]
    return float((weight * both).sum()), grad, both


@lru_cache(maxsize=131072)
def local(n, budget, both, first, last, m):
    """Expected numbers of j-element winning subsets, j=0..m in one band."""
    z = np.zeros(m + 1)
    total = comb(n, budget)
    for h in range(min(first, n - budget, m) + 1):
        for t in range(min(last, budget, m - h) + 1):
            count = comb(first, h) * comb(last, t) * comb(n - t - h, budget - t) / total
            for k in range(min(both, m - h - t) + 1):
                z[k + h + t] += comb(both, k) * count
    return z


def stratified(scores, neg, pos, call, bands, m=14):
    """Joint positive action & rank probability under within-band permutations."""
    assert len(neg) >= m and call.dtype == bool and len(scores) == len(call) == len(bands)
    classes = []
    for c in np.unique(bands):
        members = bands == c
        n = members.sum().item()
        k = int(call[members].sum())
        use = neg[members[neg]]
        classes.append((members, n, k, use))
    ans = np.zeros((len(pos), 2))
    for i, j in enumerate(pos):
        for a in (0, 1):
            coef = np.array([1.0])
            factor = 1.0
            for members, n, k, use in classes:
                inside = int(members[j])
                if inside:
                    factor = (k if a else n - k) / n
                    if factor == 0:
                        break
                ok = scores[j, a] > scores[use]
                both = int(ok.all(1).sum())
                h, t = ok.sum(0) - both
                q = local(n - inside, k - a * inside, both, int(h), int(t), m)
                coef = np.convolve(coef, q)[: m + 1]
            if factor:
                ans[i, a] = factor * coef[m] / comb(len(neg), m)
    return ans
