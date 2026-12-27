"""Exact g2 under sparse, nonnegative cell changes."""

from functools import lru_cache
import numpy as np
from peakspace.peaks import select, partition


@lru_cache(None)
def offsets(radius):
    return tuple((dy, dx) for dy in range(-radius, radius + 1) for dx in range(-radius, radius + 1))


def insert(z, pair, n, slot, query, v, total):
    """For each experiment pool only raised patches plus the two original winners."""
    cell = partition("g2", n)[0]
    out = np.broadcast_to(pair, (total, 2)).copy()
    area = z[out]
    assert (v >= z[query]).all()
    touched = np.unique(slot)
    targets = np.r_[slot, np.repeat(touched, 2)]
    q = np.r_[query, np.tile(pair, len(touched))]
    value = np.r_[v, np.tile(z[pair], len(touched))]
    order = np.lexsort((q, cell[q], -value, targets))
    indices = targets[order]
    a = order[np.r_[True, np.diff(indices) != 0]]
    np.testing.assert_array_equal(targets[a], touched)
    out[touched, 0] = q[a]
    area[touched, 0] = value[a]
    rest = order[cell[q[order]] != cell[out[indices, 0]]]
    b = rest[np.r_[True, np.diff(targets[rest]) != 0]]
    np.testing.assert_array_equal(targets[b], touched)
    out[touched, 1] = q[b]
    area[touched, 1] = value[b]
    return area.astype(float).mean(1), out


def remove(d, coords, within, radius, n):
    cells = n * n
    full = d.min(1)
    best = d.argmin(1)
    second = np.partition(d, 1, axis=1)[:, 1]
    assert np.array_equal(full, within[:, 0])
    init = select(full[None], n, "g2")
    y, x = np.divmod(coords.astype(int), n)
    pick = []
    candidates = []
    for dy, dx in offsets(radius):
        cy, cx = y[:, 0] + dy, x[:, 0] + dx
        q = np.flatnonzero((cy >= 0) & (cy < n) & (cx >= 0) & (cx < n))
        pick.extend((best[q] * cells + cy[q] * n + cx[q]).tolist())
        candidates.extend(q.tolist())
    limit = cells * d.shape[1]
    slot = np.array(pick)
    q = np.array(candidates)
    cy, cx = np.divmod(slot % cells, n)
    valid = (abs(y[q] - cy[:, None]) > radius) | (abs(x[q] - cx[:, None]) > radius)
    assert valid.any(1).all()
    rank = valid.argmax(1)
    alt = within[q, rank]
    v = np.minimum(alt, second[q])
    score, peaks = insert(full, init.positions[0], n, slot, q, v, limit)
    assert np.all(score >= init.score[0])
    count = lambda mask: np.bincount(slot[mask], minlength=limit).astype(np.uint16)
    changed = v > full[q]
    data = dict(
        raw=score,
        peaks=peaks.astype(np.uint16),
        raised=count(changed),
        switched=count(changed & (alt > second[q])),
        same=count(changed & (alt < second[q])),
        blocked=count(changed & np.isin(q, init.positions[0])),
        max_gain=np.zeros(limit, np.float32),
        total_gain=np.zeros(limit, np.float32),
    )
    np.maximum.at(data["max_gain"], slot, v - full[q])
    np.add.at(data["total_gain"], slot, v - full[q])
    return data, (slot, q, v)


def replace(field, updates, k):
    slot, q, v = updates
    hits = slot == k
    z = field.copy()
    z[q[hits]] = v[hits]
    return z
