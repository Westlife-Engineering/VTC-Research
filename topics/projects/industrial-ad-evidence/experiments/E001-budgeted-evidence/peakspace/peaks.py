"""DINO9. Spatial pooling on an unchanged 14px patch raster."""

from dataclasses import dataclass
from functools import lru_cache
import numpy as np

SIZES = (280, 336, 672, 784, 896)
GRID = ("g2", "g2x", "g2y", "g2xy", "g4", "g4x", "g4y", "g4xy", "physical10")
EXTRA = ("one", "pair", "eight", "far32", "far64", "far100", "heavy64")
ARMS = GRID + EXTRA


@lru_cache(maxsize=5)
def coords(n):
    ids = np.arange(n * n)
    return ids // n, ids % n


@lru_cache(maxsize=50)
def partition(arm, n):
    assert arm in GRID
    if arm == "physical10":
        y = x = ((2 * np.arange(n) + 1) * 10) // (2 * n)
    else:
        size = int(arm[1])
        y = (np.arange(n) + ("y" in arm) * (size // 2)) // size
        x = (np.arange(n) + ("x" in arm) * (size // 2)) // size
    label = (y[:, None] * (x[-1] + 1) + x[None]).ravel()
    order = label.argsort(kind="stable")
    sizes = np.bincount(label)
    assert sizes.min() >= 1
    start = np.cumsum(sizes) - sizes
    return label, order, start, sizes


def get(x, ix):
    return np.take_along_axis(x, ix, axis=1)


def distance(ids, n):
    y, x = coords(n)
    a, b = ids[:, 0], ids[:, 1]
    return np.hypot(y[a] - y[b], x[a] - x[b]) * (1024.0 / n)


def local_order(ids, n):
    # Order by distance to the selected point set, then by raster index.
    y, x = coords(n)
    distances = np.full((len(ids), n * n), 2 * n * n + 1, np.int64)
    for i in ids.T:
        d = (y[None] - y[i, None]) ** 2 + (x[None] - x[i, None]) ** 2
        np.minimum(distances, d, out=distances)
    index = distances * (n * n) + np.arange(n * n)[None]
    keep = np.argpartition(index, 7, axis=1)[:, :8]
    assert (get(distances, keep) == 0).sum() == ids.size
    return keep


@dataclass
class Peak:
    score: np.ndarray
    positions: np.ndarray
    threshold: np.ndarray
    cells: np.ndarray | None
    pool: int


def select(x, n, arm):
    assert x.ndim == 2 and x.shape[1] == n * n
    cells = None
    pool = n * n
    if arm in GRID:
        labels, order, start, sizes = partition(arm, n)
        scores = np.maximum.reduceat(x[:, order], start, axis=1)
        cells = np.argsort(-scores, axis=1, kind="stable")[:, :2]
        pool = len(start)
        winners = []
        for js in cells.T:
            candidates = start[js, None] + np.arange(sizes.max())[None, :]
            ids = order[np.minimum(candidates, (start[js] + sizes[js] - 1)[:, None])]
            peak = get(x, ids).argmax(1)
            winners.append(get(ids, peak[:, None])[:, 0])
        ids = np.stack(winners, axis=1)
        np.testing.assert_array_equal(labels[ids], cells)
    elif arm in ("one", "pair", "eight"):
        k = {"one": 1, "pair": 2, "eight": 8}[arm]
        ids = np.argsort(-x, axis=1, kind="stable")[:, :k]
    else:
        radius = {"far32": 32, "far64": 64, "far100": 100, "heavy64": 64}[arm]
        first = x.argmax(1)
        y, col = coords(n)
        dsq = (y[None] - y[first, None]) ** 2 + (col[None] - col[first, None]) ** 2
        allowed = dsq * 1024**2 > (radius * n) ** 2
        second = np.where(allowed, x, -np.inf).argmax(1)
        ids = np.stack((first, second), axis=1)
        assert (distance(ids, n) > radius).all()
    data = get(x, ids)
    assert (data[:, 0] == x.max(1)).all()
    value = data.astype(float).mean(1)
    if arm == "heavy64":
        value = (data[:, 0].astype(float) * 3 + data[:, 1]) / 4
    return Peak(value, ids, data[:, -1], cells, pool)


def localize(peak, arm, tiny, mask, n):
    ids = peak.positions[tiny]
    picked = get(mask, ids)
    region = local_order(ids, n)
    equal = get(mask, region).sum(1)
    if arm in GRID:
        _, order, start, sizes = partition(arm, n)
        cells = peak.cells[tiny]
        counts = np.add.reduceat(mask[:, order], start, axis=1)
        box = get(counts, cells).sum(1)
        area = sizes[cells].sum(1)
    else:
        box = picked.sum(1)
        area = np.full(len(ids), ids.shape[1])
    result = dict(
        first=picked[:, 0] > 0,
        hit=picked.sum(1) > 0,
        hit8=equal > 0,
        box=box > 0,
        cover=picked.sum(1) / mask.sum(1),
        cover8=equal / mask.sum(1),
        boxcover=box / mask.sum(1),
        boxarea=area / (n * n),
    )
    assert np.all(result["first"] <= result["hit"])
    assert np.all(result["hit"] <= result["hit8"]) and np.all(result["hit"] <= result["box"])
    return result


def certificates(x, upper, peak, n, arm, margin):
    # An upper bound below the last contributing peak cannot affect a
    # fixed grid, greedy suppression after the true first peak, or top-k.
    u = upper.astype(float) + margin
    assert np.all(u >= x)
    keep = u >= peak.threshold[:, None]
    approx = select(np.where(keep, x, -np.inf), n, arm)
    np.testing.assert_array_equal(approx.positions, peak.positions)
    np.testing.assert_array_equal(approx.score, peak.score)
    need = keep.sum(1)
    work = np.where(need <= 64, 64, np.where(need <= 256, 64 + 256, 64 + 256 + n * n))
    return need, work
