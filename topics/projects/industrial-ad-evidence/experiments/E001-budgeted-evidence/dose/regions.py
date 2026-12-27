"""Label-only geometry for the DOSE8 retrospective audit."""

import numpy as np
from scipy.ndimage import label, generate_binary_structure, binary_erosion
from scipy.spatial import cKDTree, ConvexHull, QhullError, distance
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

DEFS = ("main", "all8", "four", "strict", "bridge5", "bridge15", "ends", "quarter", "halves", "pca")


def coords(ids):
    return np.stack(np.divmod(ids, 1024), axis=-1)


def distance_between(l, r):
    if len(r) > len(l):
        l, r = r, l
    return cKDTree(coords(l)).query(coords(r))[0].min()


def components(ids, connect):
    yy, xx = np.divmod(ids, 1024)
    y = yy - yy.min()
    x = xx - xx.min()
    a = np.zeros((y.max() + 1, x.max() + 1), bool)
    a[y, x] = True
    index, n = label(a, structure=generate_binary_structure(2, connect))
    values = index[y, x] - 1
    assert np.all(values >= 0)
    edge = ~binary_erosion(a)[y, x]
    return values, n, edge


def split(ids, ix, limit):
    order = ix.argsort(kind="stable")
    groups = np.split(ids[order], np.flatnonzero(np.diff(ix[order])) + 1)
    return sorted([a for a in groups if len(a) >= limit], key=lambda a: (-len(a), a[0]))


def join(ids, index, n, edge, r):
    if n < 2:
        return index
    # Only existing pixels are counted. Minimum inter-object distance is attained on a boundary.
    y = cKDTree(coords(ids[edge]))
    pairs = y.query_pairs(r, output_type="ndarray")
    i, j = index[edge][pairs].T
    use = i != j
    z = coo_matrix((np.ones(use.sum(), dtype=bool), (i[use], j[use])), shape=(n, n))
    _, labels = connected_components(z, directed=False)
    return labels[index]


def caps(ids, limit):
    if len(ids) < 2 * limit:
        return {}
    y = coords(ids).astype(float)
    if np.linalg.norm(np.ptp(y, axis=0)) <= 100:
        return {}
    try:
        hull = y[np.sort(ConvexHull(y).vertices)]
    except QhullError:
        hull = y[[0, -1]]
    ds = distance.cdist(hull, hull, "sqeuclidean")
    a, b = np.unravel_index(ds.argmax(), ds.shape)
    if ds[a, b] <= 100**2:
        return {}
    axis = hull[b] - hull[a]
    pca = np.linalg.eigh(np.cov(y.T))[1][:, -1]
    answer = {}
    for name, u, k in [("ends", axis, 3), ("quarter", axis, 4), ("halves", axis, 2), ("pca", pca, 3)]:
        t = y @ u
        t -= t.min()
        span = t.max()
        if span <= 100 * np.linalg.norm(u):
            continue
        # Exact midpoint goes to the first cap only.
        left = t * k <= span
        right = ((span - t) * k <= span) & ~left
        if min(left.sum(), right.sum()) >= limit:
            answer[name] = [ids[left], ids[right]]
    return answer


def partition(ids):
    assert len(ids) and (np.diff(ids) > 0).all()
    ix, n, edge = components(ids, 2)
    limit = max(16, (len(ids) + 19) // 20)
    parts = dict(
        main=split(ids, ix, limit),
        all8=split(ids, ix, 1),
        four=split(ids, components(ids, 1)[0], limit),
        strict=split(ids, ix, max(64, (len(ids) + 9) // 10)),
    )
    for r in (5, 15):
        parts["bridge" + str(r)] = split(ids, join(ids, ix, n, edge, r), limit)
    if len(parts["main"]) == 1:
        parts.update(caps(parts["main"][0], limit))
    return {k: parts.get(k, []) for k in DEFS}
