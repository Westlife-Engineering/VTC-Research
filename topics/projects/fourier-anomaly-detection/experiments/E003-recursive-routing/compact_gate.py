"""G14 numerical gates. No image IDs, predictions, selection actions, or study driver."""

import numpy as np

import reference_gate as reference
from paired import check
from support_pairs import pool


KEYS = ("ff", "fs", "sf", "ss")


def _validate(x, shape, name):
    check(isinstance(x, np.ndarray) and x.shape == shape and x.dtype == np.float32,
          f"expected FP32 {name} of shape {shape}")
    check(0 <= x.min() and x.max() <= 2, f"invalid cosine distances in {name}")


def _combine(full, middle, a):
    """Use independent C-order buffers for both individual and batched maps."""
    maps = {key: x.copy(order="C") for key, x in zip(KEYS, (full, middle, full, middle), strict=True)}
    for key in ("sf", "ss"):
        maps[key][..., 0, :] = a
    return maps


def train(normal, merger_pairs, distances, idx):
    """Refit all four gates on exactly the same ascending subset of support queries."""
    n = len(normal)
    ids = np.asarray(idx)
    check(ids.ndim == 1 and ids.dtype.kind in "iu" and 2 <= len(ids) <= n
          and 0 <= ids[0] and ids[-1] < n and np.all(ids[1:] > ids[:-1]),
          "expected at least two distinct ascending support indices")
    ids = ids.astype(np.intp, copy=False)
    _validate(normal, (n, 4, 576), "normal")
    check(len(distances) == 3, "need block 8, 16 and 24 distances in order")
    all_ids = np.arange(n)
    other = ~np.eye(n, dtype=bool)
    check(merger_pairs.shape == (n, n, 576) and merger_pairs.dtype == np.float32,
          "expected FP32 directed merger distances")
    _validate(merger_pairs[other], (n*(n-1), 576), "merger pairs")
    # R00 marks self by 2. Mask explicitly even when every other distance is also 2.
    merger = merger_pairs.copy()
    merger[all_ids, all_ids] = np.inf
    check(np.array_equal(merger.min(1), normal[:, 0]), "full merger LOO mismatch")
    for j, d in enumerate(distances, 1):
        check(d.shape == (n,n,2304) and d.dtype == np.float32
              and np.isposinf(d[all_ids, all_ids]).all(), "invalid D09 matrix or diagonal")
        _validate(d[other], (n*(n-1), 2304), f"tap {j*8} pairs")
        check(np.array_equal(pool(d, all_ids, all_ids), normal[:, j]), "full tap LOO mismatch")

    full = normal[ids]
    middle, source, held = reference.partial_fit(normal, distances, ids.tolist(), "loo")
    check(not held and source == ids.tolist() and np.array_equal(full[:,0], middle[:,0]),
          "unexpected fit population")
    small = merger[np.ix_(ids, ids)].min(1)
    check(np.all(small >= full[:,0]) and np.all(middle[:,1:] >= full[:,1:]),
          "a support sublibrary improved a nearest distance")
    return {key: reference.estimate(x) for key, x in _combine(full, middle, small).items()}


def fields(full, middle, a):
    """Compose query maps, preserving the actual small-bank merger output exactly."""
    _validate(full, (4,576), "full query")
    _validate(middle, (4,576), "middle-only query")
    _validate(a, (576,), "physical small-bank merger")
    check(np.array_equal(middle[0], full[0]) and np.all(middle[1:] >= full[1:]),
          "middle-only reduction must use the same full merger and nested tap bank")
    return _combine(full, middle, a)


def evaluate(full, middle, a, fits):
    """Return {key: (branch, action, signals)} using the original binary PKB rule."""
    check(set(fits) == set(KEYS), "need exactly the four compact gate fits")
    return {key: reference.route(x, fits[key]) for key, x in fields(full, middle, a).items()}
