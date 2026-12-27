"""E003 closed-loop risk, step-only control and fixed second-largest risk."""

import ctypes
from functools import cache
import operator

import numpy as np

from control import R
from frontend import FULL_GRID, Fields, Product
from route_arms import row_signature


_MODES = {"recur_j": 0, "recur_t": 1, "recur_2": 2}
SO = R / "build/recursive_v1.so"


def arms():
    return list(_MODES)


def needs(arm):
    if arm not in _MODES:
        raise KeyError(arm)
    return (), ("merger",)


@cache
def native():
    lib = ctypes.CDLL(str(SO))
    lib.recursive_select.argtypes = (ctypes.c_int,) * 4 + (ctypes.c_void_p,) * 5
    lib.recursive_select.restype = ctypes.c_int
    return lib


def _table(loo, limit):
    # The smallest remaining global rank j never exceeds the current step t.
    x = np.asarray(loo, dtype=np.float32)
    if (x.ndim != 2 or not 2 <= len(x) <= 65536 or not 2 <= limit <= x.shape[1] <= 576
            or not np.isfinite(x).all()):
        raise ValueError("expected finite [support images,cells] LOO distances")
    return np.sort(x, axis=1)[:, ::-1][:, 1:limit].T.copy(order="C")


def _run(a, distance, table, k, mode, trace):
    mode_id = _MODES[mode]
    x, d = (np.require(v, dtype=np.float32, requirements=("C", "A")) for v in (a, distance))
    n = x.size
    if x.ndim != 1 or not 2 <= k <= n <= 576 or not np.isfinite(x).all():
        raise ValueError("invalid anomaly vector or selection budget")
    if d.shape != (n, n) or not (d.min() >= 0 and d.max() <= 2):
        raise ValueError("invalid cosine distance matrix")
    if (table.ndim != 2 or table.dtype != np.float32 or not table.flags.c_contiguous
            or not table.flags.aligned or not 2 <= table.shape[1] <= 65536
            or table.shape[0] < (1 if mode == "recur_2" else k - 1)):
        raise ValueError("incomplete order statistics")
    out = np.empty(k, dtype=np.int64)
    path = np.empty((k - 1, 3), dtype=np.int32) if trace else None
    status = native().recursive_select(n, k, table.shape[1], mode_id, x.ctypes.data,
                                       d.ctypes.data, table.ctypes.data, out.ctypes.data,
                                       path.ctypes.data if trace else None)
    if status:
        raise RuntimeError(f"recursive selector failed ({status})")
    return (out, path) if trace else out


def select(a, distance, loo, k=192, mode="recur_j", trace=False):
    """Standalone replay. Trace rows for t=2..k contain j, used rank, and 2m*r."""
    k = operator.index(k)
    if np.shape(loo)[1:] != (np.size(a),):
        raise ValueError("LOO cells must match query cells")
    table = _table(loo, 2 if mode == "recur_2" else k)
    return _run(a, distance, table, k, mode, trace)


def summarize(order, path, m):
    """Small JSON record. The full integer trajectory can be reconstructed offline."""
    j, used, num = path.T
    steps = np.arange(2, len(order) + 1)
    assert 2 <= m and path.shape == (len(order) - 1, 3)
    assert (np.diff(j) >= 0).all() and (2 <= j).all() and (j <= steps).all()
    assert (num >= 0).all() and (num <= 2 * m).all()
    prefix = min(72, len(order))
    return dict(r_changes=int(np.count_nonzero(np.diff(num))),
                r_mean=int(num.sum()) / (2 * m * len(num)), r_first=int(num[0]) / (2 * m),
                r_last=int(num[-1]) / (2 * m), denominator=2 * m,
                j_distinct=int(np.unique(j).size), j_last=int(j[-1]),
                j_behind=int(np.count_nonzero(j < steps)), used_last=int(used[-1]),
                prefix=prefix, prefix_sha=row_signature(order[:prefix].astype("<i8", copy=False)),
                path_sha=row_signature(path.astype("<i4", copy=False)))


def _route(f, arm, k, table, *, audit):
    if f.p.shape != FULL_GRID or k not in (72, 192):
        raise ValueError("E003 requires the full grid with 72 or 192 kept rows")
    before = f.transferred
    reused = "a" in f.saved
    a = f.a.cpu().numpy()
    distance = np.float32(1) - np.clip(f.gram, -1, 1)
    value = _run(a, distance, table, k, arm, audit)
    info = dict(action=arm, branch="single", x=None, steps=k, search_reused=reused,
                bank_bytes=f.transferred - before, references=table.shape[1])
    if audit:
        order, path = value
        info.update(risk_trace=summarize(order, path, table.shape[1]),
                    maps_sha=row_signature(a), distance_sha=row_signature(distance),
                    reference_sha=row_signature(table))
        return order, info
    return value, info


def pick(f, arm, k=192):
    """worker.py quality extension. Cached a must come from this same full bank."""
    needs(arm)
    limit = 2 if arm == "recur_2" else 192
    if not hasattr(f.bank, "_recursive_statistics"):
        f.bank._recursive_statistics = {}
    stats = f.bank._recursive_statistics
    if limit not in stats:
        stats[limit] = _table(f.bank.normal[:, 0, :], limit)
        assert np.array_equal(stats[limit][0], f.bank.dist)
    return _route(f, arm, k, stats[limit], audit=True)


class _Host:
    """Timed requests retain just the merger tensor and order statistics."""

    def __init__(self, product, arm):
        self.arm = arm
        self.raw = {"merger": product.raw["merger"]}
        self.table = _table(product.normal[:, 0, :], 2 if arm == "recur_2" else 192)
        assert np.array_equal(self.table[0], product.dist)
        tensor = self.raw["merger"]
        self.resident_bytes = tensor.nbytes + self.table.nbytes
        self.metadata = dict(product=product.name, source=product.source_sha, normal=product.normal_sha,
                             references=product.n, pinned=tensor.is_pinned(), tensors={"merger": tensor.nbytes},
                             tensor_bytes=tensor.nbytes, statistic_bytes=self.table.nbytes,
                             reference_sha=row_signature(self.table), resident_bytes=self.resident_bytes)

    def pick(self, p, k=192):
        return _route(Fields(p, self), self.arm, k, self.table, audit=False)


def preload(name, arm, *, pin=True):
    """online.py timing interface. New Fields per request. No quality caches."""
    needs(arm)
    native()
    return _Host(Product(name, ("merger",), pin=pin), arm)
