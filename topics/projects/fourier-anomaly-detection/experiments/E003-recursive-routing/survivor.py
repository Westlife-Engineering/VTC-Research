"""R93. Single greedy LF trajectory with an image-level survival weight."""
import ctypes
from functools import cache
from hashlib import sha256
from numbers import Real
import operator

import numpy as np

from control import R, get
from runio import sha_tensor


SO = R / "build/survivor_v1.so"
N = 576
F = np.float32
REAL = ["r93_b1", "r93_b2", "r93_a1"]
HALF = "r93_half"
PERM = [a+"_perm" for a in REAL]
ARMS = [*REAL, HALF, *PERM]
ALL = ARMS


def needs(arm):
    if arm not in ARMS:
        raise KeyError(arm)
    if arm in REAL[:2]:
        return (8, 24), ("merger", "layer8", "layer24")
    return (), ("merger",)


@cache
def native():
    lib = ctypes.CDLL(str(SO))
    lib.survivor_select.argtypes = [ctypes.c_int, ctypes.c_float] + [ctypes.c_void_p]*5
    lib.survivor_select.restype = ctypes.c_int
    return lib


def _array(x, shape):
    if (not isinstance(x, np.ndarray) or x.shape != shape or x.dtype != F
            or not x.flags.c_contiguous or not x.flags.aligned or not np.isfinite(x).all()):
        raise ValueError(f"expected contiguous finite FP32 {shape}")
    return x


def select(gram, a, residual, p, k=192, *, verify=False):
    """Return the native greedy order, with optional independent post-map NumPy check."""
    if isinstance(k, (bool, np.bool_)) or not 1 <= operator.index(k) <= N:
        raise ValueError("invalid budget")
    k = operator.index(k)
    if isinstance(p, (bool, np.bool_)) or not isinstance(p, Real) or not 0 < p <= 1:
        raise ValueError("invalid survival probability")
    scale = F(2*float(p))
    if scale <= 0:
        raise ValueError("unrepresentable weight")
    g = _array(gram, (N, N))
    x = _array(a, (N,))
    r = _array(residual, (N, N))
    if not 0 <= x.min() <= x.max() <= 2 or max(abs(g).max(), abs(r).max()) > 1.001:
        raise ValueError("expected cosine geometry")
    d, rd = F(1)-g, F(1)-r
    order = np.empty(k, np.int64)
    status = native().survivor_select(k, scale, d.ctypes.data, g.ctypes.data, x.ctypes.data,
                                       rd.ctypes.data, order.ctypes.data)
    if status or not 0 <= order.min() <= order.max() < N or len(np.unique(order)) != k:
        raise RuntimeError(f"invalid survivor trajectory ({status})")
    if verify:
        from survivor_verify import reference
        assert np.array_equal(order, reference(g, x, r, p, k))
    return order


def _values(maps, shape):
    if (not isinstance(maps, np.ndarray) or maps.dtype != F or maps.shape[-len(shape):] != shape
            or not 0 <= maps.min() <= maps.max() <= 2):
        raise ValueError("invalid normal distance maps")
    return maps.astype(np.float64)


def _peaks(b):
    pair = np.partition(b, -2, axis=-1)[..., -2:]
    return pair.max(axis=-1), pair.sum(axis=-1)


def metrics(maps):
    """Q09 order [...,4,576] to b1, b2, a1. Ignore layer 16 entirely."""
    if not isinstance(maps, np.ndarray) or maps.shape[-2:] != (4, N):
        raise ValueError("expected four distance fields")
    x = _values(maps[..., [0, 1, 3], :], (3, N))
    b = x[..., 0, :]+x[..., 1, :]+x[..., 2, :]
    return np.stack((*_peaks(b), x[..., 0, :].max(axis=-1)), axis=-1)


def _stat(x, axis):
    if axis == 2:
        return _values(x, (N,)).max(axis=-1)
    v = _values(x, (3, N))
    b = v[..., 0, :]+v[..., 1, :]+v[..., 2, :]
    if axis == 0:
        return b.max(axis=-1)
    return np.partition(b, -2, axis=-1)[..., -2:].sum(axis=-1)


def _sha(x):
    return sha256(x.tobytes(order="C")).hexdigest()


@cache
def assignment():
    """Read the signed D93 table only in the negative-control branch."""
    from study import path_for
    return get(path_for("D93", "out/assignment.json"))


def _weight(f, arm, a):
    n = f.bank.n
    if arm == HALF:
        return 1, 2, None, None, None, _sha(a)
    if arm in PERM:
        # No prompts, IDs or outcomes are passed to the native selector.
        if not hasattr(f, "_r93_visual"):
            f._r93_visual = sha_tensor(f.p.query)
        triple = assignment()[f.bank.name][f._r93_visual]
        if (type(triple) is not list or len(triple) != 3
                or any(type(v) is not int or not 1 <= v <= n+1 for v in triple)):
            raise ValueError("invalid D93 numerators")
        return triple[PERM.index(arm)], n+1, None, None, None, _sha(a)
    axis = REAL.index(arm)
    if axis == 2:
        maps, normal = a, f.bank.normal[:, 0]
    else:
        maps = np.stack([a, f.layer(8).cpu().numpy(), f.layer(24).cpu().numpy()])
        normal = f.bank.normal[:, [0, 1, 3], :]
    value = float(_stat(maps, axis))
    support = _stat(normal, axis)
    if support.shape != (n,):
        raise ValueError("support size drift")
    num = 1+int(np.count_nonzero(support >= value))
    ties = int(np.count_nonzero(support == value))
    return num, n+1, value, ties, _sha(support), _sha(maps)


def pick(f, arm, k=192):
    """Worker boundary. No route uses another arm's decisions or readout."""
    needs(arm)
    if k != 192:
        raise ValueError("R93 requires 192 rows")
    a = f.a.cpu().numpy()
    num, den, value, ties, source, signature = _weight(f, arm, a)
    p = num/den
    g, r = f.gram, f.residual
    order = select(g, a, r, p, k, verify=bool(f.p.blocks))
    if arm == HALF:
        import tracks
        expected, _ = tracks.select(tracks.LOW_FIXED, k, g, a, r, schedule="off")
        assert np.array_equal(order, expected)
    if not hasattr(f, "_r93_shared"):
        f._r93_shared = dict(gram_sha=_sha(g), residual_sha=_sha(r), merger_sha=_sha(a),
                             nearest_sha=sha_tensor(f.indices[:, 0]), nn_sha=sha_tensor(f.indices))
    return order, dict(action=arm, branch="single", x=None, steps=k, tracks={arm: k},
                       references=f.bank.n, p_num=num, p_den=den, p=p, scale=float(F(2*p)),
                       value=value, support_ties=ties, support_sha=source, maps_sha=signature,
                       permuted=arm in PERM, **f._r93_shared)


def audit(root, frozen):
    from survivor_verify import audit as check
    return check(root, frozen)
