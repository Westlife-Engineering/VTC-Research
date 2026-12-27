"""R78. Parameter-free tests of alignment on a 24 x 24 torus."""

import numpy as np


GROUPS = {"late": (0, 3, 1, 2), "split": (0, 1, 2, 3)}
RULES = ("pair", "cheap", "upper", "single")
SIDE = 24
N = SIDE*SIDE
BLIND = 12*SIDE
_IDS = np.arange(N, dtype=np.intp)


def _indices():
    row, col = divmod(_IDS, SIDE)
    table = (row[:, None]+row) % SIDE * SIDE + (col[:, None]+col) % SIDE
    table.flags.writeable = False
    return table


_INDEX = _indices()  # [delta, i] -> row-major cell i + delta, wrapping each axis separately


def _fields(d, group):
    d = np.asarray(d)
    if (d.shape != (4, N) or d.dtype != np.float32 or not 0 <= d.min() <= d.max() <= 2
            or not isinstance(group, str) or group not in GROUPS):
        raise ValueError("expected FP32 distances [4,576] in [0,2] and a known group")
    i, j, k, l = GROUPS[group]
    a = d.astype(np.float64)
    return a[i]+a[j], a[k]+a[l]


def _scores(x, y):
    value = y[_INDEX]
    value += x
    peak = value.argmax(axis=1)
    first = value[_IDS, peak]
    value[_IDS, peak] = -np.inf  # remove exactly one cell, including in a tie
    return first + value.max(axis=1)


def _roll(y, delta):
    dy, dx = divmod(int(delta), SIDE)
    return np.roll(y.reshape(SIDE, SIDE), (-dy, -dx), axis=(0, 1)).ravel()


def _oracle(x, y):
    out = np.empty(N, dtype=np.float64)
    for delta in range(N):
        ordered = np.sort(x+_roll(y, delta))
        out[delta] = ordered[-1]+ordered[-2]
    return out


def scores(d, group, *, oracle=False):
    """F[24*dy+dx] for Y(i + delta). A positive displacement reads forward."""
    x, y = _fields(d, group)
    return (_oracle if oracle else _scores)(x, y)


def _delta(i, j):
    iy, ix = divmod(i, SIDE)
    jy, jx = divmod(j, SIDE)
    return (jy-iy) % SIDE * SIDE + (jx-ix) % SIDE


def _peaks(z):
    pair = np.partition(z, -2)[-2:]
    return float(pair[0]+pair[1]), pair[0]


def _test(x, y, f, u, tx, ty, *, oracle):
    # In this coordinate frame f[0] is the hypothesis being tested.
    ix, iy = int(x.argmax()), int(y.argmax())
    delta = _delta(ix, iy)
    mx, my = x[ix], y[iy]
    shared = int(np.count_nonzero((x == mx) & (y == my)))
    single = bool((x+y).max() == mx+my)
    upper = bool(f[0] == u)
    pair = bool(f[0] >= f[1:].max())
    cheap = bool(f[0] >= f[delta])
    # There must be two admissible distinct cells, including each mandatory peak.
    # This also catches a would-be equality produced only by rounding.
    both = (x >= tx) & (y >= ty)
    common_pair = bool(both.sum() >= 2 and not np.any(((x > tx) | (y > ty)) & ~both))
    if single != bool(shared) or upper != common_pair or f.max() > u:
        raise ArithmeticError("FP64 pooling does not preserve the shared peak identities")
    if (upper and not pair) or (pair and not cheap) or (not delta and not cheap):
        raise ArithmeticError("inconsistent displacement ordering")
    if oracle:
        # Reconstruct the shift by asking which roll brings the designated Y peak to ix.
        marker = np.zeros(N, dtype=bool)
        marker[iy] = True
        if not _roll(marker, delta)[ix] or f[0] != _peaks(x+y)[0]:
            raise ArithmeticError("displacement orientation or original pooling mismatch")
    return dict(pair=pair, cheap=cheap, upper=upper, single=single,
                align_shift=delta, f_align=float(f[delta]), n_shared=shared)


def _evaluate(d, group, *, oracle):
    x, y = _fields(d, group)
    f = (_oracle if oracle else _scores)(x, y)
    top_x, tx = _peaks(x)
    top_y, ty = _peaks(y)
    u = top_x + top_y
    out = _test(x, y, f, u, tx, ty, oracle=oracle)
    # Relative shifts from an already shifted Y are a permutation of the same 576 tests.
    blind_y = _roll(y, BLIND) if oracle else y[_INDEX[BLIND]]
    blind_f = _roll(f, BLIND) if oracle else f[_INDEX[BLIND]]
    blind = _test(x, blind_y, blind_f, u, tx, ty, oracle=oracle)
    out.update({"blind_"+key: blind[key] for key in RULES})
    best, other = int(f.argmax()), 1+int(f[1:].argmax())
    out.update(f0=float(f[0]), f_blind=float(f[BLIND]), f_best=float(f[best]),
               f_other=float(f[other]), gap=float(f[0]-f[other]),
               cheap_gap=float(f[0]-out["f_align"]), u=u, upper_gap=float(u-f[0]),
               best_shift=best, other_shift=other, blind_align_shift=blind["align_shift"],
               f_blind_align=blind["f_align"], argmax_x=int(x.argmax()), argmax_y=int(y.argmax()),
               n_best=int(np.count_nonzero(f == f[best])),
               n_other=int(np.count_nonzero(f[1:] == f[other])),
               n_equal=int(np.count_nonzero(f[1:] == f[0])),
               n_better=int(np.count_nonzero(f[1:] > f[0])),
               n_x=int(np.count_nonzero(x == x.max())), n_y=int(np.count_nonzero(y == y.max())),
               n_blind_shared=blind["n_shared"])
    return out


def evaluate(d, group):
    """JSON-ready diagnostics for one grouping, including four blind controls."""
    return _evaluate(d, group, oracle=False)


def evaluate_all(d):
    """Both groupings must reproduce R64's unscaled raw two-peak sum at zero."""
    out = {name: evaluate(d, name) for name in GROUPS}
    raw = np.asarray(d)[0].astype(np.float64)
    for z in np.asarray(d)[1:]:
        raw += z
    expected = _peaks(raw)[0]
    if any(row["f0"] != expected for row in out.values()):
        raise ArithmeticError("grouped FP64 sums disagree with R64")
    return out


def reference(d, group):
    """Full-grid np.roll and sort witness for a single grouping."""
    return _evaluate(d, group, oracle=True)
