"""Synthetic checks only. No Run, labels or device are needed."""
from fractions import Fraction
from itertools import combinations
import json
from math import isqrt

import numpy as np
import pytest

from aggregation.axes import scores


CASES = [
    ("bottle_cap", 1024, 1024, 30, 30),
    ("fabric", 2448, 2048, 26, 33),
    ("mint", 1024, 1024, 30, 30),
    ("rice", 2448, 2048, 26, 33),
    ("sheet_metal", 4224, 1056, 11, 65),
    ("usb_adaptor", 1024, 1024, 30, 30),
    ("vial", 1400, 1900, 36, 25),
]


def _starts(w, h):
    s = min(isqrt(10*w*h//200), min(w, h), max(w, h)//2)

    def axis(length):
        v = list(range(0, length-s+1, max(1, s//8)))
        if v[-1] != length-s:
            v.append(length-s)
        return v

    return [(x, y) for y in axis(h) for x in axis(w)], s


def _oracle(c):
    """Evaluate the literal means and variance components as rational numbers."""
    m, n = c.shape
    cells = list(map(int, c.ravel()))
    mu = Fraction(sum(cells), m*n)
    rows = [Fraction(sum(cells[i*n:(i+1)*n]), n) for i in range(m)]
    cols = [Fraction(sum(cells[j::n]), m) for j in range(n)]
    maps = {name: [] for name in ("Rows", "Columns", "Axes", "Shift")}
    for p, a in enumerate(cells):
        i, j = divmod(p, n)
        maps["Rows"].append(a - rows[i])
        maps["Columns"].append(a - cols[j])
        maps["Axes"].append(a - rows[i] - cols[j] + mu)
        maps["Shift"].append(a - rows[(i-m//2) % m] - cols[(j-n//2) % n] + mu)
    ss = sum((a-mu)**2 for a in cells)
    variances = [n*sum((v-mu)**2 for v in rows),
                 m*sum((v-mu)**2 for v in cols),
                 sum(v**2 for v in maps["Axes"])]
    assert sum(variances) == ss
    return maps, [float(v/ss) if ss else 0. for v in variances]


def _check(w, h, c):
    raw = c.ravel().copy()
    raw.flags.writeable = False
    maps, diag = scores(w, h, raw)
    json.dumps(diag, allow_nan=False)
    expected, ratios = _oracle(c)
    assert set(maps) == set(expected)
    for name, values in expected.items():
        bottom = min(values)
        numerators = [(v-bottom)*raw.size for v in values]
        assert all(t.denominator == 1 for t in numerators)
        actual = maps[name]
        assert actual.dtype == np.int64 and actual.shape == raw.shape
        assert actual.flags.c_contiguous and actual.min() == 0 and int(actual.max()) < 2**62
        assert actual.tolist() == [int(x) for x in numerators]
    assert diag["constant"] == int(raw.min() == raw.max())
    assert diag["axes_constant"] == int(not maps["Axes"].any())
    for name, ratio in zip(("rows", "columns", "residual"), ratios):
        assert diag[name+"_fraction"] == ratio
    return maps, diag


@pytest.mark.parametrize("category,w,h,m,n", CASES)
def test_development_geometry_and_extreme_mass(category, w, h, m, n):
    starts, _ = _starts(w, h)
    assert len(starts) == m*n
    assert (len({y for _, y in starts}), len({x for x, _ in starts})) == (m, n)
    bound = 10*(w*h)**2
    assert 3*m*n*bound < 2**60
    c = np.full((m, n), bound, dtype=np.int64)
    c[::3, ::5] = 0
    c[1, 2] -= 1
    _check(w, h, c)
    # A one-unit change on a large common floor must survive cancellation.
    c.fill(bound)
    c[-1, -1] -= 1
    _check(w, h, c)


def test_odd_grid_shift_and_all_legal_pair_ties():
    w, h = 9, 5
    starts, s = _starts(w, h)
    assert s == 1
    c = np.array([(x*x + 7*y + x*y) % 11 for x, y in starts], dtype=np.int64).reshape(h, w)
    maps, _ = _check(w, h, c)
    oracle, _ = _oracle(c)
    for name, values in oracle.items():
        # Unit windows make every pair of distinct starts feasible.
        pairs = list(combinations(range(c.size), 2))
        ref = [values[i]+values[j] for i, j in pairs]
        got = [int(maps[name][i])+int(maps[name][j]) for i, j in pairs]
        best_ref, best_got = max(ref), max(got)
        assert [p for p, v in zip(pairs, ref) if v == best_ref] == [
            p for p, v in zip(pairs, got) if v == best_got]


def test_pure_interaction_and_additive_invariance():
    y, x = np.indices((5, 9), dtype=np.int64)
    c = 8 + (y-2)*(x-4)
    original, diag = _check(9, 5, c)
    assert diag["residual_fraction"] == 1.
    assert all(np.array_equal(v, (c*c.size).ravel()) for v in original.values())
    updated, _ = _check(9, 5, c+x*x+3*y)
    assert np.array_equal(original["Axes"], updated["Axes"])


def test_additive_and_flat_grids():
    y, x = np.indices((5, 9), dtype=np.int64)
    for c in (x, y, 2*y+x, 0*x, 0*x+31):
        maps, diag = _check(9, 5, c)
        assert not maps["Axes"].any() and diag["axes_constant"] == 1
        if diag["constant"]:
            assert not any(v.any() for v in maps.values())
        else:
            assert maps["Shift"].any()
        if np.array_equal(c, x):
            assert diag["columns_fraction"] == 1. and not maps["Columns"].any()
        if np.array_equal(c, y):
            assert diag["rows_fraction"] == 1. and not maps["Rows"].any()


def test_invalid_and_unsafe_inputs():
    x = np.zeros(45, dtype=np.int64)
    for bad in (x[:-1], x.reshape(5, 9), x-1):
        with pytest.raises(ValueError):
            scores(9, 5, bad)
    with pytest.raises(TypeError):
        scores(9, 5, x.astype(np.float64))
    with pytest.raises(ValueError):
        scores(1, 1, x)
    with pytest.raises(OverflowError, match="hotspot"):
        scores(9, 5, x+10*45**2+1)
    starts, _ = _starts(10000, 10000)
    huge = np.zeros(len(starts), dtype=np.int64)
    huge[-1] = 10**17
    with pytest.raises(OverflowError, match="pair"):
        scores(10000, 10000, huge)
