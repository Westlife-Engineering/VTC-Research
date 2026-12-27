"""Synthetic exhaustive checks and public development geometry only."""
import csv
from itertools import product
from math import isqrt
from pathlib import Path

import numpy as np
import pytest

from aggregation import peaks
from signalops.windows import grid


def windows(w, h, area):
    """Independent row-major geometry, including an irregular final stride."""
    s = min(isqrt(area*w*h//200), w, h, max(w, h)//2)
    def starts(n):
        return sorted(set(range(0, n-s+1, max(1, s//8))) | {n-s})
    return [(x, y, s) for y, x in product(starts(h), starts(w))]


@pytest.mark.parametrize('w,h', [(10, 10), (14, 14), (13, 18), (17, 15), (28, 20), (3, 80), (80, 3)])
def test_exhaustive_containment_and_scores(w, h):
    inner = windows(w, h, 5)
    outer = windows(w, h, 10)
    expected = []
    for x, y, s in outer:
        contained = {(u, v): i for i, (u, v, t) in enumerate(inner)
                     if x <= u and y <= v and u+t <= x+s and v+t <= y+s}
        xs, ys = zip(*contained)
        expected.append([contained[a, b] for b in (min(ys), max(ys)) for a in (min(xs), max(xs))])
    actual = peaks.indices(w, h)
    np.testing.assert_array_equal(actual, expected)
    assert not actual.flags.writeable
    assert peaks.indices(w, h) is actual
    small = np.random.default_rng(42).integers(0, 500, size=len(inner), dtype=np.int64)
    before = small.copy()
    scores = peaks.scores(w, h, small)
    assert set(scores) == {'Peak', 'Mean'}
    for key, fun in [('Peak', max), ('Mean', sum)]:
        assert scores[key].dtype == np.int64
        np.testing.assert_array_equal(scores[key], [fun(int(small[i]) for i in row) for row in expected])
    np.testing.assert_array_equal(before, small)


def test_irregular_right_and_lower_edges():
    w, h = 130, 112
    inner, outer = windows(w, h, 5), windows(w, h, 10)
    for a, b, s in (inner[-1], outer[-1]):
        assert (a+s, b+s) == (w, h)
        assert a % (s//8) and b % (s//8)
    idx = peaks.indices(w, h)
    assert idx[-1, -1] == len(inner)-1
    assert np.all(np.diff(idx, axis=1) > 0)


def test_same_support_peak_vs_mean_and_equal_mass_ties():
    w = h = 28
    corners = peaks.indices(w, h)
    v = np.zeros(len(grid(w, h, 5)[0]), dtype=np.int64)
    assert not set(corners[0]) & set(corners[-1])
    v[corners[0, 1]] = 9
    v[corners[-1]] = 6
    result = peaks.scores(w, h, v)
    assert result['Peak'][0] > result['Peak'][-1]
    assert result['Mean'][0] < result['Mean'][-1]
    for value in (0, 3):
        v.fill(value)
        result = peaks.scores(w, h, v)
        assert np.all(result['Peak'] == value)
        assert np.all(result['Mean'] == 4*value)


def test_native_development_grids_and_integer_precision():
    expected = {'bottle_cap', 'fabric', 'mint', 'rice', 'sheet_metal', 'usb_adaptor', 'vial'}
    sizes = {}
    with (Path(__file__).resolve().parents[2]/'results/geometry.csv').open() as f:
        for row in csv.DictReader(f):
            if row['category'] in expected:
                wh = int(row['width']), int(row['height'])
                assert sizes.setdefault(row['category'], wh) == wh
    assert set(sizes) == expected
    for w, h in sizes.values():
        x, y, s, _ = grid(w, h, 10)
        u, v, t, _ = grid(w, h, 5)
        ids = peaks.indices(w, h)
        assert ids.shape == (len(x), 4)
        assert np.all(np.diff(ids, axis=1) > 0)
        for main, inner, order in ((x, u, [0, 1, 0, 1]), (y, v, [0, 0, 1, 1])):
            for start in np.unique(main):
                possible = inner[(inner >= start) & (inner+t <= start+s)]
                endpoints = np.array([possible.min(), possible.max()])
                assert np.all(inner[ids[main == start]] == endpoints[order])
        # Use the interface upper bound. The large native shapes exercise
        # sums where float64 would silently collapse adjacent integers.
        mass = 1000*(w*h)**2
        values = np.full(len(u), mass, dtype=np.int64)
        values[ids[0, 0]] -= 1
        scored = peaks.scores(w, h, values)
        assert int(scored['Mean'][0]) == 4*mass-1
        assert int(scored['Mean'][-1]) == 4*mass


@pytest.mark.parametrize('w,h', [(8, 8), (3, 140), (140, 3), (0, 100), (-1, 10)])
def test_impossible_or_repeated_corners(w, h):
    with pytest.raises(ValueError):
        peaks.indices(w, h)


def test_invalid_score_vectors():
    w = h = 28
    v = np.zeros(len(grid(w, h, 5)[0]), dtype=np.int64)
    for bad in (v[:-1], v[None], v.astype(np.int32), v.astype(float), v-1, v+1000*(w*h)**2+1):
        with pytest.raises(ValueError):
            peaks.scores(w, h, bad)
    # A synthetic geometry larger than the seven supported native shapes.
    w = h = 8000
    too_large = np.full(len(grid(w, h, 5)[0]), 2**61, dtype=np.int64)
    with pytest.raises(OverflowError):
        peaks.scores(w, h, too_large)
