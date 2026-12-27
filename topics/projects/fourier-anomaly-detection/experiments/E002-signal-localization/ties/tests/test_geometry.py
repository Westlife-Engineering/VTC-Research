"""Independent small-grid pixel enumeration. Synthetic coordinates only."""
from itertools import combinations, product
from math import isqrt

import numpy as np
import pytest

from redistribution.joint import component
from ties.geometry import hits, matrices


def squares(w, h):
    """Build each square's native pixel set without the production grid helper."""
    s = min(isqrt(w*h//20), w, h, max(w, h)//2)
    def starts(length):
        return sorted(set(range(0, length-s+1, max(1, s//8))) | {length-s})
    return [set(product(range(x, x+s), range(y, y+s)))
            for y in starts(h) for x in starts(w)]


def native(w, h, regions):
    return tuple(component(w, h, *zip(*domain)) for domain in regions)


@pytest.mark.parametrize('w,h', [(10, 10), (13, 9), (9, 13), (17, 13), (3, 26)])
def test_all_pairs_against_native_pixel_sets(w, h):
    regions = ({(0, 0), (1, 1)}, {(w-1, h-1)}, {(0, 5), (1, 5), (1, 6)})
    parts = native(w, h, regions)
    coverage, miss, cap = matrices(w, h, parts)
    windows = squares(w, h)
    n = len(windows)
    assert coverage.shape == miss.shape == (n, n)
    assert coverage.dtype.kind == 'i' and miss.dtype == np.bool_
    assert np.array_equal(coverage, coverage.T) and np.array_equal(miss, miss.T)
    assert not coverage.diagonal().any() and not miss.diagonal().any()
    best = 0
    for i, j in combinations(range(n), 2):
        if windows[i] & windows[j]:
            assert coverage[i, j] == 0 and not miss[i, j]
            continue
        union = windows[i] | windows[j]
        counts = [len(region & union) for region in regions]
        expected = sum(2*count >= len(region) for count, region in zip(counts, regions))
        assert coverage[i, j] == expected
        assert bool(miss[i, j]) == (sum(counts) == 0)
        assert hits(parts, i, j).tolist() == counts
        best = max(best, expected)
    assert type(cap) is int and cap == best


def test_two_partial_hits_reach_exact_half_and_touching_is_legal():
    # 10x10 has side 2 and nine starts per axis. Each square contributes
    # exactly two of the eight pixels along the upper boundary.
    parts = native(10, 10, [{(x, 0) for x in range(8)}])
    coverage, miss, cap = matrices(10, 10, parts)
    assert hits(parts, 0, 2).tolist() == [4]
    assert coverage[0, 2] == cap == 1 and not miss[0, 2]
    assert coverage[0, 1] == 0 and not miss[0, 1]  # illegal one-column overlap
    assert coverage[0, 8] == 0 and not miss[0, 8]  # partial hit only
    assert coverage[72, 80] == 0 and miss[72, 80]


def test_odd_long_domain_can_be_touched_but_half_is_unreachable():
    parts = native(10, 10, [{(x, 0) for x in range(9)}])
    coverage, miss, cap = matrices(10, 10, parts)
    assert cap == 0 and not coverage.any()
    assert hits(parts, 0, 2).tolist() == [4] and not miss[0, 2]
    assert miss[72, 80]


def test_individual_domain_ceilings_cannot_be_added():
    regions = ({(0, 0)}, {(9, 0)}, {(9, 9)})
    parts = native(10, 10, regions)
    assert all(matrices(10, 10, (one,))[2] == 1 for one in parts)
    coverage, miss, cap = matrices(10, 10, parts)
    assert cap == 2 and coverage[0, 80] == 2
    assert hits(parts, 80, 0).tolist() == [1, 0, 1] and not miss[80, 0]
    assert hits(parts, 8, 80).tolist() == [0, 1, 1]


def test_flush_right_and_bottom_have_irregular_last_stride():
    # side=26, step=3. Origins end at 104 and 86 instead of 102 and 84.
    parts = native(130, 112, [{(129, 111)}, {(0, 0)}])
    coverage, miss, cap = matrices(130, 112, parts)
    last = 36*30-1
    assert coverage.shape == (last+1, last+1)
    assert cap == 2 and coverage[0, last] == 2 and not miss[0, last]
    target = hits(parts, np.int64(0), np.int64(last))
    assert target.shape == (2,) and target.dtype == np.int64 and target.tolist() == [1, 1]
    assert hits(parts, 0, last-1).tolist() == [0, 1]
    assert hits(parts, 0, last-36).tolist() == [0, 1]


def test_reject_empty_mixed_and_illegal_pairs():
    with pytest.raises(ValueError):
        matrices(10, 10, ())
    with pytest.raises(ValueError):
        hits((), 0, 2)
    parts = native(10, 10, [{(1, 1)}])
    other = native(11, 10, [{(1, 1)}])
    with pytest.raises(ValueError):
        matrices(10, 10, parts+other)
    with pytest.raises(ValueError):
        hits(parts+other, 0, 2)
    for pair in ((0, 0), (0, 1), (0, 10), (-1, 0), (0, 81)):
        with pytest.raises(ValueError):
            hits(parts, *pair)
