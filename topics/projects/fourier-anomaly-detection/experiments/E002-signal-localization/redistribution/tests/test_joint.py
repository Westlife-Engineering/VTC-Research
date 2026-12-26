"""Brute-force CPU checks of both blind and post-seal joint-window queries."""
from io import BytesIO
from itertools import combinations
import zlib

import numpy as np
import pytest

from redistribution import joint
from signalops import windows as win


def exhaustive(uid, w, h, values, px, py):
    """Directly test every unordered pair and every pixel in small synthetic grids."""
    x, y, s, _ = win.grid(w, h, 10)
    def location(i, j):
        return (x[i], y[i], x[j], y[j], s)

    def priority(i):
        return -int(values[i]), win.tie(uid, x[i], y[i], s)

    counts = [int(((l <= px) & (px < l+s) & (t <= py) & (py < t+s)).sum()) for l, t in zip(x, y)]
    pairs = []
    for a, b in combinations(range(len(x)), 2):
        if abs(x[a]-x[b]) < s and abs(y[a]-y[b]) < s:
            continue
        i, j = sorted((a, b), key=priority)
        pairs.append((int(values[i]+values[j]), priority(i), priority(j), location(i, j), counts[i]+counts[j]))
    greedy = min(pairs, key=lambda p: p[1:3])
    optimal = min(pairs, key=lambda p: (-p[0], p[1], p[2]))
    if greedy[0] == optimal[0]:
        optimal = greedy
    feasible = max((v for v, _, _, _, n in pairs if 2*n >= len(px)), default=None)
    return greedy, optimal, feasible, counts


@pytest.mark.parametrize('w,h', [(10, 10), (12, 8), (9, 11), (2, 19), (17, 3), (20, 1), (1, 20)])
def test_all_pairs_and_sparse_integral(w, h):
    rng = np.random.default_rng(1148)
    n = len(win.grid(w, h, 10)[0])
    for i in range(12):
        uid = f'mock-{i}'
        values = rng.integers(0, 1+i, n)
        py, px = np.divmod(rng.choice(w*h, min(w*h, 1+i), replace=False), w)
        g, j, target, counts = exhaustive(uid, w, h, values, px, py)
        pair = joint.select(uid, w, h, values, 15)
        region = joint.component(w, h, px, py)
        assert pair.greedy == g[3] and pair.joint == j[3]
        assert pair.greedy_total == g[0] and pair.joint_total == j[0]
        assert pair.gain == (j[0]-g[0])/15
        np.testing.assert_array_equal(region.counts, counts)
        result = joint.diagnose(pair, region)
        assert result['joint_pixels'] == j[4] and result['greedy_pixels'] == g[4]
        assert result['best_feasible'] == target
        assert result['feasible'] == (target is not None)
        assert result['gap_num'] == (None if target is None else j[0]-target)
        assert result['gap'] == (None if target is None else (j[0]-target)/15)
        assert result['status'] == ('unreachable' if target is None else 'strict' if j[0] > target else
                                    'covered' if 2*j[4] >= len(px) else 'tied')


def test_strict_joint_gain_single_window_priority_and_digest():
    w = h = 14
    x, y, s, _ = win.grid(w, h, 10)
    assert s == 3
    v = np.zeros_like(x)
    # Central maximum blocks four corner windows. Joint pairs have equal sums
    # 9+7 or 8+8. The 9 window and both 8 windows overlap.
    for l, t, value in [(3, 3, 10), (2, 3, 9), (5, 3, 7), (5, 4, 7), (3, 1, 8), (3, 5, 8)]:
        v[(x == l) & (y == t)] = value
    for uid in ('a', 'b', 'c'):
        pair = joint.select(uid, w, h, v, 10)
        assert pair.greedy[:2] == (3, 3) and pair.greedy_total == 10
        other = min([3, 4], key=lambda t: win.tie(uid, 5, t, s))
        assert pair.joint == (2, 3, 5, other, s)
        assert pair.joint_total == 16
        # If the best greedy partner now ties the joint maximum, preserve the former.
        v[-1] = 6
        replay = joint.select(uid, w, h, v, 10)
        assert replay.greedy == replay.joint and replay.gain == 0
        v[-1] = 0


def test_split_only_pair_and_unreachable_domain():
    w = h = 10
    x, y, s, _ = win.grid(w, h, 10)
    values = np.zeros_like(x)
    values[(x == 2) & (y == 2)] = 4
    values[(x == 6) & (y == 2)] = 2
    pair = joint.select('u', w, h, values, 4)
    # A connected eight-pixel thin domain needs both 2x2 windows to contribute.
    px = np.arange(8)
    region = joint.component(w, h, px, np.full_like(px, 9))
    assert region.counts.max() == 2
    miss = joint.diagnose(pair, region)
    assert miss['status'] == 'strict' and miss['gap_num'] == 6 and miss['best_feasible'] == 0
    values[:] = 0
    constant = joint.select('u', w, h, values, 4)
    assert joint.diagnose(constant, region)['status'] == 'tied'
    too_long = joint.component(w, h, np.arange(9), np.ones(9, dtype=int))
    assert joint.diagnose(pair, too_long)['status'] == 'unreachable'
    direct = joint.component(w, h, [2, 7], [2, 2])
    assert joint.diagnose(pair, direct)['status'] == 'covered'


def packed(native, variants):
    h, w = native.shape
    header, arrays = [], []
    for k in dict.fromkeys(k for a, k in variants):
        v = sorted(native.ravel(), reverse=True)[(k*h*w-1)//1000]
        header.extend([(native > v).sum(), (native == v).sum(), int(np.ptp(native) == 0), 0])
    for a, k in variants:
        v = sorted(native.ravel(), reverse=True)[(k*h*w-1)//1000]
        arrays.append(np.stack([win.rectangle_counts(mask, w, h, a)
                        for mask in (native > v, native == v)], axis=1).ravel())
    return zlib.compress(np.concatenate([header, *arrays]).astype('<i4').tobytes())


@pytest.mark.parametrize('constant', [False, True])
def test_decode_fractional_ties_and_corruption(constant):
    w, h = 127, 114  # irregular final strides on both axes
    rng = np.random.default_rng(25)
    native = rng.integers(0, 1 if constant else 63, (h, w)).astype(np.float32)
    variants = ((5, 5), (10, 10), (20, 10))
    sealed = win.cpu_select(native, 'u', variants)
    blob = packed(native, variants)
    entry = dict(integrals=[4, len(blob)], windows=sealed, empty=constant)
    stream = BytesIO(b'head'+blob+b'other')
    pair = joint.decode(stream, 'u', w, h, entry)
    assert pair.greedy == tuple(sealed[1][2:7])
    if constant:
        assert pair.greedy == pair.joint
    ys, xs = np.nonzero(native == native.max())
    region = joint.component(w, h, xs, ys)
    np.testing.assert_array_equal(region.counts, win.rectangle_counts(native == native.max(), w, h, 10))
    for n in (-1, 1):
        with pytest.raises(ValueError):
            joint.decode(stream, 'u', w, h, dict(entry, integrals=[4, len(blob)+n]))
    sealed[1][2] += 1
    with pytest.raises(ValueError, match='greedy replay'):
        joint.decode(stream, 'u', w, h, entry)


def test_invalid_pixel_and_score_inputs():
    with pytest.raises(ValueError):
        joint.component(64, 64, [1, 1], [1, 1])
    with pytest.raises(ValueError):
        joint.component(64, 64, [64], [1])
    with pytest.raises(ValueError):
        joint.select('u', 64, 64, np.zeros(1), 50)


def test_one_unit_gap_is_not_a_tie_after_float_rounding():
    # Exact numerators on a common denominator may exceed 2**53.
    w = h = 10
    x, y, _, _ = win.grid(w, h, 10)
    denom = 2**56
    v = np.full_like(x, denom-1)
    v[(x == 0) & (y == 0)] = denom
    v[(x == 8) & (y == 8)] = denom
    pair = joint.select('u', w, h, v, denom)
    result = joint.diagnose(pair, joint.component(w, h, [5], [5]))
    assert result['status'] == 'strict' and result['gap_num'] == 1
    assert result['gap'] == 1/denom
