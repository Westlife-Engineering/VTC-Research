"""Synthetic primary grids and an independent enumeration of shared total orders."""
from collections import Counter
from dataclasses import replace
from itertools import permutations
import json

import numpy as np
import pytest

from redistribution.joint import select
from signalops.windows import grid
from ties.orbit import build


def _pair(prefix, uid="a", denom=20):
    # side=2, starts on the first scan line at x=0,1,...,8.
    x, _, side, _ = grid(10, 8, 10)
    assert side == 2
    scores = np.zeros(len(x), dtype=np.int64)
    scores[:len(prefix)] = prefix
    return select(uid, 10, 8, scores, denom)


def _matrices(n):
    i, j = np.indices((n, n))
    hits = ((i+j)*3+i*j) % 7
    return hits.astype(np.int16), (hits == 0) & ((i+j) % 2 == 0)


def _enumerate(pair, active):
    # Positive-score starts all have positive-score partners for these examples.
    # Ordering the zero-score tail never matters, so enumerate only the prefix.
    v = pair._values
    x, y, s, _ = grid(pair.w, pair.h, 10)
    legal = [(i, j) for i in range(len(x)) for j in range(len(x))
             if max(abs(x[i]-x[j]), abs(y[i]-y[j])) >= s]
    firsts = {i for i, j in legal}
    top = max(v[i]+v[j] for i, j in legal)
    joint = {(i, j) for i, j in legal if i < j and v[i]+v[j] == top}
    partners = {i: {j for a, j in legal if a == i} for i in range(active)}
    freq = Counter()
    for order in permutations(range(active)):
        i = max((a for a in order if a in firsts), key=v.__getitem__)
        j = max((b for b in order if b in partners[i]), key=v.__getitem__)
        assert min(v[i], v[j]) > 0
        freq[i, j] += 1
    return freq, joint


@pytest.mark.parametrize("prefix", [
    [9, 9, 9, 6, 6],      # reciprocal pairs and a different number of second choices
    [9, 10, 9, 3, 3],     # no greedy pair maximizes total score
    [10, 5, 5, 5, 5],
    [3, 7, 8, 9, 2, 1],
    [8, 8, 8, 8, 8, 8],
])
def test_all_permutations(prefix):
    pair = _pair(prefix)
    orbit = build(pair)
    freq, joint = _enumerate(pair, len(prefix))
    hits, miss = _matrices(len(pair._values))
    found = {(i, j) for i, j in np.ndindex(hits.shape) if orbit.contains(i, j)}
    assert found == set(freq)
    assert not orbit.contains(-1, 0) and not orbit.contains(0, len(hits))
    describe = orbit.describe()
    fingerprint = describe.pop("fingerprint")
    assert len(bytes.fromhex(fingerprint)) == 32
    assert describe == dict(first=len({i for i, j in freq}), ordered=len(freq),
                            unordered=len({tuple(sorted(p)) for p in freq}),
                            joint_pairs=len(joint))
    expected = dict(expected=np.mean([hits[p] for p in freq.elements()]),
                    lo=min(hits[p] for p in freq), hi=max(hits[p] for p in freq),
                    miss_expected=np.mean([miss[p] for p in freq.elements()]),
                    miss_lo=min(miss[p] for p in freq), miss_hi=max(miss[p] for p in freq),
                    joint_lo=min(hits[p] for p in joint), joint_hi=max(hits[p] for p in joint))
    result = orbit.score(hits, miss)
    json.dumps([orbit.describe(), result], allow_nan=False)
    assert result == pytest.approx(expected, rel=0., abs=1e-14)
    assert orbit.describe()["fingerprint"] == fingerprint
    assert orbit.contains(*pair._greedy_indices)
    assert orbit.contains(*_pair(prefix, uid="b")._greedy_indices)


def test_uniform_order_is_not_uniform_over_pairs():
    pair = _pair([9, 9, 9, 6, 6])
    orbit = build(pair)
    hits = np.zeros((len(pair._values),)*2, dtype=np.uint8)
    hits[0, 2] = hits[2, 0] = 1
    assert orbit.describe()["ordered"] == 4
    assert orbit.score(hits, hits == 0) == dict(expected=2/3, lo=0, hi=1,
                                                miss_expected=1/3, miss_lo=0, miss_hi=1,
                                                joint_lo=1, joint_hi=1)


def test_dense_flat_map_and_partial_last_byte():
    w, h = 2448, 2048
    x, y, side, _ = grid(w, h, 10)
    n = len(x)
    assert n == 858 and n % 8
    valid = (abs(x[:, None]-x) >= side) | (abs(y[:, None]-y) >= side)
    pair = select("flat", w, h, np.full(n, 2**62-1, dtype=np.int64), 2**62-1)
    orbit = build(pair)
    data = orbit.describe()
    assert data["first"] == n
    assert data["ordered"] == valid.sum() == 2*data["unordered"] == 2*data["joint_pairs"]
    covered = np.zeros((n, n), dtype=np.int16)
    covered[-1, :] = covered[:, -1] = 3
    miss = covered == 0
    want = np.where(valid, covered, 0).sum(axis=1)/valid.sum(axis=1)
    got = orbit.score(covered, miss)
    assert got["expected"] == pytest.approx(want.mean())
    assert got["miss_expected"] == pytest.approx(1-want.mean()/3)
    assert got["lo"] == got["joint_lo"] == 0 and got["hi"] == got["joint_hi"] == 3
    assert orbit.contains(n-1, 0) and not orbit.contains(n-1, n-1)
    assert build(pair).describe() == data


def test_fingerprint_includes_scores_and_original_order():
    prefix = [9, 1, 9, 1, 1]
    pair = _pair(prefix)
    signature = build(pair).describe()["fingerprint"]
    assert signature == build(_pair(prefix)).describe()["fingerprint"]
    # An unused score, denominator and representative pair order are all bound.
    assert signature != build(_pair([9, 1, 9, 1, 2])).describe()["fingerprint"]
    assert signature != build(_pair(prefix, denom=21)).describe()["fingerprint"]
    a, b, c, d, s = pair.greedy
    swapped = (c, d, a, b, s)
    other = replace(pair, greedy=swapped, joint=swapped,
                    _greedy_indices=pair._greedy_indices[::-1],
                    _joint_indices=pair._joint_indices[::-1])
    assert signature != build(other).describe()["fingerprint"]
    with pytest.raises(ValueError):
        build(replace(pair, greedy=swapped))


def test_invalid_matrices_and_all_missed():
    pair = _pair([9, 1, 9, 1, 1])
    orbit = build(pair)
    covered = np.zeros((len(pair._values),)*2, dtype=np.int64)
    miss = covered == 0
    assert orbit.score(covered, miss) == dict(expected=0., lo=0, hi=0, miss_expected=1.,
                                              miss_lo=1, miss_hi=1, joint_lo=0, joint_hi=0)
    for bad in (covered[1:], covered.astype(float), covered-1):
        with pytest.raises(ValueError):
            orbit.score(bad, miss)
    with pytest.raises(ValueError):
        orbit.score(covered, miss.astype(np.uint8))
    covered[0, 2] = 1
    with pytest.raises(ValueError, match="symmetric"):
        orbit.score(covered, miss)
