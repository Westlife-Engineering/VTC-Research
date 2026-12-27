"""D85. Equal-product transfer of strict lower-tail counts for a fixed H score."""
from __future__ import annotations

from bisect import bisect_left
from collections import Counter
from collections.abc import Mapping
from fractions import Fraction
from numbers import Integral, Real


def _score(value):
    """Use the exact ratio of a finite real input, including a binary float."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("expected a finite real score")
    if isinstance(value, Integral):
        return Fraction(int(value))
    if isinstance(value, Fraction):
        return value
    try:
        num, den = value.as_integer_ratio()
        return Fraction(int(num), int(den))
    except (AttributeError, OverflowError, ValueError, ZeroDivisionError) as exc:
        raise ValueError("expected a finite real score") from exc


def _scores(values):
    try:
        return tuple(_score(v) for v in values)
    except TypeError as exc:
        raise ValueError("expected a sequence of scores") from exc


def _target(a, h, s):
    low, high, score = _scores(a), _scores(h), _score(s)
    n = len(low)+len(high)
    if not n:
        raise ValueError("empty target calibration")
    return low, score, sum(v < score for v in high), (19*n+19)//20


def counts(a, h, s):
    """Return strict L and H counts and the exact integer ceil(0.95*n)."""
    low, score, left_h, cut = _target(a, h, s)
    return sum(v < score for v in low), left_h, cut


def direct(a, h, s):
    """Observed alarm. Pass parent L scores for baseline, child L only for verification."""
    left_l, left_h, cut = counts(a, h, s)
    return left_l+left_h >= cut


class _Curve:
    """One source product. Each attained x has its full vertical interval."""

    def __init__(self, a, b):
        ca, cb = Counter(a), Counter(b)
        n = len(a)
        # The point BEFORE the first value is (0,0). Each simultaneous jump
        # gives the point before the next distinct value, or (1,1) at the end.
        i = j = 0
        knots = [[0, 0, 0]]
        for value in sorted(ca.keys() | cb.keys()):
            i += ca[value]
            j += cb[value]
            if i == knots[-1][0]:
                knots[-1][2] = j
            else:
                knots.append([i, j, j])
        assert i == j == n
        self.xs = tuple(Fraction(x, n) for x, _, _ in knots)
        self.lo = tuple(Fraction(y, n) for _, y, _ in knots)
        self.hi = tuple(Fraction(y, n) for _, _, y in knots)

    def bounds(self, x):
        k = bisect_left(self.xs, x)
        if self.xs[k] == x:
            return self.lo[k], self.hi[k]
        return self.hi[k-1], self.lo[k]


class Transfer:
    """Precompute source products once, with equal product weight and no target child."""

    def __init__(self, sources):
        pairs = sources.values() if isinstance(sources, Mapping) else sources
        curves = []
        shift = Fraction(0)
        try:
            for parent, child in pairs:
                a, b = _scores(parent), _scores(child)
                if not a or len(a) != len(b):
                    raise ValueError("source L samples must be nonempty with equal lengths")
                curves.append(_Curve(a, b))
                shift += (sum(b)-sum(a))/len(a)
        except TypeError as exc:
            raise ValueError("expected source pairs (parent_L, child_L)") from exc
        if not curves:
            raise ValueError("no source products")
        self._curves = tuple(curves)
        self.shift = shift/len(curves)
        self._cache = {}

    def bounds(self, x):
        """Return equal-product mean (lo,hi) at an exact L fraction x."""
        if isinstance(x, bool) or not isinstance(x, (Fraction, Integral)) or not 0 <= x <= 1:
            raise ValueError("x must be a Fraction in [0,1] or an integer endpoint")
        if isinstance(x, Integral):
            x = Fraction(int(x))
        if x not in self._cache:
            lo = hi = Fraction(0)
            for curve in self._curves:
                lower, upper = curve.bounds(x)
                lo += lower
                hi += upper
            m = len(self._curves)
            self._cache[x] = lo/m, hi/m
        return self._cache[x]

    def predict(self, a, h, s):
        """Predict the child alarm using target parent L, unchanged H and fixed score."""
        low, score, left_h, cut = _target(a, h, s)
        n = len(low)
        if not n:
            raise ValueError("no target L fraction for transfer")
        left_l = sum(v < score for v in low)
        x = Fraction(left_l, n)
        lo, hi = self.bounds(x)
        lower, upper = left_h+n*lo, left_h+n*hi
        status = "high" if lower >= cut else ("low" if upper < cut else "unknown")
        return dict(x=x, lo=lo, hi=hi, lower=lower, upper=upper,
                    left_l=left_l, left_h=left_h, cut=cut, status=status)

    def shift_alarm(self, a, h, s):
        """Apply the exact equal-product mean L shift, keeping target H fixed."""
        low, score, left_h, cut = _target(a, h, s)
        boundary = score-self.shift
        return sum(v < boundary for v in low)+left_h >= cut
