"""PT01. All decision scores use only predicted centers. Higher means more risk."""
from math import dist
from statistics import mean


CENTER = (.5, .5)
RULES = {"eccentric": (), "flip": ("flip",), "shift": ("shift",),
         "opposite": ("opposite",), "pair": ("shift", "opposite")}
BAD = 3.0  # greater than sqrt(2) * 392/280


def risk(base, probes):
    if base is None or None in probes:
        return BAD
    return round(mean(dist(base, q) for q in (probes or [CENTER])), 12)


def hit(point, truth):
    if point is None:
        return 0
    x, y = point
    return int(any(a <= x < c and b <= y < d for a, b, c, d in truth))


def quarter(indices, scores):
    assert len(indices) % 4 == 0
    return sorted(indices, key=lambda i: -scores[i])[:len(indices)//4]


def within(rows, scores, label):
    """Concordance on within-source positive-negative pairs, equal weight per pair."""
    pairs = [int(x > y) + .5*int(x == y)
             for i, x in enumerate(scores) if label[i]
             for j, y in enumerate(scores) if not label[j] and rows[i]["source"] == rows[j]["source"]]
    return mean(pairs) if pairs else None
