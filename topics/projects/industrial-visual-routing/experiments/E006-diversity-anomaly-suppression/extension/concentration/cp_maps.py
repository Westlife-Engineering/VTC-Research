"""Concentration features and P9 reference signals from cached anomaly maps."""

import numpy as np


FIELDS = ("raw", "merger", "three", "four")
PAIRS = (
    (1, 3), (1, 12), (3, 12), (6, 24), (12, 48), (24, 96),
    (48, 192), (96, 384), (192, 576), (3, 576), (12, 576), (1, 576),
)
DESIGN = tuple((field, k, m) for field in FIELDS for k, m in PAIRS)
NAMES = tuple(f"CP{index:02d}" for index in range(1, len(DESIGN) + 1))

_K, _M = np.asarray(PAIRS).T - 1
_P9_SCALE = (1, 3, 6, 12, 24, 48, 96, 192, 288, 576)


def _normalized(maps, n, axes):
    """Match the normal-only MAD path in P9's severity/risk.normalized."""
    location = np.median(maps[:n], axis=axes, keepdims=True)
    mad = np.median(abs(maps[:n] - location), axis=axes, keepdims=True)
    return (maps - location) / np.maximum(1.e-8, mad)


def _fields(query, normal):
    n = len(normal)
    if query.shape[1:] != (4, 576) or normal.shape[1:] != (4, 576) or n < 12:
        raise ValueError("expected (rows, 4, 576) maps and at least 12 normal rows")
    maps = np.concatenate((normal, query)).astype(np.float64)
    if not np.isfinite(maps).all():
        raise ValueError("anomaly maps must be finite")
    standard = _normalized(maps, n, (0, 2))
    return (
        maps[:, 0],
        standard[:, 0],
        standard[:, (1, 2, 3)].mean(1),
        standard[:, (0, 1, 2, 3)].mean(1),
    )


def _ratios(field):
    ordered = np.sort(np.maximum(field, 0.), axis=1)[:, ::-1]
    largest = ordered[:, 0]
    # A common positive scale preserves the ratio and prevents FP64 sum overflow.
    overflow = largest >= np.finfo(np.float64).max / ordered.shape[1]
    ordered[overflow] /= largest[overflow, None]
    mass = np.cumsum(ordered, axis=1, dtype=np.float64)
    denominator = mass[:, _M]
    return np.divide(
        mass[:, _K], denominator, out=np.zeros_like(denominator), where=denominator > 0.,
    )


def features(query, normal):
    """Return CP01 through CP48 in normal-then-query row order."""
    return np.column_stack([_ratios(field) for field in _fields(query, normal)])


def tail_check(query, normal):
    """Return the P9 MS0060, MS0296 and MS0553 signals before final robust scaling."""
    n = len(normal)
    _, _, three, four = _fields(query, normal)
    three_ordered = np.sort(three, axis=1)
    four_ordered = np.sort(four, axis=1)
    ms0060 = three_ordered[:, -12:].mean(1) - 0.5 * three.mean(1)
    ms0296 = four_ordered[:, -2:].mean(1) + four.mean(1)

    # P9 robust() includes the 1.4826 factor before the temperature fusion.
    scale_scores = np.column_stack([
        _normalized(four_ordered[:, -k:].mean(1), n, 0) / 1.4826
        for k in _P9_SCALE
    ])
    temperature = 8.
    peak = scale_scores.max(1)
    ms0553 = peak + temperature * np.log(
        np.exp((scale_scores - peak[:, None]) / temperature).mean(1)
    )
    return np.column_stack((ms0060, ms0296, ms0553))
