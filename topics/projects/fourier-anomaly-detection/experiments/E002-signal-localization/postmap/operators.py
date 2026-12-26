"""E002 §2.6. Stateless, label-free postprocessing of one E001 score grid."""

from __future__ import annotations

import numpy as np


_RING = ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))
_HOT = dict(top_fraction=[1, 10], ties="include_all", exclude_minimum=True)
_COUNT = dict(**_HOT, metric="manhattan", radius=2, denominator=13, outside="zero")
_AXES = dict(side=3, directions_deg=[0, 45, 90, 135], incomplete="Smooth")

SPECS = {
    "Raw": dict(controls=[], setup=dict(identity_on_valid=True, invalid=0)),
    "Smooth": dict(controls=["Raw"], setup=dict(side=3, mean="valid_including_center")),
    "Demean": dict(controls=["Raw", "Smooth"], setup=dict(subtract="Smooth", rectify=True)),
    "Hot": dict(controls=["Raw"], setup=_HOT),
    "Density": dict(controls=["Raw", "Hot"], setup=dict(**_COUNT, count="all_hot")),
    "Connect": dict(controls=["Raw", "Hot", "Density"], setup=dict(**_COUNT, count="four_connected_hot")),
    "AxisMean": dict(controls=["Raw", "Smooth"], setup=dict(**_AXES, pool="mean_of_line_means")),
    "Bend": dict(controls=["Raw", "AxisMean"], setup=dict(**_AXES, pool="mean_of_four_elbow_maxima")),
    "Line": dict(controls=["Raw", "Smooth", "AxisMean", "Bend"], setup=dict(**_AXES, pool="max_of_line_means")),
}


def _offsets(a, radius):
    """Read padded neighbors without wrapping across the raster."""
    padded = np.pad(a, radius, mode="constant")
    h, w = a.shape

    def at(y, x):
        i, j = radius + y, radius + x
        return padded[i:i+h, j:j+w]

    return at


def _local(x, valid):
    # Center-relative arithmetic keeps even inexact constants exactly flat.
    at, present = _offsets(x, 1), _offsets(valid, 1)
    count = np.ones(x.shape, np.uint8)
    delta = []
    for step in _RING:
        neighbor = present(*step)
        count += neighbor
        delta.append(np.where(neighbor, at(*step) - x, np.float32(0)))
    straight = [delta[i] + delta[i+4] for i in range(4)]
    total = (straight[0] + straight[2]) + (straight[1] + straight[3])
    smooth = x + total / count
    complete = count == 9

    # Each matching pairs the eight neighbors into four right angles.
    # Average over all four matchings to avoid a preferred corner.
    corners = [delta[i] + delta[(i+2) % 8] for i in range(8)]
    a, b, c, d = (np.maximum(corners[i], corners[i+4]) for i in (0, 2, 1, 3))
    bends = ((np.maximum(a, c) + np.maximum(a, d))
             + (np.maximum(b, c) + np.maximum(b, d)))

    maps = dict(
        Smooth=smooth,
        Demean=np.maximum(x - smooth, np.float32(0)),
        AxisMean=np.where(complete, x + total / np.float32(12), smooth),
        Bend=np.where(complete, x + bends / np.float32(12), smooth),
        Line=np.where(complete, x + np.maximum.reduce(straight) / np.float32(3), smooth),
    )
    return maps, int(np.count_nonzero(valid & ~complete))


def _components(x, valid):
    values = x[valid]
    k = (values.size + 9) // 10
    threshold = np.partition(values, -k)[-k]
    hot = valid & (x >= threshold) & (x > values.min())
    gated = np.where(hot, x, np.float32(0))

    # Same 13-cell diamond in both arms. A diagonal endpoint has two
    # potential intermediates, but contributes at most once.
    at = _offsets(hot, 2)
    density = np.ones(x.shape, np.uint8)
    connected = np.ones(x.shape, np.uint8)
    for i in range(0, 8, 2):
        y, z = _RING[i]
        near, far = at(y, z), at(2*y, 2*z)
        diagonal = at(*_RING[i+1])
        other = at(*_RING[(i+2) % 8])
        density += near
        density += far
        density += diagonal
        connected += near
        connected += far & near
        connected += diagonal & (near | other)
    maps = dict(
        Hot=gated,
        Density=gated * density / np.float32(13),
        Connect=gated * connected / np.float32(13),
    )
    return maps, dict(hot_quota=k, hot_cut=float(threshold), hot_count=int(hot.sum()))


def _order(values):
    """Stable sorting is only an implementation aid. Ties share exact integer midranks."""
    order = np.argsort(values, kind="stable")
    ordered = values[order]
    edges = np.r_[0, np.flatnonzero(ordered[1:] != ordered[:-1]) + 1, values.size]
    ranks = np.empty_like(order)
    ranks[order] = np.repeat(edges[:-1] + edges[1:] + 1, np.diff(edges))
    return order, edges[:-1], ranks


def _changes(reference, values):
    """Separate strict pair reversals, tie changes and movement of individual cells."""
    order, starts, ranks = reference
    current, groups, new_ranks = _order(values)
    by_reference = values[order]
    lo = np.minimum.reduceat(by_reference, starts)
    hi = np.maximum.reduceat(by_reference, starts)
    by_current = ranks[current]
    return dict(
        levels=int(groups.size),
        moved=int(np.count_nonzero(new_ranks != ranks)),
        reversed=bool(np.any(np.maximum.accumulate(hi)[:-1] > lo[1:])),
        split=bool(np.any(lo != hi)),
        merged=bool(np.any(np.minimum.reduceat(by_current, groups) != np.maximum.reduceat(by_current, groups))),
    )


def transform(grid: np.ndarray, valid: np.ndarray) -> tuple[dict, dict]:
    """Transform a finite FP32 score raster using only cells marked by a bool raster.

    The loader must independently validate E001 archive identity and [0, 2] range.
    Out-of-range synthetic inputs keep the signed Raw and use dense ranks elsewhere.
    """
    if not isinstance(grid, np.ndarray) or grid.ndim != 2 or grid.dtype != np.float32:
        raise ValueError("grid must be a 2D float32 array")
    if not isinstance(valid, np.ndarray) or valid.shape != grid.shape or valid.dtype != np.bool_:
        raise ValueError("valid must be a matching bool array")
    values = grid[valid]
    if not values.size or not np.isfinite(values).all():
        raise ValueError("expected nonempty finite valid scores")

    raw = np.zeros(grid.shape, np.float32)
    raw[valid] = values
    normalize = bool(values.min() < 0 or values.max() > 2)
    x = raw
    if normalize:
        levels, inverse = np.unique(values, return_inverse=True)
        if levels.size > 2**24:
            raise ValueError("too many distinct levels for exact FP32 rank ordering")
        x = np.zeros_like(raw)
        x[valid] = inverse.reshape(-1).astype(np.float32) / np.float32(max(1, levels.size - 1))

    local, fallback = _local(x, valid)
    components, diagnostics = _components(x, valid)
    diagnostics.update(valid=int(values.size), invalid=int(grid.size-values.size),
                       dense_rank=normalize, axis_fallback=fallback)
    maps = {"Raw": raw, **local, **components}
    reference = _order(values)
    for name in SPECS:
        response = maps[name]
        if name != "Raw":
            response[~valid] = 0
            if (response.dtype != np.float32 or not np.isfinite(response).all()
                    or response.min() < 0 or response.max() > 2):
                raise ArithmeticError(f"invalid {name} score")
        changes = _changes(reference, response[valid])
        diagnostics.update({f"{name}_{key}": value for key, value in changes.items()})
    return {name: maps[name] for name in SPECS}, diagnostics
