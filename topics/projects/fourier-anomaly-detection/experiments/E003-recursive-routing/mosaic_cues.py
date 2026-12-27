"""D97/R97. Blind single-image cue maps. No sample metadata or evaluation imports."""
from __future__ import annotations

import numpy as np
from PIL import Image


METHODS = ("residual", "gradient", "curvature", "chroma", "contrast", "uniform",
           "shift", "local")
BUDGETS = (8, 16, 32)
N, CELL, PEAK = 12, 56, 32


def views(rgb):
    """Exactly one resize per tower scale. No geometry transform or intermediate scale."""
    if not isinstance(rgb, Image.Image) or rgb.mode != "RGB":
        raise ValueError("a PIL RGB image is required")
    return tuple(rgb.resize((n, n), Image.Resampling.BICUBIC) for n in (672, 336))


def _check(v):
    if not isinstance(v, tuple) or len(v) != 2 or not all(
            isinstance(im, Image.Image) and im.mode == "RGB" and im.size == (n, n)
            for im, n in zip(v, (672, 336))):
        raise ValueError("expected (672 RGB, 336 RGB)")
    return v


def _cells(a):
    return a.reshape(N, CELL, N, CELL).transpose(0, 2, 1, 3).reshape(N, N, CELL*CELL)


def _peak(a):
    # All scores before pooling are integer thousandths of a grey level.
    z = _cells(a)
    z.partition(z.shape[-1] - PEAK, axis=-1)
    return z[..., -PEAK:].sum(axis=-1, dtype=np.int64) / (PEAK * 1000.)


def _luma(a):
    return a[:, :, 0]*299 + a[:, :, 1]*587 + a[:, :, 2]*114


def _uniform():
    i, j = np.indices((4, 4))
    base = (1 + 3*i) * N + (1 + 3*j)
    first = np.concatenate([base[(i+j) % 2 == b] for b in (0, 1)])
    ids = np.concatenate([first, first + N + 1])
    out = np.zeros(N*N, dtype=np.float64)
    out[ids] = np.arange(32, 0, -1)
    return out.reshape(N, N)


def _local(x):
    rings = np.lib.stride_tricks.sliding_window_view(
        np.pad(x, 1, constant_values=np.nan), (3, 3)).reshape(N, N, 9)
    background = np.nanmedian(np.delete(rings, 4, axis=2), axis=2)
    return x / np.maximum(background, 1.)


def cues(rgb, methods=None):
    """Return only requested scores. Reuse views(rgb) with mosaic_tower.prepare."""
    keys = METHODS if methods is None else ((methods,) if isinstance(methods, str)
                                           else tuple(methods))
    want = set(keys)
    if not keys or len(keys) != len(want) or not want.issubset(METHODS):
        raise ValueError("unknown, empty, or repeated cue")
    large, small = _check(rgb if isinstance(rgb, tuple) else views(rgb))
    scores = {}
    if "uniform" in want:
        scores["uniform"] = _uniform()
    if want - {"uniform"}:
        hi = np.asarray(large, dtype=np.int32)
        y = _luma(hi)
        if "contrast" in want:
            z = _cells(y).astype(np.int64)
            # Integer moments preserve exact ties (including translated textures).
            n = CELL*CELL
            var = n * (z*z).sum(axis=2) - z.sum(axis=2)**2
            scores["contrast"] = np.sqrt(var) / (n * 1000.)
        if want & {"gradient", "curvature"}:
            padded = np.pad(y, 1, mode="edge")
            dx = padded[1:-1, 2:] - y
            dy = padded[2:, 1:-1] - y
            if "gradient" in want:
                scores["gradient"] = _peak(np.maximum(np.abs(dx), np.abs(dy)))
            if "curvature" in want:
                scores["curvature"] = _peak(np.maximum(
                    np.abs(dx + padded[1:-1, :-2] - y), np.abs(dy + padded[:-2, 1:-1] - y)))
        if want & {"residual", "local", "shift", "chroma"}:
            lo = np.asarray(small.resize(large.size, Image.Resampling.BICUBIC), dtype=np.int32)
            delta = y - _luma(lo)
            if "chroma" in want:
                def channel(i):
                    return np.abs((hi[:, :, i] - lo[:, :, i])*1000 - delta)
                scores["chroma"] = _peak(np.maximum(channel(0), channel(2)))
            if want & {"residual", "local", "shift"}:
                raw = _peak(np.abs(delta))
                if "local" in want:
                    scores["local"] = _local(raw)
                if "shift" in want:
                    scores["shift"] = np.roll(raw, N//2, axis=1)
                if "residual" in want:
                    scores["residual"] = raw
    return {m: scores[m] for m in keys}


def ranking(scores, method):
    """Shift the *selection*, including the tie-break, by six columns."""
    if method not in METHODS:
        raise ValueError("unknown cue")
    z = np.asarray(scores[method], dtype=np.float64)
    if z.shape != (N, N) or not np.isfinite(z).all() or np.any(z < 0):
        raise ValueError("invalid cue map")
    if method == "shift":
        order = np.argsort(-np.roll(z, -N//2, axis=1).ravel(), kind="stable")
        return order//N*N + (order % N + N//2) % N
    return np.argsort(-z.ravel(), kind="stable")


def choose(scores, method="residual", k=16):
    if not isinstance(k, (int, np.integer)) or k not in BUDGETS:
        raise ValueError("cue budget must be 8, 16 or 32")
    fine = np.zeros((N, N), dtype=np.bool_)
    fine.ravel()[ranking(scores, method)[:k]] = True
    return fine
