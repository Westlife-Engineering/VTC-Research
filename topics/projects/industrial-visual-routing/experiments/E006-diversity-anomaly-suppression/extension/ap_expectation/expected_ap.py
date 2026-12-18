"""Expected threshold average precision under independent per-image draws."""

import ctypes as ct
import os
from functools import lru_cache
from pathlib import Path

import numpy as np


_I = np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS")
_F = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS")


@lru_cache(maxsize=2)
def _library(run_root):
    path = Path(run_root) / "extension/ap_expectation/expected_ap.so"
    try:
        library = ct.CDLL(str(path))
    except OSError as exc:
        raise RuntimeError(f"Build {path} using the E006 command in MATH.md") from exc
    library.ap_gauss_legendre.argtypes = [ct.c_int, _F, _F]
    library.ap_gauss_legendre.restype = None
    library.ap_expectation.argtypes = [ct.c_int] * 4 + [_I, _I, _I, _F, _F, _F, _F]
    library.ap_expectation.restype = None
    return library


@lru_cache(maxsize=32)
def _quadrature(run_root, points):
    nodes = np.empty(points)
    weights = np.empty(points)
    _library(run_root).ap_gauss_legendre(points, nodes, weights)
    return nodes, weights


class ExpectedAP:
    """Cache descending score groups and reuse them for multiple probability laws."""

    def __init__(self, scores, y):
        scores = np.asarray(scores, dtype=np.float64)
        y = np.asarray(y)
        if scores.ndim != 2 or not all(scores.shape) or not np.isfinite(scores).all():
            raise ValueError("scores must be a nonempty matrix of finite values")
        if y.shape != (scores.shape[0],) or y.dtype != np.bool_:
            raise ValueError("y must be a boolean vector with one entry per image")
        if scores.size > np.iinfo(np.int32).max:
            raise ValueError("the score matrix exceeds the 32-bit indexing limit")
        self.shape = scores.shape
        self._positive_indices = np.flatnonzero(y)
        self._positive_slot = np.full(len(y), -1, dtype=np.int32)
        self._positive_slot[y] = np.arange(len(self._positive_indices), dtype=np.int32)

        flat = scores.ravel()
        order = np.argsort(-flat, kind="stable")
        ordered_scores = flat[order]
        boundaries = np.flatnonzero(ordered_scores[1:] != ordered_scores[:-1]) + 1
        self._order = order.astype(np.int32)
        self._boundaries = np.r_[0, boundaries, scores.size].astype(np.int32)

    @property
    def positive_indices(self):
        """Indices of the entries returned in the expected precision array."""
        return self._positive_indices.copy()

    def evaluate(self, probs):
        """Return (expected AP, expected precision for positive images in input order).

        Each nonnegative probability row must sum to one within 1e-11. Accepted
        rows are normalized in the kernel. AP is zero when there are no positives.
        """
        probs = np.asarray(probs, dtype=np.float64, order="C")
        if probs.shape != self.shape:
            raise ValueError("probs must have the same shape as scores")
        if not np.isfinite(probs).all() or np.any(probs < 0.0):
            raise ValueError("probs must be finite and nonnegative")
        if np.any(probs > 1.0 + 1.0e-11) or np.any(np.abs(probs.sum(axis=1) - 1.0) > 1.0e-11):
            raise ValueError("each row of probs must sum to one within 1e-11")

        n, k = self.shape
        n_positive = len(self._positive_indices)
        if n_positive == 0:
            return 0.0, np.empty(0)
        if n_positive == n:
            return 1.0, np.ones(n)
        run_root = os.environ.get("R")
        if not run_root:
            raise RuntimeError("Source E006 runtime.sh to set R before evaluating AP")

        points = (n + 1) // 2
        nodes, weights = _quadrature(run_root, points)
        precisions = np.empty(n_positive)
        _library(run_root).ap_expectation(
            n, k, len(self._boundaries) - 1, points,
            self._order, self._boundaries, self._positive_slot, probs.ravel(),
            nodes, weights, precisions,
        )
        if not np.isfinite(precisions).all() or np.any(precisions > 1.0 + 5.0e-12):
            raise ArithmeticError("the expected precision exceeded its numerical bounds")
        np.minimum(precisions, 1.0, out=precisions)
        return float(precisions.mean()), precisions


def expected_ap(scores, y, probs):
    """One probability law. Use ExpectedAP to reuse sorting across calls."""
    return ExpectedAP(scores, y).evaluate(probs)
