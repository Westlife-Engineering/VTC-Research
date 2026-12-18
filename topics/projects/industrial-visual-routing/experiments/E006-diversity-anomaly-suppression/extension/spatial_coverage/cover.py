"""P19 weighted facility coverage over the E006 merger grid."""

import ctypes
from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path

import numpy as np

from extension.challengers.dpp_routes import BUDGET, CELLS, _cosine_gram


SIDE = 24


@lru_cache(maxsize=1)
def _native():
    if "R" not in os.environ:
        raise RuntimeError("Source E006 runtime.sh before using the spatial coverage kernel.")
    target = Path(os.environ["R"]) / "extension" / "spatial_coverage" / "cover.so"
    if not target.is_file():
        raise FileNotFoundError(f"{target} is missing. Build it with the command in KERNEL.md.")
    function = ctypes.CDLL(str(target)).e006_spatial_cover
    function.argtypes = [ctypes.c_int] * 4 + [ctypes.c_void_p] * 9
    function.restype = ctypes.c_int
    return function


def _nonnegative(value, shape, name, *, broadcast_scalar=False):
    array = np.asarray(value)
    if array.dtype.kind not in "fiu":
        raise ValueError(f"{name} must be real numbers")
    if (array < 0).any():
        raise ValueError(f"{name} must be finite and nonnegative with shape {shape}")
    with np.errstate(over="ignore", under="ignore"):
        array = np.array(array, dtype=np.float64, order="C", copy=True)
    if broadcast_scalar and array.ndim == 0:
        array = np.full(shape, array, dtype=np.float64)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite and nonnegative with shape {shape}")
    return array


@lru_cache(maxsize=1)
def _grid_distances():
    coordinates = np.arange(CELLS, dtype=np.int16)
    row, col = coordinates // SIDE, coordinates % SIDE
    return (row[:, None] - row) ** 2 + (col[:, None] - col) ** 2


@lru_cache(maxsize=8)
def _taper(v):
    # Compute exp once per possible squared distance, then index in raster order.
    with np.errstate(over="ignore", under="ignore"):
        values = np.exp(-np.arange(2 * (SIDE - 1) ** 2 + 1) / (2.0 * v))
    return values[_grid_distances()]


def _solve(matrix, side, w, anomaly, lam, beta, local, budget, dense):
    n = side * side
    if (isinstance(budget, (bool, np.bool_)) or not isinstance(budget, (int, np.integer))
            or not 1 <= budget <= n):
        raise ValueError(f"budget must be an integer in [1, {n}]")
    if not isinstance(local, (bool, np.bool_)) or not isinstance(dense, (bool, np.bool_)):
        raise ValueError("local and dense must be booleans")
    w = _nonnegative(w, (n,), "w")
    anomaly = _nonnegative(anomaly, (n,), "anomaly")
    lam = _nonnegative(lam, (budget,), "lam", broadcast_scalar=True)
    beta = _nonnegative(beta, (budget,), "beta", broadcast_scalar=True)
    order = np.empty(budget, dtype=np.int64)
    steps = np.empty((budget, 5), dtype=np.float64)
    coverage = np.empty(n, dtype=np.float64)
    counters = np.empty(2, dtype=np.int64)
    pointers = [v.ctypes.data for v in (matrix, w, anomaly, lam, beta, order, steps, coverage, counters)]
    error = _native()(side, budget, int(local), int(dense), *pointers)
    if error == 2:
        raise OverflowError("a winning score, suppression or weighted coverage exceeds float64")
    if error == 3:
        raise RuntimeError("the spatial coverage kernel requires round-to-nearest and gradual underflow")
    if error:
        raise RuntimeError(f"spatial coverage kernel error {error}")
    gain, suppression, adjusted, score, objective = steps.T
    return order, dict(D=gain, A=anomaly[order], C=suppression, adjusted_A=adjusted, score=score,
                       weighted_coverage=objective, coverage=coverage,
                       marginal_evaluations=int(counters[0]), dense_fallback=bool(counters[1]))


@dataclass(frozen=True)
class _CoverageKernel:
    """A prepared similarity matrix at one spatial bandwidth."""

    _matrix: np.ndarray

    @property
    def matrix(self):
        """Expose the read-only kernel for diagnostics."""
        return self._matrix.view()

    def select(self, w, anomaly, *, lam=0.0, beta=0.0, local=False, budget=BUDGET, dense=False):
        """Return greedy original row order and float64 diagnostics."""
        return _solve(self._matrix, SIDE, w, anomaly, lam, beta, local, budget, dense)


@dataclass(frozen=True)
class _CoverageGeometry:
    """P5-normalized nonnegative cosine similarities for one raw Gram."""

    _positive_cosine: np.ndarray

    def kernel(self, v=np.inf):
        """Apply the spatial factor; positive infinity disables it."""
        value = np.asarray(v)
        if value.ndim != 0 or value.dtype.kind not in "fiu" or not float(value) > 0:
            raise ValueError("v must be a positive real scalar, or positive infinity")
        v = float(value)
        if np.isposinf(v):
            matrix = self._positive_cosine
        else:
            with np.errstate(under="ignore"):
                matrix = self._positive_cosine * _taper(v)
        matrix.setflags(write=False)
        return _CoverageKernel(matrix)


def prepare(gram):
    """Validate a raw 576 × 576 float32 merger Gram and apply P5 normalization."""
    matrix = np.require(_cosine_gram(gram), requirements=("C", "A"))
    np.maximum(matrix, 0.0, out=matrix)
    matrix.setflags(write=False)
    return _CoverageGeometry(matrix)


def select(gram, w, anomaly, *, v=np.inf, lam=0.0, beta=0.0, local=False, budget=BUDGET, dense=False):
    """Select original merger rows from a raw Gram, w and nonnegative anomaly."""
    return prepare(gram).kernel(v).select(w, anomaly, lam=lam, beta=beta, local=local,
                                          budget=budget, dense=dense)
