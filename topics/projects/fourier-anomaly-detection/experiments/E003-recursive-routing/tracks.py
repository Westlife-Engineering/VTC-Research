"""E003 label-free interventions on E006 trajectories. Uses the original native kernel."""

from contextlib import ExitStack
from numbers import Real
import operator
from typing import NamedTuple

import numpy as np

from frontend import FULL_GRID, native
from bank.policy import LOW_FIXED, LOW_LINEAR, SIDE, UP_RANK, UP_BASE, carried


SIMPLE = "simple"
_UP = (UP_RANK, UP_BASE)
_N = FULL_GRID[0] * FULL_GRID[1]
_MATRIX = (_N, _N)


class Settings(NamedTuple):
    weight: float
    schedule: str
    residual_distance: bool
    residual_cover: bool


def _settings(action, weight, schedule, residual_distance, residual_cover):
    if action == SIMPLE:
        if weight is None:
            raise ValueError("simple requires an explicit weight")
        defaults = (weight, "off", False, False)
    elif action in native.PARAMETERS:
        defaults = native.PARAMETERS[action]
    else:
        raise ValueError("unknown trajectory")
    lam, mode, rd, rc = defaults
    if weight is not None:
        lam = weight
    if (not isinstance(lam, Real) or isinstance(lam, bool)
            or not 0 <= lam <= np.finfo(np.float32).max / 2):
        raise ValueError("weight must be finite and non-negative")
    lam = float(np.float32(lam))
    if schedule is not None:
        mode = schedule
    if mode not in ("off", "fixed", "linear"):
        raise ValueError("invalid penalty schedule")
    for switch in (residual_distance, residual_cover):
        if switch is not None and not isinstance(switch, bool):
            raise ValueError("residual switches must be bool or None")
    if residual_distance is not None:
        rd = residual_distance
    if residual_cover is not None:
        rc = residual_cover
    if mode == "off" or lam == 0:
        if residual_cover:
            raise ValueError("residual coverage requires a nonzero weight and penalty")
        mode, rc = "off", False
    return Settings(lam, mode, rd, rc)


def _input(source, shape, name):
    value = source() if callable(source) else source
    if (not isinstance(value, np.ndarray) or value.shape != shape or value.dtype != np.float32
            or not value.flags.c_contiguous or not value.flags.aligned or not np.isfinite(value).all()):
        raise ValueError(f"expected finite contiguous FP32 {name} of shape {shape}")
    return value


class _Track(native.Track):
    """Bind per-call parameters. Retain the inherited advance/release and original ABI."""

    def __init__(self, cfg, k, gram, distance, a, residual):
        self.order = np.empty(k, dtype=np.int64)
        self.arrays = (
            distance, gram, a,
            np.float32(1) - residual if cfg.residual_distance else None,
            residual if cfg.residual_cover else None,
            native.schedule(cfg.schedule, k), self.order,
        )
        ptrs = [x.ctypes.data if x is not None else None for x in self.arrays]
        self.lib = native.native()
        self.handle = self.lib.new_track(*ptrs, cfg.weight, *FULL_GRID, k)
        if not self.handle:
            raise MemoryError("native track allocation failed")


def _checked(order, k):
    if (order.shape != (k,) or order.dtype != np.int64 or order.min() < 0
            or order.max() >= _N or len(np.unique(order)) != k):
        raise RuntimeError("invalid native selection order")
    return order


def select(action, k, gram, a, residual=None, *, weight=None, schedule=None,
           residual_distance=None, residual_cover=None, fixed_winner=None, trace=False):
    """Return decision order and native-compatible info. Sort a copy before row gathering.

    Inputs may be FP32 arrays or zero-argument suppliers. The caller chooses local or
    raw anomaly before entry. None runs the U prefix pair. A concrete action runs just
    that track. fixed_winner retains both prefixes and overrides only the continuation.
    """
    k = operator.index(k)
    if k not in (72, 192):
        raise ValueError("E003 requires 72 or 192 rows")
    if fixed_winner is not None and (action is not None or fixed_winner not in _UP):
        raise ValueError("a forced winner requires a dual track and a U action")
    arms = _UP if action is None else (action,)
    configs = {arm: _settings(arm, weight, schedule, residual_distance, residual_cover)
               for arm in arms}
    gram = _input(gram, _MATRIX, "gram")
    distance = np.float32(1) - gram
    a = (_input(a, (_N,), "anomaly") if any(c.weight for c in configs.values())
         else np.zeros(_N, dtype=np.float32))
    use_residual = any(c.residual_distance or c.residual_cover for c in configs.values())
    residual = _input(residual, _MATRIX, "residual") if use_residual else None

    with ExitStack() as close:
        tracks = {}
        for arm, cfg in configs.items():
            track = _Track(cfg, k, gram, distance, a, residual)
            close.callback(track.close)
            tracks[arm] = track

        if action is not None:
            order = _checked(tracks[action].advance(k), k)
            return order, dict(action=action, x=None, steps=k, tracks={action: k})

        width, cutoff = carried(178, k), carried(4, k)
        prefixes = {arm: _checked(track.advance(width), width) for arm, track in tracks.items()}
        x = len(set(prefixes[UP_RANK]) - set(prefixes[UP_BASE]))
        online = UP_BASE if x >= cutoff else UP_RANK
        winner = online if fixed_winner is None else fixed_winner
        order = _checked(tracks[winner].advance(k), k)
        info = dict(action=winner, x=x, prefix=width, disagreement_cutoff=cutoff,
                    steps=k + width, tracks={arm: k if arm == winner else width for arm in arms})
        if fixed_winner is not None:
            info.update(fixed_winner=fixed_winner, online_action=online)
        if trace:
            info["prefixes"] = {arm: rows.tolist() for arm, rows in prefixes.items()}
        return order, info
