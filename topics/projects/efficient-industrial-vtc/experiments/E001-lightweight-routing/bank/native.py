"""Run the E006 stateful selector with a per-image grid and kept-row count."""

import ctypes
import fcntl
import hashlib
from contextlib import ExitStack
from functools import cache
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from .policy import LOW_FIXED, LOW_LINEAR, SIDE, UP_BASE, UP_RANK, carried


HERE = Path(__file__).resolve().parent
E006 = HERE.parents[3] / "industrial-visual-routing/experiments/E006-diversity-anomaly-suppression"
RUN_ROOT = Path.home() / "vtc-runs/efficient-industrial-vtc/bank"
FLAGS = ("-std=c++17", "-O3", "-fPIC", "-shared", "-fno-fast-math", "-ffp-contract=off")
F32 = np.float32
PARAMETERS = {
    LOW_FIXED: (2.0, "fixed", True, False),
    LOW_LINEAR: (2.0, "linear", True, True),
    UP_RANK: (8.0, "fixed", False, True),
    UP_BASE: (8.0, "fixed", False, False),
    SIDE: (4.0, "off", False, False),
}


@cache
def native():
    source = HERE / "trajectory.cpp"
    dependency = E006 / "extension/cross_routes.cpp"
    compiler = subprocess.check_output(["g++", "--version"])
    stamp = hashlib.sha256(
        source.read_bytes() + dependency.read_bytes() + compiler + " ".join(FLAGS).encode()
    ).hexdigest()[:24]
    build = RUN_ROOT / "build"
    build.mkdir(parents=True, exist_ok=True)
    dest = build / f"e001-bank-{stamp}.so"
    with dest.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not dest.exists():
            with tempfile.TemporaryDirectory(dir=build) as temp:
                binary = Path(temp) / dest.name
                subprocess.run(
                    ["g++", *FLAGS, "-I", str(dependency.parent), str(source), "-o", str(binary)],
                    check=True,
                )
                binary.replace(dest)
    library = ctypes.CDLL(str(dest))
    pointer, integer = ctypes.c_void_p, ctypes.c_int
    library.new_track.argtypes = [pointer] * 7 + [ctypes.c_float, integer, integer, integer]
    library.new_track.restype = pointer
    library.advance.argtypes = [pointer, integer]
    library.advance.restype = integer
    library.release_track.argtypes = [pointer]
    library.release_track.restype = None
    return library


@cache
def schedule(mode, k):
    if mode == "off":
        return None
    if mode == "fixed":
        return np.full(k, 0.1, dtype=F32)
    scale = np.arange(k, dtype=np.float64) / max(1, k - 1)
    return (0.2 * scale).astype(F32)


class Track:
    def __init__(self, action, shape, k, gram, distance, anomaly, residual):
        self.order = np.empty(k, dtype=np.int64)
        weight, beta, residual_distance, residual_cover = PARAMETERS[action]
        if residual is None and (residual_distance or residual_cover):
            raise ValueError(f"{action} requires the residual gram")
        self.arrays = (
            distance,
            gram,
            anomaly,
            F32(1) - residual if residual_distance else None,
            residual if residual_cover else None,
            schedule(beta, k),
            self.order,
        )
        # Keep all NumPy buffers alive and validate lengths before passing pointers.
        n = shape[0] * shape[1]
        for array, dims in zip(self.arrays, ((n, n), (n, n), (n,), (n, n), (n, n), (k,), (k,))):
            if array is not None and (array.shape != dims or not array.flags.c_contiguous or
                                      array.dtype != (np.int64 if array is self.order else F32)):
                raise ValueError("invalid native track array")
        ptrs = [array.ctypes.data if array is not None else None for array in self.arrays]
        self.lib = native()
        self.handle = self.lib.new_track(*ptrs, weight, *shape, k)

    def advance(self, stop):
        if self.lib.advance(self.handle, stop) != stop:
            raise ValueError("invalid trajectory stop")
        return self.order[:stop]

    def close(self):
        self.lib.release_track(self.handle)


def select(action, shape, k, gram, anomaly, residual, trace=False):
    distance = F32(1) - gram
    args = (shape, k, gram, distance, anomaly, residual)
    with ExitStack() as cleanup:
        if action is not None:
            track = Track(action, *args)
            cleanup.callback(track.close)
            return track.advance(k), dict(action=action, x=None, steps=k, tracks={action: k})
        width = carried(178, k)
        cutoff = carried(4, k)
        tracks, prefixes = {}, {}
        for arm in (UP_RANK, UP_BASE):
            current = Track(arm, *args)
            cleanup.callback(current.close)
            tracks[arm] = current
            prefixes[arm] = current.advance(width)
        x = len(set(prefixes[UP_RANK]) - set(prefixes[UP_BASE]))
        winner = UP_BASE if x >= cutoff else UP_RANK
        order = tracks[winner].advance(k) if width < k else prefixes[winner]
        counts = {arm: k if arm == winner else width for arm in tracks}
        info = dict(action=winner, x=x, prefix=width, disagreement_cutoff=cutoff, steps=k + width,
                    tracks=counts)
        if trace:
            info["prefixes"] = {arm: prefix.tolist() for arm, prefix in prefixes.items()}
        return order, info
