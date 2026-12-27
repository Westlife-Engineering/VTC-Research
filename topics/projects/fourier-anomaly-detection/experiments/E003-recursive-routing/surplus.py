"""R33. Select original merger rows using distances to normal and selected rows."""

import argparse
import ctypes
from functools import cache
import operator
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from control import R, lock, sha


SO = R / "build/surplus_v1.so"
FLAGS = ("-std=c++17", "-O3", "-fPIC", "-shared", "-fno-fast-math", "-ffp-contract=off",
         "-Wall", "-Wextra", "-Werror")
MODES = ("minus", "plus", "diverse", "frozen_minus", "frozen_plus", "least")


class _Stats(ctypes.Structure):
    _fields_ = [
        ("negative", ctypes.c_int32), ("d_lt_a", ctypes.c_int32),
        ("d_le_a", ctypes.c_int32), ("first_d_le_a", ctypes.c_int32),
        ("remaining_d_gt_a", ctypes.c_int32), ("score_d_le_a", ctypes.c_int32),
        ("last_score", ctypes.c_float),
    ]


@cache
def native():
    """Load the prebuilt CPU implementation without invoking a compiler."""
    lib = ctypes.CDLL(str(SO))
    lib.surplus_select.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                   ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                   ctypes.POINTER(_Stats))
    lib.surplus_select.restype = ctypes.c_int
    return lib


def select(a, gram, k, mode, *, inspect=False):
    """Return int64 selection order, step accounting and optional true-prefix counts."""
    if isinstance(k, (bool, np.bool_)) or not isinstance(inspect, (bool, np.bool_)):
        raise ValueError("expected an integer budget and a boolean inspection flag")
    k = operator.index(k)
    x, g = np.asarray(a), np.asarray(gram)
    n = x.size
    if not 1 <= k <= n <= 576 or not isinstance(mode, str) or mode not in MODES:
        raise ValueError("invalid row count, budget or mode")
    if x.shape != (n,) or g.shape != (n, n) or x.dtype != np.float32 or g.dtype != np.float32:
        raise ValueError("expected float32 a[n] and gram[n,n]")
    if not (x.min() >= 0 and x.max() <= 2 and np.isfinite(g).all()):
        raise ValueError("expected finite Gram and anomaly distances in [0,2]")
    x = np.require(x, requirements=("C", "A"))
    g = np.require(g, requirements=("C", "A"))
    order = np.empty(k, dtype=np.int64)
    stats = _Stats() if inspect else None
    status = native().surplus_select(n, k, MODES.index(mode), x.ctypes.data, g.ctypes.data,
                                     order.ctypes.data, stats)
    if status:
        raise RuntimeError(f"surplus selector failed ({status})")
    dynamic = mode in ("minus", "plus", "diverse")
    steps = k if dynamic else (1 if mode == "least" else min(k, 2))
    info = dict(steps=steps, updated=dynamic)
    if stats is not None:
        info.update(first_score=float(x[order[0]]), last_score=stats.last_score if k > 1 else None,
                    negative=stats.negative, d_lt_a=stats.d_lt_a, d_le_a=stats.d_le_a,
                    first_d_le_a=stats.first_d_le_a or None, remaining_d_gt_a=stats.remaining_d_gt_a,
                    score_d_le_a=None if mode == "least" else stats.score_d_le_a)
    return order, info


def build():
    """Explicit build only. Publish by hard link, preserving every existing binary."""
    with lock("timing", shared=True), tempfile.TemporaryDirectory(dir=SO.parent) as tmp:
        output = Path(tmp) / SO.name
        subprocess.run(["g++", *FLAGS, "surplus.cpp", "-o", str(output)],
                       cwd=Path(__file__).resolve().parent, check=True)
        try:
            os.link(output, SO)
        except FileExistsError:
            if sha(SO) != sha(output):
                raise RuntimeError(f"another binary already exists at {SO}")
        print(SO, sha(SO))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", required=True)
    parser.parse_args()
    build()
