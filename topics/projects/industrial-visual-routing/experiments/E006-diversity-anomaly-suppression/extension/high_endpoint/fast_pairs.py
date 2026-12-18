"""Evaluate AP and AUROC for E006 low/high score assignments."""

import ctypes
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

import numpy as np


_FLAGS = ("-std=c++17", "-O3", "-fPIC", "-shared", "-fno-fast-math", "-ffp-contract=off",
          "-Wall", "-Wextra", "-Wpedantic")
_MAX_SAMPLES = np.iinfo(np.uint16).max


def prepare():
    """Build or return the shared object bound to the current source and flags."""
    if "R" not in os.environ:
        raise RuntimeError("Source E006 runtime.sh before preparing the endpoint kernel.")
    directory = Path(os.environ["R"]).resolve() / "extension" / "high_endpoint"
    source = Path(__file__).with_suffix(".cpp").read_bytes()
    source_sha256 = hashlib.sha256(source).hexdigest()
    build_key = hashlib.sha256(source + b"\x00" + " ".join(_FLAGS).encode()).hexdigest()
    target = directory / f"fast_pairs-{build_key}.so"
    if target.is_file():
        return target

    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory, prefix=".build-") as scratch:
        output = Path(scratch) / target.name
        logfile = output.with_suffix(".build.log")
        log_target = directory / logfile.name
        command = ["g++", *_FLAGS, "-x", "c++", "-", "-o", str(output)]
        try:
            with logfile.open("wb") as log:
                header = f"source_sha256={source_sha256}\n{shlex.join(command)}\n"
                log.write(header.encode())
                log.flush()
                subprocess.run(command, input=source, stdout=log, stderr=subprocess.STDOUT,
                               env={**os.environ, "TMPDIR": scratch}, check=True)
        finally:
            os.replace(logfile, log_target)
        os.replace(output, target)
    return target


@lru_cache(maxsize=None)
def _native(target):
    function = ctypes.CDLL(str(target)).e006_fast_pairs
    function.argtypes = [ctypes.c_size_t] * 3 + [ctypes.c_void_p] * 5
    function.restype = ctypes.c_int
    return function


def _array(value, dtype, ndim, name):
    array = np.asarray(value)
    if array.dtype.type is not dtype or array.ndim != ndim:
        raise ValueError(f"{name} must be a {ndim}-D {np.dtype(dtype).name} array")
    return np.require(array, dtype=dtype, requirements=("C", "A"))


def evaluate(y, low, highs, masks):
    """Return float64 [AP, AUROC] per assignment row and high-score column."""
    y = _array(y, np.bool_, 1, "y")
    low = _array(low, np.float64, 1, "low")
    highs = _array(highs, np.float64, 2, "highs")
    masks = _array(masks, np.bool_, 2, "masks")
    n, a, b = y.size, highs.shape[1], masks.shape[0]
    if not 1 <= n <= _MAX_SAMPLES:
        raise ValueError(f"y must contain between 1 and {_MAX_SAMPLES} samples")
    if low.shape != (n,) or highs.shape[0] != n or masks.shape[1] != n:
        raise ValueError("low, highs and masks must use the same sample axis as y")
    if not np.isfinite(low).all() or not np.isfinite(highs).all():
        raise ValueError("low and highs must contain finite scores")

    out = np.empty((b, a, 2), dtype=np.float64)
    if out.size:
        pointers = [array.ctypes.data for array in (y, low, highs, masks, out)]
        status = _native(prepare())(n, a, b, *pointers)
        if status == 2:
            raise MemoryError("Unable to allocate endpoint kernel workspace.")
        if status:
            raise RuntimeError(f"Endpoint kernel failed with code {status}.")
    return out
