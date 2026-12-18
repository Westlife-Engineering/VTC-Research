"""Single-product P23 threshold scans with a manually compiled CPU kernel."""

import ctypes as ct
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import shlex
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "switch_kernel.cpp"
BUILD_DIR = HERE.parents[6] / ".tmp" / "e006" / "extension" / "gate_limits"
COLUMNS = (
    "cutoff", "micro_tp", "fp", "tp", "auroc", "ap", "micro_tp_at_05",
    "micro_lower", "fp_lower", "micro_upper", "fp_upper",
)
FLAGS = (
    "-std=c++17", "-O3", "-fPIC", "-shared", "-Wall", "-Wextra", "-Wpedantic",
    "-fno-fast-math", "-ffp-contract=off",
)
INT_LIMIT = np.iinfo(np.int32).max


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _library_path(source_sha):
    return BUILD_DIR / f"switch-kernel-{source_sha}.so"


def build():
    """Explicitly compile this source and print its compiler, flags and hashes."""
    cxx = shutil.which(os.environ.get("CXX", "g++"))
    if cxx is None:
        raise RuntimeError("Set CXX to a C++17 compiler executable or install g++")
    compiler_version = subprocess.check_output([cxx, "--version"], text=True).splitlines()[0]
    source_sha = _sha256(SOURCE)
    dest = _library_path(source_sha)
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    print(f"compiler {compiler_version}", flush=True)
    print(f"source_sha256 {source_sha}", flush=True)
    with TemporaryDirectory(prefix="switch-kernel-build-", dir=BUILD_DIR) as tmp:
        output = Path(tmp) / dest.name
        cmd = [cxx, *FLAGS, str(SOURCE), "-o", str(output)]
        print(f"command {shlex.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)
        if _sha256(SOURCE) != source_sha:
            raise RuntimeError("switch_kernel.cpp changed during compilation")
        binary_sha = _sha256(output)
        output.replace(dest)
    print(f"binary {dest}", flush=True)
    print(f"binary_sha256 {binary_sha}", flush=True)
    return dest


@lru_cache(maxsize=1)
def _native():
    path = _library_path(_sha256(SOURCE))
    if not path.is_file():
        raise FileNotFoundError(f"{path}. Run switch_kernel.build() before sweep().")
    lib = ct.CDLL(str(path))
    fn = lib.sweep_pairs
    f64 = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    i32 = np.ctypeslib.ndpointer(dtype=np.int32, flags=("C_CONTIGUOUS", "ALIGNED"))
    i8 = np.ctypeslib.ndpointer(dtype=np.int8, flags=("C_CONTIGUOUS", "ALIGNED"))
    fn.argtypes = [f64, f64, i8, ct.c_int, ct.c_int, ct.c_int,
                   i32, i32, ct.c_size_t, i32, i32, ct.c_int, f64]
    fn.restype = ct.c_int
    return fn


def _array(name, value, dtype, ndim):
    value = np.asarray(value)
    if value.ndim != ndim or value.dtype != np.dtype(dtype):
        raise ValueError(f"{name} must be a {ndim}-D {np.dtype(dtype)} array")
    return np.require(value, requirements=("C", "A"))


def sweep(zc, zt, y, cal, test, lo, hi):
    """Return right boundaries and a C-contiguous (pairs, states, 11) FP64 array.

    At threshold right[j] the state includes all risk ties at right[j] in
    the high arm. The state also applies to all thresholds between right[j]
    and its previous boundary, exclusive of the previous boundary.
    """
    zc = _array("zc", zc, np.float64, 1)
    zt = _array("zt", zt, np.float64, 1)
    y = _array("y", y, np.int8, 1)
    cal = _array("cal", cal, np.float64, 2)
    test = _array("test", test, np.float64, 2)
    lo = _array("lo", lo, np.int32, 1)
    hi = _array("hi", hi, np.int32, 1)
    n_cal, arms = cal.shape
    n_test = len(zt)
    if not (n_cal > 0 and arms > 0 and len(zc) == n_cal
            and test.shape == (n_test, arms) and len(y) == n_test and lo.shape == hi.shape):
        raise ValueError("incompatible risk, label, score or pair dimensions")
    if n_cal + n_test > INT_LIMIT // 2 or arms > INT_LIMIT:
        raise ValueError("too many rows or columns for the native kernel")
    if not all(np.isfinite(a).all() for a in (zc, zt, cal, test)):
        raise ValueError("risks and scores must be finite")
    if np.any((y < 0) | (y > 2)) or not np.any(y == 0) or not np.any(y > 0):
        raise ValueError("labels must be 0, 1 or 2 and include normals and positives")
    if np.any((lo < 0) | (lo >= arms) | (hi < 0) | (hi >= arms)):
        raise ValueError("pair endpoints must index score columns")

    risk = np.concatenate((zc, zt))
    events = np.argsort(risk, kind="stable").astype(np.int32, copy=False)
    ordered = risk[events]
    ends = (np.flatnonzero(np.r_[ordered[1:] != ordered[:-1], True]) + 1).astype(np.int32)
    right = np.empty(len(ends) + 1, dtype=np.float64)
    right[:-1] = ordered[ends - 1]
    right[-1] = np.inf
    shape = (len(lo), len(right), len(COLUMNS))
    if not len(lo):
        return right, np.empty(shape, dtype=np.float64)
    native = _native()
    values = np.empty(shape, dtype=np.float64)
    status = native(cal, test, y, n_cal, n_test, arms, lo, hi, len(lo),
                    events, ends, len(right), values)
    if status == 1:
        raise MemoryError("could not allocate native threshold-sweep scratch space")
    if status != 0:
        raise RuntimeError(f"native threshold sweep failed with status {status}")
    return right, values


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build",))
    parser.parse_args()
    build()
