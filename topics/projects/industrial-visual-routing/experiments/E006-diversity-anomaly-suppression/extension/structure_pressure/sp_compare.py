"""Evaluate same-draw comparisons for the structure-pressure roles."""

import ctypes as ct
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np


SOURCE = Path(__file__).with_suffix(".cpp").resolve()
SAMPLES = 2001
MASK_BYTES = (SAMPLES - 1) // 8
FLAGS = (
    "-std=c++17", "-O3", "-mavx2", "-fPIC", "-shared", "-Wall",
    "-Wextra", "-ffp-contract=off", "-fno-fast-math",
)


@lru_cache(maxsize=1)
def _bind():
    compiler = shutil.which(os.environ.get("CXX", "g++"))
    if compiler is None:
        raise RuntimeError("The comparison kernel needs a C++ compiler")
    info = {
        "compiler": compiler,
        "version": subprocess.check_output([compiler, "--version"], text=True).splitlines()[0],
        "source": sha256(SOURCE.read_bytes()).hexdigest(),
        "flags": FLAGS,
    }
    key = sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()
    root = Path(os.environ.get("R", SOURCE.parents[7] / ".tmp/e006"))
    cache = root / "tmp" / "structure-pressure-kernel"
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    binary = cache / (key + ".so")
    if not binary.exists():
        with TemporaryDirectory(dir=cache) as tmp:
            build = Path(tmp) / "sp_compare.so"
            subprocess.run([compiler, *FLAGS, str(SOURCE), "-o", str(build)], check=True)
            build.chmod(0o500)
            try:
                os.link(build, binary)
            except FileExistsError:
                if binary.read_bytes() != build.read_bytes():
                    raise RuntimeError("Concurrent builds produced different comparison binaries")
    info["binary"] = sha256(binary.read_bytes()).hexdigest()

    fn = ct.CDLL(str(binary)).structure_compare
    types = (
        np.uint32, np.uintp, np.uintp, np.int32, np.uint16, np.uint16,
        np.float64, np.float64, np.uint8, np.uint8, np.uint8, np.int16, np.float64,
    )
    fn.argtypes = [ct.c_size_t, ct.c_size_t, ct.c_int] + [
        np.ctypeslib.ndpointer(dtype=dtype, flags=("C_CONTIGUOUS", "ALIGNED"))
        for dtype in types
    ]
    fn.restype = ct.c_int
    return fn, info


def kernel():
    """Return the bound CPU function and compiler and binary provenance."""
    fn, info = _bind()
    return fn, dict(info, flags=list(FLAGS))


def _array(value, dtype, name, *, shape=None, ndim=None):
    if not (isinstance(value, np.ndarray) and value.dtype == dtype
            and value.flags.c_contiguous and value.flags.aligned
            and (shape is None or value.shape == shape)
            and (ndim is None or value.ndim == ndim)):
        raise ValueError(f"Invalid {name} layout")


def evaluate(ids, pointers, den, refs) -> dict[str, np.ndarray]:
    """Read live address tables and compare the roles with W and all 24 references.

    Pointers, denominators and references follow the te_joint layout. The
    caller keeps every underlying draw table alive through the function call.
    The first role is W, and draw zero appears only in the observed metrics.
    """
    _array(ids, np.uint32, "ids", ndim=3)
    n, roles, products = ids.shape
    if roles < 5 or products not in (1, 12, 15) or len(pointers) != products:
        raise ValueError("Expected at least five roles and 1, 12 or 15 products")
    for table in pointers:
        _array(table, np.uintp, "pointer table", ndim=1)
    _array(den, np.int32, "ROC denominator", shape=(products, SAMPLES))
    if products != 1 and np.any(den <= 0):
        raise ValueError("ROC denominators must be positive")
    if len(refs) != 3:
        raise ValueError("Expected three reference arrays")
    for ref, dtype in zip(refs, (np.uint16, np.uint16, np.float64), strict=True):
        _array(ref, dtype, "reference", shape=(26, SAMPLES))
    addresses = np.array([table.ctypes.data for table in pointers], dtype=np.uintp)
    sizes = np.array([len(table) for table in pointers], dtype=np.uintp)

    metrics = (n, roles, 3)
    masks = (n, roles, MASK_BYTES)
    observ = np.empty(metrics, dtype=np.float64)
    vs24 = np.empty(masks, dtype=np.uint8)
    over = np.empty(masks, dtype=np.uint8)
    under = np.empty(masks, dtype=np.uint8)
    facets = np.empty((n, roles, 4), dtype=np.int16)
    average = np.empty(metrics, dtype=np.float64)
    if n:
        fn, _ = _bind()
        status = fn(
            n, roles, products, ids, addresses, sizes, den, *refs,
            observ, vs24, over, under, facets, average,
        )
        if status == 2:
            raise IndexError("Draw table index out of range")
        if status:
            raise RuntimeError(f"Comparison kernel returned {status}")
    return dict(observ=observ, vs24=vs24, over=over, under=under,
                facets=facets, average=average)
