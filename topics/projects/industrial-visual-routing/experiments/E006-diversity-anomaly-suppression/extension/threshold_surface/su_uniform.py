"""Exact shared-draw rectangles on the sparse P34 threshold grid."""
import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from common6 import R, digest, hashfile, require
from su_boxes import FLAGS, HERE, RULES


@lru_cache(maxsize=1)
def kernel():
    source = HERE / 'su_uniform.cpp'
    compiler = shutil.which('g++')
    require(compiler is not None, 'g++ is required for uniform rectangles')
    version = subprocess.check_output([compiler, '--version'], text=True).splitlines()[0]
    meta = dict(source=hashfile(source), compiler=compiler, version=version, flags=FLAGS)
    cache = R / 'tmp' / 'su_uniform'
    cache.mkdir(parents=True, exist_ok=True)
    library = cache / ('uniform-' + digest(meta) + '.so')
    if not library.is_file():
        with TemporaryDirectory(dir=cache) as work:
            built = Path(work) / 'uniform.so'
            subprocess.run([compiler, *FLAGS, str(source), '-o', str(built)], check=True)
            built.chmod(0o500)
            try:
                os.link(built, library)
            except FileExistsError:
                require(hashfile(library) == hashfile(built), 'uniform rectangle binary')
    fn = ct.CDLL(str(library)).uniform_rectangles

    def ptr(dtype):
        return np.ctypeslib.ndpointer(dtype=dtype, flags=('ALIGNED', 'C_CONTIGUOUS'))

    fn.argtypes = [ct.c_int, ct.c_int, ptr(np.float64), ptr(np.float64), ct.c_int,
                   ptr(np.int32), ptr(np.int32), ptr(np.uint8), ct.c_int,
                   ptr(np.int32), ptr(np.float64)]
    fn.restype = ct.c_int
    return fn, dict(**meta, library=hashfile(library))


def boxes(u, t, i, j, masks, floor):
    """Maximize cells, finite area and scaled width with > floor common draws per library."""
    dims = (np.asarray(u), np.asarray(t))
    limit = np.iinfo(np.int32).max
    require(all(axis.ndim == 1 and 0 < len(axis) <= limit and axis.dtype.kind in 'fiu'
                for axis in dims), 'box axes')
    axes = [np.ascontiguousarray(axis, np.float64) for axis in dims]
    require(all(not np.isneginf(axis[0]) and not np.isnan(axis[0])
                and np.all(axis[1:] > axis[:-1]) for axis in axes), 'increasing right cuts')

    indices = (np.asarray(i), np.asarray(j))
    require(indices[0].shape == indices[1].shape
            and all(v.ndim == 1 and len(v) <= limit and v.dtype.kind in 'iu'
                    and (not len(v) or (v.min() >= 0 and v.max() < len(axis)))
                    for v, axis in zip(indices, axes, strict=True)), 'box coordinates')
    masks = np.asarray(masks)
    n = len(indices[0])
    require(masks.shape == (n, 3, 250) and masks.dtype == np.uint8, 'packed library masks')
    require(isinstance(floor, (int, np.integer)) and not isinstance(floor, (bool, np.bool_)),
            'integer draw floor')

    border = np.empty((3, 4), np.int32)
    values = np.empty(3, np.float64)
    fn, _ = kernel()
    rows, cols = (np.ascontiguousarray(v, np.int32) for v in indices)
    floor = max(-1, min(2000, int(floor)))
    err = fn(len(axes[0]), len(axes[1]), *axes, n, rows, cols, np.ascontiguousarray(masks),
             floor, border, values)
    require(err == 0, 'expected strictly ordered rows and columns')
    return {k: tuple(int(y) for y in b) for k, b, v in zip(RULES, border, values, strict=True) if v >= 0}
