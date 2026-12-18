"""Single-threaded AP for the fixed KSDD2 test draws."""

import ctypes
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

SOURCE = Path(__file__).with_suffix('.cpp')
DRAWS = 2001
FLAGS = ('-std=c++17', '-O3', '-mavx2', '-ffp-contract=off',
         '-fno-fast-math', '-fPIC', '-shared')
_library = None
_build = None


def _hash(data):
    return hashlib.sha256(data).hexdigest()


def prepare():
    """Compile or load the cached kernel before forking workers."""
    global _library, _build
    if _library is not None:
        return
    compiler = shutil.which('g++')
    if compiler is None:
        raise RuntimeError('te_precision requires g++')
    version = subprocess.check_output([compiler, '--version'], text=True).strip()
    source = SOURCE.read_bytes()
    build = dict(
        compiler=compiler, version=version, flags=list(FLAGS),
        cpp_sha256=_hash(source), python_sha256=_hash(Path(__file__).read_bytes()),
        numpy=np.__version__,
    )
    key = _hash(json.dumps(build, sort_keys=True).encode())
    root = Path(os.environ.get('TMPDIR') or '/tmp') / f'te_precision-{os.getuid()}'
    root.mkdir(mode=0o700, exist_ok=True)
    binary = root / (key + '.so')
    with (root / (key + '.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not binary.is_file():
            with tempfile.TemporaryDirectory(dir=root) as folder:
                cpp = Path(folder) / SOURCE.name
                cpp.write_bytes(source)
                staged = Path(folder) / binary.name
                subprocess.run([compiler, *FLAGS, str(cpp), '-o', str(staged)], check=True)
                staged.replace(binary)
        build['binary_sha256'] = _hash(binary.read_bytes())
        library = ctypes.CDLL(str(binary))
    library.te_ap.argtypes = (
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_void_p,
    )
    library.te_ap.restype = ctypes.c_int
    _build = build
    _library = library


def signature():
    """Return JSON-serializable source and build identities."""
    prepare()
    return {**_build, 'flags': _build['flags'].copy()}


def compute(part, codes, weights):
    """Return FP64 AP [code, draw], with draw 0 denoting the observed sample."""
    if codes.ndim != 2 or codes.dtype not in (np.dtype('uint8'), np.dtype('uint16')):
        raise ValueError('codes must be a two-dimensional uint8 or uint16 array')
    labels = np.ascontiguousarray(part.y > 0, dtype=np.uint8)
    count = len(labels)
    width = part.n + count
    if labels.ndim != 1 or count == 0 or codes.shape[1] != width or part.n < 0:
        raise ValueError('code width must match the product calibration and test rows')
    if (weights.shape != (count, DRAWS) or weights.dtype != np.uint8
            or not weights.flags.c_contiguous):
        raise ValueError('weights must be a C-contiguous uint8 image-by-draw matrix')
    if part.values.ndim != 2 or part.values.shape[0] != width or part.values.dtype != np.float64:
        raise ValueError('product values must be a matching FP64 matrix')
    if count > np.iinfo(np.int32).max // 255:
        raise ValueError('test product is too large for int32 row-weight totals')
    rows = np.require(codes, requirements=('C', 'A'))
    values = np.require(part.values[part.n:], requirements=('C', 'A'))
    result = np.empty((len(rows), DRAWS), dtype=np.float64)
    if not len(rows):
        return result
    prepare()
    status = _library.te_ap(
        rows.ctypes.data, len(rows), width, rows.itemsize, values.ctypes.data, values.shape[1],
        labels.ctypes.data, count, weights.ctypes.data, result.ctypes.data,
    )
    if status == 1:
        raise ValueError('test code falls outside the product score matrix')
    if status == 2:
        raise ValueError('test score is not finite')
    if status == 3:
        raise MemoryError('te_precision workspace allocation failed')
    if status:
        raise RuntimeError(f'te_precision returned unexpected status {status}')
    return result
