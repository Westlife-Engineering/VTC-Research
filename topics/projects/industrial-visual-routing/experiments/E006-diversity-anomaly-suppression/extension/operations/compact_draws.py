"""Opt-in, lossless storage for a private P33 product bootstrap stage."""

import ctypes as ct
from functools import lru_cache, wraps
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import NamedTemporaryFile
import time
from types import ModuleType

import numpy as np

_SOURCE = Path(__file__).resolve()
_SOURCE_SHA = sha256(_SOURCE.read_bytes()).hexdigest()
_P33_SHA = '7467cf4161bbdb7eeee297c6da802df6a44c4a7ddcc15e2db2cd96897ecacf13'
_LIBRARY = 'libzstd.so.1'
_LEVEL = 3
_CODECS = ('byte-shuffle', 'row-delta+byte-shuffle')
_FIELDS = ('data', 'raw_sha256', 'unique_rows', 'transform')
_WORD = {np.dtype(np.uint32): np.dtype(np.uint32), np.dtype(np.float64): np.dtype(np.uint64)}
_MAX_ROWS, _DRAWS = 2048, 2001


def _require(condition, message):
    if not condition:
        raise ValueError(message)


@lru_cache(maxsize=1)
def _zstd():
    lib = ct.CDLL(_LIBRARY)
    bindings = {
        'ZSTD_versionString': (ct.c_char_p,),
        'ZSTD_compressBound': (ct.c_size_t, ct.c_size_t),
        'ZSTD_compress': (ct.c_size_t, ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t, ct.c_int),
        'ZSTD_findFrameCompressedSize': (ct.c_size_t, ct.c_void_p, ct.c_size_t),
        'ZSTD_getFrameContentSize': (ct.c_ulonglong, ct.c_void_p, ct.c_size_t),
        'ZSTD_decompress': (ct.c_size_t, ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t),
        'ZSTD_isError': (ct.c_uint, ct.c_size_t),
        'ZSTD_getErrorName': (ct.c_char_p, ct.c_size_t),
    }
    for name, (result, *args) in bindings.items():
        function = getattr(lib, name)
        function.restype = result
        function.argtypes = args
    return lib


def signature():
    """Return the receipt binding for this exact implementation and codec."""
    _require(sys.byteorder == 'little', 'compact draws require a little-endian host')
    _require(sha256(_SOURCE.read_bytes()).hexdigest() == _SOURCE_SHA, 'compact draws source changed')
    return dict(schema=1, implementation_sha256=_SOURCE_SHA, codec=_LIBRARY,
                version=_zstd().ZSTD_versionString().decode('ascii'), level=_LEVEL,
                transforms=list(_CODECS), selection='smaller frame, ties preserve first transform',
                rows='first appearance by exact byte equality; little-endian u16 indices',
                payload='row indices then byte planes; one zstd frame',
                max_rows=_MAX_ROWS, draws=_DRAWS, byte_order=sys.byteorder)


def _zstd_result(result):
    lib = _zstd()
    if lib.ZSTD_isError(result):
        raise ValueError('compact draws zstd: ' + lib.ZSTD_getErrorName(result).decode('ascii'))
    return result


def _layout(shape, dtype):
    rows, draws = shape
    _require(sys.byteorder == 'little' and 0 < rows <= _MAX_ROWS and 0 < draws <= _DRAWS
             and dtype in _WORD, 'compact draws array layout')
    return rows, draws, dtype.itemsize


def raw_sha256(values):
    """Hash every original byte in C row order, including all FP64 bits."""
    return sha256(memoryview(values).cast('B')).hexdigest()


def _unique_rows(values):
    owners = []
    inverse = np.empty(len(values), dtype='<u2')
    seen = {}
    for i, row in enumerate(values):
        # Dict equality compares the complete byte string after a hash match.
        index = seen.setdefault(row.tobytes(), len(owners))
        if index == len(owners):
            owners.append(i)
        inverse[i] = index
    return values[owners].view(_WORD[values.dtype]), inverse


def _encode(words, inverse, delta):
    n, draws = words.shape
    width = words.dtype.itemsize
    if delta:
        differences = np.empty_like(words)
        differences[0] = words[0]
        np.subtract(words[1:], words[:-1], out=differences[1:])
        words = differences
    payload = np.empty(inverse.nbytes + words.nbytes, dtype=np.uint8)
    payload[:inverse.nbytes] = inverse.view(np.uint8)
    planes = payload[inverse.nbytes:].reshape(width, n, draws)
    planes[:] = words.view(np.uint8).reshape(n, draws, width).transpose(2, 0, 1)
    lib = _zstd()
    capacity = lib.ZSTD_compressBound(payload.nbytes)
    encoded = np.empty(capacity, dtype=np.uint8)
    size = _zstd_result(lib.ZSTD_compress(
        encoded.ctypes.data, capacity, payload.ctypes.data, payload.nbytes, _LEVEL))
    return encoded[:size].tobytes()


def _valid_sha(value):
    return (isinstance(value, str) and len(value) == 64
            and all(c in '0123456789abcdef' for c in value))


def read_tile(path, receipt, shape, dtype):
    """Validate a stored tile and return an aligned, read-only C-order array."""
    dtype = np.dtype(dtype)
    rows, draws, width = _layout(shape, dtype)
    n = receipt.get('unique_rows')
    transform = receipt.get('transform')
    _require(type(n) is int and 1 <= n <= rows and transform in _CODECS
             and all(_valid_sha(receipt.get(k)) for k in ('data', 'raw_sha256')),
             f'compact draws tile receipt {path}')
    payload_size = rows * 2 + n * draws * width
    lib = _zstd()
    limit = lib.ZSTD_compressBound(payload_size)
    with Path(path).open('rb') as stream:
        encoded = stream.read(limit + 1)
    _require(0 < len(encoded) <= limit and sha256(encoded).hexdigest() == receipt['data'],
             f'compact draws compressed SHA-256 {path}')
    frame_size = _zstd_result(lib.ZSTD_findFrameCompressedSize(encoded, len(encoded)))
    _require(frame_size == len(encoded)
             and lib.ZSTD_getFrameContentSize(encoded, len(encoded)) == payload_size,
             f'compact draws frame size {path}')
    payload = np.empty(payload_size, dtype=np.uint8)
    decoded = _zstd_result(lib.ZSTD_decompress(
        payload.ctypes.data, payload.nbytes, encoded, len(encoded)))
    _require(decoded == payload_size, f'compact draws decoded size {path}')

    inverse = payload[:rows * 2].view('<u2')
    _require(int(inverse.max()) < n, f'compact draws row index {path}')
    planes = payload[rows * 2:].reshape(width, n, draws)
    words = np.ascontiguousarray(planes.transpose(1, 2, 0)).view(_WORD[dtype]).reshape(n, draws)
    if transform == _CODECS[1]:
        np.add.accumulate(words, axis=0, dtype=words.dtype, out=words)
    restored = np.take(words, inverse, axis=0)
    restored.setflags(write=False)
    values = restored.view(dtype)
    _require(values.flags.c_contiguous and values.flags.aligned and values.shape == shape
             and raw_sha256(values) == receipt['raw_sha256'], f'compact draws raw SHA-256 {path}')
    return values


def _publish(path, encoded):
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix='.' + path.name + '.', suffix='.partial',
                            delete=False) as stream:
        partial = Path(stream.name)
        try:
            stream.write(encoded)
            stream.flush()
            os.fchmod(stream.fileno(), 0o400)
            os.fsync(stream.fileno())
            try:
                os.link(partial, path)
            except FileExistsError:
                # Another publisher may win. The caller checks the retained bytes.
                return
            directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            partial.unlink()


def write_tile(path, values):
    """Publish once, then verify the persisted frame and return receipt fields."""
    path = Path(path)
    _layout(values.shape, values.dtype)
    values = np.ascontiguousarray(values)
    words, inverse = _unique_rows(values)
    shuffled = _encode(words, inverse, delta=False)
    delta = _encode(words, inverse, delta=True)
    codec = int(len(delta) < len(shuffled))
    encoded = (shuffled, delta)[codec]
    receipt = dict(data=sha256(encoded).hexdigest(), raw_sha256=raw_sha256(values),
                   unique_rows=len(words), transform=_CODECS[codec])
    del words, inverse, shuffled, delta
    _publish(path, encoded)
    del encoded
    read_tile(path, receipt, values.shape, values.dtype)
    return receipt


def _tile_paths(folder, location):
    base = folder / location
    return base.with_suffix('.json'), base.with_suffix('.zst')


def _proof(boot, path, key, signed=None):
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    boot.require(signed is None or digest == signed, f'compact draws signed tile {path}')
    record = json.loads(raw)
    boot.require(record['key'] == key and set(record) == {'key', 'sealed', *_FIELDS},
                 f'compact draws tile key {path}')
    return record, digest


def _build(boot, job):
    start = time.process_time()
    i, a, b = job
    d, parts, codes, weights, folder, stamp, verify = boot.JOB
    location = boot.relative(i, a)
    proof, array = _tile_paths(folder, location)
    key = dict(source=stamp, category=i, first=a, stop=b)
    shape = (b - a, boot.draw.DRAWS)
    dtype = np.float64 if d == boot.t.K else np.uint32
    if verify or proof.exists():
        record, digest = _proof(boot, proof, key)
        read_tile(array, record, shape, dtype)
        if not verify:
            return location, digest, time.process_time() - start

    if not verify:
        boot.require(shutil.disk_usage(boot.ROOT).free > 10 * 2**30, 'actual disk headroom')
    sub = codes[i][a:b]
    if d == boot.t.K:
        values = boot.precision.compute(parts[i], sub, weights[i][1])
        boot.require(np.isfinite(values).all(), 'AP finite')
    else:
        values = boot.alerts.compute(parts[i], sub, weights[i])
    boot.require(values.shape == shape and values.dtype == dtype and values.flags.c_contiguous, 'encoded shape')
    if verify:
        boot.require(raw_sha256(values) == record['raw_sha256'], f'compact draws recomputed raw SHA-256 {array}')
        fields = {k: record[k] for k in _FIELDS}
    else:
        fields = write_tile(array, values)
    boot.s.rs.fixed(proof, dict(key=key, **fields), verify)
    saved, digest = _proof(boot, proof, key)
    boot.require(all(saved[k] == fields[k] for k in _FIELDS), f'compact draws changed tile {proof}')
    return location, digest, time.process_time() - start


def _read(boot, d):
    folder, receipt = boot.check(d)
    sizes = receipt['sizes']
    tables = [[] for _ in sizes]
    jobs = boot.batches(sizes)
    stamp = boot.digest(receipt['spec'])
    blocks = receipt['blocks']
    boot.require(set(blocks) == {boot.relative(i, a) for i, a, _ in jobs}, 'tile coverage')
    for i, a, b in jobs:
        location = boot.relative(i, a)
        proof, array = _tile_paths(folder, location)
        key = dict(source=stamp, category=i, first=a, stop=b)
        record, _ = _proof(boot, proof, key, blocks[location])
        dtype = np.float64 if d == boot.t.K else np.uint32
        tables[i].append(read_tile(array, record, (b - a, boot.draw.DRAWS), dtype))
    den = np.load(folder / 'roc_denominator.npy', allow_pickle=False)
    boot.require(den.dtype == np.int32 and den.shape == (len(tables), boot.draw.DRAWS), 'rank denominators')
    return tables, den


def install(boot):
    """Bind compact writes, restarts and reads to one registered private boot module."""
    _require(isinstance(boot, ModuleType) and boot.__name__.startswith('_')
             and sys.modules.get(boot.__name__) is boot
             and Path(boot.__file__).name == 'te_bootstrap.py', 'install on a private te_bootstrap module')
    if getattr(boot, '_compact_draws_installed', False):
        return
    _require(sha256(Path(boot.__file__).read_bytes()).hexdigest() == _P33_SHA
             and all(getattr(boot, name).__globals__ is vars(boot) for name in ('build', 'read', 'run', 'check'))
             and boot.WIDTH == _MAX_ROWS and boot.draw.DRAWS == _DRAWS, 'P33 bootstrap interface changed')
    signature()
    original_spec = boot.spec

    @wraps(boot.build)
    def build(job):
        # The original qualified name resolves through the private module in fork workers.
        return _build(boot, job)

    @wraps(boot.read)
    def read(dataset):
        return _read(boot, dataset)

    @wraps(original_spec)
    def spec(dataset):
        design = original_spec(dataset)
        _require('compact_draws' not in design, 'compact draws specification already defined')
        return dict(design, compact_draws=signature())

    boot.build, boot.read, boot.spec = build, read, spec
    boot._compact_draws_installed = True
