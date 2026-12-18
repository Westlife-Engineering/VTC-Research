"""Recover and authenticate the observed metrics of every P33 point on CPU."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import ctypes
from dataclasses import dataclass
import fcntl
from functools import lru_cache
from pathlib import Path
import os
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

import te_index as ix
import te_extract as extract
from te_index import DS, KEYS, REF, TOTAL, ROOT, draw, require, hashfile, load, digest, t

HERE = Path(__file__).resolve().parent
DEST = ROOT / 'points'
DETAIL = (*extract.engine.TITLES, 'cut')
INT_COLUMNS = 7
TILE = 32_768
VERIFY_TILE = 8192
SCRATCH = t.R / 'tmp'
FLAGS = ('-std=c++17', '-O3', '-fPIC', '-shared', '-fno-fast-math', '-ffp-contract=off',
         '-Wall', '-Wextra', '-Wpedantic')
SOURCES = ('te_points.py', 'te_points.cpp', 'test_te_points.py', 'te_index.py', 'te_extract.py',
           '../operations/axis_draw.py', '../../stats_bootstrap6.py')


@lru_cache(maxsize=None)
def kernel():
    code = HERE / 'te_points.cpp'
    stamp = digest(dict(source=hashfile(code), flags=FLAGS))
    target = SCRATCH / ('te-points-' + stamp + '.so')
    if not target.is_file():
        with TemporaryDirectory(dir=SCRATCH, prefix='te-points-build-') as scratch:
            temp = Path(scratch) / target.name
            subprocess.run(['g++', *FLAGS, str(code), '-o', str(temp)], check=True,
                           env={**os.environ, 'TMPDIR': scratch})
            os.replace(temp, target)
    native = ctypes.CDLL(str(target)).e006_te_points
    native.argtypes = [ctypes.c_size_t] * 5 + [ctypes.c_void_p] * 6
    native.restype = ctypes.c_int
    return native


@dataclass
class ProductPoints:
    n_cal: int
    labels: np.ndarray
    ranks: np.ndarray
    values: np.ndarray
    rounding: np.ndarray

    @classmethod
    def prepare(cls, part):
        scores, labels = part.values, part.y
        require(0 < part.n < len(scores) and scores.dtype == np.float64 and
                0 < scores.shape[1] <= 256 and np.isfinite(scores).all() and
                labels.shape == (len(scores) - part.n,) and
                np.isin(labels, (0, 1, 2)).all() and np.any(labels == 0) and np.any(labels > 0),
                'product score matrix and labels')
        values, inverse = np.unique(scores, return_inverse=True)
        rounded = np.rint(8 * values) / 8.
        require(np.isfinite(rounded).all() and len(values) < 2**32, 'finite product ranks')
        rounding = np.r_[False, rounded[1:] != rounded[:-1]].cumsum(dtype=np.uint32)
        return cls(part.n, np.ascontiguousarray(labels, dtype=np.int8),
                   np.ascontiguousarray(inverse.reshape(scores.shape), dtype=np.uint32),
                   values, rounding)

    def evaluate(self, codes, out=None):
        require(codes.ndim == 2 and codes.dtype == np.uint8 and
                codes.shape[1] == len(self.ranks), 'point code shape')
        codes = np.ascontiguousarray(codes)
        shape = (len(codes), len(DETAIL))
        if out is None:
            out = np.empty(shape, np.float64)
        require(out.shape == shape and out.dtype == np.float64 and out.flags.c_contiguous and
                out.flags.writeable and out.flags.aligned, 'point output shape')
        args = codes, self.ranks, self.values, self.rounding, self.labels, out
        status = kernel()(len(codes), self.n_cal, len(self.labels), self.ranks.shape[1],
                          len(self.values), *(a.ctypes.data for a in args))
        if status == 2:
            raise MemoryError('product point workspace')
        require(status == 0, 'point endpoint outside product library')
        return out


def compare(actual, expected, integer, title):
    require(actual.shape == expected.shape and np.isfinite(actual).all() and
            np.isfinite(expected).all(), title + ' shape or non-finite result')
    difference = np.max(np.abs(actual - expected), axis=0, initial=0)
    require(np.all(difference[:integer] == 0) and np.all(difference <= t.TOL),
            title + ' mismatch ' + str(difference))
    return difference


def refs(tables, index, den, omissions):
    reference = np.stack([table[col] for table, col in zip(tables, index[:, :len(REF)], strict=True)])
    native = draw.point_summary(reference, den)
    controls = None
    if omissions:
        areas = reference[:, :, [0, 1, 7]]
        left = areas.sum(0) - areas
        controls = np.column_stack((left[:, :, 0].max(1), left[:, :, 1].min(1),
                                    left[:, :, 2].max(1) / (len(tables) - 1)))
    return native, controls


def verify_cell(tables, index, den, controls, counts, ranks, least, title):
    n = index.shape[1]
    require(index.shape[0] == len(tables) and counts.shape == (n, 7) and ranks.shape == (n, 6)
            and (controls is None or (least is not None and least.shape == (n, 3))), title + ' point count')
    size = 0 if controls is None else 3
    delta = np.zeros(13 + size)
    for first in range(0, n, VERIFY_TILE):
        stop = min(first + VERIFY_TILE, n)
        raw = np.stack([table[col] for table, col in zip(tables, index[:, first:stop], strict=True)])
        label = f'{title} [{first},{stop})'
        test = draw.point_summary(raw, den)
        expected = np.column_stack((counts[first:stop], ranks[first:stop]))
        delta[:13] = np.maximum(delta[:13], compare(test, expected, INT_COLUMNS, label))
        if controls is not None:
            test = draw.minimum(raw, controls)
            delta[13:] = np.maximum(delta[13:], compare(test, least[first:stop], 2, label + ' omission'))
    return delta


def check_coordinates(key, parent, row, count):
    axis, spans = ix.spans(parent, key)
    line, state = ix.expand(spans) if len(spans) else (np.empty(0, np.int32),) * 2
    require(count == len(line) and np.array_equal(row['joint'], axis) and
            np.array_equal(row['line'], line) and np.array_equal(row['state'], state),
            'native coordinate order ' + key)


def fields(d):
    return ('joint', 'line', 'state', d + '_counts', d + '_rank',
            *((d + '_min',) if d != t.K else ()))


def verify_points(d, tables, arrays, extracted):
    index, offsets = arrays['index'], arrays['offsets']
    require(index.shape == (len(tables), len(REF) + TOTAL) and index.dtype == np.uint32 and
            offsets.shape == (len(KEYS) + 1,) and offsets.dtype == np.int64 and offsets[0] == 0 and
            offsets[-1] == TOTAL and np.all(np.diff(offsets) >= 0), 'point index shape')
    den = t.hf.DEN[d]
    reference, controls = refs(tables, index, den, d != t.K)
    parent = ix.tc.check()
    maximum = np.zeros(13 + (3 if d != t.K else 0))
    for j, key in enumerate(KEYS):
        a, b = offsets[j:j + 2]
        row = extract.read(key, extracted, fields(d))
        require(extracted['grid'][key]['states'] == b - a, 'signed point count ' + key)
        check_coordinates(key, parent, row, b - a)
        maximum = np.maximum(maximum, verify_cell(tables, index[:, len(REF) + a:len(REF) + b],
                                                  den, controls, row[d + '_counts'], row[d + '_rank'],
                                                  row.get(d + '_min'), d + ' ' + key))
        if j % 20 == 19 or j + 1 == len(KEYS):
            print('native points', d, j + 1, len(KEYS), int(b), maximum.max(), flush=True)
    return reference.tolist(), maximum.tolist()


def group(i):
    return f'group-{i:02d}'


def design(d, indexed, extracted):
    return dict(dataset=d, index=hashfile(ix.run_dir(ix.tag(d)) / 'accepted.json'),
                extraction=extracted['digest'], extraction_file=hashfile(extract.DEST / 'accepted.json'),
                authorization=ix.AUTH, categories=indexed['categories'], unique=indexed['shapes'],
                points=TOTAL, references=list(REF), detail=list(DETAIL), rounding='rint(8*x)/8',
                tolerance=t.TOL, native=list(extract.engine.TITLES),
                omission=list(extract.engine.DROPS) if d != t.K else [], flags=list(FLAGS),
                sources={name: hashfile(HERE / name) for name in SOURCES})


def open_points(folder, spec):
    receipt = load(folder / 'accepted.json')
    record = {k: v for k, v in receipt.items() if k not in ('digest', 'sealed')}
    stats = np.asarray(record['max_delta'])
    n_omit = len(spec['omission'])
    require(receipt['digest'] == digest(record) and record['design'] == spec and
            stats.shape == (13 + n_omit,) and np.isfinite(stats).all() and
            np.all((stats >= 0) & (stats <= t.TOL)) and np.all(stats[:7] == 0) and
            np.all(stats[13:15] == 0) and
            np.asarray(record['reference']).shape == (len(REF), 13), 'point receipt ' + str(folder))
    names = [group(i) for i in range(len(spec['unique']))]
    require(set(record['files']) == set(names), 'point product set ' + str(folder))
    arrays = draw.reopen(folder, record['files'])
    tables = tuple(arrays[name] for name in names)
    require(all(a.shape == (n, len(DETAIL)) and a.dtype == np.float64 and a.flags.c_contiguous
                for a, n in zip(tables, spec['unique'], strict=True)), 'point product table shape')
    return receipt, tables


def check(d):
    """Authenticate a dataset receipt and return read-only product tables in index order."""
    t.install()
    indexed, _ = ix.read_index(d, ('offsets',))
    _, extracted = extract.check()
    return open_points(DEST / d, design(d, indexed, extracted))


def fill(d, parts, codes, targets, workers, verify):
    # Load once before entering the worker threads. ctypes releases the GIL in the kernel.
    kernel()
    prepared = [ProductPoints.prepare(p) for p in parts]
    tasks = [(i, a, min(a + TILE, len(code))) for i, code in enumerate(codes)
             for a in range(0, len(code), TILE)]
    tasks.sort(key=lambda job: -(job[2] - job[1]) * codes[job[0]].shape[1])

    def batch(job):
        i, a, b = job
        target = targets[i][a:b]
        if verify:
            got = prepared[i].evaluate(codes[i][a:b])
            require(np.array_equal(got, target), f'{d} product {i} [{a},{b}) binary replay')
        else:
            prepared[i].evaluate(codes[i][a:b], target)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for j, _ in enumerate(pool.map(batch, tasks), 1):
            if j % 50 == 0 or j == len(tasks):
                print('product points', d, j, len(tasks), flush=True)

    state = tuple(rng.bit_generator.state for rng in draw.reset())
    for i, (part, code, table) in enumerate(zip(parts, codes, targets, strict=True)):
        at = np.unique(np.linspace(0, len(code) - 1, 8, dtype=int))
        expected = draw.estimates(part, code[at], state, d == t.K, reps=0)['detail']
        compare(table[at], expected, INT_COLUMNS, f'{d} product {i} legacy point')
        require(np.array_equal(table[at, 13].view(np.uint64), expected[:, 13].view(np.uint64)),
                f'{d} product {i} exact calibration cutoff')


def publish(folder, scratch, tables):
    hashes = {}
    for i, table in enumerate(tables):
        table.flush()
        name = group(i)
        source, target = (p / (name + '.npy') for p in (scratch, folder))
        with source.open('rb') as fp:
            os.fsync(fp.fileno())
        sha = hashfile(source)
        if target.exists():
            require(hashfile(target) == sha, 'previous product file differs ' + str(target))
        else:
            source.chmod(0o400)
            os.link(source, target)
        hashes[name] = sha
    return hashes


def run(d, workers, verify):
    t.install()
    start = monotonic()
    _, extracted = extract.check()
    indexed, _ = ix.read_index(d, ('offsets',))
    spec = design(d, indexed, extracted)
    folder = DEST / d
    if not verify:
        folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        receipt_path = folder / 'accepted.json'
        if receipt_path.exists() or verify:
            stored, tables = open_points(folder, spec)
            if not verify:
                print('already accepted', d, stored['digest'], flush=True)
                return
        keys = [f'code{i:02d}' for i in range(len(indexed['shapes']))]
        rec, arrays = ix.read_index(d, ('index', 'offsets', *keys))
        require(rec == indexed, 'point index changed')
        codes = [arrays.pop(k) for k in keys]
        cal, test, _, parts, _, _ = ix.library(d)
        require([p.category for p in parts] == indexed['categories'] and cal.sha256 == indexed['cal']
                and test.sha256 == indexed['test'] and
                all(x.shape == (n, len(p.seq)) and x.dtype == np.uint8 for x, n, p in
                    zip(codes, indexed['shapes'], parts, strict=True)), 'point index library')
        with TemporaryDirectory(dir=SCRATCH, prefix=f'te-points-{d}-') as path:
            scratch = Path(path)
            if not verify:
                tables = tuple(np.lib.format.open_memmap(scratch / (group(i) + '.npy'), mode='w+',
                                                         dtype=np.float64, shape=(n, len(DETAIL)))
                               for i, n in enumerate(indexed['shapes']))
            fill(d, parts, codes, tables, workers, verify)
            reference, maximum = verify_points(d, tables, arrays, extracted)
            _, same_extract = extract.check()
            same_index, _ = ix.read_index(d, ('offsets',))
            require(same_index == indexed and design(d, same_index, same_extract) == spec,
                    'point sources changed')
            files = stored['files'] if verify else publish(folder, scratch, tables)
            record = dict(design=spec, files=files, reference=reference, max_delta=maximum)
            receipt = dict(**record, digest=digest(record))
            t.s.rs.fixed(receipt_path, receipt, verify)
    print('accepted', d, verify, TOTAL, sum(indexed['shapes']), maximum, receipt['digest'],
          round(monotonic() - start, 2), flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('dataset', choices=DS)
    cli.add_argument('--workers', type=int, default=4)
    cli.add_argument('--verify', action='store_true')
    args = cli.parse_args()
    if args.workers < 1:
        cli.error('--workers must be positive')
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU only')
    run(args.dataset, args.workers, args.verify)
