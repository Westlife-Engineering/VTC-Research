"""Independently re-score all P40 products and compare all accepted complete positions."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

import fc_index as ix
from fc_inputs import TOL, h

point = ix.private_stage('te_points')
DEST = ix.ROOT / 'points'
point.SCRATCH = ix.R / 'tmp' / 'fc-points-kernel'
RECORD_FIELDS = ('counts', 'rank', 'minimum')


def design(d, index, grid):
    return dict(dataset=d, index=ix.hashfile(ix.run_dir(ix.tag(d)) / 'accepted.json'),
                positions=index['positions'], stamp=index['stamp'], categories=index['categories'],
                unique=index['shapes'], points=ix.total(grid), references=list(ix.REF),
                detail=list(point.DETAIL), tolerance=TOL, rounding='rint(8*x)/8',
                authorization=ix.AUTH, native=list(point.extract.engine.TITLES),
                omission=list(point.extract.engine.DROPS) if d != h.K else [],
                flags=list(point.FLAGS), adapter=ix.hashfile(__file__),
                sources={name: ix.hashfile(point.HERE / name) for name in point.SOURCES})


def check(d, grid=None):
    if grid is None:
        grid = ix.scan.open_grid()
    rec, _ = ix.read_index(d, (), grid)
    return point.open_points(DEST / d, design(d, rec, grid))


def evaluate(part, codes, native=None, out=None):
    if out is None:
        out = np.empty((len(codes), len(point.DETAIL)), dtype=np.float64)
    for span, local, narrowed in ix.narrow(part, codes):
        prepared = native if native is not None else point.ProductPoints.prepare(local)
        prepared.evaluate(narrowed, out[span])
    return out


def fill(d, parts, codes, tables, workers, verify):
    point.kernel()
    native = [point.ProductPoints.prepare(p) if p.values.shape[1] <= 256 else None for p in parts]
    tasks = [(i, a, min(a + point.TILE, len(c))) for i, c in enumerate(codes)
             for a in range(0, len(c), point.TILE)]
    tasks.sort(key=lambda job: -(job[2] - job[1]) * codes[job[0]].shape[1])

    def batch(job):
        i, a, b = job
        target = tables[i][a:b]
        if verify:
            observed = evaluate(parts[i], codes[i][a:b], native[i])
            ix.require(np.array_equal(observed, target), f'{d} product {i} [{a},{b}) point replay')
        else:
            evaluate(parts[i], codes[i][a:b], native[i], target)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for j, _ in enumerate(pool.map(batch, tasks), 1):
            if j % 50 == 0 or j == len(tasks):
                print('cube product points', d, j, len(tasks), flush=True)

    state = tuple(rng.bit_generator.state for rng in ix.draw.reset())
    for i, (part, code, table) in enumerate(zip(parts, codes, tables, strict=True)):
        at = np.unique(np.linspace(0, len(code) - 1, 8, dtype=np.int64))
        prior = ix.draw.estimates(part, code[at], state, d == h.K, reps=0)['detail']
        point.compare(table[at], prior, point.INT_COLUMNS, f'{d} product {i} original points')
        ix.require(np.array_equal(table[at, 13].view(np.uint64), prior[:, 13].view(np.uint64)),
                   f'{d} product {i} exact calibration cutoff')


def verify_points(d, tables, arrays, grid, reader=None, reference=None):
    if reader is None:
        reader = ix.scan.read
    index, offsets, full = (arrays[name] for name in ('index', 'offsets', 'full'))
    n = ix.total(grid)
    ix.require(index.shape == (len(tables), ix.NREF + n) and index.dtype == np.uint32 and
               offsets.dtype == np.int64 and offsets[0] == 0 and offsets[-1] == len(full) == n and
               np.all(np.diff(offsets) >= 0), 'cube point index shape')
    den = h.hf.DEN[d]
    observed, controls = point.refs(tables, index, den, d != h.K)
    if reference is not None:
        point.compare(observed, reference, point.INT_COLUMNS, 'cube reference point scores ' + d)
    maximum = np.zeros(13 + (3 if d != h.K else 0))
    count, rank, minimum = (d + '_' + key for key in RECORD_FIELDS)
    fields = ('full', count, rank) if d == h.K else ('full', count, rank, minimum)
    for gate, (a, b) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
        row = reader(grid, gate, fields)
        ix.require(np.array_equal(full[a:b], row['full']), f'cube native points at gate {gate}')
        delta = point.verify_cell(tables, index[:, ix.NREF + a:ix.NREF + b], den, controls,
                                  row[count], row[rank], row.get(minimum), f'{d} gate {gate}')
        maximum = np.maximum(maximum, delta)
        if gate % 24 == 23 or gate == len(offsets) - 2:
            print('cube native points', d, gate + 1, int(b), maximum.max(), flush=True)
    return observed.tolist(), maximum.tolist()


def run(d, workers, verify):
    start = monotonic()
    grid = ix.scan.open_grid()
    indexed, _ = ix.read_index(d, (), grid)
    spec = design(d, indexed, grid)
    folder = DEST / d
    if not verify:
        folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        receipt = folder / 'accepted.json'
        if verify or receipt.exists():
            stored, tables = point.open_points(folder, spec)
            if not verify:
                print('already accepted', d, stored['digest'], flush=True)
                return
        keys = [f'code{i:02d}' for i in range(len(indexed['shapes']))]
        rec, arrays = ix.read_index(d, ('index', 'offsets', 'full', *keys), grid)
        ix.require(rec == indexed, 'cube point index changed')
        codes = [arrays.pop(k) for k in keys]
        data = ix.inputs()
        cal, test, _, parts = ix.library(d, data)
        ix.require([p.category for p in parts] == indexed['categories'] and cal.sha256 == indexed['cal']
                   and test.sha256 == indexed['test'] and
                   all(x.shape == (n, len(p.seq)) and x.dtype == p.reps.dtype for x, n, p in
                       zip(codes, indexed['shapes'], parts, strict=True)), 'cube point score library')
        point.SCRATCH.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=ix.R / 'tmp', prefix=f'fc-points-{d}-') as path:
            scratch = Path(path)
            if not verify:
                tables = tuple(np.lib.format.open_memmap(scratch / (point.group(i) + '.npy'),
                               mode='w+', dtype=np.float64, shape=(n, len(point.DETAIL)))
                               for i, n in enumerate(indexed['shapes']))
            fill(d, parts, codes, tables, workers, verify)
            reference, maximum = verify_points(d, tables, arrays, grid, reference=data.static[d][len(ix.ARMS):])
            current, _ = ix.read_index(d, (), grid)
            ix.require(indexed == current and spec == design(d, current, grid), 'cube point source drift')
            files = stored['files'] if verify else point.publish(folder, scratch, tables)
            record = dict(design=spec, files=files, reference=reference, max_delta=maximum)
            proof = dict(**record, digest=ix.digest(record))
            ix.draw.fixed(receipt, proof, verify)
    print('accepted cube points', d, verify, spec['points'], maximum, proof['digest'],
          round(monotonic() - start, 2), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=ix.DS)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    ix.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and 1 <= args.workers <= 12, 'CPU only')
    ix.install()
    run(args.dataset, args.workers, args.verify)
