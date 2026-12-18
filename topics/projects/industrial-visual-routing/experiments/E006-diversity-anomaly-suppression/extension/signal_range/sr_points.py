"""Verify P37 native metrics and omission margins at every complete position."""
from argparse import ArgumentParser
import fcntl
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np

import sr_index as ix
from sr_index import AUTH, DS, R, REF, ROOT, digest, h, hashfile, require, run_dir, scan, s

DEST = ROOT / 'points'
point = ix.private_stage('te_points')
point.SCRATCH = R / 'tmp' / 'sr-points-kernel'
require(tuple(point.REF) == tuple(REF) and point.draw is ix.draw, 'range point control order')


def design(d, record, grid=None):
    return dict(dataset=d, index=hashfile(run_dir(ix.tag(d)) / 'accepted.json'),
                range=record['stamp'], categories=record['categories'], unique=record['shapes'],
                points=ix.total(grid), references=list(REF), detail=list(point.DETAIL),
                tolerance=point.t.TOL, rounding='rint(8*x)/8', authorization=AUTH,
                native=list(point.extract.engine.TITLES),
                omission=list(point.extract.engine.DROPS) if d != h.K else [],
                flags=list(point.FLAGS), adapter=hashfile(__file__),
                sources={name: hashfile(point.HERE / name) for name in point.SOURCES})


def check(d):
    rec, _ = ix.read_index(d, ())
    return point.open_points(DEST / d, design(d, rec))


def verify_points(d, tables, arrays, grid=None):
    if grid is None:
        grid = scan.open_grid()
    jobs = scan.tasks()
    index, offsets = arrays['index'], arrays['offsets']
    size = ix.total(grid)
    require(index.shape == (len(tables), len(REF) + size) and index.dtype == np.uint32
            and offsets.dtype == np.int64 and offsets.shape == (len(jobs) + 1,)
            and offsets[0] == 0 and offsets[-1] == size and np.all(np.diff(offsets) >= 0),
            'range point index shape')
    den = h.hf.DEN[d]
    reference, controls = point.refs(tables, index, den, d != h.K)
    maximum = np.zeros(13 + (3 if d != h.K else 0))
    count, rank, minimum = (d + '_' + key for key in ('counts', 'rank', 'minimum'))
    fields = (count, rank) if d == h.K else (count, rank, minimum)
    for j, job in enumerate(jobs):
        a, b = offsets[j:j + 2]
        row = scan.read(grid, job, fields)
        maximum = np.maximum(maximum, point.verify_cell(
            tables, index[:, len(REF) + a:len(REF) + b], den, controls,
            row[count], row[rank], row.get(minimum), d + ' ' + scan.name(*job)))
        if j % 50 == 49 or j + 1 == len(jobs):
            print('native points', d, j + 1, len(jobs), int(b), maximum.max(), flush=True)
    return reference.tolist(), maximum.tolist()


def run(d, workers, verify):
    start = time.monotonic()
    folder = DEST / d
    if not verify:
        folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        grid = scan.open_grid()
        indexed, _ = ix.read_index(d, ())
        spec = design(d, indexed, grid)
        receipt = folder / 'accepted.json'
        if verify:
            stored, tables = point.open_points(folder, spec)
        else:
            require(not receipt.exists(), 'point evidence already exists')
        keys = [f'code{i:02d}' for i in range(len(indexed['shapes']))]
        rec, arrays = ix.read_index(d, ('index', 'offsets', *keys))
        require(rec == indexed, 'range point index changed')
        codes = [arrays.pop(k) for k in keys]
        cal, test, _, parts, _, _ = ix.library(d, grid, signals=False)
        require([p.category for p in parts] == indexed['categories'] and cal.sha256 == indexed['cal']
                and test.sha256 == indexed['test'] and
                all(x.shape == (n, len(p.seq)) and x.dtype == np.uint8 for x, n, p in
                    zip(codes, indexed['shapes'], parts, strict=True)), 'range point library')
        point.SCRATCH.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=R / 'tmp', prefix=f'sr-points-{d}-') as path:
            scratch = Path(path)
            if not verify:
                tables = tuple(np.lib.format.open_memmap(scratch / (point.group(i) + '.npy'), mode='w+',
                                                         dtype=np.float64, shape=(n, len(point.DETAIL)))
                               for i, n in enumerate(indexed['shapes']))
            point.fill(d, parts, codes, tables, workers, verify)
            reference, maximum = verify_points(d, tables, arrays, grid)
            current, _ = ix.read_index(d, ())
            require(indexed == current and spec == design(d, current, grid), 'range point source drift')
            files = stored['files'] if verify else point.publish(folder, scratch, tables)
            record = dict(design=spec, files=files, reference=reference, max_delta=maximum)
            proof = dict(**record, digest=digest(record))
            s.rs.fixed(receipt, proof, verify)
    print('accepted', d, verify, spec['points'], maximum, proof['digest'],
          round(time.monotonic() - start, 2), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('dataset', choices=DS)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    require(os.environ['CUDA_VISIBLE_DEVICES'] == '' and 1 <= args.workers <= 12, 'CPU only')
    ix.install()
    run(args.dataset, args.workers, args.verify)
