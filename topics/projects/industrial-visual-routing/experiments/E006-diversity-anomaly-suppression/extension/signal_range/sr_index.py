"""P37 reversible index, in accepted risk, CP31, action and risk-threshold order."""
from argparse import ArgumentParser
import fcntl
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import os
import sys
from tempfile import TemporaryDirectory
import time
from types import FunctionType

import numpy as np

import sr_run as scan
import su_index as surface
from authority import allocate
from common6 import keyset
from statistics6 import _prepare
from sr_data import (AUTH, CP, DS, HERE, LEVELS, R, REF, RISK, ROOT, SPLITS, digest, h,
                     hashfile, install, load, require, run_dir, s)
from su_index import ACTIONS, COLUMNS, TARGET, draw, fold, index_product, reduce_columns, write_array, write_book

LOCK = ROOT / 'index.json'
FILES = (
    'PLAN.md', 'sr_data.py', 'sr_run.py', 'sr_index.py', 'test_sr_index.py',
    *(f'../threshold_surface/{name}' for name in surface.FILES),
)
RISK_ID = {key: i for i, key in enumerate(RISK)}
P33 = HERE.parent / 'tri_everywhere'
sys.path.insert(0, str(P33))


def private_stage(stem):
    """Load a P33 implementation with P37-owned mutable state."""
    name = '_sr_' + stem
    spec = spec_from_file_location(name, P33 / (stem + '.py'))
    module = module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def tag(d):
    return 'range-index-' + d


def file_identity(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@lru_cache(maxsize=16)
def axis_hash(path, identity):
    proof = hashfile(path)
    require(file_identity(path) == identity, 'range axis changed while hashing')
    return proof


def check_axes(base, inputs):
    old = run_dir(h.TAG)
    old_inputs = old / 'inputs.json'
    old_record = load(old / 'accepted.json')
    require(old_record['inputs'] == hashfile(old_inputs), 'P34 CP31 input binding')
    old_axes = old / 'axes.npz'
    require(inputs['cp'] == load(old_inputs)['axes'] == axis_hash(old_axes, file_identity(old_axes)),
            'range CP31 source')
    for split in SPLITS:
        name = scan.rel(split)
        path = base / (name + '.npy')
        require(inputs['axes'][name] == axis_hash(path, file_identity(path)), 'range axis ' + name)


def scan_receipt(grid=None):
    """Check accepted axis bytes without reconstructing the threshold arrays."""
    base = run_dir(scan.TAG)
    receipt = load(base / 'accepted.json')
    input_file = base / 'inputs.json'
    inputs = load(input_file)
    require(receipt['stamp'] == inputs['stamp'] == (scan.check() if grid is None else grid[1]['stamp'])
            and receipt['run'] == base.name == inputs['run']
            and receipt['inputs'] == hashfile(input_file)
            and inputs['config'] == hashfile(base / 'config.json')
            and inputs['order'] == scan.order() and set(receipt['receipts']) == set(RISK)
            and (grid is None or (base, receipt) == grid[:2]), 'range scan receipt')
    if grid is None:
        check_axes(base, inputs)
    return base, receipt, inputs


def total(grid=None):
    receipt = scan_receipt()[1] if grid is None else grid[1]
    return int(receipt['counts'][TARGET])


def spec(grid=None):
    base, receipt, _ = scan_receipt(grid)
    parents = sorted({key for d in DS for key in h.hf.w.inputs(d)})
    return dict(authorization=AUTH, files={key: hashfile(HERE / key) for key in FILES},
                scan=hashfile(base / 'accepted.json'), scan_stamp=receipt['stamp'],
                parents={key: hashfile(run_dir(key) / 'accepted.json') for key in parents},
                jobs=[scan.name(*job) for job in scan.tasks()], target=TARGET,
                points=int(receipt['counts'][TARGET]), labels=list(COLUMNS), actions=ACTIONS.tolist(),
                levels=list(LEVELS), ordering=['risk', 'u', 'line', 'z'],
                equivalence='bitwise FP64 calibration and test vectors per product')


def check(grid=None):
    record = load(LOCK)
    require(record['stamp'] == digest(spec(grid)) == digest(record['spec']), 'range index seal')
    return record['stamp']


def seal(verify):
    design = spec()
    s.rs.fixed(LOCK, dict(spec=design, stamp=digest(design)), verify)
    print('index signed', check(), flush=True)


def library(d, grid=None, *, signals=True):
    """Load exact scores in original row order and the P37 gate inputs when requested."""
    if signals and grid is None:
        grid = scan.open_grid()
    _, _, inputs = scan_receipt(grid)
    signed = inputs['datasets'][d]
    keys = (*RISK, CP)
    prepared, order, features = [], [], []
    for phase in ('cal', 'test'):
        samples, _, scores = h.hf.w.read(d, phase)
        require(keyset(samples) == signed[phase] and set(COLUMNS) <= set(scores),
                'range raw score provenance')
        x = np.column_stack([scores[key] for key in COLUMNS])
        part = _prepare(d, phase, samples, x, COLUMNS, {})
        seq = np.argsort([row['id'] for row in samples], kind='stable')
        require(np.array_equal(part.scores.view(np.uint64), x[seq].view(np.uint64)),
                'range FP64 row order')
        if signals:
            axes = grid[2]
            batch = np.stack([axes[f'{key}-{phase}-{d}'] for key in keys])
            require(batch.shape == (len(keys), len(samples)) and batch.dtype == np.float64
                    and np.isfinite(batch).all(), 'range signal coverage')
            features.append(batch)
        order.append(seq + sum(len(p.samples) for p in prepared))
        prepared.append(part)
    cal, test = prepared
    require(not (cal.groups & test.groups or cal.ids & test.ids)
            and list(cal.products) == list(test.products) == signed['cats'], 'range split integrity')
    parts = fold.products(cal, test, order)
    if not signals:
        return cal, test, order, parts, None, None
    joined = np.column_stack(features)
    return cal, test, order, parts, joined[:-1], joined[-1]


# Reuse P34's dtype, coordinate, and order checks with a private tile-reader binding.
positions = FunctionType(surface.positions.__code__, dict(surface.positions.__globals__, scan=scan),
                         surface.positions.__name__)


def slices(axes, jobs, offsets):
    require(len(jobs) + 1 == len(offsets) and len(jobs) == len({job[0] for job in jobs}),
            'one range tile per signal')
    groups = []
    for j, job in enumerate(jobs):
        key = scan.name(*job)
        axis = axes[key]
        require(axis.dtype == np.float64 and axis.ndim == 1 and 0 < len(axis) <= 2**16
                and np.isfinite(axis[:-1]).all() and axis[-1] == np.inf
                and np.all(axis[1:] > axis[:-1]), 'range risk axis ' + key)
        a, b = offsets[j:j + 2]
        if a != b:
            groups.append((RISK_ID[key], axis, slice(a, b)))
    return groups


def build(d, verify):
    start = time.monotonic()
    grid = scan.open_grid()
    stamp = check(grid)
    base, _, axes = grid
    jobs = scan.tasks()
    n = total(grid)
    require(0 < n < 2**32 and np.array_equal(axes[CP], LEVELS), 'range grid shape')
    path = run_dir(tag(d)) if verify else allocate(tag(d), [base.name], dataset=d, stamp=stamp)
    cal, test, _, parts, risk, cp = library(d, grid)
    offsets, data = positions(grid, jobs, n)
    groups = slices(axes, jobs, offsets)
    index = np.full((len(parts), len(REF) + n), np.iinfo(np.uint32).max, dtype=np.uint32)
    hashes, sizes = {}, []
    with TemporaryDirectory(prefix='sr-index-', dir=R / 'tmp') as folder:
        scratch = Path(folder)
        for i, part in enumerate(parts):
            probes = index_product(part, risk, cp, axes[CP], groups, data, index[i])
            sizes.append(len(part.table))
            name = 'code%02d' % i
            hashes[name] = write_book(scratch, path / (name + '.npy'), part, probes, verify)
            print('indexed', d, part.category, n, sizes[-1], round(time.monotonic() - start, 2), flush=True)
        del data
        owners, slots = reduce_columns(index[:, len(REF):])
        for name, value in dict(index=index, offsets=offsets, owners=owners, slots=slots).items():
            hashes[name] = write_array(scratch, path / (name + '.npy'), value, verify)
    info = dict(stamp=stamp, dataset=d, run=path.name, config=hashfile(path / 'config.json'),
                cal=cal.sha256, test=test.sha256, categories=list(test.products), shapes=sizes,
                distinct=len(owners), files=hashes)
    require(stamp == check(), 'range index source drift')
    s.rs.fixed(path / 'accepted.json', info, verify)
    print('accepted', d, verify, sum(sizes), len(owners), round(time.monotonic() - start, 2), flush=True)


def read_index(d, fields=None):
    path = run_dir(tag(d))
    rec = load(path / 'accepted.json')
    require(rec['dataset'] == d and rec['stamp'] == check() and rec['run'] == path.name
            and rec['config'] == hashfile(path / 'config.json'), 'range index metadata')
    return rec, draw.reopen(path, {key: rec['files'][key]
                                  for key in (rec['files'] if fields is None else fields)})


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('action', choices=['seal', *DS])
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    require(os.environ['CUDA_VISIBLE_DEVICES'] == '', 'CPU only')
    install()
    ROOT.mkdir(exist_ok=True, parents=True)
    with (ROOT / ('index-' + args.action + '.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        seal(args.verify) if args.action == 'seal' else build(args.action, args.verify)
