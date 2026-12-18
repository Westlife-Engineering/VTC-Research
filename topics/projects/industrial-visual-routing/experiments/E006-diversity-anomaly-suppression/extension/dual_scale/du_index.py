"""P47 reversible product score index of every complete position."""
from argparse import ArgumentParser
import fcntl
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np

import du_grid as u
import du_run as scan
from authority import allocate, install
from common6 import digest, hashfile, keyset, load, require, run_dir
from statistics6 import _prepare
from ua_grid import bind

HERE = Path(__file__).resolve().parent
EXT = HERE.parent
P33 = EXT / 'tri_everywhere'
sys.path[:0] = [str(EXT / name) for name in ('threshold_surface', 'signal_range', 'operations', 'tri_everywhere')]
import su_index as surface

ACTIONS, COLUMNS, DS, R, REF, RISK, ROOT = u.ACTIONS, u.COLUMNS, u.DS, u.R, u.REF, u.RISK, u.ROOT
STATIC = ('X_RO_2_LR', 'X_RO_2_FO', 'X_OO_8_FR', 'X_OO_8_FO', 'A5_side_3', 'A5_side_5')
STATIC_COLUMNS = tuple(COLUMNS.index(name) for name in STATIC)
require(set(STATIC) == set(u.ENDPOINTS) and COLUMNS[:len(REF)] == REF, 'P47 score column layout')
TARGET, draw, fold = surface.TARGET, surface.draw, surface.fold
LOCK = ROOT / 'index.json'
FILES = ('PLAN.md', 'du_grid.py', 'du_run.py', 'du_index.py', 'test_du_index.py',
         *(f'../threshold_surface/{name}' for name in surface.FILES))
RISK_ID = {name: i for i, name in enumerate(RISK)}
positions = bind(surface.positions, dict(vars(surface), scan=scan, ACTIONS=ACTIONS))


def tag(dataset):
    return f'{u.TAG}-index-{dataset}'


@lru_cache(maxsize=None)
def private_stage(stem):
    """Load the P33 implementation with independent P47 worker state."""
    name = '_du_' + stem
    definition = spec_from_file_location(name, P33 / (stem + '.py'))
    stage = module_from_spec(definition)
    sys.modules[name] = stage
    definition.loader.exec_module(stage)
    return stage


def scan_receipt(grid=None):
    base = run_dir(u.TAG)
    receipt = load(base / 'accepted.json')
    path = base / 'inputs.json'
    inputs = load(path)
    require(receipt['stamp'] == inputs['stamp'] == (scan.check() if grid is None else grid[1]['stamp'])
            and receipt['run'] == base.name == inputs['run'] and receipt['inputs'] == hashfile(path)
            and inputs['config'] == hashfile(base / 'config.json')
            and inputs['order'] == scan.order() and set(receipt['receipts']) == set(RISK) and (grid is None or (base, receipt) == grid[:2]),
            'P47 scan receipt')
    # An opened scan validates all input array hashes. Receipt-only consumers check the
    # same input manifest and the signed scan identity without loading all numeric arrays.
    return base, receipt, inputs


def total(grid=None):
    return int((scan_receipt()[1] if grid is None else grid[1])['counts'][TARGET])


def spec(grid=None):
    base, receipt, _ = scan_receipt(grid)
    return dict(authorization=u.AUTH, files={name: hashfile(HERE / name) for name in FILES},
                scan=hashfile(base / 'accepted.json'), scan_stamp=receipt['stamp'],
                jobs=[scan.name(*job) for job in scan.tasks()], target=TARGET,
                points=int(receipt['counts'][TARGET]), labels=list(COLUMNS), actions=ACTIONS.tolist(),
                static=list(STATIC), ordering=['risk', 'mask column', 'line', 'state'],
                equivalence='bitwise FP64 calibration and test vectors per product')


def check(grid=None):
    record = load(LOCK)
    require(record['stamp'] == digest(spec(grid)) == digest(record['spec']), 'P47 index seal')
    return record['stamp']


def seal(verify):
    grid = scan.open_grid()
    design = spec(grid)
    draw.fixed(LOCK, dict(spec=design, stamp=digest(design)), verify)
    print('P47 index signed', check(grid), flush=True)


def library(dataset, grid=None, *, signals=True):
    """Return FP64 product scores and the accepted risk and gate rows in scanner order."""
    if signals and grid is None:
        grid = scan.open_grid()
    _, _, inputs = scan_receipt(grid)
    signed = inputs['datasets'][dataset]
    prepared, order, risks, masks = [], [], [], []
    for phase in ('cal', 'test'):
        samples, scores = u.read_scores(dataset, phase)
        require(keyset(samples) == signed[phase] and set(scores) == set(COLUMNS),
                f'P47 original score provenance {dataset} {phase}')
        values = np.column_stack([scores[name] for name in COLUMNS])
        require(values.dtype == np.float64 and np.isfinite(values).all(), 'P47 FP64 inputs')
        part = _prepare(dataset, phase, samples, values, COLUMNS, {})
        sequence = np.argsort([row['id'] for row in samples], kind='stable')
        require(np.array_equal(part.scores.view(np.uint64), values[sequence].view(np.uint64)),
                f'P47 FP64 row order {dataset} {phase}')
        if signals:
            axes = grid[2]
            risk = np.stack([axes[f'{key}-{phase}-{dataset}'] for key in RISK])
            mask = u.read_masks(grid, dataset, phase)
            require(risk.shape == (len(RISK), len(samples)) and risk.dtype == np.float64
                    and np.isfinite(risk).all()
                    and mask.shape == (len(samples), u.WIDTH) and mask.dtype == np.bool_,
                    f'P47 risk and mask coverage {dataset} {phase}')
            risks.append(risk)
            masks.append(mask)
        order.append(sequence + sum(len(item.samples) for item in prepared))
        prepared.append(part)
    cal, test = prepared
    require(not (cal.groups & test.groups or cal.ids & test.ids)
            and list(cal.products) == list(test.products) == signed['cats'], 'P47 split integrity')
    parts = fold.products(cal, test, order)
    return cal, test, order, parts, np.column_stack(risks) if signals else None, np.concatenate(masks) if signals else None


def slices(axes, jobs, offsets):
    require(len(jobs) + 1 == len(offsets) and [job[0] for job in jobs] == list(RISK),
            'P47 one tile per risk')
    result = []
    for (key, lower, upper), a, b in zip(jobs, offsets[:-1], offsets[1:], strict=True):
        axis = axes[key]
        require((lower, upper) == (0, u.WIDTH) and axis.dtype == np.float64
                and axis.shape == (u.STATE_COUNT,) and np.isfinite(axis[:-1]).all()
                and axis[-1] == np.inf and np.all(axis[1:] > axis[:-1]), 'P47 risk axis ' + key)
        if a != b:
            result.append((RISK_ID[key], axis, slice(a, b)))
    return result


def lane_codes(part, signal, thresholds, high, low):
    """Reuse vectors across thresholds that do not switch a distinct FP64 score."""
    changed = np.unique(signal[low != high])
    local = np.searchsorted(changed, thresholds, side='left')
    first = np.r_[0, 1 + np.flatnonzero(local[1:] != local[:-1])]
    result = np.empty(len(first), dtype=np.uint32)
    for a in range(0, len(first), 256):
        block = thresholds[first[a:a + 256]]
        vectors = np.where(signal[None, :] < block[:, None], low, high)
        result[a:a + len(block)] = [part.register(row) for row in vectors]
    return np.repeat(result, np.diff(first, append=len(local)))


def index_product(part, risks, masks, groups, data, out):
    out[:len(REF)] = [part.register(row) for row in part.reps[:len(REF)]]
    residual = out[len(REF):]
    local_masks = masks[part.seq]
    probes = []
    for j, axis, group in groups:
        signal = risks[j, part.seq]
        columns, lines, states = (data[key][group] for key in ('u', 'line', 'state'))
        lane = columns.astype(np.uint16) * len(ACTIONS) + lines
        for key, a, b in fold.runs(lane):
            column, line = divmod(key, len(ACTIONS))
            action = ACTIONS[line]
            low, upper, background = part.reps[action]
            eligible = local_masks[:, column]
            thresholds = axis[states[a:b]]
            codes = lane_codes(part, signal, thresholds, np.where(eligible, upper, background), low)
            residual[group][a:b] = codes
            take = np.unique(np.linspace(0, b - a - 1, 3, dtype=np.int64))
            probes.append((codes[take], signal, thresholds[take], eligible, action))
    require(int(out.max()) + 1 == len(part.table), 'P47 candidate codebook coverage')
    static = np.asarray([part.register(part.reps[k]) for k in STATIC_COLUMNS], dtype=np.uint32)
    require(max(int(out.max()), int(static.max())) + 1 == len(part.table), 'P47 static codebook coverage')
    return static, probes


def write_book(scratch, path, part, static, probes, verify):
    source = scratch / path.name
    shape = (len(part.table), len(part.seq))
    with source.open('wb') as stream:
        np.lib.format.write_array_header_1_0(stream, dict(
            descr=np.lib.format.dtype_to_descr(part.reps.dtype), fortran_order=False, shape=shape))
        stream.writelines(part.table)
    part.table.clear()
    codes = np.load(source, mmap_mode='r', allow_pickle=False)
    require(codes.shape == shape, 'P47 codebook shape')
    require(np.array_equal(part.recover(codes[static]).view(np.uint64),
                           part.values[:, STATIC_COLUMNS].view(np.uint64)), 'P47 static FP64 vectors')
    for ids, signal, threshold, eligible, (low, upper, background) in probes:
        arms = np.where(signal[None, :] < threshold[:, None], low, np.where(eligible, upper, background))
        expect = part.values[np.arange(len(part.seq)), arms]
        require(np.array_equal(part.recover(codes[ids]).T.view(np.uint64), expect.view(np.uint64)),
                'P47 direct FP64 replay')
    return surface.finish(source, path, verify)


def build(dataset, verify):
    start = time.monotonic()
    grid = scan.open_grid()
    stamp = check(grid)
    base, _, axes = grid
    jobs = scan.tasks()
    n = total(grid)
    require(0 < n < 2**32, 'P47 complete point count')
    path = (run_dir(tag(dataset)) if verify else
            allocate(tag(dataset), [base.name], dataset=dataset, stamp=stamp))
    cal, test, _, parts, risks, masks = library(dataset, grid)
    offsets, data = positions(grid, jobs, n)
    groups = slices(axes, jobs, offsets)
    index = np.full((len(parts), len(REF) + n), np.iinfo(np.uint32).max, np.uint32)
    static = np.empty((len(parts), len(STATIC)), dtype=np.uint32)
    hashes, sizes = {}, []
    with TemporaryDirectory(prefix='du-index-', dir=R / 'tmp') as folder:
        scratch = Path(folder)
        for i, part in enumerate(parts):
            static[i], probes = index_product(part, risks, masks, groups, data, index[i])
            sizes.append(len(part.table))
            name = f'code{i:02d}'
            hashes[name] = write_book(scratch, path / (name + '.npy'), part, static[i], probes, verify)
            print('indexed P47', dataset, part.category, n, sizes[-1], round(time.monotonic() - start, 2),
                  flush=True)
        owners, slots = surface.reduce_columns(index[:, len(REF):])
        for name, value in dict(index=index, offsets=offsets, owners=owners, slots=slots, static=static).items():
            hashes[name] = surface.write_array(scratch, path / (name + '.npy'), value, verify)
    info = dict(stamp=stamp, dataset=dataset, run=path.name, config=hashfile(path / 'config.json'),
                cal=cal.sha256, test=test.sha256, categories=list(test.products), shapes=sizes,
                distinct=len(owners), files=hashes)
    require(stamp == check(), 'P47 index source drift')
    draw.fixed(path / 'accepted.json', info, verify)
    print('accepted P47 index', dataset, verify, sum(sizes), len(owners), round(time.monotonic() - start, 2),
          flush=True)


def read_index(dataset, fields=None):
    path = run_dir(tag(dataset))
    record = load(path / 'accepted.json')
    required = {'index', 'offsets', 'owners', 'slots', 'static',
                *(f'code{i:02d}' for i in range(len(record['categories'])))}
    require(record['dataset'] == dataset and record['stamp'] == check() and record['run'] == path.name
            and record['config'] == hashfile(path / 'config.json') and set(record['files']) == required,
            'P47 index metadata')
    return record, draw.reopen(path, {key: record['files'][key]
                                    for key in (record['files'] if fields is None else fields)})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('seal', *DS))
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU only')
    install()
    ROOT.mkdir(exist_ok=True, parents=True)
    with (ROOT / ('index-' + args.action + '.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == 'seal':
            seal(args.verify)
        else:
            build(args.action, args.verify)


if __name__ == '__main__':
    main()
