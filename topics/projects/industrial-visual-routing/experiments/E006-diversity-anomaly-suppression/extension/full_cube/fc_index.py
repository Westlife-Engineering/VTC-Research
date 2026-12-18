"""P40 exact per-product codebooks and shared complete-position numbering."""
from argparse import ArgumentParser
from dataclasses import replace
import fcntl
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import os
import sys
from tempfile import TemporaryDirectory

import numpy as np

import fc_run as scan
import fc_scan
from fc_inputs import ARMS, COLUMNS, DS, HERE, R, REF, cohort, digest, hashfile, inputs, load, require, run_dir
from fc_scan import GATES, PREFIX, ROOT, WIDTH
from authority import AUTH, allocate, install
from statistics6 import _prepare

EXT = HERE.parent
P33 = EXT / 'tri_everywhere'
sys.path[:0] = [str(P33), str(EXT / 'operations')]
import su_index as surface

draw, fold = surface.draw, surface.fold
TARGET = surface.TARGET
FULL_BIT = 1 << 7
CUBE = WIDTH ** 3
GATE_COUNT = len(GATES)
NREF = len(REF)
PHASES = ('cal', 'test')
LABELS = (*('endpoint:' + k for k in ARMS), *REF)
SHARED = ('offsets', 'full', 'nominal', 'conditions')
DEST = ROOT / 'positions'
FILES = (
    'PLAN.md', 'fc_index.py', 'test_fc_index.py', 'fc_inputs.py', 'fc_scan.py', 'fc_run.py',
    '../threshold_surface/su_index.py', '../operations/axis_fold.py', '../operations/axis_draw.py',
    '../authority.py', '../../statistics6.py', '../../common6.py',
)
BATCH = 1024


@lru_cache(maxsize=None)
def private_stage(stem):
    name = '_fc_' + stem
    spec = spec_from_file_location(name, P33 / (stem + '.py'))
    module = module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def tag(d):
    return 'cube-index-' + d


def total(grid=None):
    if grid is None:
        grid = scan.open_grid()
    return int(grid[1]['stats'][TARGET])


def position_spec(grid):
    base, receipt = grid
    return dict(authorization=AUTH, files={k: hashfile(HERE / k) for k in FILES},
                scan=hashfile(base / 'accepted.json'), scan_stamp=receipt['stamp'], target=TARGET,
                count=total(grid), gates=[fc_scan.key(i) for i in range(GATE_COUNT)],
                endpoint_order=list(ARMS), control_order=list(REF), conditions=list(fc_scan.FIELDS[4:]),
                order=['gate', 'low', 'concentrated', 'diffuse'],
                encoding='nominal = gate * 341**3 + full', equivalence='bitwise FP64 per image and product')


def positions(grid, reader=None, gates=GATE_COUNT):
    """Read in coordinate order, including empty gates and the ten selected diagnostic bits."""
    if reader is None:
        reader = scan.read
    offsets = [0]
    full, diagnostic, nominal = [], [], []
    for gate in range(gates):
        row = reader(grid, gate, ('raw', 'conditions', 'full'))
        raw, bits, cells = (row[k] for k in ('raw', 'conditions', 'full'))
        require(raw.dtype == cells.dtype == np.uint32 and bits.dtype == np.uint16 and
                raw.ndim == cells.ndim == 1 and bits.shape == raw.shape and
                np.all(raw < CUBE) and np.all(raw[1:] > raw[:-1]) and
                np.all(bits < (1 << len(fc_scan.FIELDS[4:]))), f'cube raw position order at gate {gate}')
        passed = (bits & FULL_BIT) != 0
        require(np.array_equal(raw[passed], cells), f'cube complete position order at gate {gate}')
        offsets.append(offsets[-1] + len(cells))
        full.append(cells)
        diagnostic.append(bits[passed])
        nominal.append(cells.astype(np.uint64) + gate * CUBE)
    require(offsets[-1] == total(grid) and offsets[-1] < 2**32 - NREF, 'cube complete position coverage')
    return dict(offsets=np.asarray(offsets, dtype=np.int64), full=np.concatenate(full),
                nominal=np.concatenate(nominal), conditions=np.concatenate(diagnostic))


def read_positions(fields=SHARED, grid=None):
    if grid is None:
        grid = scan.open_grid()
    path = DEST / 'accepted.json'
    rec = load(path)
    require(rec['spec'] == position_spec(grid) and rec['stamp'] == digest(rec['spec']) and
            set(rec['files']) == set(SHARED) and not (path.stat().st_mode & 0o222), 'cube position receipt')
    return rec, draw.reopen(DEST, {k: rec['files'][k] for k in fields})


def check(grid=None):
    return read_positions((), grid)[0]['stamp']


def seal(verify):
    grid = scan.open_grid()
    spec = position_spec(grid)
    values = positions(grid)
    files = draw.publish(DEST, values, verify)
    require(spec == position_spec(grid), 'cube position source drift')
    draw.fixed(DEST / 'accepted.json', dict(spec=spec, stamp=digest(spec), files=files), verify)
    print('accepted cube positions', verify, spec['count'], check(grid), flush=True)


def compact(original):
    """Encode by actual FP64 bit patterns within each image, including signed zero."""
    require(original.ndim == 2 and original.dtype == np.float64 and np.isfinite(original).all()
            and original.shape[0] and 0 < original.shape[1] <= 2**16, 'cube FP64 score library')
    rows = [np.unique(bits, return_inverse=True) for bits in original.view(np.uint64)]
    width = max(len(values) for values, _ in rows)
    dtype = np.uint8 if width <= 256 else np.uint16
    values = np.zeros((len(rows), width), dtype=np.float64)
    reps = np.asarray([code for _, code in rows], dtype=dtype)
    for i, (bits, _) in enumerate(rows):
        values[i, :len(bits)] = bits.view(np.float64)
    require(np.array_equal(np.take_along_axis(values, reps, axis=1).view(np.uint64),
                           original.view(np.uint64)), 'cube per-image bitwise score encoding')
    return values, np.ascontiguousarray(reps.T)


def narrow(part, codes):
    """Yield exact candidate batches for P33 kernels whose code ABI is uint8."""
    require(codes.ndim == 2 and codes.shape[1] == len(part.seq)
            and codes.dtype in (np.uint8, np.uint16), 'cube replay code layout')
    if not len(codes):
        return
    if part.values.shape[1] <= 256:
        yield slice(0, len(codes)), part, np.ascontiguousarray(codes, dtype=np.uint8)
        return

    def split(a, b):
        section = codes[a:b]
        used = [np.unique(row, return_inverse=True) for row in section.T]
        width = max(len(ids) for ids, _ in used)
        if width > 256:
            middle = (a + b) // 2
            yield from split(a, middle)
            yield from split(middle, b)
            return
        values = np.zeros((len(part.seq), width), np.float64)
        for j, (ids, _) in enumerate(used):
            values[j, :len(ids)] = part.values[j, ids]
        local = np.ascontiguousarray(np.asarray([inv for _, inv in used], dtype=np.uint8).T)
        yield slice(a, b), replace(part, values=values), local

    for start in range(0, len(codes), BATCH):
        yield from split(start, min(start + BATCH, len(codes)))


def product_sequences(part):
    """Match the independent E006 scorer's per-split ID ordering before drawing groups."""
    ids = np.asarray(part.ids)
    return np.r_[np.argsort(ids[:part.n], kind='stable'),
                 part.n + np.argsort(ids[part.n:], kind='stable')]


def library(d, data=None):
    """Return canonical E006 partitions and the reversible P40 products in scorer order."""
    if data is None:
        data = inputs()
    source = data.products[d]
    prepared, orders = [], []
    for phase in PHASES:
        samples = cohort(d, phase)[1]
        scores = np.empty((len(samples), len(COLUMNS)), dtype=np.float64)
        keep_cal = phase == 'cal'
        covered = np.concatenate([p.indices[0 if keep_cal else 1] for p in source])
        require(np.array_equal(np.sort(covered), np.arange(len(samples))), 'cube input product cover')
        for p in source:
            a, b = p.indices
            idx = a if keep_cal else b
            seq = slice(None, p.n) if keep_cal else slice(p.n, None)
            require(tuple(samples[i]['id'] for i in idx) == p.ids[seq], 'cube input row ID map')
            scores[idx] = p.scores[seq]
        part = _prepare(d, phase, samples, scores, LABELS, {})
        order = np.argsort([r['id'] for r in samples], kind='stable')
        require(np.array_equal(part.scores.view(np.uint64), scores[order].view(np.uint64)), 'cube row order')
        prepared.append(part)
        orders.append(order)
    cal, test = prepared
    require(not (cal.ids & test.ids or cal.groups & test.groups) and
            list(cal.products) == list(test.products) == [p.name for p in source], 'cube split integrity')
    result = []
    for p in source:
        seq = product_sequences(p)
        c, t = cal.products[p.name], test.products[p.name]
        original = p.scores[seq]
        labels = p.y[seq[p.n:] - p.n]
        cleaned = np.vstack((cal.scores[c], test.scores[t]))
        require(np.array_equal(original.view(np.uint64), cleaned.view(np.uint64)) and
                np.array_equal(labels, test.labels[t]), 'cube product independent score order')
        values, reps = compact(original)
        groups = [p.groups[j] for j in seq]
        require(groups == [*(cal.samples[j]['group_id'] for j in c),
                           *(test.samples[j]['group_id'] for j in t)], 'cube grouped draw order')
        result.append(fold.Product(p.name, seq, p.n, values, reps, labels,
                                   groups[:p.n], groups[p.n:], {}))
    return cal, test, orders, result


def register(source, part, gate, d, triples):
    group = fc_scan.grouping(source, d, gate)[part.seq]
    require(group.shape == part.seq.shape and group.dtype == np.uint8 and np.all(group < 3), 'cube branch order')
    rows = np.arange(len(group))
    ids = np.empty(len(triples), dtype=np.uint32)
    for a in range(0, len(triples), BATCH):
        chosen = triples[a:a + BATCH, group]
        codes = part.reps[chosen, rows]
        ids[a:a + len(chosen)] = [part.register(row) for row in codes]
        at = np.unique([0, len(codes) // 2, len(codes) - 1])
        expected = source.scores[part.seq, chosen[at]]
        require(np.array_equal(part.recover(codes[at]).T.view(np.uint64), expected.view(np.uint64)),
                'cube independent FP64 branch replay')
    return ids


def build_arrays(d, sources, parts, where):
    n = int(where['offsets'][-1])
    index = np.empty((len(parts), n + NREF), dtype=np.uint32)
    for i, part in enumerate(parts):
        index[i, :NREF] = [part.register(row) for row in part.reps[len(ARMS):]]
    for gate, (a, b) in enumerate(zip(where['offsets'][:-1], where['offsets'][1:], strict=True)):
        if a == b:
            continue
        triples = fc_scan.coordinates(where['full'][a:b])
        for j, (source, part) in enumerate(zip(sources, parts, strict=True)):
            index[j, NREF + a:NREF + b] = register(source, part, gate, d, triples)
    owners, slots = surface.reduce_columns(index[:, NREF:])
    return dict(index=index, owners=owners, slots=slots)


def build(d, verify):
    grid = scan.open_grid()
    position_receipt, where = read_positions(('offsets', 'full'), grid)
    stamp = position_receipt['stamp']
    data = inputs()
    cal, test, _, parts = library(d, data)
    folder = run_dir(tag(d)) if verify else allocate(tag(d), [grid[0].name], dataset=d, stamp=stamp)
    arrays = build_arrays(d, data.products[d], parts, where)
    shapes = [len(part.table) for part in parts]
    require(all(int(row.max()) + 1 == n for row, n in zip(arrays['index'], shapes, strict=True)),
            'cube codebook coverage')
    with TemporaryDirectory(prefix=f'fc-index-{d}-', dir=R / 'tmp') as temp:
        scratch = Path(temp)
        files = {name: surface.write_array(scratch, folder / (name + '.npy'), value, verify)
                 for name, value in arrays.items()}
        for i, part in enumerate(parts):
            key = f'code{i:02d}'
            files[key] = surface.write_book(scratch, folder / (key + '.npy'), part, (), verify)
    require(check(grid) == stamp, 'cube index source coverage')
    record = dict(dataset=d, stamp=stamp, positions=hashfile(DEST / 'accepted.json'),
                  run=folder.name, config=hashfile(folder / 'config.json'), cal=cal.sha256,
                  test=test.sha256, categories=list(test.products), shapes=shapes,
                  distinct=len(arrays['owners']), files=files)
    draw.fixed(folder / 'accepted.json', record, verify)
    print('accepted cube index', d, verify, total(grid), record['distinct'], shapes, flush=True)


def read_index(d, fields=None, grid=None):
    folder = run_dir(tag(d))
    record = load(folder / 'accepted.json')
    keys = list(record['files']) if fields is None else fields
    pos, where = read_positions(tuple(k for k in keys if k in SHARED), grid)
    require(record['dataset'] == d and record['stamp'] == pos['stamp'] and
            record['positions'] == hashfile(DEST / 'accepted.json') and record['run'] == folder.name and
            record['config'] == hashfile(folder / 'config.json'), 'cube dataset index receipt')
    saved = draw.reopen(folder, {k: record['files'][k] for k in keys if k not in SHARED})
    return record, {**saved, **where}


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('seal', *DS))
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU-only E006 runtime')
    install()
    ROOT.mkdir(exist_ok=True, parents=True)
    with (ROOT / ('index-' + args.action + '.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == 'seal':
            seal(args.verify)
        else:
            build(args.action, args.verify)
