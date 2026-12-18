"""Reversible P34 index of the complete passing threshold positions."""
from argparse import ArgumentParser
import fcntl
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np

import su_grid as h
import su_run as scan
from su_grid import AUTH, DS, HERE, REF, ROOT, R, allocate, digest, hashfile, install, load, require, run_dir, s

sys.path.insert(0, str(HERE.parent / 'operations'))
import axis_draw as draw
import axis_fold as fold
from common6 import keyset, publish
from statistics6 import _prepare

LOCK = ROOT / 'index.json'
COLUMNS = tuple(dict.fromkeys((*REF, *h.ENDPOINTS)))
ACTIONS = np.asarray([[COLUMNS.index(k) for k in row] for row in h.TRIPLES], dtype=np.int32)
TARGET = 'spare_iso_omit'
FILES = (
    'PLAN.md', 'su_grid.py', 'su_run.py', 'su_index.py', 'test_su_index.py',
    '../operations/axis_fold.py', '../operations/axis_draw.py', '../authority.py',
    '../host_frontier/hf_inputs.py', '../gate_limits/witness_run.py',
    '../gate_limits/rebuild.py', '../stages.py', '../challengers/confirm.py',
    '../../statistics6.py', '../../common6.py',
)
require(len(REF) == fold.NREF == 24 and len(ACTIONS) == len(h.LINES) == 8, 'surface layout')


def tag(d):
    return 'surface-index-' + d


def total(grid=None):
    if grid is None:
        grid = scan.open_grid()
    return int(grid[1]['counts'][TARGET])


def spec(grid):
    path, receipt, axes = grid
    parents = sorted({name for d in DS for name in h.hf.w.inputs(d)})
    return dict(
        authorization=AUTH, files={k: hashfile(HERE / k) for k in FILES},
        scan=hashfile(path / 'accepted.json'), scan_stamp=receipt['stamp'],
        parents={k: hashfile(run_dir(k) / 'accepted.json') for k in parents},
        jobs=[scan.name(*job) for job in scan.tasks(axes)], target=TARGET, points=total(grid),
        labels=list(COLUMNS), actions=ACTIONS.tolist(),
        ordering=['risk', 'u block', 'u', 'line', 'z'],
        equivalence='bitwise FP64 calibration and test vectors per product',
    )


def check(grid=None):
    if grid is None:
        grid = scan.open_grid()
    rec = load(LOCK)
    require(rec['stamp'] == digest(spec(grid)) == digest(rec['spec']), 'surface index seal')
    return rec['stamp']


def seal(verify):
    grid = scan.open_grid()
    design = spec(grid)
    s.rs.fixed(LOCK, dict(spec=design, stamp=digest(design)), verify)
    print('index signed', check(grid), flush=True)


def library(d, grid=None):
    """Return the P33 score inputs and the P34 axes in unsorted source row order."""
    if grid is None:
        grid = scan.open_grid()
    root, _, axes = grid
    signed = load(root / 'inputs.json')['datasets'][d]
    prepared, order = [], []
    features = []
    for phase in ('cal', 'test'):
        # This is also the default reader of the P34 scan's upstream load_products.
        samples, _, scores = h.hf.w.read(d, phase)
        require(keyset(samples) == signed[phase] and set(COLUMNS) <= set(scores),
                'surface raw score provenance')
        x = np.column_stack([scores[k] for k in COLUMNS])
        part = _prepare(d, phase, samples, x, COLUMNS, {})
        seq = np.argsort([row['id'] for row in samples], kind='stable')
        require(np.array_equal(part.scores.view(np.uint64), x[seq].view(np.uint64)),
                'surface FP64 row order')
        batch = np.stack([axes[f'{key}-{phase}-{d}'] for key in (*h.RISK, h.CP)])
        require(batch.shape == (len(h.RISK) + 1, len(samples)) and batch.dtype == np.float64
                and np.isfinite(batch).all(), 'surface signal coverage')
        order.append(seq + sum(len(p.samples) for p in prepared))
        prepared.append(part)
        features.append(batch)
    cal, test = prepared
    require(not (cal.groups & test.groups or cal.ids & test.ids) and
            list(cal.products) == list(test.products) == signed['cats'], 'surface split integrity')
    parts = fold.products(cal, test, order)
    joined = np.column_stack(features)
    return cal, test, order, parts, joined[:-1], joined[-1]


def positions(grid, jobs, expected):
    """Retain the accepted tile order, including offsets of tiles with no full positions."""
    shape = dict(u=np.uint16, line=np.uint8, state=np.uint16)
    data = {k: np.empty(expected, dtype) for k, dtype in shape.items()}
    offsets = [0]
    for job in jobs:
        key, a, b = job
        row = scan.read(grid, job, shape)
        n = len(row['line'])
        start = offsets[-1]
        end = start + n
        width = len(grid[2][key])
        require(end <= expected and all(row[k].dtype == dtype and row[k].shape == (n,)
                                       for k, dtype in shape.items()), 'surface point layout')
        require(np.all((a <= row['u']) & (row['u'] < b)) and
                np.all(row['line'] < len(ACTIONS)) and np.all(row['state'] < width),
                'surface point bounds')
        flat = ((row['u'].astype(np.int32) - a) * len(ACTIONS) + row['line']) * width + row['state']
        require(np.all(flat[1:] > flat[:-1]), 'surface point order')
        for k, out in data.items():
            out[start:end] = row[k]
        offsets.append(end)
    require(offsets[-1] == expected, 'surface full point coverage')
    return np.asarray(offsets, dtype=np.int64), data


def local_codes(part, action, risk, cp, z_axis, c_axis, u, state):
    """Collapse occupied product-specific rank cells, then intern exact score vectors."""
    low, up, other = part.reps[action]
    z_changes = (low != up) | (low != other)
    c_changes = up != other
    z_breaks = np.unique(risk[z_changes])
    c_breaks = np.unique(cp[c_changes])
    z_image = np.searchsorted(z_breaks, risk)
    c_image = np.searchsorted(c_breaks, cp)
    z_rank = np.searchsorted(z_breaks, z_axis).astype(np.uint32)
    c_rank = np.searchsorted(c_breaks, c_axis).astype(np.uint32)
    width = len(z_breaks) + 1
    keys = c_rank[u] * width + z_rank[state]
    occupied, inverse = np.unique(keys, return_inverse=True)
    c_groups = occupied // width
    z_groups = occupied % width
    codes = np.empty(len(occupied), dtype=np.uint32)
    for c, a, b in fold.runs(c_groups):
        high = np.where(c_image >= c, up, other)
        changed = z_image[low != high]
        # At this CP cut, some risk transitions have become score-identical.
        # Canonicalize those consecutive risk states before constructing any vectors.
        local = np.searchsorted(np.unique(changed), z_groups[a:b], side='left')
        first = np.r_[a, a + 1 + np.flatnonzero(local[1:] != local[:-1])]
        for i in range(0, len(first), 256):
            selected = first[i:i + 256]
            values = np.where(z_image[None, :] < z_groups[selected, None], low, high)
            codes[selected] = [part.register(row) for row in values]
        codes[a:b] = np.repeat(codes[first], np.diff(first, append=b))
    return codes[inverse]


def slices(axes, jobs, offsets):
    result = []
    for key in h.RISK:
        selected = [i for i, job in enumerate(jobs) if job[0] == key]
        if selected:
            require(selected[-1] - selected[0] + 1 == len(selected), 'surface signal order')
            a, b = offsets[selected[0]], offsets[selected[-1] + 1]
            result.append((h.RISK.index(key), axes[key], slice(a, b)))
    return result


def index_product(part, risk, cp, c_axis, groups, data, out):
    out[:len(REF)] = [part.register(row) for row in part.reps[:len(REF)]]
    u_all, line_all, z_all = (data[k] for k in ('u', 'line', 'state'))
    residual = out[len(REF):]
    probes = []
    cp = cp[part.seq]
    for j, z_axis, group in groups:
        signal = risk[j, part.seq]
        u, line, state = (z[group] for z in (u_all, line_all, z_all))
        for i, action in enumerate(ACTIONS):
            use = np.flatnonzero(line == i)
            if len(use):
                codes = local_codes(part, action, signal, cp, z_axis, c_axis, u[use], state[use])
                residual[group][use] = codes
                probe = np.unique(np.linspace(0, len(use) - 1, 5, dtype=np.int64))
                sites = use[probe]
                probes.append((codes[probe], signal, cp, z_axis[state[sites]], c_axis[u[sites]], action))
    require(int(out.max()) + 1 == len(part.table), 'surface codebook coverage')
    return probes


def replay(part, codes, probes):
    for ids, risk, cp, threshold, cut, (low, up, other) in probes:
        chosen = np.where(risk[None, :] < threshold[:, None], low,
                          np.where(cp[None, :] >= cut[:, None], up, other))
        expected = part.values[np.arange(len(part.seq)), chosen]
        actual = part.recover(codes[ids]).T
        require(np.array_equal(actual.view(np.uint64), expected.view(np.uint64)),
                'direct surface FP64 replay')


def reduce_columns(index):
    """Deduplicate whole libraries by successive exact product partitions."""
    n = index.shape[1]
    if not n:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.uint32)
    require(n < 2**32, 'surface slot width')
    inverse = None
    for row in index:
        if inverse is None:
            keys = row
        else:
            keys = inverse.astype(np.uint64)
            keys <<= 32
            keys |= row
        _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
        inverse = inverse.astype(np.uint32)
        if len(first) == n:
            return np.arange(n, dtype=np.int64), np.arange(n, dtype=np.uint32)
    order = np.argsort(first)
    owners = first[order]
    slots = np.argsort(order).astype(np.uint32)[inverse]
    for row in index:
        for a in range(0, n, 1_000_000):
            b = min(a + 1_000_000, n)
            require(np.array_equal(row[owners[slots[a:b]]], row[a:b]), 'surface library equality')
    return owners, slots


def finish(src, dst, verify):
    proof = hashfile(src)
    if not dst.exists() and not verify:
        src.chmod(0o400)
        publish(src, dst)
    require(hashfile(dst) == proof, 'surface array drift ' + dst.name)
    return proof


def write_array(temp, path, value, verify):
    src = temp / path.name
    with src.open('wb') as stream:
        np.save(stream, value, allow_pickle=False)
    return finish(src, path, verify)


def write_book(temp, path, part, probes, verify):
    src = temp / path.name
    shape = (len(part.table), len(part.seq))
    with src.open('wb') as stream:
        np.lib.format.write_array_header_1_0(stream, dict(
            descr=np.lib.format.dtype_to_descr(part.reps.dtype), fortran_order=False, shape=shape))
        stream.writelines(part.table)
    part.table.clear()
    codes = np.load(src, mmap_mode='r', allow_pickle=False)
    require(codes.shape == shape, 'surface signature width')
    replay(part, codes, probes)
    return finish(src, path, verify)


def build(d, verify):
    start = time.monotonic()
    grid = scan.open_grid()
    stamp = check(grid)
    base, _, axes = grid
    jobs = scan.tasks(axes)
    n = total(grid)
    path = (run_dir(tag(d)) if verify else
            allocate(tag(d), [base.name], dataset=d, stamp=stamp))
    cal, test, _, parts, risk, cp = library(d, grid)
    offsets, data = positions(grid, jobs, n)
    groups = slices(axes, jobs, offsets)
    index = np.full((len(parts), len(REF) + n), np.iinfo(np.uint32).max, dtype=np.uint32)
    hashes, sizes = {}, []
    with TemporaryDirectory(prefix='p34-index-', dir=R / 'tmp') as folder:
        temp = Path(folder)
        for i, part in enumerate(parts):
            probes = index_product(part, risk, cp, axes[h.CP], groups, data, index[i])
            sizes.append(len(part.table))
            name = 'code%02d' % i
            hashes[name] = write_book(temp, path / (name + '.npy'), part, probes, verify)
            print('indexed', d, part.category, n, sizes[-1],
                  round(time.monotonic() - start, 2), flush=True)
        del data
        owners, slots = reduce_columns(index[:, len(REF):])
        for name, value in dict(index=index, offsets=offsets, owners=owners, slots=slots).items():
            hashes[name] = write_array(temp, path / (name + '.npy'), value, verify)
    info = dict(stamp=stamp, dataset=d, run=path.name, config=hashfile(path / 'config.json'),
                cal=cal.sha256, test=test.sha256, categories=list(test.products), shapes=sizes,
                distinct=len(owners), files=hashes)
    require(stamp == check(), 'surface index source drift')
    s.rs.fixed(path / 'accepted.json', info, verify)
    print('verified', d, verify, sum(sizes), len(owners), round(time.monotonic() - start, 2), flush=True)


def read_index(d, fields=None):
    path = run_dir(tag(d))
    rec = load(path / 'accepted.json')
    require(rec['dataset'] == d and rec['stamp'] == check() and rec['run'] == path.name and
            rec['config'] == hashfile(path / 'config.json'), 'surface index metadata')
    return rec, draw.reopen(path, {k: rec['files'][k] for k in (rec['files'] if fields is None else fields)})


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
