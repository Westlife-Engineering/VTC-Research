"""Extract every signed P29 spare_iso_omit point for the P33 bootstrap."""

from argparse import ArgumentParser
from collections import Counter
import fcntl
import multiprocessing as mp
from pathlib import Path
import sys
from time import monotonic

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'three_actions'))
import tri_data as t
import tri_collect as panel
import tri_engine as engine
import tri_select as select
from tri_publish import unpack

KEYS = tuple(t.keyname(i, j) for i, j in t.KEYS)
DEST = t.R / 'extension/tri_everywhere/extract'
TOTAL = 12_848_475
FULL = 'spare_iso_omit'
DROP = ('drop_fp', 'drop_both')
MINIMA = tuple(d + '_min' for d in (t.V, t.M))
READOUTS = {d + '_' + suffix: (d, width, dtype) for d in t.DS
            for suffix, width, dtype in (('counts', 7, np.int16), ('rank', 6, np.float64))}
FIELDS = ('line', 'state', *DROP, 'joint', 'strict', *READOUTS, *MINIMA)
SMOKE = ('H08-CP36', 'H13-CP30')
_CONTEXT = None


def upstream():
    """Authenticate both the raw P29 sweep and its independently reduced cuts."""
    t.install()
    reduced = panel.check()
    stamp = reduced['design']['stamp']
    base, _, scan = select.read_parent(stamp, 'complete')
    scan_hash = t.hashfile(base / 'accepted.json')
    t.require(reduced['design']['scan'] == scan_hash and reduced['design']['order'] == list(KEYS)
              and set(reduced['grid']) == set(scan['grid']) == set(KEYS)
              and t.COUNT == 11790 and scan['stats'][FULL] == TOTAL, 'P29 extraction scope')
    design = dict(
        stamp=stamp, authorization=t.AUTH, scan=scan_hash,
        panels=t.hashfile(panel.ROOTDIR / 'accepted.json'),
        sources={name: t.hashfile(HERE / name) for name in (
            'te_extract.py', 'test_te_extract.py', '../three_actions/tri_publish.py',
            '../operations/control.py')},
        keys=list(KEYS), sides=list(t.LABEL), rows=t.COUNT, states=TOTAL,
        fields=list(FIELDS), strict_bits=list(engine.EXTRA),
        readouts=list(engine.TITLES), minima=list(engine.DROPS),
    )
    return design, base, scan, reduced


def from_cuts(cuts, size):
    """Encode all accepted points and all strict flags as flattened positions."""
    points = unpack(cuts, size, panel.PANEL.index(FULL))
    t.require(np.all(points[1:] > points[:-1]) and
              np.all((points >= 0) & (points < 2 * t.COUNT * size)),
              'P29 panel point order')
    strict = np.zeros(len(points), np.uint16)
    for i, name in enumerate(engine.EXTRA):
        selected = unpack(cuts, size, panel.PANEL.index(name))
        at = np.searchsorted(points, selected)
        t.require(np.all(selected[1:] > selected[:-1]) and np.all(at < len(points))
                  and np.array_equal(points[at], selected),
                  'P29 strict panel subset ' + name)
        strict[at] |= np.uint16(1 << i)
    return points, strict


def native_indices(axis):
    z = axis['joint']
    mapping = {}
    for d in t.DS:
        native = axis[d]
        t.require(native.ndim == 1 and native.dtype == np.float64 and len(native) > 0
                  and np.all(native[1:] > native[:-1]) and np.isposinf(native[-1]),
                  'P29 native axis ' + d)
        mapping[d] = np.searchsorted(native, z, side='left')
    return mapping


def shard_values(f, first, stop, axes, mapping, points, strict):
    """Use the raw diagnosis mask to align coordinates, bits, and omission minima."""
    diagnoses = f['diagnoses']
    lines, states, bits = (f[k] for k in ('line', 'state', 'strict'))
    t.require(lines.ndim == 1 and lines.shape == states.shape == bits.shape
              and lines.dtype == states.dtype == bits.dtype == np.uint16
              and diagnoses.shape == (len(lines), len(t.co.FILTERS))
              and diagnoses.dtype == bool, 'P29 raw candidate schema')
    full = diagnoses[:, -1]
    local = lines[full].astype(np.int32)
    states = states[full].astype(np.int32)
    n = stop - first
    side, row = divmod(local, n)
    size = len(axes['joint'])
    flattened = (first + row + side * t.COUNT) * size + states
    t.require(np.all(side < 2) and np.all(states < size) and np.array_equal(flattened, points),
              'P29 raw point coverage')
    t.require(np.array_equal(bits[full], strict), 'P29 raw strict bits versus panel cuts')
    values = {}
    for field, (d, width, dtype) in READOUTS.items():
        raw = f[field]
        t.require(raw.shape == (2 * n, len(axes[d]), width) and raw.dtype == dtype,
                  'P29 native readout ' + field)
        values[field] = raw[local, mapping[d][states]]
        t.require(np.all(np.isfinite(values[field])), 'P29 finite readout ' + field)
        del raw
    for field in MINIMA:
        minima = f[field]
        t.require(minima.shape == (len(points), 3) and minima.dtype == np.float64
                  and np.isfinite(minima).all() and np.all(t.pr.rs.ok(minima))
                  and np.all(minima[:, :2] == np.rint(minima[:, :2])),
                  'P29 original single-deletion minima ' + field)
        values[field] = minima
    v, m = (values[field] for field in MINIMA)
    drop_fp = (v[:, 1] >= 1) & (m[:, 1] >= 1)
    drop_both = drop_fp & (v[:, 0] >= 2) & (m[:, 0] >= 2)
    for name, drop in zip(DROP, (drop_fp, drop_both), strict=True):
        t.require(np.array_equal(drop, (strict & (1 << engine.EXTRA.index(name))) != 0),
                  'P29 single-deletion flag ' + name)
    return values


def build_cell(source, key):
    design, base, scan, reduced = source
    stamp = design['stamp']
    folder, axis_hash, axis, cell = select.axes(base, stamp, key, scan)
    accepted = panel.read(key, reduced)
    z = axis['joint']
    size = len(z)
    t.require(z.dtype == np.float64 and np.all(np.isfinite(z[:-1]))
              and np.all(z[1:] > z[:-1]) and np.array_equal(z, accepted['z'])
              and np.array_equal(axis['used'], accepted['used']),
              'P29 accepted cell axis ' + key)
    cuts = accepted['cuts']
    t.require(all(int(accepted['counts'][:, j].sum()) == cell['stats'][name]
                  for j, name in enumerate(panel.PANEL)), 'P29 accepted cell counts ' + key)
    points, strict = from_cuts(cuts, size)
    count = cell['stats'][FULL]
    t.require(len(points) == count, 'P29 accepted cell point count ' + key)
    line, state = divmod(points, size)
    line = line.astype(np.int32)
    state = state.astype(np.int32)
    out = dict(line=line, state=state, joint=z, strict=strict)
    out.update({name: (strict & (1 << engine.EXTRA.index(name))) != 0 for name in DROP})
    out.update({k: np.empty((count, width), dtype) for k, (_, width, dtype) in READOUTS.items()})
    out.update({k: np.empty((count, 3), np.float64) for k in MINIMA})
    mapping = native_indices(axis)
    pieces = {}
    census = Counter()
    for a, b in t.CHUNKS:
        piece, signature = select.receipt_for(folder, stamp, a, b, axis_hash, cell)
        path = folder / f'{a:05}.npz'
        t.require(path.stat().st_size == piece['bytes'], 'P29 raw shard size ' + str(path))
        left, right, reverse_left, reverse_right = np.searchsorted(
            line, [a, b, a + t.COUNT, b + t.COUNT])
        take = np.r_[left:right, reverse_left:reverse_right]
        t.require(len(take) == piece['stats'][FULL], 'P29 signed shard point count ' + str(path))
        for name in DROP:
            t.require(np.count_nonzero(out[name][take]) == piece['stats'][name],
                      'P29 signed shard drop count ' + str(path) + ' ' + name)
        pieces[str(a)] = dict(receipt=signature, sha256=piece['sha256'])
        census.update(piece['stats'])
        census['bytes'] += piece['bytes']
        if len(take):
            with select.open_piece(folder, a, piece) as f:
                values = shard_values(f, a, b, axis, mapping, points[take], strict[take])
            for k, v in values.items():
                out[k][take] = v
    t.require(census == cell['stats'] and cell['stats']['states'] == 2 * t.COUNT * size,
              'P29 signed shard census ' + key)
    sources = dict(cell=scan['grid'][key], axis=axis_hash, panel=reduced['grid'][key]['files'],
                   pieces=pieces)
    return {k: out[k] for k in FIELDS}, sources


def read(key, receipt, fields=None):
    """Verify the cell archive hash, then inflate only the requested NPZ members."""
    return read_at(DEST, key, receipt, fields)


def read_at(dest, key, receipt, fields=None):
    path = dest / (key + '.npz')
    record = receipt['grid'][key]
    t.require(path.stat().st_size == record['bytes'] and t.hashfile(path) == record['sha256'],
              'P33 extracted cell ' + key)
    with np.load(path, allow_pickle=False) as f:
        t.require(tuple(f.files) == FIELDS, 'P33 extracted fields ' + key)
        return {name: f[name] for name in (FIELDS if fields is None else fields)}


def check():
    """Return the destination and receipt validated against the current P29 sources."""
    design, _, scan, reduced = upstream()
    receipt = t.load(DEST / 'accepted.json')
    grid = receipt['grid']
    t.require(receipt['design'] == design and set(grid) == set(KEYS)
              and receipt['digest'] == t.digest(dict(design=design, grid=grid))
              and sum(grid[k]['states'] for k in KEYS) == TOTAL
              and all(grid[k]['sources']['cell'] == scan['grid'][k]
                      and grid[k]['sources']['panel'] == reduced['grid'][k]['files']
                      for k in KEYS), 'P33 extraction receipt')
    return DEST, receipt


def save_cell(source, key, verify):
    began = monotonic()
    arrays, proof = build_cell(source, key)
    path = DEST / (key + '.npz')
    sha256 = t.p.compress(path, arrays, verify)
    record = dict(sources=proof, states=len(arrays['line']), sha256=sha256,
                  bytes=path.stat().st_size)
    print(key, record['states'], record['bytes'], round(monotonic() - began, 2), flush=True)
    return key, record


def worker(key):
    source, verify = _CONTEXT
    return save_cell(source, key, verify)


def smoke(source):
    for key in SMOKE:
        start = monotonic()
        arrays, _ = build_cell(source, key)
        states = len(arrays['line'])
        t.require((states > 0) == (key == SMOKE[0])
                  and all(arrays[k].shape[0] == states for k in FIELDS if k != 'joint'),
                  'P33 bounded smoke ' + key)
        print('smoke passed', key, states, sum(v.nbytes for v in arrays.values()),
              round(monotonic() - start, 2), flush=True)


def run(workers, verify):
    global _CONTEXT
    source = upstream()
    if not verify:
        DEST.mkdir(parents=True, exist_ok=True)
    with (DEST / 'run.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _CONTEXT = source, verify
        try:
            with mp.get_context('fork').Pool(min(workers, len(KEYS))) as pool:
                grid = dict(pool.imap_unordered(worker, KEYS))
        finally:
            _CONTEXT = None
        design, _, scan, _ = source
        t.require(set(grid) == set(KEYS) and sum(v['states'] for v in grid.values()) == TOTAL
                  and scan['stats'][FULL] == TOTAL and upstream()[0] == design,
                  'P33 whole extraction census')
        record = dict(design=design, grid={k: grid[k] for k in KEYS})
        t.s.rs.fixed(DEST / 'accepted.json', dict(**record, digest=t.digest(record)), verify)
        print('accepted', verify, len(grid), TOTAL, sum(v['bytes'] for v in grid.values()),
              flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--workers', type=int, default=6)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument('--verify', action='store_true')
    mode.add_argument('--smoke', action='store_true')
    args = cli.parse_args()
    if args.workers < 1:
        cli.error('--workers must be positive')
    if args.smoke:
        smoke(upstream())
    else:
        run(args.workers, args.verify)
