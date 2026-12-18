"""Align every P44 full point in scan order with its signed paired draws."""
import time

import numpy as np

import ms_replay as replay
from ms_replay import ix, joint
from ms_index import DS, REF, h, hashfile, require, run_dir, scan
from su_population import METRICS, pp

OUT = h.OUT / 'paired'
BLOCK = 1_000_000
LOC_FIELDS = ('u', 'line', 'state', 'drop_fp', 'drop_both')


def blocks(n):
    for first in range(0, n, BLOCK):
        yield slice(first, min(first + BLOCK, n))


def index_sources(grid):
    n = ix.total(grid)
    jobs = scan.tasks(grid[2])
    require(0 < n < 2**31, 'nonempty population and signed 32-bit ordinal width')
    offsets = None
    for d in DS:
        record, data = ix.read_index(d, ('offsets', 'owners', 'slots'))
        current = data['offsets']
        if offsets is None:
            offsets = current
        require(current.dtype == np.int64 and current.shape == (len(jobs) + 1,)
                and current[0] == 0 and current[-1] == n and np.all(np.diff(current) >= 0)
                and np.array_equal(current, offsets), 'shared P44 tile offsets ' + d)
        require(data['owners'].shape == (record['distinct'],) and data['owners'].dtype.kind in 'iu'
                and data['slots'].shape == (n,) and data['slots'].dtype == np.uint32,
                'P44 index layout ' + d)
        yield d, record, data


def validated_counts(d, record):
    reader = replay.SurfaceJoint(d, record)
    require(record['distinct'] > 0, 'nonempty joint score groups')
    out = np.empty((record['distinct'], len(pp.FIELDS)), np.int16)
    for first, stop in joint.sizes(len(out)):
        tile = reader.tile(first)
        pp.verify_counts(tile['counts'], tile['against'], tile['mask'], REF.index('AP192'), d == h.K)
        out[first:stop] = tile['counts']
    return out


def outcomes(grid):
    total = ix.total(grid)
    slots = np.empty((total, len(DS)), np.uint32)
    counts = np.empty((total, len(DS), len(pp.FIELDS)), np.int16)
    parents = {}
    for j, (d, record, data) in enumerate(index_sources(grid)):
        start = time.monotonic()
        values = validated_counts(d, record)
        owners, slots_d = data['owners'], data['slots']
        for q in blocks(len(owners)):
            take = owners[q]
            require(np.all(take >= 0) and np.all(take < total)
                    and np.array_equal(slots_d[take], np.arange(q.start, q.stop, dtype=np.uint32)),
                    'distinct P44 owners ' + d)
        for q in blocks(total):
            take = slots_d[q]
            require(np.all(take < len(values)), 'P44 score slot bounds ' + d)
            slots[q, j] = take
            counts[q, j] = values[take]
        parents[d] = hashfile(run_dir(joint.tag(d)) / 'accepted.json')
        wins = counts[:, j, 0]
        print('paired', d, len(values), int(wins.max()), int((wins > 1000).sum()),
              round(time.monotonic() - start, 1), flush=True)
        del values
    return slots, counts, data['offsets'], parents


def axis_size(axes):
    for key in (h.CP, *h.RISK):
        cuts = axes[key]
        require(cuts.ndim == 1 and 0 < len(cuts) <= 2**16 and np.all(cuts[1:] > cuts[:-1]),
                'ordered independent endpoint axis ' + key)
    size = len(h.RISK) * len(axes[h.CP])
    require(size <= np.iinfo(np.uint32).max, 'combined risk and CP axis width')
    return size


def locate(grid, offsets, with_positions=True):
    axes = grid[2]
    n = len(axes[h.CP])
    axis_size(axes)
    loc = np.empty((ix.total(grid), 5), np.uint32) if with_positions else None
    tally = np.zeros((len(h.RISK), n, len(h.LINES), len(h.FIELDS)), np.uint16)
    jobs = scan.tasks(axes)
    require(len(offsets) == len(jobs) + 1 and offsets[0] == 0 and offsets[-1] == ix.total(grid)
            and np.all(np.diff(offsets) >= 0), 'P44 position offsets')
    fields = (*LOC_FIELDS, 'counts') if with_positions else ('counts',)
    target = h.FIELDS.index(ix.TARGET)
    for j, job in enumerate(jobs):
        risk, a, b = job
        z = h.RISK.index(risk)
        p, q = offsets[j:j + 2]
        row = scan.read(grid, job, fields)
        native = row['counts']
        require(native.shape == tally[z, a:b].shape and native.dtype == tally.dtype
                and int(native[:, :, target].sum()) == q - p, 'P44 tile coverage ' + scan.name(*job))
        tally[z, a:b] = native
        if with_positions:
            width = len(axes[risk])
            u, line, state, drop_fp, drop_both = (row[k] for k in LOC_FIELDS)
            require(all(row[k].shape == (q - p,) and row[k].dtype.kind in 'bu' for k in LOC_FIELDS)
                    and np.all((a <= u) & (u < b)) and np.all(line < len(h.LINES))
                    and np.all(state < width) and np.all(drop_both <= drop_fp) and np.all(drop_fp <= 1),
                    'P44 tile coordinates ' + scan.name(*job))
            key = ((u.astype(np.int64) - a) * len(h.LINES) + line) * width + state
            require(np.all(key[1:] > key[:-1]) and
                    np.array_equal([drop_fp.sum(), drop_both.sum()], native[:, :, -2:].sum((0, 1))),
                    'P44 tile order and omission counts ' + scan.name(*job))
            loc[p:q, 0] = u.astype(np.uint32) + z * n
            for c, name in enumerate(LOC_FIELDS[1:], 1):
                loc[p:q, c] = row[name]
    require(tally.sum((0, 1, 2)).tolist() == [grid[1]['counts'][k] for k in h.FIELDS],
            'P44 whole-surface native counts')
    return loc, tally


def attach_axes(r, grid):
    size = axis_size(grid[2])
    require(r.loc.dtype == np.uint32 and np.all(r.axis[1:] >= r.axis[:-1])
            and r.axis[-1] < size, 'ordered P44 combined axis')
    r.grid = grid
    r.uaxis = grid[2][h.CP]
    r.z = (r.axis // len(r.uaxis)).astype(np.uint8)
    r.u = (r.axis % len(r.uaxis)).astype(np.uint16)
    r.axis_bounds = np.searchsorted(r.axis, np.arange(size + 1, dtype=np.uint32))
    r.labs = h.labels()


def overlap(r):
    """Summarize the separately signed, exact P39 replay comparisons by action."""
    prev, history = replay.read_p39()
    current, previous, coverage = replay.matched_positions(r.grid, r.offsets, history)
    levels = history['cp_levels']
    code = {name: hashfile(h.HERE.parent / name)
            for name in ('mixture_surface/ms_replay.py', 'tail_mixture/tm_results.py')}
    for d in DS:
        mark = h.load(h.ROOT / 'overlap' / d / 'accepted.json')
        tags = (ix.tag(d), replay.boot.tag(d), joint.tag(d), replay.p39.ix.tag(d),
                replay.p39.tm_replay.boot.tag(d), replay.p39.tm_replay.joint.tag(d))
        require(mark['dataset'] == d and mark['stamp'] == ix.check(r.grid) and mark['matched'] == len(current)
                and mark['per_risk'] == coverage and mark['risks'] == list(h.RISK)
                and mark['levels'] == levels.tolist() and mark['counts'] == list(pp.FIELDS)
                and mark['references'] == list(REF) and mark['joint_draws'] == 2000
                and mark['bit_order'] == 'big' and set(mark['values']) == set(replay.OUTPUTS)
                and mark['P39_summary'] == hashfile(replay.p39.DEST / 'accepted.json')
                and mark['sources'] == {tag: hashfile(run_dir(tag) / 'accepted.json') for tag in tags}
                and mark['code'] == code,
                'P44 signed P39 overlap ' + d)
    require(len(current) == len(previous) > 0 and
            prev['settings']['draws'] == 2000, 'nonempty P44/P39 overlap')
    rows, start = [], 0
    old = history['loc'][previous]
    for risk, ns in coverage.items():
        z = h.RISK.index(risk)
        for level, count in zip(levels, ns, strict=True):
            ids = current[start:start + count]
            u = int(np.searchsorted(r.uaxis, level))
            require(np.all(r.axis[ids] == len(r.uaxis) * z + u)
                    and np.array_equal(r.loc[ids, 1:], old[start:start + count, 1:]),
                    'P44/P39 summary coordinates')
            start += count
            for line, label in enumerate(r.labs):
                chosen = ids[r.line[ids] == line]
                rows.append(dict(risk=risk, cp=float(level), u=u, line=line, arm=label['arm'],
                                 matched=len(chosen), strict=int((r.weak[chosen] > 1000).sum())))
    require(start == len(current), 'P44 overlap table coverage')
    return rows


def population(grid=None):
    if grid is None:
        grid = scan.open_grid()
    slots, counts, offsets, parents = outcomes(grid)
    loc, native = locate(grid, offsets)
    r = pp.Population(loc, slots, counts)
    attach_axes(r, grid)
    r.offsets, r.native = offsets, native
    r.prior = overlap(r)
    r.sources = dict(paired=parents, native=hashfile(grid[0] / 'accepted.json'),
                     prior={d: hashfile(h.ROOT / 'overlap' / d / 'accepted.json') for d in DS})
    print('distinct', len(r.first), 'peak', int(r.weak.max()), 'strict', int((r.weak > 1000).sum()), flush=True)
    return r
