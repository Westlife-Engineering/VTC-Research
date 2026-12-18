"""Read accepted P39 evidence and export a reversible, compact census."""
from argparse import ArgumentParser
from collections import defaultdict
import fcntl
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np

import tm_data as t
import tm_index as ix
import tm_points
import tm_replay
import tm_run
from tm_test import Witness, slice_level

import paired_panels as pp
import sr_index
import sr_replay
from sr_results import (
    CONTROLS, CRITERIA_ID, DRAW_LIMIT, HALF, NATIVE_FIELDS, decimal, interval, locate, recount, risk_axes,
)

DEST = t.ROOT / 'summary'
CHUNK = 131_072
JOINT_FIELDS = ('counts', 'against', 'mask')
SCOPES = ('full', 'drop_fp', 'drop_both', 'majority', 'majority_drop_fp', 'majority_drop_both')
CODE = ('tm_results.py', 'test_tm_results.py', 'tm_data.py', 'tm_run.py', 'tm_test.py',
        'tm_index.py', 'tm_points.py', 'tm_replay.py', '../signal_range/sr_results.py',
        '../operations/paired_panels.py')


def blocks(n, width=CHUNK):
    for first in range(0, n, width):
        yield first, min(first + width, n)


class Bundle:
    def __init__(self, directory):
        self.directory = directory
        self.arrays = {}
        self.tables = {}

    def array(self, name, shape, dtype):
        t.require(name not in self.arrays, 'duplicate export array ' + name)
        path = self.directory / (name + '.npy')
        out = np.lib.format.open_memmap(path, mode='w+', shape=shape, dtype=dtype)
        self.arrays[name] = path
        return out

    def store(self, name, value):
        out = self.array(name, value.shape, value.dtype)
        out[...] = value
        out.flush()
        return out

    def table(self, name, rows):
        pp.public(self.directory, name, rows, False, self.tables)

    def seal(self, body):
        body.update(files={k: t.hashfile(path) for k, path in self.arrays.items()}, tables=self.tables)
        record = dict(body, digest=t.digest(body))
        path = self.directory / 'accepted.json'
        path.write_text(json.dumps(record, allow_nan=False, sort_keys=True, indent=2) + '\n')
        for out in (*self.arrays.values(), *(self.directory / (k + '.csv') for k in self.tables), path):
            out.chmod(0o400)
        return record


class Sources:
    def __init__(self):
        self.proofs = {}

    def add(self, label, path):
        t.require(label not in self.proofs, 'duplicate evidence label ' + label)
        self.proofs[label] = path, t.hashfile(path)

    def verify(self):
        for key, (path, sha) in self.proofs.items():
            t.require(t.hashfile(path) == sha, 'source changed ' + key)
        return {key: dict(path=str(path.relative_to(t.R)), sha256=sha)
                for key, (path, sha) in self.proofs.items()}


def ordered_axis(axis):
    return (axis.dtype == np.float64 and axis.ndim == 1 and len(axis) > 1
            and np.isfinite(axis[:-1]).all() and axis[-1] == np.inf
            and np.all(axis[1:] > axis[:-1]))


def cut_axis(axes, bundle):
    offsets = np.cumsum([0, *map(len, axes)], dtype=np.int64)
    cuts = bundle.array('risk_cuts', (int(offsets[-1]),), np.float64)
    for j, a in enumerate(axes):
        cuts[offsets[j]:offsets[j + 1]] = a
    cuts.flush()
    return bundle.store('risk_cut_offsets', offsets), cuts


class Overlap:
    """Map all 45 × 15 vertex slices to their signed P37 native point offsets."""
    def __init__(self, previous):
        self.witness = Witness(previous)
        self.p37 = {key: i for i, key in enumerate(t.sr.RISK)}
        self.rows = []
        self.slices = []

    def add(self, key, row, axis, offset):
        p37_key = t.VERTICES[key]
        risk = self.p37[p37_key]
        for u, value in enumerate(t.LEVELS):
            self.witness(key, u, value, axis, slice_level(row, len(axis), u))
            prior_u = int(np.searchsorted(t.sr.LEVELS, value))
            a, b = np.searchsorted(row['u'], [u, u + 1])
            c, d = np.searchsorted(self.witness.row['u'], [prior_u, prior_u + 1])
            t.require(b - a == d - c, 'P37 full vertex length')
            self.rows.append(dict(risk=key, cp_index=u, cp=value, P37_risk=p37_key,
                                  P37_cp_index=prior_u, states=len(axis) * len(t.LINES),
                                  full=int(b - a), P39_first=int(offset + a), P39_stop=int(offset + b),
                                  P37_risk_first=int(c), P37_risk_stop=int(d)))
            self.slices.append((int(offset + a), int(offset + b), risk, int(c), int(d)))

    def mapping(self, offsets, n):
        t.require(offsets.shape == (len(self.p37) + 1,) and offsets.dtype == np.int64
                  and offsets[0] == 0 and offsets[-1] == n and np.all(offsets[1:] >= offsets[:-1]),
                  'P37 accepted offsets')
        left, right = [], []
        for row, (a, b, risk, c, d) in zip(self.rows, self.slices, strict=True):
            root = int(offsets[risk])
            t.require(b - a == d - c and 0 <= c <= d <= offsets[risk + 1] - root,
                      'P37 vertex offsets')
            left.append(np.arange(a, b, dtype=np.uint32))
            right.append(np.arange(root + c, root + d, dtype=np.uint32))
            row.update(P37_first=root + c, P37_stop=root + d)
        now, old = np.concatenate(left), np.concatenate(right)
        t.require(np.all(now[1:] > now[:-1]) and len(np.unique(old)) == len(old),
                  'one-to-one P37 native vertex overlap')
        return now, old


def native_survey(grid, previous, cp_axis, bundle):
    start = time.monotonic()
    axes = risk_axes(grid, t.RISK)
    t.require(np.array_equal(grid[2][t.CP], t.LEVELS) and ordered_axis(cp_axis)
              and np.array_equal(previous[2][t.CP], t.sr.LEVELS), 'accepted CP31 axes')
    cp_levels = np.asarray(t.LEVELS, np.float64)
    cp_states = np.searchsorted(cp_axis, cp_levels)
    cp_bounds = np.c_[np.r_[-np.inf, cp_axis][cp_states], cp_axis[cp_states]]
    for name, value in dict(cp_levels=cp_levels, cp_states=cp_states, cp_bounds=cp_bounds).items():
        bundle.store(name, value)

    n = ix.total(grid)
    total_axes, width, lines = len(t.RISK), t.WIDTH, len(t.LINES)
    t.require(n < 2**32 and total_axes * width <= 2**16 and max(map(len, axes)) < 2**16,
              'native coordinate storage width')
    native = bundle.array('native', (total_axes, width, lines, len(t.FIELDS)), np.uint16)
    loc = bundle.array('loc', (n, 5), np.uint16)
    offsets = bundle.array('offsets', (total_axes + 1,), np.int64)
    offsets[0] = 0
    overlap = Overlap(previous)
    jobs = tm_run.tasks()
    t.require(len(jobs) == total_axes, 'complete native job list')
    changes = 0
    refreshes = dict.fromkeys(t.DS, 0)
    cpu_seconds, starts, stops = [], [], []
    for j, (key, job, axis) in enumerate(zip(t.RISK, jobs, axes, strict=True)):
        vertex = key in t.VERTICES
        t.require(job == (key, 0, width), 'native job order')
        row = tm_run.read(grid, job, None if vertex else NATIVE_FIELDS)
        native[j] = recount(row, len(axis), levels=width, lines=lines)
        observed = locate(row, len(axis), j, levels=width, lines=lines)
        t.require(np.all(observed[:, 4] <= observed[:, 3]), 'nested omission flags')
        a = int(offsets[j])
        b = a + len(observed)
        t.require(b <= n, 'native count exceeds scan receipt')
        loc[a:b] = observed
        offsets[j + 1] = b
        changes += len(row['change'])
        if vertex:
            overlap.add(key, row, axis, a)
        meta = t.load(grid[0] / 'signals' / key / 'accepted.json')
        for d in t.DS:
            refreshes[d] += meta['calls'][d]
        cpu_seconds.append(meta['usage']['cpu'])
        starts.append(meta['usage']['start'])
        stops.append(meta['usage']['end'])
        if (j + 1) % 400 == 0 or j + 1 == total_axes:
            print('native', j + 1, total_axes, b, round(time.monotonic() - start, 1), flush=True)
    receipts = grid[1]['counts']
    t.require(np.array_equal(native.sum((0, 1, 2)), [receipts[k] for k in t.FIELDS])
              and offsets[-1] == n and width * lines * sum(map(len, axes)) == receipts['states']
              and changes == receipts['changes'] and overlap.witness.matches == len(overlap.rows)
              == len(t.VERTICES) * t.WIDTH == receipts['prior'], 'complete P39 native census and P37 overlap')
    for out in (native, loc, offsets):
        out.flush()
    cut_offsets, cuts = cut_axis(axes, bundle)
    packed_axes = [cuts[a:b] for a, b in zip(cut_offsets[:-1], cut_offsets[1:], strict=True)]
    usage = {key: receipts[key] for key in ('states', 'changes', 'bytes')}
    usage.update(product_refreshes=refreshes, worker_cpu_seconds=math.fsum(cpu_seconds),
                 tile_wall_span_seconds=max(stops) - min(starts))
    return native, loc, offsets, packed_axes, cp_states, cp_bounds, overlap, usage


def verify_slots(arrays, offsets, distinct):
    slots, owners = arrays['slots'], arrays['owners']
    n = int(offsets[-1])
    t.require(np.array_equal(arrays['offsets'], offsets) and slots.shape == (n,)
              and slots.dtype == np.uint32 and owners.shape == (distinct,) and owners.dtype == np.int64
              and np.all(owners[1:] > owners[:-1]) and np.all((owners >= 0) & (owners < n)),
              'signed score slots and owners')
    for a, b in blocks(n):
        s = slots[a:b]
        t.require(np.all(s < distinct) and np.all(owners[s] <= np.arange(a, b)),
                  'first native score owners')
    for a, b in blocks(distinct):
        t.require(np.array_equal(slots[owners[a:b]], np.arange(a, b)), 'reversible score owners')


def compare_books(dataset, current, previous, a, b, current_total, previous_total):
    t.require(all(current[k] == previous[k] for k in ('cal', 'test', 'categories'))
              and ix.COLUMNS == sr_index.COLUMNS and np.array_equal(ix.ACTIONS, sr_index.ACTIONS),
              'P37 per-product score input alignment ' + dataset)
    books = [f'code{i:02d}' for i in range(len(current['categories']))]
    _, x = ix.read_index(dataset, ('index', *books))
    _, y = sr_index.read_index(dataset, ('index', *books))
    t.require(x['index'].shape == (len(books), current_total + len(t.REF))
              and y['index'].shape == (len(books), previous_total + len(t.REF)), 'product index width')
    a = np.r_[np.arange(len(t.REF)), a + len(t.REF)]
    b = np.r_[np.arange(len(t.REF)), b + len(t.REF)]
    for j, key in enumerate(books):
        p, q = x[key], y[key]
        t.require(p.dtype == q.dtype == np.uint8 and p.shape[1] == q.shape[1],
                  'P37 per-product codebook schema')
        for lo, hi in blocks(len(a), 2048):
            t.require(np.array_equal(p[x['index'][j, a[lo:hi]]], q[y['index'][j, b[lo:hi]]]),
                      'P37 exact FP64 code vector ' + dataset + ' ' + current['categories'][j])


class Joint:
    """Read signed P33 joint tiles without allocating a library-wide bitmap."""
    def __init__(self, stage, dataset, index, adapter, distinct):
        self.folder = t.run_dir(stage.tag(dataset))
        record = t.load(self.folder / 'accepted.json')
        spec = record['spec']
        self.stamp = t.digest(spec)
        self.size = distinct
        self.width = stage.BLOCK
        # A signed binary can be checked directly. The replay spec calls a compiler
        # helper that may build it, which is unnecessary for a read of accepted tiles.
        compiler = spec['compiler']
        identity = {k: v for k, v in compiler.items() if k != 'binary'}
        binary = stage.ROOT / ('joint-' + t.digest(identity) + '.so')
        t.require(identity['source'] == t.hashfile(stage.g.HERE / 'te_joint.cpp')
                  and identity['flags'] == list(stage.boot.alerts.FLAGS)
                  and compiler['binary'] == t.hashfile(binary), 'accepted joint binary')
        tags = (stage.g.tag(dataset), stage.boot.tag(dataset), 'tri-frontier-paired-' + dataset)
        expected = dict(dataset=dataset, authorization=stage.AUTH, index=index['stamp'],
                        columns=list(pp.FIELDS), reference=list(t.REF),
                        bits='big, 2000 draws excluding observed', block=self.width, compiler=compiler,
                        files={k: t.hashfile(stage.g.HERE / k) for k in stage.FILES},
                        parents={k: t.hashfile(t.run_dir(k) / 'accepted.json') for k in tags},
                        range={k: t.hashfile(Path(adapter.__file__).parent / k) for k in (
                            'PLAN.md', adapter.__name__[:2] + '_data.py',
                            adapter.__name__[:2] + '_index.py', adapter.__name__ + '.py')})
        t.require(spec == expected and record['run'] == self.folder.name
                  and record['config'] == t.hashfile(self.folder / 'config.json')
                  and distinct == record['unique'] == index['distinct']
                  and set(record['tiles']) == {str(a) for a, _ in blocks(distinct, self.width)},
                  'complete signed joint source ' + dataset)
        self.tiles = record['tiles']

    def tile(self, a):
        b = min(a + self.width, self.size)
        folder = self.folder / 'tiles' / f'{a:08d}'
        path = folder / 'accepted.json'
        record = t.load(path)
        t.require(self.tiles[str(a)] == t.hashfile(path)
                  and record['spec'] == dict(stamp=self.stamp, first=a, stop=b)
                  and set(record['files']) == set(JOINT_FIELDS), 'accepted paired tile ' + str(path))
        out = ix.draw.reopen(folder, record['files'])
        t.require(out['counts'].shape == (b - a, len(pp.FIELDS))
                  and out['against'].shape == (b - a, len(t.REF)) and out['mask'].shape == (b - a, 250)
                  and out['counts'].dtype == out['against'].dtype == np.int16
                  and out['mask'].dtype == np.uint8, 'paired tile layout')
        return out

    def compare(self, current, current_index, before, cache):
        """Read just the P37 tiles required by one P39 joint tile."""
        first = (before // self.width) * self.width
        for a in np.unique(first):
            pos = first == a
            a = int(a)
            if a not in cache:
                cache[a] = self.tile(a)
            for key in JOINT_FIELDS:
                t.require(np.array_equal(current[key][current_index[pos]], cache[a][key][before[pos] - a]),
                          'P37 vertex paired overlap ' + key)


def paired_inputs(bundle, sources, offsets, overlap, prior_total):
    n = int(offsets[-1])
    slots = bundle.array('slots', (n, len(t.DS)), np.uint32)
    counts, against = [], []
    prior_offsets = None
    for j, dataset in enumerate(t.DS):
        sources.add('points:' + dataset, tm_points.DEST / dataset / 'accepted.json')
        points, product_tables = tm_points.check(dataset)
        del product_tables
        for stem, tag in (('index', ix.tag(dataset)), ('bootstrap', tm_replay.boot.tag(dataset)),
                          ('joint', tm_replay.joint.tag(dataset)), ('P37_index', sr_index.tag(dataset)),
                          ('P37_bootstrap', sr_replay.boot.tag(dataset)),
                          ('P37_joint', sr_replay.joint.tag(dataset))):
            sources.add(stem + ':' + dataset, t.run_dir(tag) / 'accepted.json')
        record, x = ix.read_index(dataset, ('offsets', 'owners', 'slots'))
        t.require(points['design']['points'] == n and points['design']['categories'] == record['categories'],
                  'signed product point coverage ' + dataset)
        verify_slots(x, offsets, record['distinct'])
        prior, y = sr_index.read_index(dataset, ('offsets', 'slots'))
        if prior_offsets is None:
            prior_offsets = y['offsets']
            a, b = overlap.mapping(prior_offsets, prior_total)
        else:
            t.require(np.array_equal(prior_offsets, y['offsets']), 'P37 common native offsets')
        t.require(y['slots'].shape == (y['offsets'][-1],) and y['slots'].dtype == np.uint32
                  and np.all(y['slots'][b] < prior['distinct']), 'P37 slots')
        compare_books(dataset, record, prior, a, b, n, prior_total)
        old = Joint(sr_replay.joint, dataset, prior, sr_replay, prior['distinct'])
        new = Joint(tm_replay.joint, dataset, record, tm_replay, record['distinct'])
        t.require(len(a) > 0 and len(a) == sum(row['full'] for row in overlap.rows), 'full P37 paired mapping')
        if j == 0:
            bundle.store('P37_positions', np.column_stack((a, b)))
        now_slots, old_slots = x['slots'][a], y['slots'][b]
        order = np.argsort(now_slots, kind='stable')
        now_slots, old_slots = now_slots[order], old_slots[order]

        slots[:, j] = x['slots']
        each = bundle.array('against_' + dataset, (new.size, len(t.REF)), np.int16)
        total = bundle.array('counts_' + dataset, (new.size, len(pp.FIELDS)), np.int16)
        cache = {}
        for lo, hi in blocks(new.size, new.width):
            tile = new.tile(lo)
            pp.verify_counts(tile['counts'], tile['against'], tile['mask'], t.REF.index('AP192'),
                             dataset == t.K)
            first, stop = np.searchsorted(now_slots, (lo, hi))
            if first < stop:
                old.compare(tile, now_slots[first:stop] - lo, old_slots[first:stop], cache)
            each[lo:hi], total[lo:hi] = tile['against'], tile['counts']
        each.flush()
        total.flush()
        against.append(each)
        counts.append(total)
        print('paired', dataset, 'groups', new.size, 'P37 positions', len(a), flush=True)
    slots.flush()
    return slots, counts, against


def score_groups(slots, bundle):
    """Lexicographic FP64-score tuple IDs, with the first native owner of each tuple."""
    n = len(slots)
    order = np.lexsort((slots[:, 2], slots[:, 1], slots[:, 0])).astype(np.uint32)
    begins = np.ones(n, np.bool_)
    previous = None
    for a, b in blocks(n):
        tuples = slots[order[a:b]]
        begins[a + 1:b] = np.any(tuples[1:] != tuples[:-1], axis=1)
        if a:
            begins[a] = np.any(previous != tuples[0])
        previous = tuples[-1].copy()
    score = bundle.array('score', (n,), np.uint32)
    owner = bundle.array('owner', (int(begins.sum()),), np.uint32)
    start = 0
    for a, b in blocks(n):
        rank = np.cumsum(begins[a:b], dtype=np.int64) + start - 1
        score[order[a:b]] = rank
        stop = int(rank[-1]) + 1
        owner[start:stop] = order[a:b][begins[a:b]]
        start = stop
    for a, b in blocks(n):
        lo = owner[score[a:b]]
        t.require(np.array_equal(slots[lo], slots[a:b]) and np.all(lo <= np.arange(a, b)),
                  'reversible first owner of each three-library score group')
    score.flush()
    owner.flush()
    return score, owner


def quantile(hist, q):
    n = int(hist.sum())
    if not n:
        return ''
    rank = (n - 1) * q
    lo, hi = int(np.floor(rank)), int(np.ceil(rank))
    first, last = np.searchsorted(hist.cumsum(), (lo, hi), side='right')
    return float(first + (last - first) * (rank - lo))


def replay_summary(bundle, slots, score, owners, counts, against):
    n, unique = len(slots), len(owners)
    minimum = bundle.array('best24_min', (n,), np.uint16)
    for a, b in blocks(n):
        selected = slots[a:b]
        minimum[a:b] = np.minimum.reduce([out[selected[:, j], 0] for j, out in enumerate(counts)])
    minimum.flush()

    hist = np.zeros((2, len(t.DS) + 1, len(CONTROLS), DRAW_LIMIT + 1), np.uint32)
    multiplicity = np.bincount(score, minlength=unique)
    t.require(int(multiplicity.sum()) == n and np.all(multiplicity > 0), 'exact score group populations')
    for a, b in blocks(unique):
        idx = slots[owners[a:b]]
        c = [x[idx[:, j]] for j, x in enumerate(counts)]
        each = [x[idx[:, j]] for j, x in enumerate(against)]
        for field in range(len(CONTROLS)):
            if field < len(CRITERIA_ID):
                joined = [x[:, CRITERIA_ID[field]] for x in c]
            else:
                joined = [x[:, field - len(CRITERIA_ID)] for x in each]
            values = [*joined, np.minimum.reduce(joined)]
            for j, v in enumerate(values):
                hist[0, j, field] += np.bincount(v, weights=multiplicity[a:b],
                                                minlength=DRAW_LIMIT + 1).astype(np.uint32)
                hist[1, j, field] += np.bincount(v, minlength=DRAW_LIMIT + 1).astype(np.uint32)
    t.require(np.all(hist[0].sum(axis=-1) == n) and np.all(hist[1].sum(axis=-1) == unique)
              and np.array_equal(hist[0, -1, 0], np.bincount(minimum, minlength=DRAW_LIMIT + 1)),
              'full paired histogram counts')
    bundle.store('hist', hist)
    return minimum, hist


def comparison_rows(hist):
    for j, name in enumerate((*t.DS, 'min')):
        for k, control in enumerate(CONTROLS):
            all_points, dedup = hist[:, j, k]
            peaks = np.flatnonzero(all_points)
            peak = int(peaks[-1]) if len(peaks) else ''
            yield dict(dataset=name, comparison=control, positions=int(all_points.sum()),
                       distinct=int(dedup.sum()), peak=peak,
                       ties=int(all_points[peak]) if len(peaks) else 0,
                       distinct_ties=int(dedup[peak]) if len(peaks) else 0,
                       at_half=int(all_points[HALF]), strict=int(all_points[HALF + 1:].sum()),
                       strict_distinct=int(dedup[HALF + 1:].sum()),
                       median=quantile(all_points, .5), distinct_median=quantile(dedup, .5),
                       p90=quantile(all_points, .9), distinct_p90=quantile(dedup, .9))


def floor_rows(hist):
    for sample, h in zip(('positions', 'distinct_scores'), hist, strict=True):
        for k in range(len(CRITERIA_ID)):
            f = h[-1, k]
            for floor in pp.FLOORS:
                yield dict(sample=sample, rule=CONTROLS[k], strictly_over=floor,
                           denominator=int(f.sum()), passed=int(f[floor + 1:].sum()))


def local_scopes(local, minimum):
    fp = local[:, 3] > 0
    both = local[:, 4] > 0
    yield 'full', np.arange(len(local))
    yield 'drop_fp', np.flatnonzero(fp)
    yield 'drop_both', np.flatnonzero(both)
    if minimum is not None:
        strict = minimum > HALF
        yield 'majority', np.flatnonzero(strict)
        yield 'majority_drop_fp', np.flatnonzero(strict & fp)
        yield 'majority_drop_both', np.flatnonzero(strict & both)


def segment_index(bundle, offsets, loc, minimum):
    """Two bounded passes write maximal spans with compact first/stop positions."""
    names = SCOPES if minimum is not None else SCOPES[:3]
    offsets_by_scope = np.zeros((len(offsets), len(names)), np.int64)

    def risk_segments(risk):
        a, b = offsets[risk:risk + 2]
        local = loc[a:b]
        local_min = minimum[a:b] if minimum is not None else None
        for name, active in local_scopes(local, local_min):
            left, right = pp.ranges(*local[:, :3].T, active)
            t.require(np.sum(right - left + 1) == len(active), 'segment population ' + name)
            yield left + a, right + a + 1

    for j in range(len(offsets) - 1):
        offsets_by_scope[j + 1] = [len(first) for first, _ in risk_segments(j)]
    np.cumsum(offsets_by_scope, axis=0, out=offsets_by_scope)
    out = {name: bundle.array('segments_' + name, (int(offsets_by_scope[-1, k]), 2), np.uint32)
           for k, name in enumerate(names)}
    for j in range(len(offsets) - 1):
        for k, (name, (first, stop)) in enumerate(zip(names, risk_segments(j), strict=True)):
            a, b = offsets_by_scope[j:j + 2, k]
            out[name][a:b, 0] = first
            out[name][a:b, 1] = stop
    for a in out.values():
        a.flush()
    bundle.store('segment_offsets', offsets_by_scope)
    return offsets_by_scope, out


def simple_threshold(lo, hi):
    """Prefer the fewest decimal places, then the value nearest zero in (lo, hi]."""
    if lo < 0 <= hi:
        return 0.
    for places in range(7):
        scale = 10**places
        limit = lo if lo >= 0 else hi
        scaled = float(limit) * scale
        if not np.isfinite(scaled):
            break
        base = int(np.floor(scaled))
        candidates = ((base, base + 1, base + 2) if lo >= 0 else (base + 1, base, base - 1))
        for k in candidates:
            value = k / scale
            if lo < value <= hi:
                return value
    return float(hi if np.isfinite(hi) else np.nextafter(lo, np.inf))


def census(counts, states):
    return dict(states=int(states), **{k: int(v) for k, v in zip(t.FIELDS, counts, strict=True)})


def paired_stats(ids, loc, minimum, score):
    if minimum is None:
        return {}
    wins = minimum[ids]
    result = dict(majority=0, distinct=0, majority_distinct=0, at_half=0,
                  majority_drop_fp=0, majority_drop_both=0, majority_drop_both_distinct=0,
                  best_min='', best_position='', best_ties=0)
    if not len(wins):
        return result
    codes = score[ids]
    strict = wins > HALF
    yes = loc[ids, 3:5][strict]
    best = int(wins.max())
    tied = np.flatnonzero(wins == best)
    first = int(tied[0])
    if isinstance(ids, slice):
        first += ids.start
    else:
        first = int(ids[first])
    result.update(majority=int(strict.sum()), distinct=len(np.unique(codes)),
                  majority_distinct=len(np.unique(codes[strict])), at_half=int(np.count_nonzero(wins == HALF)),
                  majority_drop_fp=int(yes[:, 0].sum()), majority_drop_both=int(yes[:, 1].sum()),
                  majority_drop_both_distinct=len(np.unique(codes[strict][yes[:, 1] > 0])),
                  best_min=best, best_position=first, best_ties=len(tied))
    return result


def cohort(i, j):
    vertex = t.VERTEX_K.get((i, j))
    if vertex is not None:
        return f'T{vertex}'
    if min(i, j, t.DENOMINATOR - i - j) == 0:
        return 'edge'
    return 'interior'


def parameters(risk):
    i, j, gain = t.SETTINGS[risk]
    return dict(i=i, j=j, g=gain, w1=i / t.DENOMINATOR, w2=(t.DENOMINATOR - i - j) / t.DENOMINATOR,
                w3=j / t.DENOMINATOR, weight_region=cohort(i, j))


def axes_rows(axes, native, offsets, loc, minimum, score, spans, span_offsets):
    for j, axis in enumerate(axes):
        a, b = map(int, offsets[j:j + 2])
        row = dict(risk_index=j, risk=t.RISK[j], **parameters(j), p37=t.VERTICES.get(t.RISK[j], ''),
                   risk_states=len(axis), observed_t_min=float(axis[0]), observed_t_max=float(axis[-2]),
                   **census(native[j].sum((0, 1)), len(axis) * t.WIDTH * len(t.LINES)),
                   **paired_stats(slice(a, b), loc, minimum, score))
        for k, (name, ranges) in enumerate(spans.items()):
            q = ranges[span_offsets[j, k]:span_offsets[j + 1, k]]
            row[name + '_segments'] = len(q)
            if len(q):
                first, last = q[:, 0], q[:, 1] - 1
                lo, hi = loc[first, 2], loc[last, 2]
                bounded = (lo > 0) & (hi < len(axis) - 1)
                row[name + '_unbounded_segments'] = int((~bounded).sum())
                row[name + '_widest_bounded_t'] = (float((axis[hi[bounded]] - axis[lo[bounded] - 1]).max())
                                                    if np.any(bounded) else '')
                row[name + '_longest_states'] = int(np.max(last - first) + 1)
        yield row


def group_rows(axis_rows, offsets, loc, minimum, score):
    groups = defaultdict(list)
    for row in axis_rows:
        risk = row['risk_index']
        for tag, key in (('all', ()), ('weight', (row['i'], row['j'])), ('g', (row['g'],)),
                         ('weight_region', (row['weight_region'],)),
                         ('weight_region_g', (row['weight_region'], row['g']))):
            groups[tag, key].append(risk)
    for (tag, key), risks in groups.items():
        labels = dict(zip({'all': (), 'weight': ('i', 'j'), 'g': ('g',),
                           'weight_region': ('weight_region',),
                           'weight_region_g': ('weight_region', 'g')}[tag], key, strict=True))
        totals = {name: sum(axis_rows[j][name] for j in risks) for name in ('states', *t.FIELDS)}
        if risks[-1] - risks[0] + 1 == len(risks):
            ids = slice(int(offsets[risks[0]]), int(offsets[risks[-1] + 1]))
            size = ids.stop - ids.start
        else:
            ids = np.concatenate([np.arange(offsets[j], offsets[j + 1], dtype=np.uint32) for j in risks])
            size = len(ids)
        t.require(totals[ix.TARGET] == size, 'group census ' + tag)
        yield dict(group=tag, risks=len(risks), **labels, **totals, **paired_stats(ids, loc, minimum, score))


def gain_runs(axis_rows, paired):
    """Consecutive tested g labels with at least one qualifying risk state at a weight."""
    fields = [ix.TARGET, 'drop_fp', 'drop_both']
    if paired:
        fields += ['majority', 'majority_drop_fp', 'majority_drop_both']
    width = len(t.GAIN)
    for w, (i, j) in enumerate(t.WEIGHTS):
        rows = axis_rows[w * width:(w + 1) * width]
        t.require([r['g'] for r in rows] == list(t.GAIN)
                  and all((r['i'], r['j']) == (i, j) for r in rows), 'weighted gain ordering')
        for field in fields:
            active = np.flatnonzero([row[field] > 0 for row in rows])
            for run in np.split(active, np.flatnonzero(np.diff(active) != 1) + 1):
                if len(run):
                    yield dict(i=i, j=j, weight_region=cohort(i, j), scope=field, first_g=t.GAIN[run[0]],
                               last_g=t.GAIN[run[-1]], tested_g=len(run),
                               covers_minus_quarter=bool(t.GAIN.index(-.25) in run))


def make_cp_rows(states, bounds):
    for i, (value, state, pair) in enumerate(zip(t.LEVELS, states, bounds, strict=True)):
        lo, hi = pair
        yield dict(cp_index=i, cp=value, cp_native_state=int(state),
                   cp_open=float(lo) if np.isfinite(lo) else '-inf',
                   cp_closed=float(hi) if np.isfinite(hi) else '+inf',
                   labels_in_state=int(np.count_nonzero(states == state)))


def overlap_rows(overlap, loc, minimum, score):
    for row in overlap.rows:
        selected = slice(row['P39_first'], row['P39_stop'])
        yield dict(row, drop_fp=int(loc[selected, 3].sum()), drop_both=int(loc[selected, 4].sum()),
                   **paired_stats(selected, loc, minimum, score))


def locate_position(arrays, risk, cp, action, state):
    """Find the full native position for integer axis coordinates."""
    loc, offsets = arrays['loc'], arrays['offsets']
    if not (0 <= risk < len(offsets) - 1 and 0 <= cp < t.WIDTH and 0 <= action < len(t.LINES)
            and 0 <= state < arrays['risk_cut_offsets'][risk + 1] - arrays['risk_cut_offsets'][risk]):
        raise IndexError('P39 grid coordinate out of bounds')
    a, b = map(int, offsets[risk:risk + 2])
    for col, key in enumerate((risk * t.WIDTH + cp, action, state)):
        left = np.searchsorted(loc[a:b, col], key)
        right = np.searchsorted(loc[a:b, col], key, side='right')
        a, b = a + int(left), a + int(right)
    if b - a != 1:
        raise KeyError((risk, cp, action, state))
    return a


def point_at(arrays, position, stop=None):
    """Decode a position or one contiguous same-cell segment into exact bounds."""
    loc = arrays['loc']
    stop = position + 1 if stop is None else stop
    if not 0 <= position < stop <= len(loc):
        raise IndexError('P39 position interval out of bounds')
    cp_id, action, state, fp, both = map(int, loc[position])
    other_id, other_action, last = map(int, loc[stop - 1, :3])
    t.require((other_id, other_action, last - state) == (cp_id, action, stop - position - 1),
              'positions do not form one consecutive risk interval')
    risk, cp = divmod(cp_id, t.WIDTH)
    cut = arrays['risk_cuts'][slice(*arrays['risk_cut_offsets'][risk:risk + 2])]
    lo, hi, width = interval(cut, state, last)
    t_min = cut[state - 1] if state else -np.inf
    cp_lo, cp_hi = (decimal(x) for x in arrays['cp_bounds'][cp])
    return dict(first=position, stop=stop, risk=t.RISK[risk], risk_index=risk, **parameters(risk),
                cp=float(arrays['cp_levels'][cp]), cp_index=cp, action=t.h.labels()[action]['arm'],
                action_index=action, first_state=state, last_state=last,
                t_open=lo, t_closed=hi, t_width=width, simple_t=simple_threshold(t_min, cut[last]),
                cp_open=cp_lo, cp_closed=cp_hi, first_drop_fp=fp, first_drop_both=both)


def paired_at(arrays, positions):
    """Retrieve 8 joint and 24 individual-control counts per library at each position."""
    ids = np.asarray(positions)
    if ids.dtype.kind not in 'iu' or np.any((ids < 0) | (ids >= len(arrays['slots']))):
        raise IndexError('P39 paired position out of bounds')
    slots = arrays['slots'][ids]
    return {d: {key: arrays[key + '_' + d][slots[..., j]] for key in JOINT_FIELDS[:2]}
            for j, d in enumerate(t.DS)}


def leaders(axis, bundle, loc, minimum, counts, slots, spans, span_offsets):
    arrays = {key: np.load(bundle.arrays[key], mmap_mode='r', allow_pickle=False)
              for key in ('cp_levels', 'cp_bounds', 'risk_cuts', 'risk_cut_offsets')}
    arrays['loc'] = loc
    for row in axis:
        if row['best_position'] == '':
            continue
        pos = row['best_position']
        risk = row['risk_index']
        scope = 'majority' if minimum[pos] > HALF else 'full'
        k = SCOPES.index(scope)
        pairs = spans[scope][span_offsets[risk, k]:span_offsets[risk + 1, k]]
        j = np.searchsorted(pairs[:, 0], pos, side='right') - 1
        t.require(j >= 0 and pairs[j, 0] <= pos < pairs[j, 1], 'axis leader continuity')
        first, stop = map(int, pairs[j])
        record = point_at(arrays, first, stop)
        record.update(position=pos, scope=scope, minimum=int(minimum[pos]), ties=row['best_ties'])
        for k, d in enumerate(t.DS):
            outcome = counts[k][slots[pos, k]]
            record.update({d + '_' + key: int(outcome[pp.FIELDS.index(key)])
                           for key in ('best24', 'best21', 'AP192', 'single_min')})
        yield record


def build(bundle, scan_only):
    sources = Sources()
    for key, tag in (('P39_scan', t.TAG), ('P37_scan', t.prior_scan.TAG), ('P34_CP31', t.h.TAG)):
        sources.add(key, t.run_dir(tag) / 'accepted.json')
    code = {key: t.hashfile(t.HERE / key) for key in CODE}
    grid = tm_run.open_grid()
    previous = t.prior_scan.open_grid()
    cp_real = t.parent.open_grid()[2][t.CP]
    native, loc, offsets, axes, cp_states, cp_bounds, overlap, scan_usage = native_survey(
        grid, previous, cp_real, bundle)
    prior_total = sr_index.total(previous)
    overlap.witness = None
    del grid, previous
    minimum, score = None, None
    if not scan_only:
        slots, counts, against = paired_inputs(bundle, sources, offsets, overlap, prior_total)
        score, owner = score_groups(slots, bundle)
        minimum, hist = replay_summary(bundle, slots, score, owner, counts, against)
        bundle.table('criteria', comparison_rows(hist))
        bundle.table('floors', floor_rows(hist))
    span_offsets, spans = segment_index(bundle, offsets, loc, minimum)
    details = list(axes_rows(axes, native, offsets, loc, minimum, score, spans, span_offsets))
    groups = list(group_rows(details, offsets, loc, minimum, score))
    t.require(groups[0]['group'] == 'all', 'overall census row')
    if minimum is not None:
        bundle.table('leaders', leaders(details, bundle, loc, minimum, counts, slots, spans, span_offsets))
    bundle.table('axes', details)
    bundle.table('groups', groups)
    bundle.table('cp', make_cp_rows(cp_states, cp_bounds))
    bundle.table('gain_runs', gain_runs(details, not scan_only))
    bundle.table('P37', overlap_rows(overlap, loc, minimum, score))
    summary = {key: value for key, value in groups[0].items() if key not in ('group', 'risks')}
    summary.update(active_risks=int(np.count_nonzero(np.diff(offsets))),
                   segments={name: len(array) for name, array in spans.items()})
    if minimum is not None:
        summary['majority_risks'] = sum(row['majority'] != 0 for row in details)
    t.require(code == {key: t.hashfile(t.HERE / key) for key in CODE}, 'export source changed')
    return bundle.seal(dict(phase='P39', schema=1, mode='native' if scan_only else 'paired',
                            summary=summary, sources=sources.verify(), code=code,
                            scan_usage=scan_usage,
                            P37=dict(vertex_risks=len(t.VERTICES), slices=len(overlap.rows),
                                     full=sum(row['full'] for row in overlap.rows),
                                     paired=not scan_only),
                            settings=dict(risks=list(t.RISK), weights=[list(x) for x in t.WEIGHTS],
                                          gains=list(t.GAIN), denominator=t.DENOMINATOR,
                                          cp_labels=list(t.LEVELS), native_fields=list(t.FIELDS),
                                          actions=t.h.labels(), datasets=list(t.DS), references=list(t.REF),
                                          segment_scopes=list(spans), draws=DRAW_LIMIT,
                                          paired_fields=list(pp.FIELDS), histogram_fields=list(CONTROLS),
                                          histogram_scopes=['positions', 'distinct_scores'])))


def read(fields=None, output=DEST):
    """Verify the manifest and reopen requested NPY files as read-only memmaps."""
    output = Path(output)
    record = t.load(output / 'accepted.json')
    body = {key: value for key, value in record.items() if key != 'digest'}
    t.require(record['phase'] == 'P39' and record['schema'] == 1 and record['digest'] == t.digest(body),
              'P39 summary seal')
    files = record['files'] if fields is None else {key: record['files'][key] for key in fields}
    return record, ix.draw.reopen(output, files)


def read_table(name, output=DEST):
    """Return the path of one verified CSV partition registered in the manifest."""
    output = Path(output)
    receipt, _ = read((), output)
    meta = receipt['tables'][name]
    path = output / (name + '.csv')
    t.require(t.hashfile(path) == meta['sha256'], 'P39 table digest')
    return path


def export(output=DEST, verify=False, scan_only=False):
    output = Path(output).resolve()
    t.require(output == DEST or (t.R / 'tmp') in output.parents, 'summary destination outside E006')
    t.require(not scan_only or output != DEST, 'scan-only output requires independent E006 scratch')
    t.require(output.exists() == verify, 'expected fresh output or accepted verification target')
    if verify:
        accepted, _ = read((), output)
        t.require(accepted['mode'] == ('native' if scan_only else 'paired'), 'verification mode')
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=t.R / 'tmp', prefix='tm-summary-') as folder:
        stage = Path(folder)
        record = build(Bundle(stage), scan_only)
        if verify:
            t.require(record == accepted, 'P39 re-export manifest mismatch')
            for name, proof in record['files'].items():
                t.require(t.hashfile(output / (name + '.npy')) == proof, 'P39 NPY bytes changed ' + name)
            for name, meta in record['tables'].items():
                t.require(t.hashfile(output / (name + '.csv')) == meta['sha256'], 'P39 CSV bytes changed ' + name)
        else:
            t.require(not output.exists(), 'refusing to overwrite an existing export')
            stage.rename(output)
    print('accepted', verify, output, record['summary'], record['digest'], flush=True)
    return record


def main():
    parser = ArgumentParser()
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--scan-only', action='store_true')
    parser.add_argument('--output', type=Path, default=DEST)
    args = parser.parse_args()
    t.require(os.environ['CUDA_VISIBLE_DEVICES'] == '', 'CPU only')
    output = args.output.resolve()
    t.require(output == DEST or (t.R / 'tmp') in output.parents, 'summary destination outside E006')
    ix.install()
    if args.verify:
        export(output, True, args.scan_only)
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        with (output.parent / ('.' + output.name + '.lock')).open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            export(output, False, args.scan_only)


if __name__ == '__main__':
    main()
