"""Replay P44 product draws and verify every complete P39 overlap."""
from argparse import ArgumentParser
import fcntl
from hashlib import sha256
import os

import numpy as np

import ms_index as ix
import tm_results as p39
from ms_index import CP, DS, HERE, R, REF, RISK, ROOT, draw, hashfile, load, require, run_dir, scan

OUTPUTS = ('counts', 'against', 'mask')
P39_FIELDS = ('loc', 'offsets', 'risk_cuts', 'risk_cut_offsets', 'cp_levels')
P39_STAGES = ('index', 'bootstrap', 'joint')
POSITION_FIELDS = ('u', 'line', 'state', 'drop_fp', 'drop_both')


class IndexBinding:
    HERE = ix.P33
    ROOT = ROOT
    check = staticmethod(ix.check)
    read_index = staticmethod(ix.read_index)
    library = staticmethod(ix.library)
    tag = staticmethod(ix.tag)

    @property
    def TOTAL(self):
        return ix.total()


def bind(stem, prefix):
    stage = ix.private_stage(stem)
    require(tuple(stage.REF) == REF and tuple(stage.DS) == tuple(DS) and stage.draw is draw
            and (draw.REPS, draw.DRAWS) == (2000, 2001), 'P44 reference order and paired draws')
    stage.g = IndexBinding()
    stage.ROOT = ROOT
    stage.AUTH = ix.AUTH
    stage.allocate = ix.allocate
    stage.tag = lambda d: prefix + d
    original = stage.spec

    def spec(d):
        design = original(d)
        design['surface'] = {name: hashfile(HERE / name) for name in (
            'PLAN.md', 'ms_grid.py', 'ms_run.py', 'ms_index.py', 'ms_replay.py',
            '../threshold_surface/su_replay.py')}
        return design

    stage.spec = spec
    return stage


boot = bind('te_bootstrap', 'mixture-surface-bootstrap-')
boot.alerts = ix.private_stage('te_alarms')
boot.alerts.g = ix
boot.precision = ix.private_stage('te_precision')
joint = bind('te_joint', 'mixture-surface-joint-')
joint.boot = boot


def read_p39():
    record, data = p39.read(P39_FIELDS)
    settings = record['settings']
    n = record['summary'][ix.TARGET]
    risks = len(p39.t.RISK)
    off, cut_off = data['offsets'], data['risk_cut_offsets']
    require(record['mode'] == 'paired' and tuple(settings['risks']) == p39.t.RISK
            and tuple(settings['cp_labels']) == p39.t.LEVELS
            and tuple(settings['references']) == REF and tuple(settings['paired_fields']) == draw.FIELDS
            and settings['draws'] == draw.REPS and settings['actions'] == ix.h.labels()
            and tuple(p39.t.TRIPLES) == tuple(ix.h.TRIPLES)
            and np.array_equal(data['cp_levels'], p39.t.LEVELS)
            and data['loc'].shape == (n, 5) and data['loc'].dtype == np.uint16
            and off.shape == cut_off.shape == (risks + 1,) and off.dtype == cut_off.dtype == np.int64
            and off[0] == cut_off[0] == 0 and off[-1] == n and np.all(np.diff(off) >= 0)
            and cut_off[-1] == len(data['risk_cuts']) and np.all(np.diff(cut_off) > 0),
            'signed P39 coordinate layout')
    parent = run_dir(p39.t.TAG) / 'accepted.json'
    require(record['sources']['P39_scan'] == dict(path=str(parent.relative_to(R)), sha256=hashfile(parent)),
            'P39 coordinates bind the signed scan')
    return record, data


def matched_positions(grid, offsets, history):
    """For every P39 label, prove identical lists of full points in the two scans."""
    axes = grid[2]
    c_axis = axes[CP]
    levels = history['cp_levels']
    require(p39.ordered_axis(c_axis) and levels.ndim == 1 and np.isfinite(levels).all()
            and np.all(levels[1:] > levels[:-1]), 'P44/P39 concentration axis')
    u = np.searchsorted(c_axis, levels, side='left')
    jobs = scan.tasks(axes)
    require(offsets.dtype == np.int64 and offsets.shape == (len(jobs) + 1,) and offsets[0] == 0
            and offsets[-1] == ix.total(grid) and np.all(np.diff(offsets) >= 0), 'P44 index offsets')
    new, old, coverage = [], [], {}
    loc = history['loc']
    for key in RISK:
        j = p39.ix.RISK_ID[key]
        ca, cb = history['risk_cut_offsets'][j:j + 2]
        previous_axis = history['risk_cuts'][ca:cb]
        require(p39.ordered_axis(previous_axis) and p39.t.same_bits(axes[key], previous_axis),
                'P39 matched risk axis ' + key)
        pa, pb = history['offsets'][j:j + 2]
        cells = loc[pa:pb, 0]
        require(np.all(cells[1:] >= cells[:-1]) and
                np.all((cells >= j * len(levels)) & (cells < (j + 1) * len(levels))),
                'P39 coordinate order ' + key)
        boundaries = pa + np.searchsorted(cells, j * len(levels) + np.arange(len(levels) + 1))
        counts = []
        seen = []
        for block, job in enumerate(jobs):
            signal, a, b = job
            if signal != key:
                continue
            labels = np.flatnonzero((a <= u) & (u < b))
            if not len(labels):
                continue
            row = scan.read(grid, job, POSITION_FIELDS)
            start, stop = offsets[block:block + 2]
            require(all(x.shape == (stop - start,) for x in row.values())
                    and np.all(row['u'][1:] >= row['u'][:-1]), 'P44 coordinate order ' + scan.name(*job))
            for i in labels:
                left, right = np.searchsorted(row['u'], [u[i], u[i] + 1])
                oa, ob = boundaries[i:i + 2]
                reference = loc[oa:ob, 1:]
                require(np.array_equal(np.column_stack([row[k][left:right] for k in POSITION_FIELDS[1:]]),
                                       reference), f'full P39 coordinates and omissions {key} CP31 {levels[i]}')
                new.append(np.arange(start + left, start + right, dtype=np.int64))
                old.append(np.arange(oa, ob, dtype=np.int64))
                counts.append(int(ob - oa))
                seen.append(int(i))
        require(seen == list(range(len(levels))) and sum(counts) == pb - pa,
                'all P39 labels and full points ' + key)
        coverage[key] = counts
    return np.concatenate(new), np.concatenate(old), coverage


class SurfaceJoint(p39.Joint):
    """Use the signed joint tile reader with the P44 joint design."""
    def __init__(self, d, index):
        self.folder = run_dir(joint.tag(d))
        record = load(self.folder / 'accepted.json')
        self.width = joint.BLOCK
        self.size = index['distinct']
        self.stamp = ix.digest(record['spec'])
        self.tiles = record['tiles']
        require(record['spec'] == joint.spec(d) and record['run'] == self.folder.name and
                record['config'] == hashfile(self.folder / 'config.json') and
                record['unique'] == self.size and
                set(self.tiles) == {str(a) for a, _ in joint.sizes(self.size)}, 'signed P44 joint source')


def selected_outcomes(reader, slots):
    """Read just the authenticated joint tiles touched by the overlapping score slots."""
    require(slots.ndim == 1 and slots.dtype == np.uint32 and np.all(slots < reader.size), 'joint slot bounds')
    out = dict(counts=np.empty((len(slots), len(draw.FIELDS)), np.int16),
               against=np.empty((len(slots), len(REF)), np.int16),
               mask=np.empty((len(slots), draw.REPS // 8), np.uint8))
    starts = slots // reader.width * reader.width
    order = np.argsort(starts, kind='stable')
    if len(order):
        for a, first, stop in ix.fold.runs(starts[order]):
            take = order[first:stop]
            tile = reader.tile(a)
            for key in OUTPUTS:
                out[key][take] = tile[key][slots[take] - a]
    return out


def verify_outcomes(current, previous, message):
    for key in OUTPUTS:
        require(np.array_equal(current[key], previous[key]), message + ' ' + key)


def p39_outcomes(d, record, history, locations):
    indexed, arrays = p39.ix.read_index(d, ('offsets', 'slots'))
    require(np.array_equal(arrays['offsets'], history['offsets']) and
            arrays['slots'].shape == (len(history['loc']),), 'P39 score slot alignment')
    tags = (p39.ix.tag(d), p39.tm_replay.boot.tag(d), p39.tm_replay.joint.tag(d))
    for stage, tag in zip(P39_STAGES, tags, strict=True):
        source = run_dir(tag) / 'accepted.json'
        require(record['sources'][stage + ':' + d] ==
                dict(path=str(source.relative_to(R)), sha256=hashfile(source)), 'P39 signed ' + stage)
    reader = p39.Joint(p39.tm_replay.joint, d, indexed, p39.tm_replay, indexed['distinct'])
    return selected_outcomes(reader, arrays['slots'][locations])


def prior(d, verify):
    folder = ROOT / 'overlap' / d
    if not verify:
        folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        grid = scan.open_grid()
        indexed, arrays = ix.read_index(d, ('offsets', 'slots'))
        require(indexed['stamp'] == ix.check(grid) and arrays['slots'].shape == (ix.total(grid),),
                'P44 overlap score slot alignment')
        record, history = read_p39()
        a, b, coverage = matched_positions(grid, arrays['offsets'], history)
        actual = selected_outcomes(SurfaceJoint(d, indexed), arrays['slots'][a])
        expected = p39_outcomes(d, record, history, b)
        verify_outcomes(actual, expected, 'exact P39 overlap ' + d)
        tags = (ix.tag(d), boot.tag(d), joint.tag(d), p39.ix.tag(d), p39.tm_replay.boot.tag(d),
                p39.tm_replay.joint.tag(d))
        proof = dict(dataset=d, stamp=indexed['stamp'], matched=len(a), per_risk=coverage,
                     risks=list(RISK), levels=history['cp_levels'].tolist(), counts=list(draw.FIELDS),
                     references=list(REF), joint_draws=draw.REPS, bit_order='big',
                     P39_summary=hashfile(p39.DEST / 'accepted.json'),
                     sources={tag: hashfile(run_dir(tag) / 'accepted.json') for tag in tags},
                     code={str(p.relative_to(HERE.parent)): hashfile(p)
                           for p in (HERE / 'ms_replay.py', HERE.parent / 'tail_mixture/tm_results.py')},
                     values={key: sha256(value.tobytes()).hexdigest() for key, value in actual.items()})
        draw.fixed(folder / 'accepted.json', proof, verify)
    print('accepted P44/P39 complete overlap', d, verify, proof['matched'],
          {key: sum(values) for key, values in coverage.items()}, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('paired', 'joint', 'prior'))
    parser.add_argument('dataset', choices=DS)
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    require(os.environ['CUDA_VISIBLE_DEVICES'] == '' and 1 <= args.workers <= 20, 'CPU only')
    ix.install()
    if args.action == 'prior':
        prior(args.dataset, args.verify)
    else:
        with (ROOT / (args.action + '-' + args.dataset + '.lock')).open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            stage = boot if args.action == 'paired' else joint
            stage.run(args.dataset, args.workers, args.verify)
