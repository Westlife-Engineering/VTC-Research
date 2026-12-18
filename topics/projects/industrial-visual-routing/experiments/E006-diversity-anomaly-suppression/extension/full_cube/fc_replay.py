"""P40 paired product resampling, joint outcomes, and exact P31/P34 overlap checks."""
from argparse import ArgumentParser
import fcntl
from functools import lru_cache
import os
from types import SimpleNamespace

import numpy as np

import fc_index as ix
from fc_index import DS, HERE, P33, ROOT, draw, hashfile, require

OUTPUTS = ('counts', 'against', 'mask')


class IndexBinding:
    HERE = P33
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
    require(tuple(stage.REF) == ix.REF and tuple(stage.DS) == tuple(DS)
            and stage.draw is draw and (draw.REPS, draw.DRAWS) == (2000, 2001),
            'cube references and paired draw definition')
    stage.g = IndexBinding()
    stage.ROOT = ROOT
    stage.AUTH = ix.AUTH
    stage.allocate = ix.allocate
    stage.tag = lambda d: prefix + d
    original = stage.spec

    def spec(d):
        design = original(d)
        design['cube'] = {name: hashfile(HERE / name)
                          for name in ('PLAN.md', 'fc_index.py', 'fc_replay.py', 'test_fc_index.py')}
        design['dataset_index'] = hashfile(ix.run_dir(ix.tag(d)) / 'accepted.json')
        return design

    stage.spec = spec
    return stage


boot = bind('te_bootstrap', 'cube-bootstrap-')
boot.alerts = ix.private_stage('te_alarms')
boot.alerts.g = ix
boot.precision = ix.private_stage('te_precision')
joint = bind('te_joint', 'cube-joint-')
joint.boot = boot
native_alerts = boot.alerts.compute


def compact_alerts(part, codes, weights):
    if part.values.shape[1] <= 256:
        return native_alerts(part, codes, weights)
    out = np.empty((len(codes), draw.DRAWS), dtype=np.uint32)
    for span, local, selected in ix.narrow(part, codes):
        out[span] = native_alerts(local, selected, weights)
    return out


boot.alerts.compute = compact_alerts


def surface_history(d, gates):
    if not gates:
        return {}
    surface = ix.surface
    grid = surface.scan.open_grid()
    receipt, indexed = surface.read_index(d, ('offsets', 'slots'))
    require(receipt['stamp'] == surface.check(grid), 'P34 replay index identity')
    jobs = {job: i for i, job in enumerate(surface.scan.tasks(grid[2]))}

    @lru_cache(maxsize=4)
    def tile(job):
        return surface.scan.read(grid, job, ('u', 'state', 'line'))

    selected = {}
    bounds = grid[2]
    for gate in gates:
        key = ix.fc_scan.key(gate)
        z, t, u = (key[x] for x in ('risk', 't', 'u'))
        ui = int(np.searchsorted(bounds[surface.h.CP], u))
        ti = int(np.searchsorted(bounds[z], t))
        a = ui // surface.h.BATCH * surface.h.BATCH
        job = (z, a, min(a + surface.h.BATCH, len(bounds[surface.h.CP])))
        row = tile(job)
        at = np.flatnonzero((row['u'] == ui) & (row['state'] == ti))
        a, b = indexed['offsets'][jobs[job]:jobs[job] + 2]
        require(b - a == len(row['line']), 'P34 replay position span')
        selected[gate] = ix.fc_scan.positions(ix.fc_scan.PREVIOUS[row['line'][at]]), indexed['slots'][a + at]
    folder = ix.run_dir('surface-joint-' + d)
    record = ix.load(folder / 'accepted.json')
    old = record['spec']
    require(record['run'] == folder.name and record['config'] == hashfile(folder / 'config.json') and
            old['dataset'] == d and old['index'] == receipt['stamp'] and
            old['parents'][surface.tag(d)] == hashfile(ix.run_dir(surface.tag(d)) / 'accepted.json') and
            tuple(old['reference']) == ix.REF and tuple(old['columns']) == draw.FIELDS and
            old['bits'] == 'big, 2000 draws excluding observed', 'P34 paired design')
    return {gate: (flat, read_joint_tiles(folder, record, slots)) for gate, (flat, slots) in selected.items()}


def read_joint_tiles(folder, record, slots):
    """Authenticate only the historical joint tiles containing overlap points."""
    width = record['spec']['block']
    require(np.all(slots < record['unique']), 'legacy joint slot bounds')
    out = dict(counts=np.empty((len(slots), len(draw.FIELDS)), np.int16),
               against=np.empty((len(slots), ix.NREF), np.int16),
               mask=np.empty((len(slots), draw.REPS // 8), np.uint8))
    for a in np.unique(slots // width * width):
        base = folder / 'tiles' / f'{int(a):08d}'
        path = base / 'accepted.json'
        mark = ix.load(path)
        require(record['tiles'][str(a)] == hashfile(path) and mark['spec'] ==
                dict(stamp=ix.digest(record['spec']), first=int(a), stop=min(int(a) + width, record['unique'])),
                'signed P34 paired tile')
        take = np.flatnonzero((slots >= a) & (slots < a + width))
        for k, x in draw.reopen(base, {k: mark['files'][k] for k in OUTPUTS}).items():
            out[k][take] = x[slots[take] - a]
    return out


def crossing_history(d, gates):
    if not gates:
        return {}
    import axis_replay as legacy
    t, ex, _, _ = ix.fold.binding('P31')
    stamp = legacy.check('P31', t, ex, draw)
    _, indexed = legacy.reopen(t, d, stamp, draw, fields=('loc', 'slots', *OUTPUTS))
    loc = indexed['loc']
    rows = {}
    for gate in gates:
        axis, cut, u = ix.GATES[gate]
        name, source = ix.fc_scan.earlier(axis, u)
        signal = t.NAMES.index(name)
        state = np.searchsorted(source['joint'], cut)
        use = source['state'] == state
        lines = source['line'][use]
        a = np.searchsorted(loc[:, 0], signal, side='left')
        b = np.searchsorted(loc[:, 0], signal, side='right')
        selected = np.flatnonzero(loc[a:b, 2] == state) + a
        require(np.array_equal(lines, loc[selected, 1]), 'P31 paired overlap coordinates')
        slots = indexed['slots'][selected]
        flat = ix.fc_scan.positions(ix.fc_scan.LEGACY[lines])
        rows[gate] = flat, {k: indexed[k][slots] for k in OUTPUTS}
    return rows


def historical(d, gates):
    return {**surface_history(d, [g for g in gates if g < 72]),
            **crossing_history(d, [g for g in gates if g >= 72])}


def prior(d, verify):
    folder = ROOT / 'overlap' / d
    if not verify:
        folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        grid = ix.scan.open_grid()
        rec, where = ix.read_index(d, ('offsets', 'full', 'slots'), grid)
        joint_receipt, results = joint.read(d, OUTPUTS)
        require(joint_receipt['unique'] == rec['distinct'], 'cube paired overlap index count')
        history = historical(d, range(ix.GATE_COUNT))
        counts = []
        for gate, (flat, expected) in sorted(history.items()):
            a, b = where['offsets'][gate:gate + 2]
            cells = where['full'][a:b]
            q = np.searchsorted(cells, flat)
            require(np.all(q < len(cells)) and np.array_equal(cells[q], flat), 'cube old complete coverage')
            slots = where['slots'][a + q]
            require(all(np.array_equal(results[k][slots], expected[k]) for k in OUTPUTS),
                    f'cube historical paired equality {d} gate {gate}')
            counts.append(len(q))
        require(len(counts) == ix.GATE_COUNT, 'cube paired overlap gate coverage')
        old_tags = ['surface-joint-' + d, 'conditional-standardization-all-paired-' + d]
        tags = [ix.tag(d), joint.tag(d), *old_tags]
        proof = dict(dataset=d, stamp=rec['stamp'], paired=list(OUTPUTS), counts=counts,
                     P34=sum(counts[:72]), P31=sum(counts[72:]),
                     sources={name: hashfile(ix.run_dir(name) / 'accepted.json') for name in tags},
                     implementation=hashfile(__file__))
        draw.fixed(folder / 'accepted.json', proof, verify)
    print('accepted cube paired overlap', d, verify, proof['P34'], proof['P31'], flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('paired', 'joint', 'prior'))
    parser.add_argument('dataset', choices=DS)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and 1 <= args.workers <= 20, 'CPU-only E006 runtime')
    ix.install()
    if args.action == 'prior':
        prior(args.dataset, args.verify)
    else:
        with (ROOT / (args.action + '-' + args.dataset + '.lock')).open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            stage = boot if args.action == 'paired' else joint
            stage.run(args.dataset, args.workers, args.verify)
