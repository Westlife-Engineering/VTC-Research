"""P42 paired bootstrap, joint outcomes, and all registered P39 overlaps."""
from argparse import ArgumentParser
import fcntl
import os
import sys

import numpy as np

import mc_index as ix
import fc_replay as previous
from fc_inputs import ENDPOINT

sys.path.insert(0, str(ix.HERE.parent / 'tail_mixture'))
import tm_results as p39

DS, ROOT, draw, hashfile, require = ix.DS, ix.ROOT, ix.draw, ix.hashfile, ix.require
OUTPUTS = previous.OUTPUTS
P39_FIELDS = ('loc', 'offsets', 'risk_cuts', 'risk_cut_offsets', 'cp_levels')
P39_PROOFS = ('index', 'bootstrap', 'joint')


class IndexBinding(previous.IndexBinding):
    HERE = ix.P33
    ROOT = ROOT
    check = staticmethod(ix.check)
    read_index = staticmethod(ix.read_index)
    library = staticmethod(ix.library)
    tag = staticmethod(ix.tag)

    @property
    def TOTAL(self):
        return ix.total()


_paired = dict(vars(previous), __name__=__name__, ix=ix, ROOT=ROOT, IndexBinding=IndexBinding)
_base_bind = ix.bind(previous.bind, _paired)


def bind(stem, prefix):
    stage = _base_bind(stem, prefix)
    original = stage.spec

    def spec(d):
        design = original(d)
        design['mixture_cube'] = {k: hashfile(ix.HERE / k)
                                  for k in ('PLAN.md', 'mc_index.py', 'mc_replay.py', 'test_mc_index.py',
                                            'mc_scan.py', 'mc_run.py')}
        return design

    stage.spec = spec
    return stage


boot = bind('te_bootstrap', 'mixture-cube-bootstrap-')
boot.alerts = ix.private_stage('te_alarms')
boot.alerts.g = ix
boot.precision = ix.private_stage('te_precision')
joint = bind('te_joint', 'mixture-cube-joint-')
joint.boot = boot
_paired['native_alerts'] = boot.alerts.compute
compact_alerts = ix.bind(previous.compact_alerts, _paired)
boot.alerts.compute = compact_alerts


def p39_summary():
    receipt, data = p39.read(P39_FIELDS)
    settings = receipt['settings']
    count = receipt['summary'][ix.TARGET]
    require(receipt['mode'] == 'paired' and tuple(settings['risks']) == p39.t.RISK
            and tuple(settings['cp_labels']) == p39.t.LEVELS and tuple(settings['references']) == ix.REF
            and tuple(settings['paired_fields']) == draw.FIELDS and settings['draws'] == draw.REPS
            and settings['actions'] == p39.t.h.labels() and np.array_equal(data['cp_levels'], p39.t.LEVELS)
            and data['loc'].shape == (count, 5) and data['loc'].dtype == np.uint16
            and data['offsets'].shape == data['risk_cut_offsets'].shape == (len(p39.t.RISK) + 1,)
            and data['offsets'][0] == 0 and data['offsets'][-1] == count
            and np.all(np.diff(data['offsets']) >= 0)
            and data['risk_cut_offsets'][0] == 0 and data['risk_cut_offsets'][-1] == len(data['risk_cuts'])
            and np.all(np.diff(data['risk_cut_offsets']) > 0), 'signed P39 mixture coordinates')
    source = ix.run_dir(p39.t.TAG) / 'accepted.json'
    require(receipt['sources']['P39_scan'] == dict(path=str(source.relative_to(ix.R)), sha256=hashfile(source)),
            'P39 native coordinates bind accepted scan')
    return receipt, data


def find_overlap(data, risk, cp, cut, actions, width):
    """Locate all prior directions complete at the risk interval containing the new threshold."""
    a, b = data['risk_cut_offsets'][risk:risk + 2]
    axis = data['risk_cuts'][a:b]
    require(p39.ordered_axis(axis) and np.isfinite(cut), 'P39 risk threshold axis')
    state = int(np.searchsorted(axis, cut, side='left'))
    a, b = data['offsets'][risk:risk + 2]
    loc = data['loc']
    cell = risk * width + cp
    left = a + np.searchsorted(loc[a:b, 0], cell, side='left')
    right = a + np.searchsorted(loc[a:b, 0], cell, side='right')
    selected = left + np.flatnonzero(loc[left:right, 2] == state)
    lines = loc[selected, 1]
    require(np.all(lines < len(actions)) and np.all(lines[1:] > lines[:-1]), 'P39 complete action order')
    order = np.argsort(actions[lines])
    return actions[lines][order], selected[order]


def p39_actions():
    legacy = np.array([[ENDPOINT[key] for key in triple] for triple in p39.t.TRIPLES], dtype=np.uint16)
    require(np.array_equal(legacy, ix.mc_scan.PREVIOUS), 'registered P39 action alignment')
    actions = ix.mc_scan.positions(legacy).astype(np.uint32)
    require(len(np.unique(actions)) == len(actions) == 8, 'P39 overlap action inventory')
    return actions


def p39_positions(data, gates):
    actions = p39_actions()
    selected = {}
    for gate in gates:
        key = ix.mc_scan.key(gate)
        risk, cut, cp = ix.GATES[gate]
        require(key == dict(gate=gate, risk=ix.RISKS[risk], t=cut, u=cp, cp='CP31'),
                'P42 registered gate meaning')
        selected[gate] = find_overlap(data, p39.ix.RISK_ID[key['risk']], p39.t.LEVELS.index(cp),
                                      cut, actions, p39.t.WIDTH)
    return selected


def read_old_outcomes(old, slots):
    require(slots.ndim == 1 and slots.dtype == np.uint32 and np.all(slots < old.size),
            'P39 joint slot bounds')
    out = dict(counts=np.empty((len(slots), len(draw.FIELDS)), np.int16),
               against=np.empty((len(slots), ix.NREF), np.int16),
               mask=np.empty((len(slots), draw.REPS // 8), np.uint8))
    first = slots // old.width * old.width
    for a in np.unique(first):
        keep = np.flatnonzero(first == a)
        tile = old.tile(int(a))
        for key in OUTPUTS:
            out[key][keep] = tile[key][slots[keep] - a]
    return out


def historical(d, gates, summary=None):
    if summary is None:
        summary = p39_summary()
    receipt, data = summary
    located = p39_positions(data, gates)
    indexed, arrays = p39.ix.read_index(d, ('offsets', 'slots'))
    require(np.array_equal(arrays['offsets'], data['offsets']) and
            arrays['slots'].shape == (len(data['loc']),), 'P39 joint position alignment')
    tags = (p39.ix.tag(d), p39.tm_replay.boot.tag(d), p39.tm_replay.joint.tag(d))
    for stage, tag in zip(P39_PROOFS, tags, strict=True):
        source = ix.run_dir(tag) / 'accepted.json'
        require(receipt['sources'][stage + ':' + d] ==
                dict(path=str(source.relative_to(ix.R)), sha256=hashfile(source)), 'P39 signed ' + stage)
    old = p39.Joint(p39.tm_replay.joint, d, indexed, p39.tm_replay, indexed['distinct'])
    coordinates = [value[1] for value in located.values()]
    slots = arrays['slots'][np.concatenate(coordinates)] if coordinates else np.empty(0, np.uint32)
    outcomes = read_old_outcomes(old, slots)
    records = {}
    a = 0
    for gate, (flat, positions) in located.items():
        b = a + len(positions)
        records[gate] = flat, {k: outcomes[k][a:b] for k in OUTPUTS}
        a = b
    return records


def exact_coverage(cells, actions, expected):
    actual = np.intersect1d(cells, actions, assume_unique=True)
    require(np.array_equal(actual, expected), 'P42 complete coverage of the eight P39 directions')
    return np.searchsorted(cells, expected)


def prior(d, verify):
    folder = ROOT / 'overlap' / d
    if not verify:
        folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        grid = ix.scan.open_grid()
        rec, where = ix.read_index(d, ('offsets', 'full', 'slots'), grid)
        joint_receipt, results = joint.read(d, OUTPUTS)
        require(joint_receipt['unique'] == rec['distinct'], 'P42 paired overlap index count')
        history = historical(d, range(ix.GATE_COUNT))
        actions = p39_actions()
        counts = []
        for gate, (flat, expected) in sorted(history.items()):
            a, b = where['offsets'][gate:gate + 2]
            cells = where['full'][a:b]
            local = exact_coverage(cells, actions, flat)
            slots = where['slots'][a + local]
            require(all(np.array_equal(results[k][slots], expected[k]) for k in OUTPUTS),
                    f'P42 P39 paired equality {d} gate {gate}')
            counts.append(len(local))
        require(len(counts) == ix.GATE_COUNT, 'P42 paired overlap gate coverage')
        tags = [ix.tag(d), joint.tag(d), p39.ix.tag(d), p39.tm_replay.joint.tag(d)]
        proof = dict(dataset=d, stamp=rec['stamp'], paired=list(OUTPUTS), counts=counts, P39=sum(counts),
                     P39_summary=hashfile(p39.DEST / 'accepted.json'),
                     sources={name: hashfile(ix.run_dir(name) / 'accepted.json') for name in tags},
                     implementation=hashfile(__file__), prior_reader=hashfile(p39.__file__))
        draw.fixed(folder / 'accepted.json', proof, verify)
    print('accepted P42 paired overlap', d, verify, proof['P39'], flush=True)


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
