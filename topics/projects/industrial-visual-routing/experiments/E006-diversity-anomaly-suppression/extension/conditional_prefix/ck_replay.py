"""Recalibrate every P59 score vector on the paired draws and verify signed overlaps."""
import fcntl

import numpy as np

import ck_grid as u
import ck_index as ix
import ck_probe as probe
import cc_replay as previous
import compact_draws
from ck_index import DS, HERE, P33, REF, ROOT, bind, draw, hashfile, require

FIELDS, COORDINATES = previous.FIELDS, previous.COORDINATES
SOURCES = ('PLAN.md', 'ck_grid.py', 'ck_run.py', 'ck_probe.py', 'ck_index.py', 'ck_points.py',
           'ck_replay.py', '../operations/compact_draws.py', '../coverage_choice/cc_replay.py',
           '../dual_scale/du_replay.py', '../upper_action/ua_replay.py')
JointEvidence, compare_books, same_joint = previous.JointEvidence, previous.compare_books, previous.same_joint
check_offsets, lane_positions = previous.check_offsets, previous.lane_positions
receipt, native_fields = previous.receipt, previous.native_fields
score_alignment = previous.previous.score_alignment
HISTORIES = probe.HISTORIES


class IndexBinding(previous.IndexBinding):
    HERE = P33
    ROOT = ROOT
    check = staticmethod(ix.check)
    read_index = staticmethod(ix.read_index)
    tag = staticmethod(ix.tag)

    @staticmethod
    def library(dataset):
        return ix.library(dataset, signals=False)

    @property
    def TOTAL(self):
        return ix.total()


def bind_stage(stem, prefix):
    stage = ix.private_stage(stem)
    require(tuple(stage.REF) == REF and tuple(stage.DS) == tuple(DS) and stage.draw is draw
            and (draw.REPS, draw.DRAWS) == (2000, 2001), 'P59 paired draw definition')
    stage.g = IndexBinding()
    stage.ROOT = ROOT
    stage.AUTH = u.AUTH
    stage.allocate = ix.allocate
    stage.tag = lambda dataset: f'{u.TAG}-{prefix}-{dataset}'
    original = stage.spec

    def spec(dataset):
        design = original(dataset)
        design['conditional_prefix'] = {name: hashfile(HERE / name) for name in SOURCES}
        return design

    stage.spec = spec
    return stage


boot = bind_stage('te_bootstrap', 'bootstrap')
boot.alerts = ix.private_stage('te_alarms')
boot.alerts.g = ix
boot.precision = ix.private_stage('te_precision')
joint = bind_stage('te_joint', 'joint')
joint.boot = boot
compact_draws.install(boot)


def point_at(row, mask, line, state):
    """Locate a complete position by coordinates in a checked archive tile."""
    lane = lane_positions(row, mask, line)
    states = row['state'][lane]
    at = int(np.searchsorted(states, state))
    return lane.start + at if at < len(states) and states[at] == state else None


def history_mapping(source, grid, offsets, older, historical):
    """Match both directions of support and retain each complete P59 occurrence."""
    index = HISTORIES[source]
    jobs, old_jobs = ix.scan.tasks(), index.scan.tasks()
    check_offsets(offsets, jobs, ix.total(grid))
    check_offsets(historical['offsets'], old_jobs, len(historical['slots']))
    old_ids = {job[0]: i for i, job in enumerate(old_jobs)}
    require(tuple(jobs) == tuple((key, 0, u.WIDTH) for key in ix.RISK)
            and tuple(old_jobs) == tuple((risk, 0, index.u.WIDTH) for risk in index.RISK),
            f'P59 {source} signed tile order')
    archive = {}
    left, right, cases, attempts = [], [], [], 0
    for i, job in enumerate(jobs):
        key = job[0]
        gates = probe.overlaps(key)[source]
        if not gates:
            continue
        now = ix.scan.read(grid, job, COORDINATES)
        start, end = map(int, offsets[i:i+2])
        require(end - start == len(now['state']), f'P59 signed position coverage {key}')
        attempts += len(gates)
        for gate in gates:
            require(0 <= gate.line < len(ix.ACTIONS) and 0 <= gate.state < u.STATE_COUNT
                    and gate.risk in old_ids and 0 <= gate.mask < index.u.WIDTH
                    and 0 <= gate.old_line < len(index.ACTIONS), f'P59 {source} gate bounds')
            if gate.risk not in archive:
                j = old_ids[gate.risk]
                row = index.scan.read(older, old_jobs[j], COORDINATES)
                a, b = map(int, historical['offsets'][j:j+2])
                require(b - a == len(row['state']), f'P59 {source} signed position coverage {gate.risk}')
                archive[gate.risk] = row, a
            before, old_start = archive[gate.risk]
            state = probe.historical_state(source, gate, older[2])
            a = point_at(now, 0, gate.line, gate.state)
            b = point_at(before, gate.mask, gate.old_line, state)
            require((a is None) == (b is None), f'P59 {source} complete support {key} {gate}')
            if a is not None:
                left.append(start + a)
                right.append(old_start + b)
                cases.append([key, *gate, state])
    require(attempts > 0, f'P59 {source} shared gate coverage')
    return np.asarray(left, np.uint32), np.asarray(right, np.uint32), cases, attempts


def compare_static(current, old, products, before, scope):
    for j, (part, historical) in enumerate(zip(products, before, strict=True)):
        name = f'code{j:02d}'
        a = part.recover(current[name][current['static'][j]])
        b = historical.recover(old[name][old['static'][j]])
        require(u.mixture.same_bits(a, b), f'{scope} {part.category} static FP64 scores')


def compare_history(dataset, source, grid, current, library, products, signed, older, index, files):
    record, old = index.read_index(dataset, files)
    old_library = index.library(dataset, older, signals=False)
    before = score_alignment(record, old_library, dataset)
    require(ix.STATIC == index.STATIC, f'P59 {source} static labels')
    for part, earlier in zip(library[:2], old_library[:2], strict=True):
        require(part.samples == earlier.samples and np.array_equal(part.labels, earlier.labels),
                f'P59 {source} {dataset} scorer rows')
    a, b, cases, attempts = history_mapping(source, grid, current['offsets'], older, old)
    historical = JointEvidence(dataset, index.u.TAG, index.tag(dataset), record)
    scope = f'P59 {source} {dataset}'
    compare_books(current, old, products, before, a, b, scope)
    compare_static(current, old, products, before, scope)
    same_joint(signed.read(current['slots'][a]), historical.read(old['slots'][b]), scope)
    paths = dict(scan=older[0] / 'accepted.json', joint=historical.path,
                 bootstrap=receipt(index.u.TAG + '-bootstrap-' + dataset),
                 index=receipt(index.tag(dataset)))
    return dict(points=len(cases), gate_positions=attempts, distinct_P59=len(np.unique(a)),
                distinct_historical=len(np.unique(b)), cases=cases,
                sources={key: hashfile(path) for key, path in paths.items()})


def prior(dataset, verify):
    archive = u.verify_archive()
    folder = ROOT / 'overlap' / dataset
    if not verify:
        folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        grid, older = ix.scan.open_grid(), probe.signed_grids()
        record, _ = ix.read_index(dataset, ())
        fields = ('index', 'offsets', 'slots', 'static',
                  *(f'code{i:02d}' for i in range(len(record['categories']))))
        checked, current = ix.read_index(dataset, fields)
        require(checked == record, 'P59 index receipt')
        library = ix.library(dataset, grid, signals=False)
        products = score_alignment(record, library, dataset)
        signed = JointEvidence(dataset, u.TAG, ix.tag(dataset), record)
        histories = {source: compare_history(dataset, source, grid, current, library, products, signed,
                                             older[source], index, fields)
                     for source, index in HISTORIES.items()}
        counts = {source: item['points'] for source, item in histories.items()}
        paths = dict(scan=grid[0] / 'accepted.json', joint=signed.path,
                     bootstrap=receipt(boot.tag(dataset)), index=receipt(ix.tag(dataset)))
        sources = (*SOURCES, '../policy_range/pr_index.py', '../policy_range/pr_run.py',
                   '../joint_switch/js_index.py', '../joint_switch/js_run.py', '../../verification/archived.py')
        proof = dict(dataset=dataset, stamp=record['stamp'], controls=list(REF), static=list(ix.STATIC),
                     fields=list(FIELDS), counts=counts, histories=histories, archive=archive,
                     sources={key: hashfile(path) for key, path in paths.items()},
                     implementation={name: hashfile(HERE / name) for name in sources})
        draw.fixed(folder / 'accepted.json', proof, verify)
    print('accepted P59 paired overlap', dataset, verify, counts, flush=True)


if __name__ == '__main__':
    scope = dict(vars(previous), __doc__=__doc__, ix=ix, ROOT=ROOT, DS=DS, boot=boot, joint=joint, prior=prior)
    bind(previous.main, scope)()
