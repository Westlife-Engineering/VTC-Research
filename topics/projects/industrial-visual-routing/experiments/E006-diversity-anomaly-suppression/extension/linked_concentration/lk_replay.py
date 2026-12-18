"""P58 paired product replay and signed overlap with P53."""
import fcntl

import numpy as np

import lk_grid as u
import lk_index as ix
import lk_probe as probe
import ns_index as old_index
import compact_draws
import cc_replay as previous
from lk_index import DS, HERE, P33, REF, ROOT, bind, draw, hashfile, require

FIELDS, COORDINATES = previous.FIELDS, previous.COORDINATES
SOURCES = ('PLAN.md', 'lk_grid.py', 'lk_run.py', 'lk_probe.py', 'lk_index.py', 'lk_points.py',
           'lk_replay.py', '../operations/compact_draws.py', '../normal_switch/ns_index.py', '../coverage_choice/cc_index.py', '../coverage_choice/cc_replay.py',
           '../dual_scale/du_replay.py', '../upper_action/ua_replay.py')
JointEvidence, compare_books, same_joint = previous.JointEvidence, previous.compare_books, previous.same_joint
check_offsets, lane_positions = previous.check_offsets, previous.lane_positions
compare_static, receipt, native_fields = previous.compare_static, previous.receipt, previous.native_fields
score_alignment = previous.previous.score_alignment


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
            and (draw.REPS, draw.DRAWS) == (2000, 2001), 'P58 paired draw definition')
    stage.g = IndexBinding()
    stage.ROOT = ROOT
    stage.AUTH = u.AUTH
    stage.allocate = ix.allocate
    stage.tag = lambda dataset: f'{u.TAG}-{prefix}-{dataset}'
    original = stage.spec

    def spec(dataset):
        design = original(dataset)
        design['linked_concentration'] = {name: hashfile(HERE / name) for name in SOURCES}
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
    """Look up a complete position by coordinates in its signed tile."""
    lane = lane_positions(row, mask, line)
    states = row['state'][lane]
    at = int(np.searchsorted(states, state))
    return lane.start + at if at < len(states) and states[at] == state else None


def history_mapping(grid, offsets, older, historical):
    """Match all fixed-upper shared coordinates and retain repeated occurrences."""
    jobs, old_jobs = ix.scan.tasks(), old_index.scan.tasks()
    check_offsets(offsets, jobs, ix.total(grid))
    check_offsets(historical['offsets'], old_jobs, len(historical['slots']))
    old_ids = {job[0]: i for i, job in enumerate(old_jobs)}
    require(jobs == [(ix.RISK[0], 0, u.WIDTH)] and len(old_ids) == len(old_jobs),
            'P58 P53 signed risk order')
    key = ix.RISK[0]
    matches = probe.overlaps(key)
    now = ix.scan.read(grid, jobs[0], COORDINATES)
    a, b = map(int, offsets)
    require(a == 0 and b == len(now['state']), 'P58 signed position coverage')
    axis = grid[2][key]
    left, right, cases = [], [], []
    previous_signal = None
    for item in matches:
        line, cut, risk = item.line, item.cut, item.signal
        old_mask, old_line, old_state = item.old_mask, item.old_line, item.old_state
        state = probe.state_at(axis, cut)
        require(0 <= line < len(ix.ACTIONS) and 0 <= state < u.STATE_COUNT
                and risk in old_ids and 0 <= old_mask < old_index.u.WIDTH
                and 0 <= old_line < len(old_index.ACTIONS)
                and 0 <= old_state < old_index.u.STATE_COUNT, 'P58 P53 overlap coordinate bounds')
        if risk != previous_signal:
            previous_signal = risk
            i = old_ids[risk]
            old_job = old_jobs[i]
            before = old_index.scan.read(older, old_job, COORDINATES)
            c, d = map(int, historical['offsets'][i:i + 2])
            require(old_job[1:] == (0, old_index.u.WIDTH) and d - c == len(before['state']),
                    f'P53 signed position coverage {risk}')
        current = point_at(now, 0, line, state)
        old = point_at(before, old_mask, old_line, old_state)
        require((current is None) == (old is None),
                f'P58 P53 complete support {line}/{state} {risk}/{old_mask}/{old_line}/{old_state}')
        if current is not None:
            left.append(current)
            right.append(c + old)
            cases.append([key, line, state, cut, risk, old_mask, old_line, old_state])
    require(len(matches) > 0, 'P58 P53 shared gate coverage')
    return np.asarray(left, np.uint32), np.asarray(right, np.uint32), cases, len(matches)


def prior(dataset, verify):
    archive_stamp = old_index.u.verify_archive()
    folder = ROOT / 'overlap' / dataset
    if not verify:
        folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        grid, older = ix.scan.open_grid(), old_index.scan.open_grid()
        record, _ = ix.read_index(dataset, ())
        fields = ('index', 'offsets', 'slots', 'static',
                  *(f'code{i:02d}' for i in range(len(record['categories']))))
        checked, current = ix.read_index(dataset, fields)
        old_record, old = old_index.read_index(dataset, fields)
        require(checked == record and ix.STATIC == old_index.STATIC, 'P58 index identity and static labels')
        library = ix.library(dataset, grid, signals=False)
        old_library = old_index.library(dataset, older, signals=False)
        products = score_alignment(record, library, dataset)
        before = score_alignment(old_record, old_library, dataset)
        for part, earlier in zip(library[:2], old_library[:2], strict=True):
            require(part.samples == earlier.samples and np.array_equal(part.labels, earlier.labels),
                    f'P58 P53 scorer rows {dataset}')
        a, b, cases, gates = history_mapping(grid, current['offsets'], older, old)
        signed = JointEvidence(dataset, u.TAG, ix.tag(dataset), record)
        historical = JointEvidence(dataset, old_index.u.TAG, old_index.tag(dataset), old_record)
        compare_books(current, old, products, before, a, b, f'P58 P53 {dataset}')
        compare_static(current, old, products, before, dataset)
        same_joint(signed.read(current['slots'][a]), historical.read(old['slots'][b]), f'P58 P53 {dataset}')
        paths = dict(P58_scan=grid[0] / 'accepted.json', P58_joint=signed.path,
                     P58_index=receipt(ix.tag(dataset)), P53_scan=older[0] / 'accepted.json',
                     P53_joint=historical.path, P53_index=receipt(old_index.tag(dataset)))
        proof = dict(dataset=dataset, stamp=record['stamp'], controls=list(REF), static=list(ix.STATIC),
                     fields=list(FIELDS), counts={'P53': len(a)}, shared_gate_positions=gates,
                     distinct_P58_positions=len(np.unique(a)), distinct_P53_positions=len(np.unique(b)),
                     cases=cases, archive=archive_stamp, sources={key: hashfile(path) for key, path in paths.items()},
                     implementation={name: hashfile(HERE / name) for name in (*SOURCES,
                         '../coverage_choice/cc_run.py', '../../verification/archived.py')})
        draw.fixed(folder / 'accepted.json', proof, verify)
    print('accepted P58 paired overlap', dataset, verify, proof['counts'], gates, flush=True)


if __name__ == '__main__':
    scope = dict(vars(previous), __doc__=__doc__, ix=ix, ROOT=ROOT, DS=DS, boot=boot, joint=joint, prior=prior)
    bind(previous.main, scope)()
