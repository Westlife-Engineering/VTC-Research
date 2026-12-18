"""P54 paired product replay and signed overlap with P52."""
import fcntl

import numpy as np

import kb_grid as u
import kb_index as ix
import kb_probe as probe
import cc_index as old_index
import cc_replay as previous
from kb_index import DS, HERE, P33, REF, ROOT, bind, draw, hashfile, require

FIELDS, COORDINATES = previous.FIELDS, previous.COORDINATES
SOURCES = ('PLAN.md', 'kb_grid.py', 'kb_run.py', 'kb_probe.py', 'kb_index.py', 'kb_points.py',
           'kb_replay.py', '../coverage_choice/cc_index.py', '../coverage_choice/cc_replay.py',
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
            and (draw.REPS, draw.DRAWS) == (2000, 2001), 'P54 paired draw definition')
    stage.g = IndexBinding()
    stage.ROOT = ROOT
    stage.AUTH = u.AUTH
    stage.allocate = ix.allocate
    stage.tag = lambda dataset: f'{u.TAG}-{prefix}-{dataset}'
    original = stage.spec

    def spec(dataset):
        design = original(dataset)
        design['prefix_boundary'] = {name: hashfile(HERE / name) for name in SOURCES}
        return design

    stage.spec = spec
    return stage


boot = bind_stage('te_bootstrap', 'bootstrap')
boot.alerts = ix.private_stage('te_alarms')
boot.alerts.g = ix
boot.precision = ix.private_stage('te_precision')
joint = bind_stage('te_joint', 'joint')
joint.boot = boot


def point_at(row, mask, line, state):
    """Look up a complete position by coordinates in its signed tile."""
    lane = lane_positions(row, mask, line)
    states = row['state'][lane]
    at = int(np.searchsorted(states, state))
    return lane.start + at if at < len(states) and states[at] == state else None


def history_mapping(grid, offsets, older, historical):
    """Match all shared coordinates and preserve each signed P52 occurrence."""
    jobs, old_jobs = ix.scan.tasks(), old_index.scan.tasks()
    check_offsets(offsets, jobs, ix.total(grid))
    check_offsets(historical['offsets'], old_jobs, len(historical['slots']))
    old_ids = {job[0]: i for i, job in enumerate(old_jobs)}
    require(tuple(job[0] for job in jobs) == ix.RISK and len(old_ids) == len(old_jobs),
            'P54 P52 signed risk order')
    archive = {}
    left, right, cases, gates = [], [], [], 0
    for j, job in enumerate(jobs):
        key, begin, stop = job
        matches = probe.overlaps(key)
        if not matches:
            continue
        now = ix.scan.read(grid, job, COORDINATES)
        a, b = map(int, offsets[j:j + 2])
        require((begin, stop) == (0, u.WIDTH) and b - a == len(now['state']),
                f'P54 signed position coverage {key}')
        gates += len(matches)
        for line, h, risk, old_mask, old_line, old_state in matches:
            require(0 <= line < len(ix.ACTIONS) and 0 <= h < u.STATE_COUNT
                    and risk in old_ids and 0 <= old_mask < old_index.u.WIDTH
                    and 0 <= old_line < len(old_index.ACTIONS)
                    and 0 <= old_state < old_index.u.STATE_COUNT, 'P54 P52 overlap coordinate bounds')
            if risk not in archive:
                i = old_ids[risk]
                old_job = old_jobs[i]
                row = old_index.scan.read(older, old_job, COORDINATES)
                c, d = map(int, historical['offsets'][i:i + 2])
                require(old_job[1:] == (0, old_index.u.WIDTH) and d - c == len(row['state']),
                        f'P52 signed position coverage {risk}')
                archive[risk] = row, c
            before, c = archive[risk]
            current = point_at(now, 0, line, h)
            old = point_at(before, old_mask, old_line, old_state)
            require((current is None) == (old is None),
                    f'P54 P52 complete support {key}/{line}/{h} {risk}/{old_mask}/{old_line}/{old_state}')
            if current is not None:
                left.append(a + current)
                right.append(c + old)
                cases.append([key, int(line), int(h), risk, int(old_mask), int(old_line), int(old_state)])
    require(gates > 0, 'P54 P52 shared gate coverage')
    return np.asarray(left, np.uint32), np.asarray(right, np.uint32), cases, gates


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
        require(checked == record and ix.STATIC == old_index.STATIC, 'P54 index identity and static labels')
        library = ix.library(dataset, grid, signals=False)
        old_library = old_index.library(dataset, older, signals=False)
        products = score_alignment(record, library, dataset)
        before = score_alignment(old_record, old_library, dataset)
        for part, earlier in zip(library[:2], old_library[:2], strict=True):
            require(part.samples == earlier.samples and np.array_equal(part.labels, earlier.labels),
                    f'P54 P52 scorer rows {dataset}')
        a, b, cases, gates = history_mapping(grid, current['offsets'], older, old)
        signed = JointEvidence(dataset, u.TAG, ix.tag(dataset), record)
        historical = JointEvidence(dataset, old_index.u.TAG, old_index.tag(dataset), old_record)
        compare_books(current, old, products, before, a, b, f'P54 P52 {dataset}')
        compare_static(current, old, products, before, dataset)
        same_joint(signed.read(current['slots'][a]), historical.read(old['slots'][b]), f'P54 P52 {dataset}')
        paths = dict(P54_scan=grid[0] / 'accepted.json', P54_joint=signed.path,
                     P54_index=receipt(ix.tag(dataset)), P52_scan=older[0] / 'accepted.json',
                     P52_joint=historical.path, P52_index=receipt(old_index.tag(dataset)))
        proof = dict(dataset=dataset, stamp=record['stamp'], controls=list(REF), static=list(ix.STATIC),
                     fields=list(FIELDS), counts={'P52': len(a)}, shared_gate_positions=gates,
                     distinct_P54_positions=len(np.unique(a)), distinct_P52_positions=len(np.unique(b)),
                     cases=cases, archive=archive_stamp, sources={key: hashfile(path) for key, path in paths.items()},
                     implementation={name: hashfile(HERE / name) for name in (*SOURCES,
                         '../coverage_choice/cc_run.py', '../../verification/archived.py')})
        draw.fixed(folder / 'accepted.json', proof, verify)
    print('accepted P54 paired overlap', dataset, verify, proof['counts'], gates, flush=True)


if __name__ == '__main__':
    scope = dict(vars(previous), __doc__=__doc__, ix=ix, ROOT=ROOT, DS=DS, boot=boot, joint=joint, prior=prior)
    bind(previous.main, scope)()
