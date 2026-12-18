"""P62 compact paired replay and exact signed overlap with P57."""
import fcntl
import os
import sys

import numpy as np

import tp_grid as u
import tp_index as ix
import pkb_index as p57
import pkb_replay as previous
from tp_index import DS, HERE, P33, REF, ROOT, bind, draw, hashfile, require

FIELDS, COORDINATES = previous.FIELDS, previous.COORDINATES
SOURCES = ('PLAN.md', 'tp_grid.py', 'tp_run.py', 'tp_index.py', 'tp_points.py', 'tp_replay.py',
           '../peak_balance/pkb_replay.py', '../peak_balance/pkb_run.py', '../peak_balance/pkb_index.py',
           '../operations/compact_draws.py', '../coverage_choice/cc_replay.py',
           '../dual_scale/du_replay.py', '../upper_action/ua_replay.py',
           '../../verification/archived.py')
HISTORIES = {'P57': p57}
PRIOR_COUNT = {'P57': 15}
OLD_LEVELS = u.HISTORY_MASKS
SHARED_ACTION = tuple(dict.fromkeys(arm for row in u.TRIPLES for arm in row))
JointEvidence, compare_books, same_joint = previous.JointEvidence, previous.compare_books, previous.same_joint
check_offsets, lane_positions = previous.check_offsets, previous.lane_positions
compare_static, receipt, native_fields = previous.compare_static, previous.receipt, previous.native_fields
exact_fp64, score_alignment = previous.exact_fp64, previous.score_alignment
compare_joint = previous.compare_joint

import compact_draws


class IndexBinding(previous.IndexBinding):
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


_stage_binding = bind(previous._stage_binding, dict(previous._stage_binding.__globals__,
                                                    ix=ix, u=u, HERE=HERE, ROOT=ROOT, SOURCES=SOURCES,
                                                    IndexBinding=IndexBinding))


def bind_stage(stem, prefix):
    stage = _stage_binding(stem, prefix)
    inherited = stage.spec

    def spec(dataset):
        design = inherited(dataset)
        design['third_peak'] = design.pop('coverage_choice')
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


def common_levels(predecessor):
    present, older = np.asarray(u.CP31), np.asarray(predecessor.CP31)
    require(present.shape == (u.WIDTH,) and u.WIDTH == len(OLD_LEVELS)
            and exact_fp64(present, older[list(OLD_LEVELS)])
            and all(u.TRIPLES[new] == predecessor.TRIPLES[old] for new, old in u.HISTORY_LINES),
            'P62 shared P57 CP31 cuts and actions')
    return tuple((i, old, float(present[i])) for i, old in enumerate(OLD_LEVELS))


input_routes = bind(previous.input_routes, dict(vars(previous), u=u, OLD_LEVELS=OLD_LEVELS))


def lane_pair(now, before, level, old_level, line, old_line, lines, states, fields, scope):
    """Compare all mapped decision words and all complete native readings."""
    decisions = previous.previous.decisions
    current = decisions(now, level, line, states, len(states), len(u.TRIPLES))
    earlier = decisions(before, old_level, old_line, states, len(states), lines)
    require(all(np.array_equal(a, b) for a, b in zip(current, earlier, strict=True)),
            'P62 historical decisions and conditions ' + scope)
    left = lane_positions(now, level, line)
    right = lane_positions(before, old_level, old_line)
    complete = now['state'][left]
    require(np.array_equal(complete, before['state'][right])
            and np.all(complete[1:] > complete[:-1]), 'P62 historical complete coordinates ' + scope)
    require(all(np.array_equal(now[key][left], before[key][right])
                for key in (fields[0], 'drop_fp', 'drop_both')), 'P62 historical counts and deletion flags ' + scope)
    require(all(exact_fp64(now[key][left], before[key][right]) for key in fields[1:]),
            'P62 historical ranks and margins ' + scope)
    return left, right


def history_mapping(dataset, source, archive, grid, offsets, older, historical):
    jobs, old_jobs = ix.scan.tasks(), archive.scan.tasks()
    check_offsets(offsets, jobs, ix.total(grid))
    check_offsets(historical['offsets'], old_jobs, len(historical['slots']))
    predecessor = archive.u
    require(tuple(jobs) == tuple((key, 0, u.WIDTH) for key in ix.RISK)
            and tuple(old_jobs) == tuple((key, 0, predecessor.WIDTH) for key in predecessor.RISK)
            and set(u.PRIORS) <= set(ix.RISK) and len(u.PRIORS) == PRIOR_COUNT[source]
            and u.STATE_COUNT == predecessor.STATE_COUNT == 16400, f'P62 {source} risk scope')
    levels = common_levels(predecessor)
    fields = native_fields(dataset)
    request = (*COORDINATES, 'change', 'conditions', 'decisions', 'drop_fp', 'drop_both', *fields)
    states = np.arange(u.STATE_COUNT, dtype=np.int64)
    old_positions = {job[0]: k for k, job in enumerate(old_jobs)}

    pairs, cases = [], []
    samples = 0
    for j, job in enumerate(jobs):
        risk = job[0]
        if risk not in u.PRIORS:
            continue
        stage, old_risk = u.PRIORS[risk]
        require(stage == source and old_risk in old_positions, f'P62 {source} unknown historical axis {old_risk}')
        native, earlier = grid[2][risk], older[2][old_risk]
        require(native.shape == states.shape and exact_fp64(native, earlier)
                and np.isposinf(native[-1]) and np.isfinite(native[:-1]).all()
                and np.all(native[1:] > native[:-1]), f'P62 {source} native axis {risk}/{old_risk}')
        samples += input_routes(dataset, source, risk, old_risk, grid[2], older[2])
        now = ix.scan.read(grid, job, request)
        k = old_positions[old_risk]
        before = archive.scan.read(older, old_jobs[k], request)
        old_start, old_stop = map(int, historical['offsets'][k:k + 2])
        start, stop = map(int, offsets[j:j + 2])
        require(stop - start == len(now['state']) and old_stop - old_start == len(before['state']),
                f'P62 signed index coverage {risk}/{old_risk}')
        for level, old_level, cut in levels:
            for line, old_line in u.HISTORY_LINES:
                scope = f'{source} {risk}/{old_risk} CP31={cut} line={line}/{old_line}'
                left, right = lane_pair(now, before, level, old_level, line, old_line,
                                        len(predecessor.TRIPLES), states, fields, scope)
                pairs.append((np.arange(start + left.start, start + left.stop, dtype=np.uint32),
                              np.arange(old_start + right.start, old_start + right.stop, dtype=np.uint32)))
                cases.append(dict(risk=risk, old_risk=old_risk, cp=cut, cp_index=level, old_cp_index=old_level,
                                  line=line, old_line=old_line, points=right.stop - right.start))
    left, right = (np.concatenate(group) for group in zip(*pairs, strict=True))
    require(len(cases) == PRIOR_COUNT[source] * u.WIDTH * len(u.HISTORY_LINES)
            and np.all(left[1:] > left[:-1]) and len(np.unique(right)) == len(right),
            f'P62 {source} one-to-one complete overlap coverage')
    return left, right, cases, samples


_history = dict(vars(previous), u=u, ix=ix, history_mapping=history_mapping, SHARED_ACTION=SHARED_ACTION)
compare_endpoints = _history['compare_endpoints'] = bind(previous.compare_endpoints, _history)
compare_history = bind(previous.compare_history, _history)


def prior(dataset, verify):
    archive_stamp = u.verify_archive()
    folder = ROOT / 'overlap' / dataset
    if not verify:
        folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        grid = ix.scan.open_grid()
        record, _ = ix.read_index(dataset, ())
        files = ('index', 'offsets', 'slots', 'static', *(f'code{i:02d}' for i in range(len(record['categories']))))
        checked, current = ix.read_index(dataset, files)
        require(checked == record, 'P62 signed index identity')
        library = ix.library(dataset, grid, signals=False)
        products = score_alignment(record, library, dataset)
        signed = JointEvidence(dataset, u.TAG, ix.tag(dataset), record)
        histories = {'P57': compare_history(dataset, 'P57', p57, grid, current, products, library, signed)}
        counts = {name: result['points'] for name, result in histories.items()}
        paths = dict(scan=grid[0] / 'accepted.json', joint=signed.path,
                     bootstrap=receipt(boot.tag(dataset)), index=receipt(ix.tag(dataset)))
        proof = dict(dataset=dataset, stamp=record['stamp'], controls=list(REF), static=list(ix.STATIC),
                     fields=list(FIELDS), counts=counts, histories=histories, archive=archive_stamp,
                     sources={key: hashfile(path) for key, path in paths.items()},
                     implementation={name: hashfile(HERE / name) for name in SOURCES})
        draw.fixed(folder / 'accepted.json', proof, verify)
    print('accepted P62 paired overlap', dataset, verify, counts, flush=True)


def preflight():
    """Validate the P57 product indices, point receipts, paired specs and joint manifests."""
    import pkb_points as historical_points

    grid = p57.scan.open_grid()
    for dataset in DS:
        record, _ = p57.read_index(dataset, ())
        point_record, _ = historical_points.check(dataset)
        signed = JointEvidence(dataset, p57.u.TAG, p57.tag(dataset), record)
        boot_path, boot_record = previous.boot.check(dataset)
        require(point_record['design']['points'] == p57.total(grid)
                and boot_record['sizes'] == record['shapes'], f'P62 {dataset} signed P57 product layout')
        print('P62 signed product', dataset, boot_path.name, signed.size, flush=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['preflight']:
        require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'P62 CPU only')
        ix.install()
        preflight()
    else:
        scope = dict(vars(previous.previous), __doc__=__doc__, ix=ix, ROOT=ROOT, DS=DS, boot=boot, joint=joint, prior=prior)
        bind(previous.previous.main, scope)()
