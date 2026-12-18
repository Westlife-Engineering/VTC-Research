"""P57 paired replay and exact signed overlap with P50 and P47."""
import fcntl
from functools import lru_cache

import numpy as np

import pkb_grid as u
import pkb_index as ix
import compact_draws
import cc_replay as previous
import du_index as p47
import tw_index as p50
from pkb_index import DS, HERE, P33, REF, ROOT, bind, draw, hashfile, require

FIELDS, COORDINATES = previous.FIELDS, previous.COORDINATES
SOURCES = ('PLAN.md', 'pkb_grid.py', 'pkb_run.py', 'pkb_index.py', 'pkb_points.py', 'pkb_replay.py',
           '../operations/compact_draws.py', '../coverage_choice/cc_replay.py',
           '../dual_scale/du_replay.py', '../upper_action/ua_replay.py')
HISTORIES = {'P50': p50, 'P47': p47}
PRIOR_COUNT = {'P50': 52, 'P47': 2}
OLD_LEVELS = (3, 4, 5)
SHARED_ACTION = ('X_RO_2_LR', 'X_OO_8_FR', 'A5_side_3')
JOINT_BATCH = 16384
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


_stage_binding = bind(previous.bind_stage, dict(vars(previous), ix=ix, u=u, HERE=HERE, ROOT=ROOT,
                                                SOURCES=SOURCES, IndexBinding=IndexBinding))


def bind_stage(stem, prefix):
    stage = _stage_binding(stem, prefix)
    inherited = stage.spec

    def spec(dataset):
        design = inherited(dataset)
        design['peak_balance'] = design.pop('coverage_choice')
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


def exact_fp64(a, b):
    return (a.dtype == b.dtype == np.float64 and
            np.array_equal(a.view(np.uint64), b.view(np.uint64)))


def common_levels(predecessor):
    present, older = np.asarray(u.CP31), np.asarray(predecessor.CP31)
    require(present.shape == (u.WIDTH,) and u.WIDTH == len(OLD_LEVELS)
            and exact_fp64(present, older[list(OLD_LEVELS)])
            and u.TRIPLES[0] == predecessor.TRIPLES[0] == SHARED_ACTION,
            'P57 shared P50/P47 CP31 cuts and fixed action')
    return tuple((i, old, float(present[i])) for i, old in enumerate(OLD_LEVELS))


def input_routes(dataset, source, risk, old_risk, axes, prior):
    """Check all image-level risk values and every shared CP31 gate in both splits."""
    samples = 0
    for phase in ('cal', 'test'):
        suffix = f'{phase}-{dataset}'
        cp, before_cp = (x[f'CP31-{suffix}'] for x in (axes, prior))
        masks, before_masks = (x[f'masks-{suffix}'] for x in (axes, prior))
        expect = cp[:, None] >= np.asarray(u.CP31)[None, :]
        require(exact_fp64(cp, before_cp) and np.isfinite(cp).all()
                and masks.dtype == before_masks.dtype == np.bool_
                and np.array_equal(expect, masks)
                and np.array_equal(expect, before_masks[:, OLD_LEVELS]), f'P57 {source} CP31 routes {suffix}')
        current, earlier = axes[f'{risk}-{suffix}'], prior[f'{old_risk}-{suffix}']
        require(current.shape == cp.shape and exact_fp64(current, earlier) and np.isfinite(current).all(),
                f'P57 {source} {risk}/{old_risk} risk routes {suffix}')
        samples += len(cp)
    return samples


def lane_pair(now, before, level, old_level, lines, states, fields, scope):
    """Check both compressed decision words and every signed reading on the lane."""
    current = previous.decisions(now, level, 0, states, len(states), len(u.TRIPLES))
    earlier = previous.decisions(before, old_level, 0, states, len(states), lines)
    require(all(np.array_equal(a, b) for a, b in zip(current, earlier, strict=True)),
            'P57 historical decisions and conditions ' + scope)
    left = lane_positions(now, level, 0)
    right = lane_positions(before, old_level, 0)
    complete = now['state'][left]
    require(np.array_equal(complete, before['state'][right])
            and np.all(complete[1:] > complete[:-1]), 'P57 historical complete coordinates ' + scope)
    require(all(np.array_equal(now[key][left], before[key][right])
                for key in (fields[0], 'drop_fp', 'drop_both')),
            'P57 historical counts and deletion flags ' + scope)
    require(all(np.allclose(now[key][left], before[key][right], atol=u.mixture.g.TOL, rtol=0)
                for key in fields[1:]), 'P57 historical ranks and margins ' + scope)
    return left, right


def history_mapping(dataset, source, archive, grid, offsets, older, historical):
    jobs, old_jobs = ix.scan.tasks(), archive.scan.tasks()
    check_offsets(offsets, jobs, ix.total(grid))
    check_offsets(historical['offsets'], old_jobs, len(historical['slots']))
    predecessor = archive.u
    require(tuple(jobs) == tuple((key, 0, u.WIDTH) for key in ix.RISK)
            and tuple(old_jobs) == tuple((key, 0, predecessor.WIDTH) for key in predecessor.RISK)
            and set(u.PRIORS) <= set(ix.RISK)
            and {name: sum(stage == name for stage, _ in u.PRIORS.values()) for name in HISTORIES} == PRIOR_COUNT
            and len(u.PRIORS) == sum(PRIOR_COUNT.values())
            and u.STATE_COUNT == predecessor.STATE_COUNT == 16400, f'P57 {source} risk scope')
    levels = common_levels(predecessor)
    fields = native_fields(dataset)
    request = (*COORDINATES, 'change', 'conditions', 'decisions', 'drop_fp', 'drop_both', *fields)
    states = np.arange(u.STATE_COUNT, dtype=np.int64)
    old_positions = {job[0]: k for k, job in enumerate(old_jobs)}

    @lru_cache(maxsize=1)
    def historical_tile(old_risk):
        k = old_positions[old_risk]
        before = archive.scan.read(older, old_jobs[k], request)
        start, stop = map(int, historical['offsets'][k:k + 2])
        require(stop - start == len(before['state']), f'P57 {source} signed index coverage {old_risk}')
        return before, start

    pairs, cases = [], []
    samples = 0
    for j, job in enumerate(jobs):
        risk = job[0]
        stage, old_risk = u.PRIORS.get(risk, (None, None))
        if stage != source:
            continue
        require(old_risk in old_positions, f'P57 {source} unknown historical axis {old_risk}')
        native, earlier = grid[2][risk], older[2][old_risk]
        require(native.shape == states.shape and exact_fp64(native, earlier)
                and np.isposinf(native[-1]) and np.isfinite(native[:-1]).all()
                and np.all(native[1:] > native[:-1]), f'P57 {source} native axis {risk}/{old_risk}')
        samples += input_routes(dataset, source, risk, old_risk, grid[2], older[2])
        now = ix.scan.read(grid, job, request)
        before, old_start = historical_tile(old_risk)
        start, stop = map(int, offsets[j:j + 2])
        require(stop - start == len(now['state']), f'P57 signed index coverage {risk}')
        for level, old_level, cut in levels:
            scope = f'{source} {risk}/{old_risk} CP31={cut}'
            left, right = lane_pair(now, before, level, old_level, len(predecessor.TRIPLES), states, fields, scope)
            pairs.append((np.arange(start + left.start, start + left.stop, dtype=np.uint32),
                          np.arange(old_start + right.start, old_start + right.stop, dtype=np.uint32)))
            cases.append(dict(risk=risk, old_risk=old_risk, cp=cut, cp_index=level, old_cp_index=old_level,
                              line=0, old_line=0, points=right.stop - right.start))
    left, right = (np.concatenate(group) for group in zip(*pairs, strict=True))
    require(len(cases) == PRIOR_COUNT[source] * u.WIDTH and np.all(left[1:] > left[:-1]),
            f'P57 {source} complete overlap coverage')
    return left, right, cases, samples


def compare_endpoints(products, historical, archive, dataset, source):
    now = [ix.COLUMNS.index(arm) for arm in SHARED_ACTION]
    old = [archive.COLUMNS.index(arm) for arm in SHARED_ACTION]
    for part, earlier in zip(products, historical, strict=True):
        require(exact_fp64(part.values[:, now], earlier.values[:, old]),
                f'P57 {source} {dataset} {part.category} shared FP64 endpoints')


def compare_joint(signed, historical, current_slots, old_slots, scope):
    """An exact slot pair may repeat. Bound each comparison's bitmap and counts allocations."""
    require(current_slots.shape == old_slots.shape and current_slots.ndim == 1
            and current_slots.dtype == old_slots.dtype == np.uint32, 'P57 joint overlap slot layout')
    ids = current_slots.astype(np.uint64)
    ids <<= 32
    ids |= old_slots
    pairs = np.unique(ids)
    for start in range(0, len(pairs), JOINT_BATCH):
        block = pairs[start:start + JOINT_BATCH]
        current = signed.read((block >> 32).astype(np.uint32))
        earlier = historical.read(block.astype(np.uint32))
        same_joint(current, earlier, scope)
    return len(pairs)


def compare_history(dataset, source, archive, grid, current, products, library, signed):
    older = archive.scan.open_grid()
    files = ('index', 'offsets', 'slots', 'static', *(f'code{i:02d}' for i in range(len(products))))
    record, old = archive.read_index(dataset, files)
    historical_library = archive.library(dataset, older, signals=False)
    before = score_alignment(record, historical_library, dataset)
    require(ix.STATIC == archive.STATIC, f'P57 {source} static labels')
    for part, earlier in zip(library[:2], historical_library[:2], strict=True):
        require(part.samples == earlier.samples and np.array_equal(part.labels, earlier.labels),
                f'P57 {source} original scorer rows {dataset}')
    a, b, cases, samples = history_mapping(dataset, source, archive, grid, current['offsets'], older, old)
    historical = JointEvidence(dataset, archive.u.TAG, archive.tag(dataset), record)
    scope = f'P57 {source} {dataset}'
    compare_endpoints(products, before, archive, dataset, source)
    compare_books(current, old, products, before, a, b, scope)
    compare_static(current, old, products, before, dataset)
    pairs = compare_joint(signed, historical, current['slots'][a], old['slots'][b], scope)
    paths = dict(scan=older[0] / 'accepted.json', joint=historical.path,
                 bootstrap=receipt(archive.u.TAG + '-bootstrap-' + dataset),
                 index=receipt(archive.tag(dataset)))
    return dict(points=len(a), distinct_historical_positions=len(np.unique(b)), distinct_joint_pairs=pairs,
                lanes=len(cases), total_gate_positions=len(cases) * u.STATE_COUNT,
                risk_image_pairs=samples, cases=cases, shared_endpoints=list(SHARED_ACTION),
                shared_cp=list(u.CP31), sources={key: hashfile(path) for key, path in paths.items()})


def prior(dataset, verify):
    archive = u.verify_archive()
    folder = ROOT / 'overlap' / dataset
    if not verify:
        folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        grid = ix.scan.open_grid()
        record, _ = ix.read_index(dataset, ())
        files = ('index', 'offsets', 'slots', 'static', *(f'code{i:02d}' for i in range(len(record['categories']))))
        checked, current = ix.read_index(dataset, files)
        require(checked == record, 'P57 signed index identity')
        library = ix.library(dataset, grid, signals=False)
        products = score_alignment(record, library, dataset)
        signed = JointEvidence(dataset, u.TAG, ix.tag(dataset), record)
        histories = {name: compare_history(dataset, name, index, grid, current, products, library, signed)
                     for name, index in HISTORIES.items()}
        counts = {name: result['points'] for name, result in histories.items()}
        paths = dict(scan=grid[0] / 'accepted.json', joint=signed.path,
                     bootstrap=receipt(boot.tag(dataset)), index=receipt(ix.tag(dataset)))
        proof = dict(dataset=dataset, stamp=record['stamp'], controls=list(REF), static=list(ix.STATIC),
                     fields=list(FIELDS), counts=counts, histories=histories, archive=archive,
                     sources={key: hashfile(path) for key, path in paths.items()},
                     implementation={name: hashfile(HERE / name) for name in (*SOURCES,
                         '../dual_scale/du_index.py', '../dual_scale/du_run.py',
                         '../tail_width/tw_index.py', '../tail_width/tw_run.py',
                         '../../verification/archived.py')})
        draw.fixed(folder / 'accepted.json', proof, verify)
    print('accepted P57 paired overlap', dataset, verify, counts, flush=True)


if __name__ == '__main__':
    scope = dict(vars(previous), __doc__=__doc__, ix=ix, ROOT=ROOT, DS=DS, boot=boot, joint=joint, prior=prior)
    bind(previous.main, scope)()
