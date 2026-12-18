"""P56 paired replay and exact signed overlap on the full P47 risk axes."""
import fcntl

import numpy as np

import pr_grid as u
import pr_index as ix
import compact_draws
import cc_replay as previous
import du_index as old_index
from pr_index import DS, HERE, P33, REF, ROOT, bind, draw, hashfile, require

FIELDS, COORDINATES = previous.FIELDS, previous.COORDINATES
SOURCES = ('PLAN.md', 'pr_grid.py', 'pr_run.py', 'pr_index.py', 'pr_points.py', 'pr_replay.py',
           '../operations/compact_draws.py', '../coverage_choice/cc_replay.py',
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


_stage_binding = bind(previous.bind_stage, dict(vars(previous), ix=ix, u=u, HERE=HERE, ROOT=ROOT,
                                                SOURCES=SOURCES, IndexBinding=IndexBinding))


def bind_stage(stem, prefix):
    stage = _stage_binding(stem, prefix)
    inherited = stage.spec

    def spec(dataset):
        design = inherited(dataset)
        design['policy_range'] = design.pop('coverage_choice')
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


def history_lines():
    lines = tuple(u.HISTORY_LINES)
    require(lines == ((0, 0), (2, 1))
            and all(old_index.u.TRIPLES[a] == u.TRIPLES[b] for a, b in lines), 'P56 P47 shared actions')
    return lines


def input_routes(dataset, risk, axes, older):
    """Identical native risks and CP31 masks give identical routes at every original break."""
    samples = 0
    for phase in ('cal', 'test'):
        suffix = f'{phase}-{dataset}'
        cp, prior_cp = (x[f'CP31-{suffix}'] for x in (axes, older))
        masks, prior_masks = (x[f'masks-{suffix}'] for x in (axes, older))
        expect = cp[:, None] >= np.asarray(u.CP31)[None, :]
        require(exact_fp64(cp, prior_cp) and np.isfinite(cp).all()
                and masks.dtype == prior_masks.dtype == np.bool_
                and np.array_equal(expect, masks)
                and np.array_equal(expect, prior_masks[:, :u.WIDTH]), f'P56 P47 CP31 routes {suffix}')
        current, before = (x[f'{risk}-{suffix}'] for x in (axes, older))
        require(current.shape == cp.shape and exact_fp64(current, before) and np.isfinite(current).all(),
                f'P56 P47 {risk} native risk routes {suffix}')
        samples += len(cp)
    return samples


def lane_pair(now, before, level, old_line, line, states, fields, scope):
    this = previous.decisions(now, level, line, states, len(states), len(u.TRIPLES))
    prior = previous.decisions(before, level, old_line, states, len(states), len(old_index.u.TRIPLES))
    require(all(np.array_equal(a, b) for a, b in zip(this, prior, strict=True)),
            'P56 P47 native decisions and conditions ' + scope)
    left = lane_positions(now, level, line)
    right = lane_positions(before, level, old_line)
    complete = now['state'][left]
    require(np.array_equal(complete, before['state'][right])
            and np.all(complete[1:] > complete[:-1]), 'P56 P47 complete coordinates ' + scope)
    require(all(np.array_equal(now[k][left], before[k][right]) for k in (fields[0], 'drop_fp', 'drop_both')),
            'P56 P47 native counts and deletion flags ' + scope)
    require(all(np.allclose(now[k][left], before[k][right], atol=u.mixture.g.TOL, rtol=0) for k in fields[1:]),
            'P56 P47 native ranks and margins ' + scope)
    return left, right


def history_mapping(dataset, grid, offsets, older, historical):
    jobs, old_jobs = ix.scan.tasks(), old_index.scan.tasks()
    check_offsets(offsets, jobs, ix.total(grid))
    check_offsets(historical['offsets'], old_jobs, len(historical['slots']))
    require(tuple(jobs) == tuple((risk, 0, u.WIDTH) for risk in ix.RISK)
            and tuple(old_jobs) == tuple((risk, 0, old_index.u.WIDTH) for risk in ix.RISK)
            and exact_fp64(np.asarray(u.CP31), np.asarray(old_index.u.CP31)) and u.WIDTH == 8
            and u.STATE_COUNT == old_index.u.STATE_COUNT == 16400, 'P56 P47 risk and CP31 scope')
    lines = history_lines()
    fields = native_fields(dataset)
    request = (*COORDINATES, 'change', 'conditions', 'decisions', 'drop_fp', 'drop_both', *fields)
    states = np.arange(u.STATE_COUNT, dtype=np.int64)
    pairs, cases = [], []
    samples = 0
    for j, (job, old_job) in enumerate(zip(jobs, old_jobs, strict=True)):
        risk = job[0]
        native, earlier = grid[2][risk], older[2][risk]
        require(native.shape == states.shape and exact_fp64(native, earlier)
                and np.isposinf(native[-1]) and np.isfinite(native[:-1]).all()
                and np.all(native[1:] > native[:-1]), 'P56 P47 shared native axis ' + risk)
        samples += input_routes(dataset, risk, grid[2], older[2])
        now, before = ix.scan.read(grid, job, request), old_index.scan.read(older, old_job, request)
        start, stop = map(int, offsets[j:j + 2])
        old_start, old_stop = map(int, historical['offsets'][j:j + 2])
        require(stop - start == len(now['state']) and old_stop - old_start == len(before['state']),
                'P56 P47 signed index coverage ' + risk)
        for level, cut in enumerate(u.CP31):
            for old_line, line in lines:
                scope = f'{risk} CP31={cut} {old_line}/{line}'
                left, right = lane_pair(now, before, level, old_line, line, states, fields, scope)
                pairs.append((np.arange(start + left.start, start + left.stop, dtype=np.uint32),
                              np.arange(old_start + right.start, old_start + right.stop, dtype=np.uint32)))
                cases.append(dict(risk=risk, cp=cut, cp_index=level, line=line,
                                  old_line=old_line, points=right.stop - right.start))
    left, right = (np.concatenate(group) for group in zip(*pairs, strict=True))
    require(len(cases) * len(states) == 3411200 and np.all(left[1:] > left[:-1])
            and np.all(right[1:] > right[:-1]), 'P56 P47 full one-to-one overlap')
    return left, right, cases, samples


def compare_endpoints(products, historical, dataset):
    """Verify the FP64 endpoint inputs also for lanes without complete points."""
    shared = sorted({arm for _, line in history_lines() for arm in u.TRIPLES[line]})
    now = [ix.COLUMNS.index(arm) for arm in shared]
    old = [old_index.COLUMNS.index(arm) for arm in shared]
    for part, earlier in zip(products, historical, strict=True):
        require(exact_fp64(part.values[:, now], earlier.values[:, old]),
                f'P56 P47 {dataset} {part.category} shared FP64 endpoints')
    return shared


def prior(dataset, verify):
    archive = u.verify_archive()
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
        require(checked == record and ix.STATIC == old_index.STATIC, 'P56 P47 index and static labels')
        library = ix.library(dataset, grid, signals=False)
        historical_library = old_index.library(dataset, older, signals=False)
        products = score_alignment(record, library, dataset)
        before = score_alignment(old_record, historical_library, dataset)
        for part, earlier in zip(library[:2], historical_library[:2], strict=True):
            require(part.samples == earlier.samples and np.array_equal(part.labels, earlier.labels),
                    f'P56 P47 original scorer rows {dataset}')
        a, b, cases, samples = history_mapping(dataset, grid, current['offsets'], older, old)
        signed = JointEvidence(dataset, u.TAG, ix.tag(dataset), record)
        historical = JointEvidence(dataset, old_index.u.TAG, old_index.tag(dataset), old_record)
        scope = f'P56 P47 {dataset}'
        endpoints = compare_endpoints(products, before, dataset)
        compare_books(current, old, products, before, a, b, scope)
        compare_static(current, old, products, before, dataset)
        same_joint(signed.read(current['slots'][a]), historical.read(old['slots'][b]), scope)
        paths = dict(P56_scan=grid[0] / 'accepted.json', P56_joint=signed.path,
                     P56_bootstrap=receipt(boot.tag(dataset)), P56_index=receipt(ix.tag(dataset)),
                     P47_scan=older[0] / 'accepted.json', P47_joint=historical.path,
                     P47_bootstrap=receipt(old_index.u.TAG + '-bootstrap-' + dataset),
                     P47_index=receipt(old_index.tag(dataset)))
        proof = dict(dataset=dataset, stamp=record['stamp'], controls=list(REF), static=list(ix.STATIC),
                     fields=list(FIELDS), counts={'P47': len(a)}, distinct_P47_positions=len(b), lanes=len(cases),
                     total_gate_positions=len(cases) * u.STATE_COUNT, risk_image_pairs=samples, cases=cases,
                     shared_cp=list(u.CP31), shared_endpoints=endpoints, archive=archive,
                     sources={key: hashfile(path) for key, path in paths.items()},
                     implementation={name: hashfile(HERE / name) for name in (*SOURCES,
                         '../dual_scale/du_index.py', '../dual_scale/du_run.py',
                         '../../verification/archived.py')})
        draw.fixed(folder / 'accepted.json', proof, verify)
    print('accepted P56 paired overlap', dataset, verify, proof['counts'], proof['lanes'], flush=True)


if __name__ == '__main__':
    scope = dict(vars(previous), __doc__=__doc__, ix=ix, ROOT=ROOT, DS=DS, boot=boot, joint=joint, prior=prior)
    bind(previous.main, scope)()
