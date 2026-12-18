"""P55 paired replay and exact signed overlap with P52 and P53."""
from argparse import ArgumentParser
import fcntl
from functools import partial
import os

import numpy as np

import js_grid as u
import js_index as ix
import compact_draws
import cc_index as p52
import cc_replay as previous
import ns_index as p53
from js_index import DS, HERE, P33, REF, ROOT, draw, hashfile, require

FIELDS, COORDINATES = previous.FIELDS, previous.COORDINATES
SOURCES = ('PLAN.md', 'js_grid.py', 'js_run.py', 'js_index.py', 'js_points.py', 'js_replay.py',
           '../operations/compact_draws.py', '../coverage_choice/cc_replay.py',
           '../dual_scale/du_replay.py', '../upper_action/ua_replay.py')
HISTORIES = {'P52': p52, 'P53': p53}
JointEvidence, compare_books, same_joint = previous.JointEvidence, previous.compare_books, previous.same_joint
check_offsets, lane_positions = previous.check_offsets, previous.lane_positions
receipt, native_fields, score_alignment = previous.receipt, previous.native_fields, previous.previous.score_alignment


class IndexBinding:
    HERE = P33
    ROOT = ROOT
    check = staticmethod(ix.check)
    read_index = staticmethod(ix.read_index)
    library = staticmethod(partial(ix.library, signals=False))
    tag = staticmethod(ix.tag)

    @property
    def TOTAL(self):
        return ix.total()


def bind_stage(stem, prefix):
    stage = ix.private_stage(stem)
    require(tuple(stage.REF) == REF and tuple(stage.DS) == tuple(DS) and stage.draw is draw
            and (draw.REPS, draw.DRAWS) == (2000, 2001), 'P55 paired draw definition')
    stage.g = IndexBinding()
    stage.ROOT = ROOT
    stage.AUTH = u.AUTH
    stage.allocate = ix.allocate
    stage.tag = lambda dataset: f'{u.TAG}-{prefix}-{dataset}'
    original = stage.spec

    def spec(dataset):
        design = original(dataset)
        design['joint_switch'] = {name: hashfile(HERE / name) for name in SOURCES}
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


def shared_lines(source, predecessor):
    old_ids = {triple: line for line, triple in enumerate(predecessor.TRIPLES)}
    pairs = tuple((old_ids[triple], line) for line, triple in enumerate(u.TRIPLES) if triple in old_ids)
    require(len(pairs) == 32 and pairs == u.OLD_LINES[source], f'P55 {source} exact shared actions')
    return pairs


def input_routes(dataset, source, risk, axes, older):
    """Check the signed risk encodings and CP31 gates on each image in both splits."""
    samples = 0
    for phase in ('cal', 'test'):
        suffix = f'{phase}-{dataset}'
        cp, prior_cp = (x[f'CP31-{suffix}'] for x in (axes, older))
        masks, prior_masks = (x[f'masks-{suffix}'] for x in (axes, older))
        expect = cp[:, None] >= np.asarray(u.CP31)[None, :]
        require(exact_fp64(cp, prior_cp) and np.isfinite(cp).all()
                and masks.dtype == prior_masks.dtype == np.bool_
                and np.array_equal(expect, masks) and np.array_equal(expect, prior_masks),
                f'P55 {source} CP31 routes {suffix}')
        current, raw = (x[f'{risk}-{suffix}'] for x in (axes, older))
        require(current.shape == cp.shape and exact_fp64(current, raw) and np.isfinite(current).all(),
                f'P55 {source} {risk} risk routes {suffix}')
        samples += len(cp)
    return samples


def lane_pair(now, before, level, line, old_line, old_lines, fields, scope):
    """Check decision words at every gate and all signed fields at common complete points."""
    states = np.arange(u.STATE_COUNT, dtype=np.int64)
    this = previous.decisions(now, level, line, states, u.STATE_COUNT, len(u.TRIPLES))
    prior = previous.decisions(before, level, old_line, states, u.STATE_COUNT, old_lines)
    require(all(np.array_equal(a, b) for a, b in zip(this, prior, strict=True)),
            'P55 historical decisions and conditions ' + scope)
    left = lane_positions(now, level, line)
    right = lane_positions(before, level, old_line)
    complete = now['state'][left]
    require(np.array_equal(complete, before['state'][right])
            and np.all(complete[1:] > complete[:-1]), 'P55 historical complete coordinates ' + scope)
    require(all(np.array_equal(now[key][left], before[key][right])
                for key in (fields[0], 'drop_fp', 'drop_both')),
            'P55 historical native counts and deletion flags ' + scope)
    require(all(np.allclose(now[key][left], before[key][right], atol=u.mixture.g.TOL, rtol=0)
                for key in fields[1:]), 'P55 historical native ranks and margins ' + scope)
    return left, right


def history_mapping(dataset, source, historical_index, grid, offsets, older, historical):
    jobs, old_jobs = ix.scan.tasks(), historical_index.scan.tasks()
    check_offsets(offsets, jobs, ix.total(grid))
    check_offsets(historical['offsets'], old_jobs, len(historical['slots']))
    predecessor = historical_index.u
    require(tuple(jobs) == tuple(old_jobs) == tuple((risk, 0, u.WIDTH) for risk in ix.RISK)
            and exact_fp64(np.asarray(u.CP31), np.asarray(predecessor.CP31))
            and predecessor.WIDTH == u.WIDTH and predecessor.STATE_COUNT == u.STATE_COUNT,
            f'P55 {source} shared risk and CP31 scope')
    lines = shared_lines(source, predecessor)
    fields = native_fields(dataset)
    request = (*COORDINATES, 'change', 'conditions', 'decisions', 'drop_fp', 'drop_both', *fields)
    pairs, cases = [], []
    samples = 0
    for j, job in enumerate(jobs):
        risk = job[0]
        cuts, earlier = grid[2][risk], older[2][risk]
        require(exact_fp64(cuts, u.AXIS) and exact_fp64(cuts, earlier),
                f'P55 {source} shared risk axis {risk}')
        samples += input_routes(dataset, source, risk, grid[2], older[2])
        now, before = ix.scan.read(grid, job, request), historical_index.scan.read(older, job, request)
        start, stop = map(int, offsets[j:j + 2])
        old_start, old_stop = map(int, historical['offsets'][j:j + 2])
        require(stop - start == len(now['state']) and old_stop - old_start == len(before['state']),
                f'P55 {source} signed index coverage {risk}')
        for level, cut in enumerate(u.CP31):
            for old_line, line in lines:
                scope = f'{source} {risk} CP31={cut} {old_line}/{line}'
                left, right = lane_pair(now, before, level, line, old_line, len(predecessor.TRIPLES),
                                        fields, scope)
                pairs.append((np.arange(start + left.start, start + left.stop, dtype=np.uint32),
                              np.arange(old_start + right.start, old_start + right.stop, dtype=np.uint32)))
                cases.append(dict(risk=risk, cp=cut, cp_index=level, line=line,
                                  old_line=old_line, points=right.stop - right.start))
    left, right = (np.concatenate(group) for group in zip(*pairs, strict=True))
    require(len(cases) * u.STATE_COUNT == 149760 and np.all(left[1:] > left[:-1])
            and len(np.unique(right)) == len(right), f'P55 {source} overlap coverage')
    return left, right, cases, samples


def compare_endpoints(products, historical, predecessor, source, dataset):
    """Compare the shared action inputs even when a gate has no complete support."""
    arms = sorted({arm for _, line in shared_lines(source, predecessor) for arm in u.TRIPLES[line]})
    columns = [ix.COLUMNS.index(arm) for arm in arms]
    old_columns = [predecessor.COLUMNS.index(arm) for arm in arms]
    for part, older in zip(products, historical, strict=True):
        require(exact_fp64(part.values[:, columns], older.values[:, old_columns]),
                f'P55 {source} {dataset} {part.category} shared FP64 endpoints')
    return arms


def compare_history(dataset, source, historical_index, grid, current, products, library, signed):
    older = historical_index.scan.open_grid()
    files = ('index', 'offsets', 'slots', 'static', *(f'code{i:02d}' for i in range(len(products))))
    record, old = historical_index.read_index(dataset, files)
    historical_library = historical_index.library(dataset, older, signals=False)
    before = score_alignment(record, historical_library, dataset)
    require(ix.STATIC == historical_index.STATIC, f'P55 {source} static labels')
    for part, earlier in zip(library[:2], historical_library[:2], strict=True):
        require(part.samples == earlier.samples and np.array_equal(part.labels, earlier.labels),
                f'P55 {source} scorer rows {dataset}')
    a, b, cases, samples = history_mapping(dataset, source, historical_index, grid, current['offsets'], older, old)
    historical = JointEvidence(dataset, historical_index.u.TAG, historical_index.tag(dataset), record)
    scope = f'P55 {source} {dataset}'
    compare_books(current, old, products, before, a, b, scope)
    endpoints = compare_endpoints(products, before, historical_index.u, source, dataset)
    previous.compare_static(current, old, products, before, scope)
    same_joint(signed.read(current['slots'][a]), historical.read(old['slots'][b]), scope)
    paths = dict(scan=older[0] / 'accepted.json', joint=historical.path,
                 bootstrap=receipt(historical_index.u.TAG + '-bootstrap-' + dataset),
                 index=receipt(historical_index.tag(dataset)))
    return dict(points=len(a), distinct_historical_positions=len(b), lanes=len(cases),
                total_gate_positions=len(cases) * u.STATE_COUNT, risk_image_pairs=samples, cases=cases,
                shared_endpoints=endpoints, shared_cp=list(u.CP31),
                sources={key: hashfile(path) for key, path in paths.items()})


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
        require(checked == record, 'P55 index identity')
        library = ix.library(dataset, grid, signals=False)
        products = score_alignment(record, library, dataset)
        signed = JointEvidence(dataset, u.TAG, ix.tag(dataset), record)
        histories = {source: compare_history(dataset, source, index, grid, current, products, library, signed)
                     for source, index in HISTORIES.items()}
        counts = {source: item['points'] for source, item in histories.items()}
        paths = dict(scan=grid[0] / 'accepted.json', joint=signed.path,
                     bootstrap=receipt(boot.tag(dataset)), index=receipt(ix.tag(dataset)))
        proof = dict(dataset=dataset, stamp=record['stamp'], controls=list(REF), static=list(ix.STATIC),
                     fields=list(FIELDS), counts=counts, histories=histories, archive=archive,
                     sources={key: hashfile(path) for key, path in paths.items()},
                     implementation={name: hashfile(HERE / name) for name in (*SOURCES,
                         '../coverage_choice/cc_index.py', '../coverage_choice/cc_run.py',
                         '../normal_switch/ns_index.py', '../normal_switch/ns_run.py',
                         '../../verification/archived.py')})
        draw.fixed(folder / 'accepted.json', proof, verify)
    print('accepted P55 paired overlap', dataset, verify, counts, flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('paired', 'joint', 'prior'))
    parser.add_argument('dataset', choices=DS)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and 1 <= args.workers <= 20, 'CPU only')
    ix.install()
    if args.action == 'prior':
        prior(args.dataset, args.verify)
    else:
        with (ROOT / (args.action + '-' + args.dataset + '.lock')).open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            stage = boot if args.action == 'paired' else joint
            stage.run(args.dataset, args.workers, args.verify)


if __name__ == '__main__':
    main()
