"""P53 paired product replay and signed overlap with P47 and P49."""
from argparse import ArgumentParser
import fcntl
from functools import partial
import os
import sys

import numpy as np

import ns_grid as u
import ns_index as ix
from ns_index import DS, EXT, HERE, P33, REF, ROOT, draw, hashfile, require

sys.path.insert(0, str(EXT / 'low_crossing'))
import cc_replay as previous
import du_index as p47
import lc_index as p49

FIELDS, COORDINATES = previous.FIELDS, previous.COORDINATES
SOURCES = ('PLAN.md', 'ns_grid.py', 'ns_run.py', 'ns_index.py', 'ns_points.py', 'ns_replay.py',
           '../coverage_choice/cc_replay.py', '../dual_scale/du_replay.py', '../upper_action/ua_replay.py')
JointEvidence, compare_books, same_joint = previous.JointEvidence, previous.compare_books, previous.same_joint
check_offsets, lane_positions = previous.check_offsets, previous.lane_positions
receipt, native_fields = previous.receipt, previous.native_fields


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
            and (draw.REPS, draw.DRAWS) == (2000, 2001), 'P53 paired draw definition')
    stage.g = IndexBinding()
    stage.ROOT = ROOT
    stage.AUTH = u.AUTH
    stage.allocate = ix.allocate
    stage.tag = lambda dataset: f'{u.TAG}-{prefix}-{dataset}'
    original = stage.spec

    def spec(dataset):
        design = original(dataset)
        design['normal_switch'] = {name: hashfile(HERE / name) for name in SOURCES}
        return design

    stage.spec = spec
    return stage


boot = bind_stage('te_bootstrap', 'bootstrap')
boot.alerts = ix.private_stage('te_alarms')
boot.alerts.g = ix
boot.precision = ix.private_stage('te_precision')
joint = bind_stage('te_joint', 'joint')
joint.boot = boot


def levels(source, axes):
    """Match only IEEE FP64 equal cut values to historical coordinates."""
    if source == 'P47':
        prior = np.asarray(p47.u.CP31, dtype=np.float64)
    else:
        prior = axes[p49.u.CP]
        require(np.array_equal(prior.view(np.uint64), np.asarray(p49.u.LEVELS).view(np.uint64)),
                'P53 P49 signed CP31 axis')
    now = np.asarray(u.CP31, dtype=np.float64)
    require(prior.dtype == np.float64 and np.all(prior[1:] > prior[:-1])
            and len(now) == u.WIDTH, 'P53 previous CP31 scope')
    older = np.searchsorted(prior, now)
    matched = (older < len(prior)) & (prior[np.minimum(older, len(prior) - 1)] == now)
    require(set(now[~matched]) == (set() if source == 'P47' else {.47})
            and np.array_equal(prior[older[matched]].view(np.uint64), now[matched].view(np.uint64)),
            f'P53 {source} exact shared CP31 cuts')
    return tuple((int(k), int(older[k]), float(now[k])) for k in np.flatnonzero(matched))


def action_lines(source, predecessor):
    if source == 'P47':
        pairs = u.HISTORY_LINES
        require(pairs == ((0, 0), (2, 1), (4, 2), (6, 3)), 'P53 P47 fixed lines')
    else:
        pairs = tuple((predecessor.TRIPLES.index(u.TRIPLES[k]), k) for k in (4, 5))
        require(all(a in predecessor.DEPLOYABLE_LINES and u.TRIPLES[b][0] == 'X_RO_2_FR'
                    for a, b in pairs), 'P53 P49 fixed FR lines')
    require(all(predecessor.TRIPLES[a] == u.TRIPLES[b] for a, b in pairs), f'P53 {source} action identity')
    return pairs


def input_routes(dataset, source, risk, cuts, selected, axes, older, shared):
    """Check retained CP31 and risk decisions on every calibration and test image."""
    present = list(k for k, _, _ in shared)
    former = list(k for _, k, _ in shared)
    new_cuts = np.asarray(u.CP31)[present]
    old_cuts = older[risk][selected]
    samples = 0
    for phase in ('cal', 'test'):
        suffix = f'{phase}-{dataset}'
        cp, prior_cp = (x[f'CP31-{suffix}'] for x in (axes, older))
        masks, prior_masks = (x[f'masks-{suffix}'] for x in (axes, older))
        expect = prior_cp[:, None] >= new_cuts[None, :]
        require(cp.dtype == prior_cp.dtype == np.float64
                and np.array_equal(cp.view(np.uint64), prior_cp.view(np.uint64))
                and np.array_equal(expect, masks[:, present])
                and np.array_equal(expect, prior_masks[:, former]), f'P53 {source} routes {suffix}')
        encoded, raw = (x[f'{risk}-{suffix}'] for x in (axes, older))
        require(encoded.shape == raw.shape == cp.shape and encoded.dtype == raw.dtype == np.float64
                and np.isfinite(raw).all() and np.all(raw >= cuts[0])
                and np.array_equal(encoded.view(np.uint64),
                                   cuts[np.searchsorted(cuts, raw, side='right') - 1].view(np.uint64))
                and np.array_equal(encoded < cuts[:, None], raw < cuts[:, None])
                and np.array_equal(encoded < cuts[:, None], raw < old_cuts[:, None]),
                f'P53 {source} {risk} risk routes {suffix}')
        samples += len(cp)
    return samples


def lane_mapping(now, before, level, previous_level, old_line, line, selected, scope):
    """Map both complete sets and retain repeated historical states."""
    left = lane_positions(now, level, line)
    right = lane_positions(before, previous_level, old_line)
    old_complete = before['state'][right]
    expected = np.flatnonzero(np.isin(selected, old_complete))
    require(np.array_equal(now['state'][left], expected), 'P53 historical complete coordinates ' + scope)
    return left, right.start + np.searchsorted(old_complete, selected[expected])


def history_mapping(dataset, source, historical_index, grid, offsets, older, historical):
    jobs, old_jobs = ix.scan.tasks(), historical_index.scan.tasks()
    check_offsets(offsets, jobs, ix.total(grid))
    check_offsets(historical['offsets'], old_jobs, len(historical['slots']))
    require(tuple(job[0] for job in jobs) == tuple(job[0] for job in old_jobs) == ix.RISK,
            f'P53 {source} shared risk labels')
    predecessor = historical_index.u
    lines = action_lines(source, predecessor)
    shared = levels(source, older[2])
    fields = native_fields(dataset)
    request = (*COORDINATES, 'change', 'conditions', 'decisions', 'drop_fp', 'drop_both', *fields)
    pairs, cases, thresholds = [], [], {}
    states = np.arange(u.STATE_COUNT, dtype=np.int64)
    samples = 0
    for j, (job, old_job) in enumerate(zip(jobs, old_jobs, strict=True)):
        risk = job[0]
        cuts, earlier = grid[2][risk], older[2][risk]
        selected = previous.old_states(cuts, earlier)
        thresholds[risk] = selected.tolist()
        samples += input_routes(dataset, source, risk, cuts, selected, grid[2], older[2], shared)
        now, before = ix.scan.read(grid, job, request), historical_index.scan.read(older, old_job, request)
        start, stop = map(int, offsets[j:j + 2])
        old_start, old_stop = map(int, historical['offsets'][j:j + 2])
        require(job[1:] == (0, u.WIDTH) and old_job[1:] == (0, predecessor.WIDTH)
                and stop - start == len(now['state']) and old_stop - old_start == len(before['state']),
                f'P53 {source} signed index coverage {risk}')
        for level, old_level, cut in shared:
            for old_line, line in lines:
                scope = f'{source} {risk} CP31={cut} {old_line}/{line}'
                this = previous.decisions(now, level, line, states, len(cuts), len(u.TRIPLES))
                prior = previous.decisions(before, old_level, old_line, selected, len(earlier), len(predecessor.TRIPLES))
                require(all(np.array_equal(a, b) for a, b in zip(this, prior, strict=True)),
                        'P53 historical decisions ' + scope)
                left, right = lane_mapping(now, before, level, old_level, old_line, line, selected, scope)
                require(all(np.array_equal(now[key][left], before[key][right])
                            for key in (fields[0], 'drop_fp', 'drop_both')),
                        'P53 historical native counts and deletion flags ' + scope)
                require(all(np.allclose(now[key][left], before[key][right], atol=u.mixture.g.TOL, rtol=0)
                            for key in fields[1:]), 'P53 historical ranks and margins ' + scope)
                pairs.append((np.arange(start + left.start, start + left.stop, dtype=np.uint32),
                              old_start + right.astype(np.uint32)))
                cases.append(dict(risk=risk, cp=cut, cp_index=level, old_cp_index=old_level,
                                  line=line, old_line=old_line, points=len(right)))
    left, right = (np.concatenate(group) for group in zip(*pairs, strict=True))
    require(len(cases) == len(ix.RISK) * len(shared) * len(lines) and np.all(left[1:] > left[:-1]),
            f'P53 {source} all shared lanes')
    return left, right, cases, thresholds, samples, shared


def compare_endpoints(products, historical, predecessor, source, dataset):
    """Authenticate the arm inputs even on gates without complete joint evidence."""
    arms = sorted({arm for _, line in action_lines(source, predecessor) for arm in u.TRIPLES[line]})
    columns = [ix.COLUMNS.index(arm) for arm in arms]
    old_columns = [predecessor.COLUMNS.index(arm) for arm in arms]
    for part, older in zip(products, historical, strict=True):
        require(np.array_equal(part.values[:, columns].view(np.uint64),
                               older.values[:, old_columns].view(np.uint64)),
                f'P53 {source} {dataset} {part.category} shared FP64 endpoints')
    return arms


def compare_history(dataset, source, historical_index, grid, older, current, products, library, signed):
    fields = ('index', 'offsets', 'slots', 'static', *(f'code{i:02d}' for i in range(len(products))))
    old_rec, old = historical_index.read_index(dataset, fields)
    older_library = historical_index.library(dataset, older, signals=False)
    before = previous.previous.score_alignment(old_rec, older_library, dataset)
    require(ix.STATIC == historical_index.STATIC, f'P53 {source} static labels')
    for part, earlier in zip(library[:2], older_library[:2], strict=True):
        require(part.samples == earlier.samples and np.array_equal(part.labels, earlier.labels),
                f'P53 {source} scorer rows {dataset}')
    a, b, cases, thresholds, samples, shared = history_mapping(
        dataset, source, historical_index, grid, current['offsets'], older, old)
    historical = JointEvidence(dataset, historical_index.u.TAG, historical_index.tag(dataset), old_rec)
    compare_books(current, old, products, before, a, b, f'P53 {source} {dataset}')
    endpoints = compare_endpoints(products, before, historical_index.u, source, dataset)
    previous.compare_static(current, old, products, before, f'{source} {dataset}')
    same_joint(signed.read(current['slots'][a]), historical.read(old['slots'][b]), f'P53 {source} {dataset}')
    paths = dict(scan=older[0] / 'accepted.json', joint=historical.path,
                 index=receipt(historical_index.tag(dataset)))
    return dict(points=len(a), distinct_historical_positions=int(len(np.unique(b))), lanes=len(cases),
                total_gate_positions=len(cases) * u.STATE_COUNT, risk_image_pairs=samples, cases=cases,
                historical_states=thresholds, shared_endpoints=endpoints,
                shared_cp=[cut for _, _, cut in shared],
                outside_shared_cp=sorted(set(u.CP31) - {cut for _, _, cut in shared}),
                sources={key: hashfile(path) for key, path in paths.items()})


def prior(dataset, verify):
    archive_stamp = u.verify_archive()
    folder = ROOT / 'overlap' / dataset
    if not verify:
        folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        grid = ix.scan.open_grid()
        record, _ = ix.read_index(dataset, ())
        fields = ('index', 'offsets', 'slots', 'static',
                  *(f'code{i:02d}' for i in range(len(record['categories']))))
        checked, current = ix.read_index(dataset, fields)
        require(checked == record, 'P53 index identity')
        library = ix.library(dataset, grid, signals=False)
        products = previous.previous.score_alignment(record, library, dataset)
        signed = JointEvidence(dataset, u.TAG, ix.tag(dataset), record)
        archives = {'P47': (p47, u.histories()), 'P49': (p49, p49.scan.open_grid())}
        histories = {name: compare_history(dataset, name, index, grid, older, current, products, library, signed)
                     for name, (index, older) in archives.items()}
        paths = dict(scan=grid[0] / 'accepted.json', joint=signed.path, index=receipt(ix.tag(dataset)))
        counts = {name: item['points'] for name, item in histories.items()}
        proof = dict(dataset=dataset, stamp=record['stamp'], controls=list(REF), static=list(ix.STATIC),
                     fields=list(FIELDS), counts=counts, histories=histories, archive=archive_stamp,
                     sources={key: hashfile(path) for key, path in paths.items()},
                     implementation={name: hashfile(HERE / name) for name in (*SOURCES,
                         '../dual_scale/du_index.py', '../dual_scale/du_run.py',
                         '../low_crossing/lc_index.py', '../low_crossing/lc_run.py',
                         '../../verification/archived.py')})
        draw.fixed(folder / 'accepted.json', proof, verify)
    print('accepted P53 paired overlap', dataset, verify, counts, flush=True)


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
