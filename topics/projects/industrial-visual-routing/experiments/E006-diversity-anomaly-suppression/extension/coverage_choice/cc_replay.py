"""P52 paired product replay and signed overlap with P47."""
from argparse import ArgumentParser
import fcntl
from functools import partial
import os

import numpy as np

import cc_grid as u
import cc_index as ix
import du_replay as previous
import du_index as old_index
from cc_index import DS, HERE, P33, REF, ROOT, draw, hashfile, require, run_dir

FIELDS = ('counts', 'against', 'mask')
COORDINATES = ('u', 'line', 'state')
SOURCES = ('PLAN.md', 'cc_grid.py', 'cc_run.py', 'cc_index.py', 'cc_points.py', 'cc_replay.py',
           '../dual_scale/du_replay.py', '../upper_action/ua_replay.py')
JointEvidence, compare_books, same_joint = previous.JointEvidence, previous.compare_books, previous.same_joint
check_offsets, lane_positions = previous.check_offsets, previous.lane_positions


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
            and (draw.REPS, draw.DRAWS) == (2000, 2001), 'P52 paired draw definition')
    stage.g = IndexBinding()
    stage.ROOT = ROOT
    stage.AUTH = u.AUTH
    stage.allocate = ix.allocate
    stage.tag = lambda dataset: f'{u.TAG}-{prefix}-{dataset}'
    original = stage.spec

    def spec(dataset):
        design = original(dataset)
        design['coverage_choice'] = {name: hashfile(HERE / name) for name in SOURCES}
        return design

    stage.spec = spec
    return stage


boot = bind_stage('te_bootstrap', 'bootstrap')
boot.alerts = ix.private_stage('te_alarms')
boot.alerts.g = ix
boot.precision = ix.private_stage('te_precision')
joint = bind_stage('te_joint', 'joint')
joint.boot = boot


def receipt(tag):
    return run_dir(tag) / 'accepted.json'


def native_fields(dataset):
    fields = tuple(dataset + '_' + name for name in ('counts', 'rank', 'minimum'))
    return fields[:2] if dataset == u.K else fields


def old_states(cuts, prior):
    """P47 stores observed breaks, and <t moves at the first observed break >=t."""
    require(cuts.dtype == prior.dtype == np.float64 and cuts.ndim == prior.ndim == 1
            and len(cuts) == u.STATE_COUNT and len(prior) == old_index.u.STATE_COUNT
            and cuts[-1] == prior[-1] == np.inf and np.all(cuts[1:] > cuts[:-1])
            and np.all(prior[1:] > prior[:-1]), 'P52 P47 risk axes')
    selected = np.searchsorted(prior, cuts, side='left')
    require(selected[0] == 0 and selected[-1] == len(prior) - 1, 'P52 P47 extreme gates')
    return selected


def input_routes(dataset, risk, cuts, selected, axes, prior):
    """Verify every P52 gate and CP31 mask on every image in the two splits."""
    older_cuts = prior[risk][selected]
    samples = 0
    for phase in ('cal', 'test'):
        suffix = f'{phase}-{dataset}'
        cp, old_cp = (x[f'CP31-{suffix}'] for x in (axes, prior))
        new_mask, old_mask = (x[f'masks-{suffix}'] for x in (axes, prior))
        expect = old_cp[:, None] >= np.asarray(u.CP31)[None, :]
        require(cp.dtype == old_cp.dtype == np.float64
                and np.array_equal(cp.view(np.uint64), old_cp.view(np.uint64))
                and np.array_equal(expect, new_mask)
                and np.array_equal(expect, old_mask[:, :u.WIDTH]),
                f'P52 P47 CP31 routes {suffix}')
        encoded, raw = (x[f'{risk}-{suffix}'] for x in (axes, prior))
        require(encoded.shape == raw.shape == cp.shape and encoded.dtype == raw.dtype == np.float64
                and np.isfinite(raw).all() and np.all(raw >= cuts[0])
                and np.array_equal(encoded.view(np.uint64),
                                   cuts[np.searchsorted(cuts, raw, side='right') - 1].view(np.uint64))
                and np.array_equal(encoded < cuts[:, None], raw < cuts[:, None])
                and np.array_equal(encoded < cuts[:, None], raw < older_cuts[:, None]),
                f'P52 P47 risk routes {risk} {suffix}')
        samples += len(cp)
    return samples


def decisions(row, column, line, states, width, lines):
    """Look up the compressed decision and condition words for the requested states."""
    keys = (column * lines + line) * width + states
    ids = np.searchsorted(row['change'], keys, side='right') - 1
    require(np.all(ids >= 0), 'P52 P47 decision coverage')
    return row['decisions'][ids], row['conditions'][ids]


def lane_mapping(now, before, level, old_line, line, selected, scope):
    """Test both complete sets on the P52 gates, including repeated P47 states."""
    left = lane_positions(now, level, line)
    right = lane_positions(before, level, old_line)
    old_complete = before['state'][right]
    expected = np.flatnonzero(np.isin(selected, old_complete))
    require(np.array_equal(now['state'][left], expected), 'P52 P47 complete coordinates ' + scope)
    matched = np.searchsorted(old_complete, selected[expected])
    return left, right.start + matched


def history_mapping(dataset, grid, offsets, older, historical):
    jobs, old_jobs = ix.scan.tasks(), old_index.scan.tasks()
    check_offsets(offsets, jobs, ix.total(grid))
    check_offsets(historical['offsets'], old_jobs, len(historical['slots']))
    require(tuple(job[0] for job in jobs) == tuple(job[0] for job in old_jobs) == ix.RISK
            and tuple(u.CP31) == tuple(old_index.u.CP31) and len(u.CP31) == u.WIDTH,
            'P52 P47 shared risk and CP31 labels')
    lines = u.HISTORY_LINES
    require(lines == ((0, 0), (2, 1), (4, 128), (6, 129))
            and all(u.TRIPLES[b] == old_index.u.TRIPLES[a] for a, b in lines),
            'P52 P47 shared actions')
    fields = native_fields(dataset)
    count, rank = fields[:2]
    request = (*COORDINATES, 'change', 'conditions', 'decisions', 'drop_fp', 'drop_both', *fields)
    pairs, cases, thresholds = [], [], {}
    states = np.arange(u.STATE_COUNT, dtype=np.int64)
    samples = 0
    for j, (job, old_job) in enumerate(zip(jobs, old_jobs, strict=True)):
        risk = job[0]
        cuts, earlier = grid[2][risk], older[2][risk]
        selected = old_states(cuts, earlier)
        thresholds[risk] = selected.tolist()
        samples += input_routes(dataset, risk, cuts, selected, grid[2], older[2])
        now, before = ix.scan.read(grid, job, request), old_index.scan.read(older, old_job, request)
        start, stop = map(int, offsets[j:j + 2])
        old_start, old_stop = map(int, historical['offsets'][j:j + 2])
        require(job[1:] == (0, u.WIDTH) and old_job[1:] == (0, old_index.u.WIDTH)
                and stop - start == len(now['state']) and old_stop - old_start == len(before['state']),
                f'P52 P47 signed index coverage {risk}')
        for level, cut in enumerate(u.CP31):
            for old_line, line in lines:
                scope = f'{risk} CP31={cut} {old_line}/{line}'
                this = decisions(now, level, line, states, len(cuts), len(u.TRIPLES))
                previous = decisions(before, level, old_line, selected, len(earlier), len(old_index.u.TRIPLES))
                require(all(np.array_equal(x, y) for x, y in zip(this, previous, strict=True)),
                        'P52 P47 all retained decisions ' + scope)
                left, right = lane_mapping(now, before, level, old_line, line, selected, scope)
                require(all(np.array_equal(now[key][left], before[key][right])
                            for key in (count, 'drop_fp', 'drop_both')),
                        'P52 P47 signed native counts and deletion flags ' + scope)
                require(all(np.allclose(now[key][left], before[key][right], atol=u.mixture.g.TOL, rtol=0)
                            for key in fields[1:]), 'P52 P47 signed native ranks and margins ' + scope)
                pairs.append((np.arange(start + left.start, start + left.stop, dtype=np.uint32),
                              old_start + right.astype(np.uint32)))
                cases.append(dict(risk=risk, cp=cut, line=line, old_line=old_line, points=len(right)))
    left, right = (np.concatenate(group) for group in zip(*pairs, strict=True))
    require(len(cases) == len(ix.RISK) * u.WIDTH * len(lines) and len(left) > 0
            and np.all(left[1:] > left[:-1]), 'P52 P47 all shared lanes')
    return left, right, cases, thresholds, samples


def compare_static(current, old, products, before, dataset):
    for j, (part, predecessor) in enumerate(zip(products, before, strict=True)):
        key = f'code{j:02d}'
        a = part.recover(current[key][current['static'][j]])
        b = predecessor.recover(old[key][old['static'][j]])
        require(np.array_equal(a.view(np.uint64), b.view(np.uint64)),
                f'P52 P47 {dataset} {part.category} six static FP64 vectors')


def prior(dataset, verify):
    archive_stamp = u.verify_archive()
    folder = ROOT / 'overlap' / dataset
    if not verify:
        folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        grid, older = ix.scan.open_grid(), u.histories()
        record, _ = ix.read_index(dataset, ())
        fields = ('index', 'offsets', 'slots', 'static',
                  *(f'code{i:02d}' for i in range(len(record['categories']))))
        checked, current = ix.read_index(dataset, fields)
        require(checked == record and ix.STATIC == old_index.STATIC, 'P52 index and static labels')
        old_record, old = old_index.read_index(dataset, fields)
        a, b, cases, thresholds, samples = history_mapping(dataset, grid, current['offsets'], older, old)
        library = ix.library(dataset, grid, signals=False)
        historical_library = old_index.library(dataset, older, signals=False)
        products = previous.score_alignment(record, library, dataset)
        before = previous.score_alignment(old_record, historical_library, dataset)
        for part, earlier in zip(library[:2], historical_library[:2], strict=True):
            require(part.samples == earlier.samples and np.array_equal(part.labels, earlier.labels),
                    f'P52 P47 original scorer rows {dataset}')
        signed = JointEvidence(dataset, u.TAG, ix.tag(dataset), record)
        historical = JointEvidence(dataset, old_index.u.TAG, old_index.tag(dataset), old_record)
        compare_books(current, old, products, before, a, b, f'P52 P47 {dataset}')
        compare_static(current, old, products, before, dataset)
        same_joint(signed.read(current['slots'][a]), historical.read(old['slots'][b]), f'P52 P47 {dataset}')
        paths = dict(P52_scan=grid[0] / 'accepted.json', P52_joint=signed.path,
                     P52_index=receipt(ix.tag(dataset)), P47_scan=older[0] / 'accepted.json',
                     P47_joint=historical.path, P47_index=receipt(old_index.tag(dataset)))
        proof = dict(dataset=dataset, stamp=record['stamp'], controls=list(REF), static=list(ix.STATIC),
                     fields=list(FIELDS), counts={'P47': int(len(a))},
                     distinct_P47_positions=int(len(np.unique(b))), lanes=len(cases),
                     total_gate_positions=len(cases) * u.STATE_COUNT, risk_image_pairs=samples,
                     cases=cases, P47_states=thresholds, archive=archive_stamp,
                     sources={key: hashfile(path) for key, path in paths.items()},
                     implementation={name: hashfile(HERE / name) for name in (*SOURCES,
                         '../dual_scale/du_index.py', '../dual_scale/du_run.py',
                         '../../verification/archived.py')})
        draw.fixed(folder / 'accepted.json', proof, verify)
    print('accepted P52 paired overlap', dataset, verify, proof['counts'], proof['lanes'], flush=True)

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
