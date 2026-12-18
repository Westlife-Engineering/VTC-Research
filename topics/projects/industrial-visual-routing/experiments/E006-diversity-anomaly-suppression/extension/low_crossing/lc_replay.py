"""P49 paired product replay and exact overlap with the signed P45 archive."""
from argparse import ArgumentParser
import fcntl
from functools import partial
import os

import numpy as np

import lc_grid as u
import lc_index as ix
import du_replay as previous
import ua_grid as old_grid
import ua_index as old_index
from lc_index import DS, HERE, P33, REF, ROOT, draw, hashfile, require, run_dir

FIELDS = ('counts', 'against', 'mask')
COORDINATES = ('u', 'line', 'state')
SOURCES = ('PLAN.md', 'lc_grid.py', 'lc_run.py', 'lc_index.py', 'lc_points.py', 'lc_replay.py',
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
            and (draw.REPS, draw.DRAWS) == (2000, 2001), 'P49 paired draw definition')
    stage.g = IndexBinding()
    stage.ROOT = ROOT
    stage.AUTH = u.AUTH
    stage.allocate = ix.allocate
    stage.tag = lambda dataset: f'{u.TAG}-{prefix}-{dataset}'
    original = stage.spec

    def spec(dataset):
        design = original(dataset)
        design['low_crossing'] = {name: hashfile(HERE / name) for name in SOURCES}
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
    columns = tuple(dataset + '_' + name for name in ('counts', 'rank', 'minimum'))
    return columns[:2] if dataset == u.K else columns


def history_mapping(dataset, grid, offsets, older, old, *, older_scan=old_index.scan):
    """Pair every full position in the 960 shared risk, concentration, and action lanes."""
    jobs = ix.scan.tasks()
    historic_jobs = older_scan.tasks()
    check_offsets(offsets, jobs, ix.total(grid))
    check_offsets(old['offsets'], historic_jobs, len(old['slots']))
    historical = {name: (j, job) for j, job in enumerate(historic_jobs) for name in (job[0],)}
    levels = np.asarray(u.LEVELS, dtype=np.float64)
    old_levels = older[2][old_grid.CP]
    require(set(historical) == set(old_grid.RISK) <= set(u.RISK)
            and levels.shape == old_levels.shape == (15,) and old_levels.dtype == np.float64
            and np.array_equal(levels.view(np.uint64), old_levels.view(np.uint64)),
            'P49 P45 shared risk and CP31 coordinate labels')
    lines = tuple(sorted(u.HISTORY_LINES, key=lambda pair: pair[1]))
    require(len(lines) == len({a for a, _ in lines}) == len({b for _, b in lines}) == 8
            and all(old_grid.TRIPLES[a] == u.TRIPLES[b] and b in u.DEPLOYABLE_LINES for a, b in lines),
            'P49 P45 shared deployable actions')
    fields = native_fields(dataset)
    count, rank = fields[:2]
    requested = (*COORDINATES, 'drop_fp', 'drop_both', *fields)
    pairs, cases = [], []
    for j, job in enumerate(jobs):
        risk = job[0]
        if risk not in historical:
            continue
        require(np.array_equal(grid[2][risk].view(np.uint64), older[2][risk].view(np.uint64)),
                'P49 P45 FP64 risk axis ' + risk)
        k, old_job = historical[risk]
        now = ix.scan.read(grid, job, requested)
        before = older_scan.read(older, old_job, requested)
        start, stop = map(int, offsets[j:j + 2])
        a, b = map(int, old['offsets'][k:k + 2])
        require(job[1:] == old_job[1:] == (0, len(levels)) and stop - start == len(now['state'])
                and b - a == len(before['state']), f'P49 P45 signed index coverage {risk}')
        for level, cut in enumerate(levels):
            for old_line, line in lines:
                left = lane_positions(now, level, line)
                right = lane_positions(before, level, old_line)
                scope = f'{risk} CP31={cut} {old_line}/{line}'
                require(np.array_equal(now['state'][left], before['state'][right]),
                        'P49 P45 complete coordinates ' + scope)
                cases.append(dict(risk=risk, cp=float(cut), line=int(line), old_line=int(old_line),
                                  points=left.stop - left.start))
                if left.start == left.stop:
                    continue
                require(np.array_equal(now['drop_fp'][left], before['drop_fp'][right])
                        and np.array_equal(now['drop_both'][left], before['drop_both'][right]),
                        'P49 P45 single-deletion flags ' + scope)
                require(np.array_equal(now[count][left], before[count][right])
                        and np.allclose(now[rank][left], before[rank][right], atol=old_grid.g.TOL, rtol=0)
                        and (len(fields) == 2 or np.allclose(now[fields[2]][left], before[fields[2]][right],
                                                             atol=old_grid.g.TOL, rtol=0)),
                        'P49 P45 signed native readings ' + scope)
                pairs.append((np.arange(start + left.start, start + left.stop, dtype=np.uint32),
                              np.arange(a + right.start, a + right.stop, dtype=np.uint32)))
    require(len(cases) == 960 and pairs, 'P49 all 960 historical lanes')
    left, right = (np.concatenate(group) for group in zip(*pairs, strict=True))
    require(np.all(left[1:] > left[:-1]) and len(np.unique(right)) == len(right),
            'P49 P45 one-to-one complete overlap')
    return left, right, cases


def score_alignment(record, library, dataset):
    cal, test, _, products, *_ = library
    require((record['cal'], record['test']) == (cal.sha256, test.sha256)
            and record['categories'] == [product.category for product in products],
            f'P49 overlap score input identity {dataset}')
    return products


def prior(dataset, verify):
    archive_stamp = u.verify_archive()
    folder = ROOT / 'overlap' / dataset
    if not verify:
        folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        grid = ix.scan.open_grid()
        older = old_index.scan.open_grid()
        record, _ = ix.read_index(dataset, ())
        fields = ('index', 'offsets', 'slots', *(f'code{i:02d}' for i in range(len(record['categories']))))
        checked, current = ix.read_index(dataset, fields)
        require(checked == record, 'P49 current index changed')
        old_record, old = old_index.read_index(dataset, fields)
        a, b, cases = history_mapping(dataset, grid, current['offsets'], older, old)
        library = ix.library(dataset, grid, signals=False)
        previous_library = old_index.library(dataset, older, signals=False)
        products = score_alignment(record, library, dataset)
        before = score_alignment(old_record, previous_library, dataset)
        for part, previous_part in zip(library[:2], previous_library[:2], strict=True):
            require(part.samples == previous_part.samples and np.array_equal(part.labels, previous_part.labels),
                    f'P49 P45 original scorer rows {dataset}')
        signed = JointEvidence(dataset, u.TAG, ix.tag(dataset), record)
        historical = JointEvidence(dataset, old_grid.TAG, old_index.tag(dataset), old_record)
        compare_books(current, old, products, before, a, b, f'P49 P45 {dataset}')
        same_joint(signed.read(current['slots'][a]), historical.read(old['slots'][b]), f'P49 P45 {dataset}')
        paths = dict(P49_scan=grid[0] / 'accepted.json', P49_joint=signed.path,
                     P49_index=receipt(ix.tag(dataset)), P45_scan=older[0] / 'accepted.json',
                     P45_joint=historical.path, P45_index=receipt(old_index.tag(dataset)))
        proof = dict(dataset=dataset, stamp=record['stamp'], controls=list(REF), fields=list(FIELDS),
                     counts={'P45': int(len(a))}, lanes=len(cases), cases=cases, archive=archive_stamp,
                     sources={key: hashfile(path) for key, path in paths.items()},
                     implementation={name: hashfile(HERE / name) for name in (*SOURCES,
                         '../upper_action/ua_index.py', '../../verification/archived.py')})
        draw.fixed(folder / 'accepted.json', proof, verify)
    print('accepted P49 paired overlap', dataset, verify, proof['counts'], proof['lanes'], flush=True)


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
