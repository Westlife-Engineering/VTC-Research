"""P50 paired product replay and signed overlap with the P39 tail-mixture archive."""
from argparse import ArgumentParser
from collections import defaultdict
import fcntl
from functools import partial
import os

import numpy as np

import tw_grid as u
import tw_index as ix
import du_replay as previous
import tm_index as old_index
from tw_index import DS, HERE, P33, REF, ROOT, draw, hashfile, require, run_dir

FIELDS = ('counts', 'against', 'mask')
COORDINATES = ('u', 'line', 'state')
SOURCES = ('PLAN.md', 'tw_grid.py', 'tw_run.py', 'tw_index.py', 'tw_points.py', 'tw_replay.py',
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
            and (draw.REPS, draw.DRAWS) == (2000, 2001), 'P50 paired draw definition')
    stage.g = IndexBinding()
    stage.ROOT = ROOT
    stage.AUTH = u.AUTH
    stage.allocate = ix.allocate
    stage.tag = lambda dataset: f'{u.TAG}-{prefix}-{dataset}'
    original = stage.spec

    def spec(dataset):
        design = original(dataset)
        design['tail_width'] = {name: hashfile(HERE / name) for name in SOURCES}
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


def historical_levels(older):
    """Map current CP31 columns to exact P39 gate coordinates."""
    cuts = np.asarray(u.LEVELS, dtype=np.float64)
    previous = older[2][u.h.CP]
    selected = np.searchsorted(previous, cuts)
    require(cuts.shape == (u.WIDTH,) and previous.dtype == np.float64
            and (selected < len(previous)).all()
            and np.array_equal(cuts.view(np.uint64), previous[selected].view(np.uint64)),
            'P50 P39 shared CP31 levels')
    return [(int(level), float(cut)) for level, cut in zip(selected, cuts, strict=True)]


def history_mapping(dataset, grid, offsets, older, historical):
    """Pair the four shared directions for all sign-equivalent P50 risk labels."""
    jobs = ix.scan.tasks()
    old_jobs = u.weighted.tasks(older[2])
    check_offsets(offsets, jobs, ix.total(grid))
    check_offsets(historical['offsets'], old_jobs, len(historical['slots']))
    levels = historical_levels(older)
    lines = tuple(sorted(u.HISTORY_LINES, key=lambda pair: pair[1]))
    require(len(lines) == len({a for a, _ in lines}) == len({b for _, b in lines}) == 4
            and all(u.h.TRIPLES[a] == u.TRIPLES[b] for a, b in lines), 'P50 P39 shared actions')
    fields = native_fields(dataset)
    count, rank = fields[:2]
    requested = (*COORDINATES, 'drop_fp', 'drop_both', *fields)
    old_locations = {job[0]: (j, job) for j, job in enumerate(old_jobs)}
    by_source = defaultdict(list)
    for j, job in enumerate(jobs):
        if job[0] in u.PRIOR:
            by_source[u.PRIOR[job[0]]].append((j, job))
    require(sum(map(len, by_source.values())) == len(u.PRIOR)
            and set(by_source) <= set(old_locations), 'P50 P39 risk label coverage')
    positions = {}
    lane_cases = {}
    for source, family in by_source.items():
        k, old_job = old_locations[source]
        before = u.weighted.read(older, old_job, requested)
        a, b = map(int, historical['offsets'][k:k + 2])
        require(b - a == len(before['state']), f'P50 P39 signed index coverage {source}')
        for j, job in family:
            risk = job[0]
            require(np.array_equal(grid[2][risk].view(np.uint64), older[2][source].view(np.uint64)),
                    f'P50 P39 risk axis {risk}/{source}')
            now = ix.scan.read(grid, job, requested)
            start, stop = map(int, offsets[j:j + 2])
            require(job[1:] == (0, u.WIDTH) and stop - start == len(now['state']),
                    f'P50 new signed index coverage {risk}')
            pairs, cases = [], []
            for level, (old_level, cut) in enumerate(levels):
                for old_line, line in lines:
                    left = lane_positions(now, level, line)
                    right = lane_positions(before, old_level, old_line)
                    scope = f'{risk}/{source} CP31={cut} {old_line}/{line}'
                    require(np.array_equal(now['state'][left], before['state'][right]),
                            'P50 P39 complete coordinates ' + scope)
                    cases.append(dict(risk=risk, historical=source, cp=cut, line=int(line),
                                      old_line=int(old_line), points=left.stop - left.start))
                    if left.start == left.stop:
                        continue
                    require(np.array_equal(now['drop_fp'][left], before['drop_fp'][right])
                            and np.array_equal(now['drop_both'][left], before['drop_both'][right]),
                            'P50 P39 single-deletion flags ' + scope)
                    require(np.array_equal(now[count][left], before[count][right])
                            and np.allclose(now[rank][left], before[rank][right], atol=u.mixture.g.TOL, rtol=0)
                            and (len(fields) == 2 or np.allclose(now[fields[2]][left], before[fields[2]][right],
                                                               atol=u.mixture.g.TOL, rtol=0)),
                            'P50 P39 signed native readings ' + scope)
                    pairs.append((np.arange(start + left.start, start + left.stop, dtype=np.uint32),
                                  np.arange(a + right.start, a + right.stop, dtype=np.uint32)))
            lane_cases[j] = cases
            if pairs:
                first, second = (np.concatenate(group) for group in zip(*pairs, strict=True))
                require(np.all(first[1:] > first[:-1]) and len(np.unique(second)) == len(second),
                        'P50 P39 one-to-one overlap inside each current risk')
                positions[j] = first, second
    cases = [item for j in sorted(lane_cases) for item in lane_cases[j]]
    require(len(cases) == len(u.PRIOR) * u.WIDTH * len(lines) and positions, 'P50 historical lane coverage')
    left, right = (np.concatenate(group) for group in zip(*(positions[j] for j in sorted(positions)), strict=True))
    require(np.all(left[1:] > left[:-1]), 'P50 increasing current position order')
    return left, right, cases


def score_alignment(record, library, dataset):
    cal, test, _, products, *_ = library
    require((record['cal'], record['test']) == (cal.sha256, test.sha256)
            and record['categories'] == [product.category for product in products],
            f'P50 overlap score input identity {dataset}')
    return products


def prior(dataset, verify):
    archive_stamp = u.verify_archive()
    folder = ROOT / 'overlap' / dataset
    if not verify:
        folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        grid = ix.scan.open_grid()
        original, older = u.histories()
        record, _ = ix.read_index(dataset, ())
        fields = ('index', 'offsets', 'slots', *(f'code{i:02d}' for i in range(len(record['categories']))))
        checked, current = ix.read_index(dataset, fields)
        require(checked == record, 'P50 current index changed')
        old_record, old = old_index.read_index(dataset, fields)
        a, b, cases = history_mapping(dataset, grid, current['offsets'], older, old)
        library = ix.library(dataset, grid, signals=False)
        historical_library = ix.surface.library(dataset, original)
        products = score_alignment(record, library, dataset)
        before = score_alignment(old_record, historical_library, dataset)
        for part, earlier in zip(library[:2], historical_library[:2], strict=True):
            require(part.samples == earlier.samples and np.array_equal(part.labels, earlier.labels),
                    f'P50 P39 original scorer rows {dataset}')
        signed = JointEvidence(dataset, u.TAG, ix.tag(dataset), record)
        historical = JointEvidence(dataset, 'mixture', old_index.tag(dataset), old_record)
        compare_books(current, old, products, before, a, b, f'P50 P39 {dataset}')
        same_joint(signed.read(current['slots'][a]), historical.read(old['slots'][b]), f'P50 P39 {dataset}')
        paths = dict(P50_scan=grid[0] / 'accepted.json', P50_joint=signed.path,
                     P50_index=receipt(ix.tag(dataset)), P39_scan=older[0] / 'accepted.json',
                     P39_joint=historical.path, P39_index=receipt(old_index.tag(dataset)))
        proof = dict(dataset=dataset, stamp=record['stamp'], controls=list(REF), fields=list(FIELDS),
                     counts={'P39': int(len(a))}, different_P39_positions=int(len(np.unique(b))),
                     lanes=len(cases), cases=cases, archive=archive_stamp,
                     sources={key: hashfile(path) for key, path in paths.items()},
                     implementation={name: hashfile(HERE / name) for name in (*SOURCES,
                         '../tail_mixture/tm_index.py', '../../verification/archived.py')})
        draw.fixed(folder / 'accepted.json', proof, verify)
    print('accepted P50 paired overlap', dataset, verify, proof['counts'], proof['lanes'], flush=True)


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
