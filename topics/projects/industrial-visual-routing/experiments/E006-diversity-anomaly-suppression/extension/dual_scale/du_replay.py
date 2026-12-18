"""P47 signed product resampling, joint wins, and historical CP31 overlap."""
from argparse import ArgumentParser
import fcntl
from functools import lru_cache, partial
from pathlib import Path
import os
import sys

import numpy as np

import du_grid as u
import du_index as ix
from du_index import DS, EXT, HERE, P33, REF, ROOT, draw, hashfile, load, require, run_dir

sys.path.insert(0, str(EXT / 'upper_action'))
from ua_replay import JointEvidence, compare_books, same_joint

FIELDS = ('counts', 'against', 'mask')
COORDINATES = ('u', 'line', 'state')
SOURCES = ('PLAN.md', 'du_grid.py', 'du_run.py', 'du_index.py', 'du_points.py', 'du_replay.py')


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
            and (draw.REPS, draw.DRAWS) == (2000, 2001), 'P47 paired draw definition')
    stage.g = IndexBinding()
    stage.ROOT = ROOT
    stage.AUTH = u.AUTH
    stage.allocate = ix.allocate
    stage.tag = lambda dataset: f'{u.TAG}-{prefix}-{dataset}'
    original = stage.spec

    def spec(dataset):
        design = original(dataset)
        design['dual_scale'] = {name: hashfile(HERE / name) for name in SOURCES}
        return design

    stage.spec = spec
    return stage


boot = bind_stage('te_bootstrap', 'bootstrap')
boot.alerts = ix.private_stage('te_alarms')
boot.alerts.g = ix
boot.precision = ix.private_stage('te_precision')
joint = bind_stage('te_joint', 'joint')
joint.boot = boot

READERS = {'P34': u.surface, 'P39': u.weighted}
PREFIXES = {'P34': 'surface', 'P39': 'mixture'}


def receipt(tag):
    return run_dir(tag) / 'accepted.json'


def check_offsets(offsets, jobs, size):
    require(offsets.dtype == np.int64 and offsets.shape == (len(jobs) + 1,) and offsets[0] == 0
            and offsets[-1] == size and np.all(offsets[:-1] <= offsets[1:]), 'P47 overlap offsets')


def lane_positions(row, level, line):
    first, stop = np.searchsorted(row['u'], (level, level + 1))
    a, b = np.searchsorted(row['line'][first:stop], (line, line + 1)) + first
    return slice(int(a), int(b))


def lane_mapping(new, old, level, old_level):
    """Match the complete state sets in both directions for all four old lines."""
    for old_line, new_line in u.HISTORY_LINES:
        a = lane_positions(new, level, new_line)
        b = lane_positions(old, old_level, old_line)
        require(np.array_equal(new['state'][a], old['state'][b]),
                f'P47 historical states CP31 {level}/{old_level}, line {new_line}/{old_line}')
        yield a, b


def historical_levels(source, axes):
    """P34 uses all observed CP31 breaks, P39 has an explicit subset of cuts."""
    old_cp = axes['CP31']
    for level, cut in enumerate(u.CP31):
        old_level = int(np.searchsorted(old_cp, cut))
        if source == 'P39' and (old_level == len(old_cp) or old_cp[old_level] != cut):
            continue
        require(old_level < len(old_cp), 'P47 P34 historical CP31 coordinate')
        if source == 'P39':
            first, stop = 0, len(old_cp)
        else:
            first = old_level // u.h.BATCH * u.h.BATCH
            stop = min(first + u.h.BATCH, len(old_cp))
        yield level, float(cut), old_level, first, stop


def threshold_history(grid, offsets, histories, old_indices):
    """Map each P34/P39 historical CP31 lane to P47 complete-point positions."""
    jobs = ix.scan.tasks()
    check_offsets(offsets, jobs, ix.total(grid))
    locations, cases, old_jobs = {name: [] for name in READERS}, {name: [] for name in READERS}, {}
    expected = {name: 0 for name in READERS}
    for source, reader in READERS.items():
        prior_jobs = reader.tasks(histories[source][2])
        offset = old_indices[source]['offsets']
        check_offsets(offset, prior_jobs, len(old_indices[source]['slots']))
        old_jobs[source] = {job: j for j, job in enumerate(prior_jobs)}

    @lru_cache(maxsize=1)
    def history_tile(source, job):
        old = READERS[source].read(histories[source], job, COORDINATES)
        j = old_jobs[source][job]
        start, stop = old_indices[source]['offsets'][j:j + 2]
        require(stop - start == len(old['state']), f'P47 {source} historical tile index coverage')
        return old, int(start)

    require(tuple(old for old, _ in u.HISTORY_LINES) == (2, 3, 6, 7)
            and all(u.TRIPLES[new] == u.h.TRIPLES[old] for old, new in u.HISTORY_LINES),
            'P47 shared CP31 action identities')
    for j, job in enumerate(jobs):
        risk = job[0]
        source = 'P34' if risk in u.h.RISK else 'P39'
        old_axes = histories[source][2]
        require(np.array_equal(grid[2][risk].view(np.uint64), old_axes[risk].view(np.uint64)),
                'P47 overlap risk axis ' + risk)
        now = ix.scan.read(grid, job, COORDINATES)
        start, stop = map(int, offsets[j:j + 2])
        require(stop - start == len(now['state']), 'P47 current tile index coverage')
        levels = tuple(historical_levels(source, old_axes))
        require(len(levels) == (8 if source == 'P34' else 7)
                and (source == 'P34' or {cut for _, cut, *_ in levels} == set(u.CP31) - {.47}),
                f'P47 shared CP31 cut coverage {risk}')
        expected[source] += len(levels) * len(u.HISTORY_LINES)
        for level, cut, old_level, a, b in levels:
            old, old_start = history_tile(source, (risk, a, b))
            for (old_line, new_line), (left, right) in zip(
                    u.HISTORY_LINES, lane_mapping(now, old, level, old_level), strict=True):
                locations[source].append((np.arange(start + left.start, start + left.stop, dtype=np.uint32),
                                          np.arange(old_start + right.start, old_start + right.stop, dtype=np.uint32)))
                cases[source].append(dict(risk=risk, cp=cut, line=int(new_line), old_line=int(old_line),
                                          points=int(left.stop - left.start)))
    pairs = {}
    for source in READERS:
        require(cases[source] and len(cases[source]) == expected[source], f'P47 {source} lane coverage')
        left, right = (np.concatenate(group) for group in zip(*locations[source], strict=True))
        require(np.all(left[1:] > left[:-1]) and len(np.unique(right)) == len(right),
                f'P47 {source} one-to-one overlap')
        pairs[source] = left, right
    return pairs, cases


def score_alignment(record, library, dataset):
    cal, test, _, products, *_ = library
    require((record['cal'], record['test']) == (cal.sha256, test.sha256)
            and record['categories'] == [product.category for product in products],
            f'P47 overlap score input identity {dataset}')
    return products


def prior(dataset, verify):
    archive_stamp = u.verify_archive()
    import tm_index as mixture

    folder = ROOT / 'overlap' / dataset
    if not verify:
        folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        grid = ix.scan.open_grid()
        record, _ = ix.read_index(dataset, ())
        fields = ('index', 'offsets', 'slots', *(f'code{i:02d}' for i in range(len(record['categories']))))
        current_record, current = ix.read_index(dataset, fields)
        require(current_record == record, 'P47 index changed')
        library = ix.library(dataset, grid, signals=False)
        products = score_alignment(record, library, dataset)
        histories = {name: reader.open_grid() for name, reader in READERS.items()}
        indexes = {'P34': ix.surface, 'P39': mixture}
        old_records, old_indexes = {}, {}
        for source, module in indexes.items():
            old_records[source], old_indexes[source] = module.read_index(dataset, fields)
        pairs, cases = threshold_history(grid, current['offsets'], histories, old_indexes)
        signed = JointEvidence(dataset, u.TAG, ix.tag(dataset), record)
        parents = {'P47_scan': grid[0] / 'accepted.json', 'P47_joint': signed.path,
                   'P47_index': receipt(ix.tag(dataset))}
        old_library = ix.surface.library(dataset, histories['P34'])
        for part, before in zip(library[:2], old_library[:2], strict=True):
            require(part.samples == before.samples and np.array_equal(part.labels, before.labels),
                    f'P47 historical scorer rows {dataset}')
        counts = {}
        for source, module in indexes.items():
            a, b = pairs[source]
            old_products = score_alignment(old_records[source], old_library, dataset)
            source_tag = module.tag(dataset)
            old = JointEvidence(dataset, PREFIXES[source], source_tag, old_records[source])
            compare_books(current, old_indexes[source], products, old_products, a, b, f'{dataset} {source}')
            same_joint(signed.read(current['slots'][a]), old.read(old_indexes[source]['slots'][b]),
                       f'{dataset} {source}')
            parents.update({source + '_index': receipt(source_tag), source + '_joint': old.path,
                            source + '_scan': histories[source][0] / 'accepted.json'})
            counts[source] = int(len(a))
            print('P47 paired overlap', dataset, source, counts[source], flush=True)
        inputs = {name: hashfile(path) for name, path in parents.items()}
        proof = dict(dataset=dataset, stamp=record['stamp'], controls=list(REF), fields=list(FIELDS),
                     counts=counts, cases=cases, sources=inputs, archive=archive_stamp,
                     implementation={name: hashfile(path) for name, path in {
                         'du_replay.py': Path(__file__),
                         'ua_replay.py': EXT / 'upper_action' / 'ua_replay.py',
                         'archived.py': EXT.parent / 'verification' / 'archived.py',
                     }.items()})
        draw.fixed(folder / 'accepted.json', proof, verify)
    print('accepted P47 paired overlap', dataset, verify, counts, flush=True)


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
