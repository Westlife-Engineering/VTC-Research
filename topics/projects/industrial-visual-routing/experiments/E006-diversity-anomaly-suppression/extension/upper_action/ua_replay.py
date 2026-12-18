"""P45 paired product resampling, joint comparisons, and signed P34/P39/P40 overlap."""
from argparse import ArgumentParser
import fcntl
from functools import lru_cache, partial
import os

import numpy as np

import ua_grid as u
import ua_index as ix
from ua_index import DS, HERE, P33, REF, ROOT, digest, draw, hashfile, load, require, run_dir
from ua_probe import CUBE_ACTION, CUBE_CASES

FIELDS = ('counts', 'against', 'mask')
COORDINATES = ('u', 'line', 'state')
SOURCES = ('PLAN.md', 'ua_grid.py', 'ua_run.py', 'ua_index.py', 'ua_points.py', 'ua_replay.py')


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
            and (draw.REPS, draw.DRAWS) == (2000, 2001), 'P45 paired draw definition')
    stage.g = IndexBinding()
    stage.ROOT = ROOT
    stage.AUTH = ix.AUTH
    stage.allocate = ix.allocate
    stage.tag = lambda dataset: 'upper-action-' + prefix + '-' + dataset
    original = stage.spec

    def spec(dataset):
        design = original(dataset)
        design['upper_action'] = {name: hashfile(HERE / name) for name in SOURCES}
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


def check_offsets(offsets, jobs, size):
    require(offsets.dtype == np.int64 and offsets.shape == (len(jobs) + 1,) and offsets[0] == 0
            and offsets[-1] == size and np.all(offsets[:-1] <= offsets[1:]), 'P45 overlap offsets')


def lane_positions(row, level, line):
    first, stop = np.searchsorted(row['u'], (level, level + 1))
    a, b = np.searchsorted(row['line'][first:stop], (line, line + 1)) + first
    return slice(a, b)


def lane_mapping(new, old, level, old_level):
    """Compare both directions of complete coverage on each historical action."""
    for old_line, new_line in u.HISTORY_LINES:
        a = lane_positions(new, level, new_line)
        b = lane_positions(old, old_level, old_line)
        require(np.array_equal(new['state'][a], old['state'][b]),
                f'P45 history states CP31 {level}/{old_level}, line {new_line}/{old_line}')
        yield a, b


def threshold_history(grid, offsets, histories, old_indices):
    """Return exact position pairs for all 480 shared risk, CP31 and action lanes."""
    newer_jobs = ix.scan.tasks()
    check_offsets(offsets, newer_jobs, ix.total(grid))
    positions, lane_counts = {'P34': [], 'P39': []}, {'P34': [], 'P39': []}
    readers = {'P34': u.surface, 'P39': u.weighted}
    prior_jobs = {}
    for source, reader in readers.items():
        history = histories[source]
        jobs = reader.tasks(history[2])
        check_offsets(old_indices[source]['offsets'], jobs, len(old_indices[source]['slots']))
        prior_jobs[source] = {job: i for i, job in enumerate(jobs)}

    @lru_cache(maxsize=1)
    def read_old(source, job):
        row = readers[source].read(histories[source], job, COORDINATES)
        j = prior_jobs[source][job]
        a, b = old_indices[source]['offsets'][j:j + 2]
        require(b - a == len(row['state']), 'P45 historical tile index coverage')
        return row, int(a)

    for j, job in enumerate(newer_jobs):
        risk, first, stop = job
        source = 'P39' if risk in u.TAILS else 'P34'
        old_axes = histories[source][2]
        require(u.mixture.same_bits(grid[2][risk], old_axes[risk]), 'P45 overlap risk axis ' + risk)
        now = ix.scan.read(grid, job, COORDINATES)
        start, end = offsets[j:j + 2]
        require(end - start == len(now['state']), 'P45 current tile index coverage')
        for level in range(first, stop):
            cut = grid[2][u.CP][level]
            old_cp = old_axes[u.CP]
            if source == 'P39':
                old_level = level
                require(old_cp[old_level] == cut, 'P45 P39 CP31 overlap')
                old_job = risk, 0, u.WIDTH
            else:
                old_level = int(np.searchsorted(old_cp, cut))
                begin = old_level // u.h.BATCH * u.h.BATCH
                require(old_level < len(old_cp), 'P45 P34 CP31 overlap')
                old_job = risk, begin, min(begin + u.h.BATCH, len(old_cp))
            old, old_start = read_old(source, old_job)
            for (old_line, new_line), (a, b) in zip(u.HISTORY_LINES, lane_mapping(now, old, level, old_level),
                                                  strict=True):
                positions[source].append((np.arange(start + a.start, start + a.stop, dtype=np.uint32),
                                          np.arange(old_start + b.start, old_start + b.stop, dtype=np.uint32)))
                lane_counts[source].append(dict(risk=risk, cp=float(cut), line=new_line,
                                                old_line=old_line, points=a.stop - a.start))
    for source, expected in (('P34', len(u.h.RISK)), ('P39', len(u.TAILS))):
        require(len(lane_counts[source]) == expected * u.WIDTH * len(u.HISTORY_LINES),
                f'P45 {source} shared lane coverage')
        left, right = (np.concatenate(group) for group in zip(*positions[source], strict=True))
        require(len(left) > 0 and np.all(left[1:] > left[:-1]) and len(np.unique(right)) == len(right),
                f'P45 {source} overlap is one-to-one')
        positions[source] = left, right
    return positions, lane_counts


def cube_history(grid, offsets, cube, where):
    """Map both absolute P40 gates to the complete P45 lambda-16 lane."""
    require(where['offsets'].shape == (cube.GATE_COUNT + 1,) and where['full'].ndim == 1
            and len(where['full']) == len(where['slots']), 'P40 index coverage')
    current_jobs = {job[0]: (j, job) for j, job in enumerate(ix.scan.tasks())}
    action = np.asarray([[cube.fc_scan.f.ENDPOINT[arm] for arm in CUBE_ACTION]], np.uint16)
    cell, = cube.fc_scan.positions(action)
    line = u.TRIPLES.index(CUBE_ACTION)
    current, old, labels = [], [], []
    for risk, t, cut in CUBE_CASES:
        gate = cube.GATES.index((cube.fc_scan.f.RISKS.index(risk), t, cut))
        require(cube.fc_scan.key(gate) == dict(gate=gate, risk=risk, t=t, u=cut, cp=u.CP), 'P40 gate labels')
        a, b = where['offsets'][gate:gate + 2]
        prior = where['full'][a:b]
        before = int(np.searchsorted(prior, cell))
        require(before < len(prior) and prior[before] == cell, f'P40 complete lambda-16 gate {gate}')
        j, job = current_jobs[risk]
        row = ix.scan.read(grid, job, COORDINATES)
        require(len(row['state']) == offsets[j + 1] - offsets[j], 'P45 lambda-16 tile coverage')
        level = int(np.searchsorted(grid[2][u.CP], cut))
        require(grid[2][u.CP][level] == cut, 'P45 lambda-16 CP31 threshold')
        z = int(np.searchsorted(grid[2][risk], t))
        lane = lane_positions(row, level, line)
        states = row['state'][lane]
        after = int(np.searchsorted(states, z))
        require(after < len(states) and states[after] == z, f'P45 complete lambda-16 gate {gate}')
        current.append(int(offsets[j]) + lane.start + after)
        old.append(int(a) + before)
        labels.append(dict(risk=risk, t=t, cp=cut, gate=gate, line=line, state=z, points=1))
    return (np.asarray(current, dtype=np.uint32), np.asarray(old, dtype=np.uint32)), labels


class JointEvidence:
    """Read only signed joint tiles that intersect the requested positions."""

    def __init__(self, dataset, prefix, index_tag, index_record):
        tag = prefix + '-joint-' + dataset
        self.folder = run_dir(tag)
        self.path = self.folder / 'accepted.json'
        self.record = load(self.path)
        spec = self.record['spec']
        self.width = spec['block']
        self.size = self.record['unique']
        self.stamp = digest(spec)
        require(self.record['run'] == self.folder.name and spec['dataset'] == dataset
                and self.record['config'] == hashfile(self.folder / 'config.json')
                and spec['index'] == index_record['stamp'] and self.size == index_record['distinct']
                and tuple(spec['reference']) == REF and tuple(spec['columns']) == draw.FIELDS
                and spec['bits'] == 'big, 2000 draws excluding observed' and self.width == joint.BLOCK
                and set(self.record['tiles']) == {str(a) for a in range(0, self.size, self.width)},
                f'{tag} accepted joint layout')
        tags = (index_tag, prefix + '-bootstrap-' + dataset, 'tri-frontier-paired-' + dataset)
        require(spec['parents'] == {name: hashfile(receipt(name)) for name in tags}, f'{tag} signed parents')

    def read(self, slots):
        require(slots.dtype.kind == 'u' and slots.ndim == 1 and np.all(slots < self.size),
                f'{self.path} joint slot bounds')
        result = dict(counts=np.empty((len(slots), len(draw.FIELDS)), np.int16),
                      against=np.empty((len(slots), len(REF)), np.int16),
                      mask=np.empty((len(slots), draw.REPS // 8), np.uint8))
        order = np.argsort(slots, kind='stable')
        ordered = slots[order]
        for first, a, b in ix.fold.runs(ordered // self.width * self.width):
            folder = self.folder / 'tiles' / f'{first:08d}'
            meta = folder / 'accepted.json'
            item = load(meta)
            stop = min(first + self.width, self.size)
            require(self.record['tiles'][str(first)] == hashfile(meta) and
                    item['spec'] == dict(stamp=self.stamp, first=first, stop=stop)
                    and set(item['files']) == set(FIELDS), f'{self.path} signed tile {first}')
            for key, values in draw.reopen(folder, item['files']).items():
                require(values.shape == (stop - first, result[key].shape[1])
                        and values.dtype == result[key].dtype, f'{self.path} {key} tile shape')
                result[key][order[a:b]] = values[ordered[a:b] - first]
        return result


def score_alignment(record, library, dataset):
    cal, test, _, products, *_ = library
    require((record['cal'], record['test']) == (cal.sha256, test.sha256)
            and record['categories'] == [product.category for product in products],
            f'P45 overlap score input identity {dataset}')
    return products


def compare_books(current, previous, now_products, old_products, first, second, scope):
    """Compare FP64 score vectors because each index has its own code alphabet."""
    first = np.r_[np.arange(len(REF)), first.astype(np.int64) + len(REF)]
    second = np.r_[np.arange(len(REF)), second.astype(np.int64) + len(REF)]
    for j, (now, old) in enumerate(zip(now_products, old_products, strict=True)):
        require(now.category == old.category and now.n == old.n and np.array_equal(now.y, old.y)
                and now.calgroups == old.calgroups and now.testgroups == old.testgroups,
                f'{scope} {now.category} scorer row and draw groups')
        name = f'code{j:02d}'
        for a in range(0, len(first), 2048):
            i, k = first[a:a + 2048], second[a:a + 2048]
            left = current[name][current['index'][j, i]]
            right = previous[name][previous['index'][j, k]]
            require(np.array_equal(now.recover(left).view(np.uint64), old.recover(right).view(np.uint64)),
                    f'{scope} {now.category} FP64 scores, including original controls')


def same_joint(current, historical, scope):
    require(current.keys() == historical.keys() == set(FIELDS), f'{scope} joint fields')
    for key in FIELDS:
        require(np.array_equal(current[key], historical[key]), f'{scope} paired overlap {key}')


def prior(dataset, verify):
    folder = ROOT / 'overlap' / dataset
    if not verify:
        folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        grid = ix.scan.open_grid()
        record, _ = ix.read_index(dataset, ())
        fields = ('index', 'offsets', 'slots', *(f'code{i:02d}' for i in range(len(record['categories']))))
        current_record, current = ix.read_index(dataset, fields)
        require(current_record == record, 'P45 index changed')
        library = ix.library(dataset, grid, signals=False)
        products = score_alignment(record, library, dataset)
        older, tails = u.histories()
        histories = {'P34': older, 'P39': tails}
        u.score_source()
        import fc_index as cube
        import tm_index as mixture

        indexes = {'P34': ix.surface, 'P39': mixture, 'P40': cube}
        prefix = {'P34': 'surface', 'P39': 'mixture', 'P40': 'cube'}
        old_records, old_indexes = {}, {}
        for source, module in indexes.items():
            requested = (*fields, 'full') if source == 'P40' else fields
            old_records[source], old_indexes[source] = module.read_index(dataset, requested)
        pairs, cases = threshold_history(grid, current['offsets'], histories, old_indexes)
        pairs['P40'], cases['P40'] = cube_history(grid, current['offsets'], cube, old_indexes['P40'])
        signed = JointEvidence(dataset, 'upper-action', ix.tag(dataset), record)
        source_books = {'P45_scan': grid[0] / 'accepted.json', 'P45_joint': signed.path,
                        'P45_index': receipt(ix.tag(dataset)), 'P34_scan': older[0] / 'accepted.json',
                        'P39_scan': tails[0] / 'accepted.json', 'P40_scan': receipt(ix.scan.P40)}
        counts = {}
        for source, module in indexes.items():
            a, b = pairs[source]
            old_record = old_records[source]
            old_library = (ix.surface.library(dataset, older) if source != 'P40' else cube.library(dataset))
            old_products = score_alignment(old_record, old_library, dataset)
            for part, before in zip(library[:2], old_library[:2], strict=True):
                require(part.samples == before.samples and np.array_equal(part.labels, before.labels),
                        f'{source} scorer rows {dataset}')
            source_tag = module.tag(dataset)
            historical = JointEvidence(dataset, prefix[source], source_tag, old_record)
            compare_books(current, old_indexes[source], products, old_products, a, b, f'{dataset} {source}')
            same_joint(signed.read(current['slots'][a]), historical.read(old_indexes[source]['slots'][b]),
                       f'{dataset} {source}')
            source_books.update({source + '_index': receipt(source_tag), source + '_joint': historical.path})
            counts[source] = len(a)
            print('P45 paired overlap', dataset, source, counts[source], flush=True)
        proof = dict(dataset=dataset, stamp=record['stamp'], controls=list(REF), fields=list(FIELDS),
                     counts=counts, cases=cases, sources={name: hashfile(path) for name, path in source_books.items()},
                     implementation=hashfile(__file__))
        draw.fixed(folder / 'accepted.json', proof, verify)
    print('accepted P45 paired overlap', dataset, verify, counts, flush=True)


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
