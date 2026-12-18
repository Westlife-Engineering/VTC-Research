"""Read the already accepted P42 and P47 comparisons on the original coordinates."""
import csv
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
import sys

import numpy as np

from common6 import DS, R, digest, hashfile, load, run_dir
from ct_metrics import TOL, batches, require


HERE = Path(__file__).resolve().parent
EXT = HERE.parent
CONFIG = {'P42': ('mixture_cube', 'mc', 'mixture-action-cube'),
          'P47': ('dual_scale', 'du', 'dual-scale')}
GROUPS = {'P42': ('LR_3',), 'P47': ('LR_3', 'LR_5', 'FO_3', 'FO_5')}
LINES = ((0, 2), (1, 3), (4, 6), (5, 7))
SUMMARY_GROUPS = dict(P42=GROUPS['P42'], P47=(*GROUPS['P47'], 'all'))
EXPECTED = {'P42': (83,), 'P47': (140892, 5044, 78026, 55120)}
TARGETS = ('raw', 'all12', 'spare_iso_omit')
METRICS = ('micro', 'fp', 'tp', 'inclusive_micro', 'inclusive_fp', 'strict_micro',
           'strict_fp', 'AUROC', 'AP', 'micro05', 'rounded_AUROC', 'rounded_AP',
           'rounded_micro05')
FR = 'X_OO_8_FR'
FO = 'X_OO_8_FO'
PRODUCT_N = dict(VisA=12, MVTec=15, KSDD2=1)
RAW_MASK = np.uint64((1 << 24) - 1)


def csv_rows(path):
    with path.open(newline='', encoding='utf8') as stream:
        return list(csv.DictReader(stream))


def receipt_file(tag):
    return run_dir(tag) / 'accepted.json'


def archive_paths(stage):
    folder, _, scan = CONFIG[stage]
    root = R / 'extension' / folder
    stem = 'mixture-cube' if stage == 'P42' else scan
    paths = {'scan': receipt_file(scan),
             'summary': root / ('tree_summary.json' if stage == 'P42' else 'action_summary.json'),
             'index_protocol': root / ('positions/accepted.json' if stage == 'P42' else 'index.json')}
    tags = [scan]
    for dataset in DS:
        for kind in ('index', 'bootstrap', 'joint'):
            tag = f'{stem}-{kind}-{dataset}'
            tags.append(tag)
            paths[f'{kind}_{dataset}'] = receipt_file(tag)
        paths[f'points_{dataset}'] = root / 'points' / dataset / 'accepted.json'
    return paths, tags


@dataclass
class Selection:
    stage: str
    coordinates: np.ndarray
    positions: np.ndarray
    thresholds: np.ndarray
    observed: dict
    scope: list
    history: dict
    grid: object
    offsets: np.ndarray
    smoke: bool


@dataclass
class Codebook:
    record: dict
    arrays: dict
    parts: list
    observed: tuple
    code_observed: list


class Archive:
    def __init__(self, stage, *, smoke=False):
        self.stage = stage
        self.smoke = smoke
        folder, stem, _ = CONFIG[stage]
        for name in (folder, 'operations'):
            sys.path.insert(0, str(EXT / name))
        self.scan, self.index, self.point, self.replay = [
            import_module(f'{stem}_{k}') for k in ('run', 'index', 'points', 'replay')]
        require(tuple(self.index.DS) == DS and len(self.index.REF) == 24, 'signed comparison controls')
        self.paths, _ = archive_paths(stage)
        self.source_hashes = {k: hashfile(v) for k, v in self.paths.items()}
        summary = load(self.paths['summary'])
        self.public = summary['report']
        require(summary['stamp'] == digest(self.public) and self.public['stage'] == stage,
                'signed original publication')
        binding = self.public['sources']
        require(binding['scan'] == self.source_hashes['scan'], 'historical scan receipt')
        if stage == 'P42':
            require(binding['positions'] == self.source_hashes['index_protocol'], 'P42 historical coordinates')
        for d in DS:
            for kind in ('index', 'points', 'joint'):
                key = (f'{d}_{kind}' if stage == 'P47' else
                       f'{"paired" if kind == "joint" else kind}_{d}')
                require(binding[key] == self.source_hashes[f'{kind}_{d}'],
                        f'{stage} published {kind} source for {d}')

    def public_rows(self, name):
        if self.stage == 'P42':
            path = self.index.HERE / 'results' / 'tree' / (name + '.csv')
        else:
            path = self.index.HERE / 'results' / 'paired' / (name + '.csv')
        proof = self.public['tables'][name]
        require(path.stat().st_size == proof['bytes'] and hashfile(path) == proof['sha256'],
                f'{self.stage} published {name}')
        rows = csv_rows(path)
        require(len(rows) == proof['rows'], f'{self.stage} table cardinality {name}')
        return rows

    def p42_select(self, grid):
        source = self.index.mc_scan
        low, background = 'X_RO_2_LR', 'A5_side_3'
        endpoints = source.positions(np.array([[source.ENDPOINT[a] for a in (low, u, background)]
                                               for u in (FR, FO)], dtype=np.uint16))
        _, where = self.index.read_positions(('offsets', 'full'), grid)
        historical = {}
        for name in sorted(key for key in self.public['tables'] if key.startswith('positions')):
            for row in self.public_rows(name):
                if row['L'] == low and row['B'] == background and row['U'] in (FR, FO):
                    cell = (int(row['gate']), row['U'])
                    require(cell not in historical, 'P42 duplicate published position')
                    historical[cell] = row
        both_historical = sorted(g for g in range(self.index.GATE_COUNT)
                                 if all((g, arm) in historical for arm in (FR, FO)))
        require(len(both_historical) == EXPECTED['P42'][0], 'P42 historical common complete')
        gates = both_historical[:3] if self.smoke else range(self.index.GATE_COUNT)
        coords, pos, thresholds = [], [], []
        reads = {d: [] for d in DS}
        totals = np.zeros((len(TARGETS), 4), dtype=np.int64)
        keys = ('raw', 'full', 'conditions', *(f'{d}_{k}' for d in DS for k in ('counts', 'rank')))
        for gate in gates:
            row = self.scan.read(grid, gate, keys)
            a, b = where['offsets'][gate:gate + 2]
            require(np.array_equal(where['full'][a:b], row['full']), f'P42 full at gate {gate}')
            raw, bits = row['raw'], row['conditions']
            at = np.searchsorted(raw, endpoints)
            safe = np.minimum(at, max(0, len(raw) - 1))
            found = (at < len(raw)) & (raw[safe] == endpoints) if len(raw) else np.zeros(2, bool)
            cond = np.where(found, bits[safe], 0) if len(raw) else np.zeros(2, np.uint16)
            flags = np.stack((found, (cond & 1) != 0, (cond & 128) != 0))
            totals += binary_tally(flags)
            require(all(bool(p) == (int(v) in row['full']) for p, v in zip(flags[-1], endpoints, strict=True)),
                    f'P42 complete flag at gate {gate}')
            if flags[-1].all():
                local = np.searchsorted(row['full'], endpoints)
                positions = a + local
                coords.append((0, gate, -1, -1))
                pos.append(positions)
                t = source.key(gate)['t']
                thresholds.append((t, t))
                for j, arm in enumerate((FR, FO)):
                    require(int(historical[gate, arm]['position']) == positions[j],
                            'P42 signed position map')
                for d in DS:
                    values = np.column_stack((row[d + '_counts'], row[d + '_rank']))[local]
                    old = np.array([[float(historical[gate, arm][d + '_' + m]) for m in METRICS]
                                    for arm in (FR, FO)])
                    verify_observed(values, old, f'published P42 {gate} {d}')
                    reads[d].append(values)
        positions = np.asarray(pos, dtype=np.int32)
        require(np.array_equal(np.asarray(coords)[:, 1], both_historical[:len(pos)]) and
                (self.smoke or len(pos) == EXPECTED['P42'][0]), 'P42 common positions exactly match publication')
        return Selection(self.stage, np.asarray(coords, np.int32), positions, np.asarray(thresholds),
                         {d: np.stack(x) for d, x in reads.items()},
                         scope_rows(self.stage, (totals,)), historical, grid, where['offsets'], self.smoke)

    def p47_select(self, grid):
        source = self.index.u
        require(all(source.TRIPLES[a][1] == FR and source.TRIPLES[b][1] == FO and
                    source.TRIPLES[a][::2] == source.TRIPLES[b][::2] for a, b in LINES),
                'P47 orientation and fixed branches')
        from sr_results import locate, recount

        masks, states = source.WIDTH, source.STATE_COUNT
        history = {(int(row['left']), int(row['right'])): row
                   for row in self.public_rows('matched') if row['factor'] == 'U'}
        require(set(history) == set(LINES), 'P47 historical U matches')
        coords, pos, thresholds = ([[] for _ in LINES] for _ in range(3))
        reads = {d: [[] for _ in LINES] for d in DS}
        totals = np.zeros((len(LINES), len(TARGETS), 4), dtype=np.int64)
        offsets = [0]
        jobs = self.scan.tasks()
        for risk, job in enumerate(jobs):
            if self.smoke and all(sum(map(len, x)) == 3 for x in pos):
                break
            row = self.scan.read(grid, job)
            recounted = recount(row, states, masks, len(source.TRIPLES))
            loc = locate(row, states, risk, masks, len(source.TRIPLES))
            axis = row['shared']
            require(np.array_equal(axis.view(np.uint64), grid[2][job[0]].view(np.uint64)), 'P47 risk axis')
            case = loc[:, 0].astype(np.int64) * states + loc[:, 2]
            desc = np.diff(row['change'].astype(np.int64), append=masks * len(source.TRIPLES) * states)
            flags = ((row['decisions'] & RAW_MASK) == RAW_MASK, (row['conditions'] & 1) != 0,
                     (row['conditions'] & 128) != 0)
            for k, flag in enumerate(flags):
                packed = np.packbits(np.repeat(flag, desc).reshape(masks, len(source.TRIPLES), states), axis=-1)
                for group, (a, b) in enumerate(LINES):
                    shared = int(np.unpackbits(packed[:, a] & packed[:, b]).sum())
                    i = source.FIELDS.index(TARGETS[k])
                    before, after = recounted[:, [a, b], i].sum(axis=0)
                    totals[group, k] += (shared, before - shared, after - shared,
                                         masks * states - before - after + shared)
            for group, (a, b) in enumerate(LINES):
                left, right = (np.flatnonzero(loc[:, 1] == x) for x in (a, b))
                _, i, j = np.intersect1d(case[left], case[right], assume_unique=True, return_indices=True)
                if self.smoke:
                    remaining = 3 - sum(map(len, pos[group]))
                    i, j = i[:remaining], j[:remaining]
                if not len(i):
                    continue
                pair = np.column_stack((left[i], right[j]))
                choose = left[i]
                coords[group].append(np.column_stack((np.full(len(i), group), np.full(len(i), risk),
                                                      loc[choose, 0] % masks, loc[choose, 2])))
                pos[group].append(offsets[-1] + pair)
                values = loc[choose, 2]
                thresholds[group].append(np.column_stack((np.where(values > 0, axis[values - 1], -np.inf),
                                                          axis[values])))
                for d in DS:
                    block = np.column_stack((row[d + '_counts'], row[d + '_rank']))
                    reads[d][group].append(block[pair])
            offsets.append(offsets[-1] + len(loc))
        if not self.smoke:
            require(tuple(sum(map(len, x)) for x in pos) == EXPECTED['P47'] and
                    offsets[-1] == self.index.total(grid), 'P47 full scan coverage')
            for pair, counts in zip(LINES, totals, strict=True):
                old = history[pair]
                require(int(old['states']) == int(counts[0].sum()) and all(
                    [int(old[k + '_' + column]) for column in ('both', 'left_only', 'right_only')] ==
                    current[:3].tolist() for k, current in zip(TARGETS, counts, strict=True)),
                    f'P47 historical original-scan count {pair}')
        require(all(pos), 'P47 selected pairs cover all four L/B groups')
        return Selection(self.stage, flatten(coords).astype(np.int32), flatten(pos).astype(np.int32),
                         flatten(thresholds), {d: flatten(x) for d, x in reads.items()},
                         scope_rows(self.stage, totals), history, grid, np.asarray(offsets), self.smoke)

    def select(self):
        grid = self.scan.open_grid()
        return self.p42_select(grid) if self.stage == 'P42' else self.p47_select(grid)

    def codebook(self, dataset, selection):
        n = PRODUCT_N[dataset]
        fields = ('index', 'slots', 'offsets', 'owners', *(f'code{i:02d}' for i in range(n)))
        if self.stage == 'P42':
            rec, arrays = self.index.read_index(dataset, fields, selection.grid)
            _, tables = self.point.check(dataset, selection.grid)
            cal, test, _, parts = self.index.library(dataset)
        else:
            rec, arrays = self.index.read_index(dataset, fields)
            _, tables = self.point.check(dataset)
            cal, test, _, parts, _, _ = self.index.library(dataset, selection.grid, signals=False)
        require(np.array_equal(arrays['offsets'][:len(selection.offsets)], selection.offsets) and
                arrays['index'].shape == (n, len(arrays['slots']) + 24) and
                np.array_equal(arrays['slots'][arrays['owners']], np.arange(rec['distinct'])) and
                (rec['cal'], rec['test']) == (cal.sha256, test.sha256) and
                rec['categories'] == [p.category for p in parts], 'product codebook source and order')
        samples = tuple(([cal.samples[k] for k in cal.products[p.category]],
                         [test.samples[k] for k in test.products[p.category]]) for p in parts)
        for i, p in enumerate(parts):
            require([r['group_id'] for r in samples[i][0]] == p.calgroups and
                    [r['group_id'] for r in samples[i][1]] == p.testgroups and
                    arrays[f'code{i:02d}'].shape == (rec['shapes'][i], len(p.seq)),
                    'signed product row identities')
        return Codebook(rec, arrays, parts, tables,
                        [arrays['index'][i, 24 + selection.positions] for i in range(n)])

    def joint(self, dataset, paired_slots):
        """Read and authenticate only joint tiles that enter this diagnosis."""
        stage = self.replay.joint
        folder = run_dir(stage.tag(dataset))
        rec = load(folder / 'accepted.json')
        require(rec['spec'] == stage.spec(dataset) and rec['config'] == hashfile(folder / 'config.json') and
                rec['run'] == folder.name and paired_slots.max() < rec['unique'], 'joint signed source')
        shape = paired_slots.shape
        flat = paired_slots.ravel()
        counts = np.empty(len(flat), dtype=np.int16)
        masks = np.empty((len(flat), 250), dtype=np.uint8)
        tile_ids = flat // stage.BLOCK * stage.BLOCK
        for start in np.unique(tile_ids):
            stop = min(rec['unique'], int(start) + stage.BLOCK)
            path = folder / 'tiles' / f'{start:08d}'
            marker = path / 'accepted.json'
            record = load(marker)
            require(hashfile(marker) == rec['tiles'][str(start)] and
                    record['spec'] == dict(stamp=digest(rec['spec']), first=int(start), stop=int(stop)),
                    'signed joint tile')
            current = self.index.draw.reopen(path, record['files'])
            q = np.flatnonzero(tile_ids == start)
            sel = flat[q] - start
            counts[q] = current['counts'][sel, 0]
            masks[q] = current['mask'][sel]
            require(np.all(current['against'][sel] >= counts[q][:, None]), 'joint subset of each control')
        return counts.reshape(shape), masks.reshape(*shape, 250)

    def draw_totals(self, dataset, codebook):
        """Sum the original draws 1–2000 for each used code, preserving exact integers."""
        stage = self.replay.boot
        folder, rec = stage.check(dataset)
        sizes = rec['sizes']
        require(sizes == codebook.record['shapes'], 'bootstrap code counts')
        require(len(stage.batches(sizes)) == len(rec['blocks']), 'original draw map')
        signature = digest(rec['spec'])
        result = []
        for i, observed in enumerate(codebook.code_observed):
            used = np.unique(observed)
            code_sums = np.zeros((sizes[i], 2), dtype=np.int64)
            code_raw = np.zeros((sizes[i], 2), dtype=np.int32)
            tile_ids = used // stage.WIDTH * stage.WIDTH
            for start in np.unique(tile_ids):
                stop = min(sizes[i], int(start) + stage.WIDTH)
                loc = stage.relative(i, int(start))
                path = folder / loc
                meta, data = path.with_suffix('.json'), path.with_suffix('.npy')
                marker = load(meta)
                require(hashfile(meta) == rec['blocks'][loc] and hashfile(data) == marker['data'] and
                        marker['key'] == dict(source=signature, category=i, first=int(start), stop=int(stop)),
                        'signed original bootstrap block')
                values = np.load(data, mmap_mode='r', allow_pickle=False)
                require(values.shape == (stop - start, 2001) and values.dtype == np.uint32,
                        'original packed main-library resamples')
                selected = used[tile_ids == start]
                for part in batches(len(selected)):
                    codes = selected[part]
                    encoded = values[codes - start]
                    code_raw[codes] = np.column_stack((encoded[:, 0] & 255, (encoded[:, 0] >> 8) & 255))
                    code_sums[codes, 0] = (encoded[:, 1:] & 255).sum(axis=1, dtype=np.int64)
                    code_sums[codes, 1] = ((encoded[:, 1:] >> 8) & 255).sum(axis=1, dtype=np.int64)
            require(np.array_equal(code_raw[used], codebook.observed[i][used, :2]),
                    'original product bootstrap row 0 agrees with independent observed table')
            result.append(code_sums)
        return result

    def unchanged(self):
        require(all(hashfile(path) == self.source_hashes[k] for k, path in self.paths.items()),
                'original archive changed during P51')


def flatten(list_of_lists):
    return np.concatenate([row for column in list_of_lists for row in column])


def verify_observed(actual, expected, label):
    require(actual.shape == expected.shape and np.array_equal(actual[..., :7], expected[..., :7]) and
            np.allclose(actual[..., 7:], expected[..., 7:], rtol=0, atol=TOL),
            label + ' original metrics do not match')


def binary_tally(flags):
    a, b = flags.T
    return np.column_stack((a & b, a & ~b, ~a & b, ~a & ~b))


def scope_rows(stage, totals):
    if stage == 'P47':
        totals = np.concatenate((totals, totals.sum(0, keepdims=True)))
    return [dict(source=stage, group=group, condition=key, states=int(values.sum()),
                 both=int(values[0]), FR_only=int(values[1]), FO_only=int(values[2]), neither=int(values[3]))
            for group, counts in zip(SUMMARY_GROUPS[stage], totals, strict=True)
            for key, values in zip(TARGETS, counts, strict=True)]
