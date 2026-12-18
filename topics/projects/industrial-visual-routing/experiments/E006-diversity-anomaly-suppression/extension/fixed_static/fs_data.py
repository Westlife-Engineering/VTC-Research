"""Read signed P35/P43 inputs for the P46 fixed-static comparison."""

from dataclasses import dataclass
from functools import lru_cache
from importlib import import_module
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
STATIC = ('X_RO_2_LR', 'X_RO_2_FO', 'X_OO_8_FR', 'X_OO_8_FO', 'A5_side_3', 'A5_side_5')
STUDIES = {'P35': ('structure_pressure', 'sp', 59693, 255860),
           'P43': ('mixture_pressure', 'mp', 136139, 136139)}
DATASETS = ('VisA', 'MVTec', 'KSDD2')
ROLES = ('L', 'U', 'B')
POSITION = ('loc', 'cuts', 'rates', 'slot', 'owner', 'line', 'ends')
MIXTURE_POSITION = ('alternate', 'state', 't_bounds', 'cp_bounds', 'p39_slots', 'p39_score')


def require(condition, message):
    if not condition:
        raise ValueError(message)


@lru_cache(maxsize=2)
def stage(study):
    folder, stem, paths, labels = STUDIES[study]
    for source in ('structure_pressure', folder):
        path = str(HERE.parent / source)
        if path not in sys.path:
            sys.path.insert(0, path)
    positions, index, bootstrap, outcomes, points, summary = (
        import_module(stem + '_' + kind) for kind in
        ('positions', 'index', 'bootstrap', 'outcomes', 'points', 'results'))
    return SimpleNamespace(study=study, paths=paths, labels=labels, positions=positions,
                           index=index, boot=bootstrap.boot, outcomes=outcomes,
                           points=points, summary=summary, draw=index.draw, root=positions.R,
                           run_dir=index.run_dir, hashfile=index.hashfile, load=index.load)


def position_fields(study):
    return POSITION + (MIXTURE_POSITION if study == 'P43' else ())


def root(study):
    return stage(study).root / 'extension' / 'fixed_static'


def scratch(study):
    return stage(study).root / 'tmp' / 'fixed_static'


def position_receipt(source):
    return source.run_dir(source.positions.TAG) / 'accepted.json'


def parent_receipts(study, dataset):
    """Stable paths to the current signed inputs, including the P35 static donor."""
    source = stage(study)
    f = source.run_dir
    receipts = {'positions': position_receipt(source),
                'index': f(source.index.tag(dataset)) / 'accepted.json',
                'bootstrap': f(source.boot.tag(dataset)) / 'accepted.json',
                'outcomes': f(source.outcomes.tag(dataset)) / 'accepted.json',
                'points': source.points.DEST / dataset / 'accepted.json',
                'summary': source.summary.ROWS / 'accepted.json',
                'reference': f('tri-frontier-paired-' + dataset) / 'accepted.json'}
    if study == 'P35':
        donor = stage('P43')
        receipts.update(donor_positions=position_receipt(donor),
                        donor_index=donor.run_dir(donor.index.tag(dataset)) / 'accepted.json',
                        donor_bootstrap=donor.run_dir(donor.boot.tag(dataset)) / 'accepted.json',
                        donor_points=donor.points.DEST / dataset / 'accepted.json')
    return {key: dict(path=str(path.relative_to(source.root)), sha256=source.hashfile(path))
            for key, path in receipts.items()}


def configure_kernel_cache(source):
    """Keep legacy kernel loaders' temporary writes within P46's scratch directory."""
    from mp_shared import kernel_os

    cache = scratch(source.study) / source.study
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    source.boot.alerts.g = SimpleNamespace(ROOT=cache, require=require, hashfile=source.hashfile,
                                           digest=source.index.digest, draw=source.draw)
    source.boot.precision.os = kernel_os('TMPDIR', cache)
    source.outcomes.native.os = kernel_os('R', cache)


def load_positions(study, fields=None):
    source = stage(study)
    mark, positions = source.positions.read(position_fields(study) if fields is None else fields)
    require(mark['paths'] == source.paths, f'{study} signed path count')
    return mark, positions


def own_columns(source, lines):
    """Map a historical line to three columns of the same six-method panel."""
    triples = source.index.TRIPLES
    lines = np.asarray(lines)
    require(lines.ndim == 1 and np.isin(lines, (2, 6, 7)).all(), 'historical line codes')
    result = np.empty((len(lines), len(ROLES)), np.intp)
    for line in np.unique(lines):
        result[lines == line] = [STATIC.index(name) for name in triples[int(line)]]
    return result


def fixed_codes(source, index, lines):
    """Read one full-image code per method, proving it stays constant where defined."""
    found = {}
    origins = {}
    role_ids = [source.index.LABELS.index(name) for name in ROLES]
    for line in np.unique(lines):
        rows = np.flatnonzero(lines == line)
        for name, role in zip(source.index.TRIPLES[int(line)], role_ids, strict=True):
            cols = index[:, rows, role]
            code = cols[:, 0]
            require(np.all(cols == code[:, None]), f'{source.study} {line} {name} constant code')
            require(name not in found or np.array_equal(found[name], code),
                    f'{source.study} {name} cross-line code')
            found[name] = code
            origins.setdefault(name, []).append(dict(study=source.study, line=int(line),
                                                      role=source.index.LABELS[role],
                                                      path=int(rows[0]), codes=code.tolist()))
    return found, origins


def draw_rows(blocks, codes, width):
    """Gather a few validated code rows by block while preserving caller order."""
    codes = np.asarray(codes)
    groups = codes // width
    result = np.empty((*codes.shape, blocks[0].shape[1]), blocks[0].dtype)
    for group in np.unique(groups):
        use = groups == group
        result[use] = blocks[group][codes[use] % width]
    return result


def pool(tables, codes, den, width, *, ksdd):
    """Pool the signed product draws in the existing C++ evaluator's product order."""
    require(codes.ndim == 2 and len(codes) == len(tables) == len(den), 'draw pool alignment')
    if ksdd:
        require(len(tables) == 1, 'AP is a single-product draw')
        return (draw_rows(tables[0], codes[0], width),)
    shape = (codes.shape[1], den.shape[1])
    micro, fp = (np.zeros(shape, np.int32) for _ in range(2))
    rank = np.zeros(shape, np.float64)
    for blocks, ids, divisor in zip(tables, codes, den, strict=True):
        values = draw_rows(blocks, ids, width)
        micro += values & 255
        fp += (values >> 8) & 255
        rank += (values >> 16) / divisor
    rank /= len(tables)
    return micro, fp, rank


@dataclass
class Bootstrap:
    source: SimpleNamespace
    record: dict
    control_codes: np.ndarray
    path_codes: np.ndarray
    tables: list
    den: np.ndarray
    controls: tuple
    points: dict
    fixed: dict
    origins: dict

    def pool(self, codes):
        return pool(self.tables, codes, self.den, self.source.boot.WIDTH,
                    ksdd=self.record['dataset'] == 'KSDD2')

    def point(self, name):
        role = self.source.index.LABELS.index(self.origins[name][0]['role'])
        values = self.points['observed'][self.origins[name][0]['path'], role]
        return values[[8]] if self.record['dataset'] == 'KSDD2' else values[[0, 1, 7]]


def load_bootstrap(source, dataset, position):
    print('loading historical bootstrap', source.study, dataset, flush=True)
    configure_kernel_cache(source)
    ref = tuple(source.index.REF)
    mark, index = source.index.read_index(dataset, ('index',))
    codes = index['index']
    n = source.paths
    require(tuple(source.index.DS) == DATASETS and len(ref) == 24
            and tuple(mark['roles']) == source.index.LABELS and mark['paths'] == n
            and codes.shape == (len(mark['categories']), 24 + n * len(mark['roles']))
            and codes.dtype == np.uint32 and len(position['line']) == n, 'historical index alignment')
    paths = codes[:, 24:].reshape(len(codes), n, len(mark['roles']))
    fixed, origins = fixed_codes(source, paths, position['line'])
    tables, den = source.boot.read(dataset)
    _, points = source.points.read(dataset, ('observed', 'against', 'against24'))
    require(len(tables) == len(codes) and points['observed'].shape[:2] == paths.shape[1:]
            and np.array_equal(np.asarray(mark['shapes']),
                               [sum(len(v) for v in group) for group in tables]),
            'historical bootstrap and original point alignment')
    entry = Bootstrap(source, mark, codes[:, :24], paths, tables, den, (), points, fixed, origins)
    entry.controls = entry.pool(entry.control_codes)
    prior = source.draw.reference(dataset, ref)
    columns = (4,) if dataset == 'KSDD2' else (0, 1, 3)
    require(all(np.array_equal(v, prior[k].T) for v, k in zip(entry.controls, columns, strict=True)),
            f'{source.study} signed 24-control bootstrap vectors')
    return entry


def cross_check(primary, donor):
    """Require the same image cohorts, product order, RNG specification and drawn controls."""
    keys = ('cal', 'test', 'categories')
    draw = primary.source.draw
    require(all(primary.record[k] == donor.record[k] for k in keys)
            and primary.source.draw is donor.source.draw
            and (draw.REPS, draw.DRAWS) == (2000, 2001)
            and np.array_equal(primary.den, donor.den), 'cross-study cohort and draw alignment')
    shared = tuple(name for name in STATIC if name in primary.fixed and name in donor.fixed)
    require(set(primary.fixed) == set(STATIC[:-1]) and set(donor.fixed) == set(STATIC)
            and shared == STATIC[:-1], 'cross-study constant coverage')
    for i, (left, right) in enumerate(zip(primary.tables, donor.tables, strict=True)):
        left_codes = np.r_[primary.control_codes[i], [primary.fixed[k][i] for k in shared]]
        right_codes = np.r_[donor.control_codes[i], [donor.fixed[k][i] for k in shared]]
        a = draw_rows(left, left_codes, primary.source.boot.WIDTH)
        b = draw_rows(right, right_codes, donor.source.boot.WIDTH)
        require(a.dtype == b.dtype and np.array_equal(a.view(np.uint8), b.view(np.uint8)),
                f'cross-study identical per-product draw vectors {i}')
    for name in shared:
        require(np.allclose(primary.point(name), donor.point(name), rtol=0., atol=1.e-14),
                f'cross-study observed static metrics {name}')


def panel(primary, donor=None):
    """Return six common static draw vectors and six corresponding signed original points."""
    static = {}
    if donor is not None:
        cross_check(primary, donor)
    for record in (primary,) if donor is None else (primary, donor):
        names = [name for name in STATIC if name in record.fixed and name not in static]
        values = record.pool(np.column_stack([record.fixed[name] for name in names]))
        for i, name in enumerate(names):
            metrics = tuple(value[i] for value in values)
            point = record.point(name)
            require(np.allclose([v[0] for v in metrics], point, rtol=0., atol=1.e-14),
                    f'{name} signed original versus draw zero')
            static[name] = metrics, point, record.origins[name]
    require(tuple(static) == STATIC, 'complete ordered static panel')
    return static


class OutcomeTiles:
    """Read just the historical tile columns required for the signed comparison."""

    def __init__(self, source, dataset):
        self.source = source
        self.folder = source.run_dir(source.outcomes.tag(dataset))
        self.mark, _ = source.outcomes.read(dataset, ())
        self.block = source.outcomes.BLOCK
        self.size = self.mark.get('unique', self.mark['paths'])
        self.stamp = source.index.digest(self.mark['spec'])
        require(self.mark['paths'] == source.paths and self.mark['matched'] == source.labels,
                'historical outcome path and position counts')
        if source.study == 'P43':
            _, index = source.index.read_index(dataset, ('slots', 'owners'))
            self.slots, self.owners = index['slots'], index['owners']
        else:
            self.slots = self.owners = np.arange(self.size)
        require(len(self.slots) == source.paths and len(self.owners) == self.size
                and np.all(self.slots < self.size)
                and np.array_equal(self.slots[self.owners], np.arange(self.size))
                and len(self.mark['tiles']) == (self.size + self.block - 1) // self.block,
                'historical outcome slot map')

    def read(self, first):
        stop = min(first + self.block, self.size)
        folder = self.folder / 'tiles' / f'{first:08d}'
        path = folder / 'accepted.json'
        rec = self.source.load(path)
        require(self.source.hashfile(path) == self.mark['tiles'][str(first)]
                and rec['stamp'] == self.stamp and (rec['first'], rec['stop']) == (first, stop),
                'historical outcome tile signature')
        value = self.source.draw.reopen(folder, {key: rec['files'][key] for key in ('vs24', 'over')})
        expected = (stop - first, len(self.source.index.LABELS), 250)
        require(all(a.shape == expected and a.dtype == np.uint8 for a in value.values()),
                'historical outcome tile layout')
        return value
