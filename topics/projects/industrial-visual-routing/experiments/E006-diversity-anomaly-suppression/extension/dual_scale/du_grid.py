"""P47's fixed mask and direction inventory and its native CPU scan."""
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
EXT = HERE.parent
sys.path[:0] = [str(EXT / stage) for stage in
                ('operations', 'threshold_surface', 'tail_mixture', 'upper_action')]

import branch_grid
import su_grid as h
import su_run as surface
import tm_data as mixture
import tm_run as weighted
from authority import AUTH, allocate
from common6 import cohort, keyset, sha
from su_grid import (DS, FIELDS, K, M, R, REF, SPLITS, V, checked_csv, digest, g,
                     hashfile, load, p, rd, require, run_dir, s)
from verification import archived

TAG = 'dual-scale'
ROOT = R / 'extension' / 'dual_scale'
LOCK = ROOT / 'protocol.json'
OUT = ROOT / 'results'
TAILS = ('TM0133', 'TM0148', 'TM0177', 'TM0190', 'TM0448', 'TM0426',
         'TM0711', 'TM0081', 'TM0160', 'TM0175')
RISK = (*h.RISK, *TAILS)
RISKS_BY_ID = {name: index for index, name in enumerate(RISK)}
STATE_COUNT = 16400
CP31 = (.40, .42, .43, .435, .435696935861624, .44, .45, .47)
CP30 = (.25, .30, .325, .35, .36, .37, .40, .45)
BANDS = ((.435, .44), (.435, .435696935861624), (.435696935861624, .44),
         (.43, .445), (.425, .45), (.40, .47))
LOWER = ('X_RO_2_LR', 'X_RO_2_FO')
UPPER = ('X_OO_8_FR', 'X_OO_8_FO')
BACKGROUNDS = ('A5_side_3', 'A5_side_5')
TRIPLES = tuple(product(LOWER, UPPER, BACKGROUNDS))
LINES = tuple(range(len(TRIPLES)))
ENDPOINTS = (*LOWER, *UPPER, *BACKGROUNDS)
COLUMNS = tuple(dict.fromkeys((*REF, *ENDPOINTS)))
ACTIONS = np.asarray([[COLUMNS.index(arm) for arm in triple] for triple in TRIPLES], np.int32)
HISTORY_LINES = tuple((i, TRIPLES.index(triple)) for i, triple in enumerate(h.TRIPLES)
                      if triple in TRIPLES)


@dataclass(frozen=True)
class Mask:
    kind: str
    a: float | None = None
    b: float | None = None
    c: float | None = None
    reverse: bool = False

    def evaluate(self, cp31, cp30):
        if self.kind == 'CP31':
            return cp31 >= self.a
        if self.kind == 'CP30':
            return cp30 >= self.c
        predicate = cp30 < self.c if self.reverse else cp30 >= self.c
        return (cp31 >= self.b) | ((cp31 >= self.a) & (cp31 < self.b) & predicate)


MASKS = (
    *(Mask('CP31', a=a) for a in CP31),
    *(Mask('CP30', c=c) for c in CP30),
    *(Mask('band', a, b, c, reverse) for (a, b), c, reverse in product(BANDS, CP30, (False, True))),
)
WIDTH = len(MASKS)
LEVELS = tuple(range(WIDTH))
TOTAL = len(RISK) * WIDTH * len(LINES) * STATE_COUNT
require(TOTAL == 191027200 and len(set(MASKS)) == 112 and len(set(ENDPOINTS)) == 6
        and len(set(RISK)) == 13 and set(TAILS) <= set(weighted.RISK)
        and set(ENDPOINTS) <= set(h.ENDPOINTS)
        and HISTORY_LINES == ((2, 0), (3, 1), (6, 6), (7, 7)),
        'P47 coordinates and endpoint inventory')
Library, reduce_state = branch_grid._kernel(TRIPLES, ENDPOINTS)


def labels():
    historical = {triple: h.LINES[i] for i, triple in enumerate(h.TRIPLES)}
    return [dict(index=i, arm=f'DUD{i + 1:03}', low=lo, upper=up, other=bg,
                 prior=f'RGD{historical[lo, up, bg] + 1:03}' if (lo, up, bg) in historical else '')
            for i, (lo, up, bg) in enumerate(TRIPLES)]


def mask_labels():
    return [dict(index=i, mask=f'DUM{i + 1:03}', kind=m.kind,
                 a='' if m.a is None else m.a, b='' if m.b is None else m.b,
                 c='' if m.c is None else m.c, reverse=m.reverse)
            for i, m in enumerate(MASKS)]


def masks(cp31, cp30):
    """Return a Boolean image-by-mask matrix in the supplied sample order."""
    require(cp31.ndim == 1 and cp31.shape == cp30.shape
            and cp31.dtype == cp30.dtype == np.float64
            and np.isfinite(cp31).all() and np.isfinite(cp30).all(), 'concentration observations')
    return np.column_stack([spec.evaluate(cp31, cp30) for spec in MASKS])


def read_masks(grid, d, phase):
    return grid[2][f'masks-{phase}-{d}']


@lru_cache(maxsize=1)
def verify_archive():
    return archived.install()


def histories():
    verify_archive()
    return surface.open_grid(), weighted.open_grid()


@dataclass(frozen=True)
class Bank:
    cp: dict
    scores: dict
    parts: dict
    datasets: dict
    refs: dict
    exact: tuple


@lru_cache(maxsize=1)
def score_source():
    """Project the accepted original P31/P34 FP64 rows and exact comparator context."""
    verify_archive()
    (cache, raw, meta, _, refs, exact), _ = g.support()
    cp = {(ph, d): {code: cache[ph, d][1][g.CODES.index(code)] for code in ('CP31', 'CP30')}
          for ph, d in SPLITS}
    scores, parts = {}, {}
    for d in DS:
        columns = [meta[d]['columns'].index(arm) for arm in COLUMNS]
        rows = {ph: cohort(d, ph)[1] for ph in ('cal', 'test')}
        require(all(keyset(q) == meta[d][ph] and len({r['id'] for r in q}) == len(q)
                    for ph, q in rows.items()) and list(raw[d]) == meta[d]['cats'],
                f'P31 score provenance {d}')
        covered = {ph: np.zeros(len(q), bool) for ph, q in rows.items()}
        matrices = {ph: np.empty((len(q), len(COLUMNS)), np.float64) for ph, q in rows.items()}
        parts[d] = {}
        for cat, (_, _, y, a, b, _, j, k) in raw[d].items():
            projected = []
            for ph, idx, values in (('cal', j, a), ('test', k, b)):
                expected = np.flatnonzero([row['category'] == cat for row in rows[ph]])
                require(np.array_equal(idx, expected) and values.dtype == np.float64
                        and len(idx) == len(values) and not covered[ph][idx].any(),
                        f'P31 product order {ph} {d} {cat}')
                matrices[ph][idx] = values[:, columns]
                projected.append(matrices[ph][idx][:, [COLUMNS.index(arm) for arm in ENDPOINTS]])
                covered[ph][idx] = True
            expected_y = np.asarray([0 if not rows['test'][i]['gold'] else
                                     1 if rows['test'][i].get('micro', False) else 2 for i in k],
                                    dtype=np.int8)
            require(np.array_equal(y, expected_y), f'P31 labels {d} {cat}')
            parts[d][cat] = dict(indices=(j, k), y=y, scores=tuple(projected))
        for ph, matrix in matrices.items():
            require(covered[ph].all() and np.isfinite(matrix).all(), f'FP64 coverage {ph} {d}')
            matrix.flags.writeable = False
            scores[ph, d] = matrix
    return Bank(cp, scores, parts, meta, refs, exact)


def read_scores(d, phase):
    """Return ordered original samples and an FP64 vector for every named column."""
    return cohort(d, phase)[1], dict(zip(COLUMNS, score_source().scores[phase, d].T, strict=True))


@dataclass(frozen=True)
class Inputs:
    risk: dict
    concentration: dict
    masks: dict
    bank: Bank


def prepare(prior):
    original, tails = prior
    bank = score_source()
    require(bank.datasets == load(original[0] / 'inputs.json')['datasets']
            == load(tails[0] / 'inputs.json')['datasets'], 'P31/P34/P39 cohort identity')
    risk, by_mask = {}, {}
    for ph, d in SPLITS:
        suffix = f'{ph}-{d}'
        cp31, cp30 = (bank.cp[ph, d][code] for code in ('CP31', 'CP30'))
        require(mixture.same_bits(cp31, original[2][f'CP31-{suffix}'])
                and mixture.same_bits(cp31, tails[2][f'CP31-{suffix}']),
                f'P31/P34/P39 CP31 observations {suffix}')
        risk[ph, d] = np.stack([(tails if name in TAILS else original)[2][f'{name}-{suffix}']
                                for name in RISK])
        require(risk[ph, d].shape == (len(RISK), len(cp31)) and np.isfinite(risk[ph, d]).all(),
                f'risk observations {suffix}')
        by_mask[ph, d] = masks(cp31, cp30)
    for j, name in enumerate(RISK):
        historical = tails if name in TAILS else original
        shared, _, _ = rd.grid(risk, j)
        require(len(shared) == STATE_COUNT and np.isposinf(shared[-1])
                and mixture.same_bits(shared, historical[2][name]), f'accepted risk axis {name}')
    return Inputs(risk, bank.cp, by_mask, bank)


def profile(data):
    rows = []
    for j, name in enumerate(RISK):
        shared, native, _ = rd.grid(data.risk, j)
        rows.append(dict(index=j, arm=name, source='P39' if name in TAILS else 'P34',
                         shared=len(shared), sha=digest([sha(data.risk[k][j].tobytes()) for k in SPLITS]),
                         **{d: len(native[d]) for d in DS}))
    return rows


def axis_arrays(data):
    return {f'{feature}-{ph}-{d}': values for ph, d in SPLITS
            for feature, values in (('risk', data.risk[ph, d]), ('masks', data.masks[ph, d]),
                                    *data.concentration[ph, d].items())}


def mask_cells(data, j, chosen=range(WIDTH)):
    """Yield complete P34 output rows for each named mask on a fixed risk axis."""
    key = RISK[j]
    grid = rd.grid(data.risk, j)
    risk = {split: values[j] for split, values in data.risk.items()}
    selected = {d: {cat: tuple(data.masks[ph, d][idx] for ph, idx in
                              zip(('cal', 'test'), part['indices'], strict=True))
                    for cat, part in data.bank.parts[d].items()} for d in DS}
    for u in chosen:
        # Native threshold 1 retains exactly the true side of the Boolean mask.
        source = {d: {cat: dict(part, c=tuple(v[:, u] for v in selected[d][cat]))
                      for cat, part in data.bank.parts[d].items()} for d in DS}
        native = source, {key: risk}, {key: grid}, data.bank.refs, data.bank.exact
        books = {d: Library(native, key, d) for d in DS}
        calls = {d: lib.update(1) for d, lib in books.items()}
        require(all(calls[d] == len(source[d]) for d in DS), f'mask refresh {key} {u}')
        yield u, grid[0], reduce_state(books, grid[0], u), calls


def tile(data, j, validate):
    cells = []
    calls = dict.fromkeys(DS, 0)
    for u, axis, row, work in mask_cells(data, j):
        validate(RISK[j], u, axis, row)
        row['change'] += u * len(LINES) * len(axis)
        cells.append(row)
        for d in DS:
            calls[d] += work[d]
    return {key: np.concatenate([cell[key] for cell in cells]) for key in cells[0]}, axis, calls
