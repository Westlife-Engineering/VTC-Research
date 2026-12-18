"""P49 action inventory, accepted FP64 images, and native CP31 threshold sweep."""
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
EXT = HERE.parent
sys.path[:0] = [str(EXT / name) for name in ('dual_scale', 'upper_action')]

import du_grid as dual
import ua_grid as upper
import ua_run as upper_scan
from du_grid import (AUTH, DS, FIELDS, K, M, R, REF, SPLITS, V, allocate, branch_grid,
                     checked_csv, digest, hashfile, keyset, load, require, run_dir,
                     s, verify_archive)

TAG = 'low-crossing'
ROOT = R / 'extension' / HERE.name
LOCK = ROOT / 'protocol.json'
OUT = ROOT / 'results'
RISK, TAILS, STATE_COUNT = dual.RISK, dual.TAILS, dual.STATE_COUNT
RISKS_BY_ID = {name: i for i, name in enumerate(RISK)}
CP = upper.CP
CP31 = LEVELS = upper.LEVELS
MASKS = tuple(dual.Mask('CP31', a=cut) for cut in LEVELS)
WIDTH = len(MASKS)
LOWER = upper.UPPER
UPPER, BACKGROUNDS = dual.UPPER, dual.BACKGROUNDS
FACTORIAL, EXTRA, BY_FACTOR = upper.FACTORIAL, upper.EXTRA, upper.BY_FACTOR
LOW_REFERENCE = 'X_RO_2_LR'
STATIC = (LOW_REFERENCE, 'X_RO_2_FO', *UPPER, *BACKGROUNDS)
REPLACEMENTS = tuple(f'X_RO_2_{suffix}' for suffix in ('ZO', 'FO', 'FR', 'LO'))
DIAGNOSTIC = {f'{arm}@{phase}': (arm, phase) for arm, phase in product(REPLACEMENTS, ('cal', 'test'))}
TRIPLES = (*product(LOWER, UPPER, BACKGROUNDS), *product(DIAGNOSTIC, UPPER, BACKGROUNDS[:1]))
LINES = tuple(range(len(TRIPLES)))
DEPLOYABLE_LINES = LINES[:len(LOWER) * len(UPPER) * len(BACKGROUNDS)]
DIAGNOSTIC_LINES = LINES[len(DEPLOYABLE_LINES):]
HISTORY_LINES = tuple((upper.TRIPLES.index(triple), i) for i, triple in enumerate(TRIPLES)
                      if triple in upper.TRIPLES)
ENDPOINTS = tuple(dict.fromkeys(arm for triple in TRIPLES for arm in triple))
COLUMNS = tuple(dict.fromkeys((*REF, *ENDPOINTS)))
ACTIONS = np.asarray([[COLUMNS.index(arm) for arm in triple] for triple in TRIPLES], dtype=np.int32)
DEPLOYABLE_TOTAL = len(RISK) * WIDTH * len(DEPLOYABLE_LINES) * STATE_COUNT
DIAGNOSTIC_TOTAL = len(RISK) * WIDTH * len(DIAGNOSTIC_LINES) * STATE_COUNT
TOTAL = DEPLOYABLE_TOTAL + DIAGNOSTIC_TOTAL

require(RISK == ('MS0296', 'MS0297', 'MS0298', 'TM0133', 'TM0148', 'TM0177', 'TM0190',
                 'TM0448', 'TM0426', 'TM0711', 'TM0081', 'TM0160', 'TM0175')
        and set(upper.RISK) == set(RISK[:8]) and WIDTH == 15
        and (DEPLOYABLE_TOTAL, DIAGNOSTIC_TOTAL, TOTAL) == (511680000, 51168000, 562848000)
        and len(set(TRIPLES)) == len(LINES) == 176 and len(HISTORY_LINES) == 8
        and set((*REPLACEMENTS, LOW_REFERENCE)) <= set(LOWER)
        and set(ENDPOINTS) - DIAGNOSTIC.keys() <= set(upper.ENDPOINTS)
        and len(LINES) <= np.iinfo(np.uint8).max + 1
        and WIDTH * len(LINES) * STATE_COUNT <= np.iinfo(np.uint32).max,
        'P49 native axes, actions and coordinate types')

Library, reduce_state = branch_grid._kernel(TRIPLES, ENDPOINTS)


def score_arm(arm, phase):
    """Map a routing action to the original FP64 column used in this phase."""
    require(phase in ('cal', 'test'), 'P49 score phase')
    replacement, target = DIAGNOSTIC.get(arm, (arm, phase))
    return replacement if target == phase else LOW_REFERENCE


def labels():
    prior = {current: original for original, current in HISTORY_LINES}
    rows = []
    for i, (low, up, bg) in enumerate(TRIPLES):
        replacement, phase = DIAGNOSTIC.get(low, ('', ''))
        rows.append(dict(index=i, arm=f'LCD{i + 1:03}', low=low, upper=up, other=bg,
                         kind='diagnostic' if phase else 'deployable', phase=phase,
                         low_cal=score_arm(low, 'cal'), low_test=score_arm(low, 'test'),
                         replacement=replacement, prior=f'UAD{prior[i] + 1:03}' if i in prior else ''))
    return rows


def mask_labels():
    return [dict(index=i, mask=f'LCM{i + 1:03}', kind='CP31', a=cut, b='', c='', reverse=False)
            for i, cut in enumerate(LEVELS)]


def masks(cp31):
    require(cp31.ndim == 1 and cp31.dtype == np.float64 and np.isfinite(cp31).all(),
            'P49 CP31 observations')
    return cp31[:, None] >= np.asarray(LEVELS)


def read_masks(grid, dataset, phase):
    return grid[2][f'masks-{phase}-{dataset}']


@dataclass(frozen=True)
class Bank:
    rows: dict
    scores: dict
    parts: dict
    concentration: dict
    refs: dict
    exact: tuple


@lru_cache(maxsize=1)
def score_source():
    """Read the same accepted FP64 score rows and exact contexts as P45."""
    verify_archive()
    cube, frozen = upper.score_source()
    rows, scores, parts = {}, {}, {}
    concentration = {(phase, d): frozen.axes[f'{CP}-{phase}-{d}'] for phase, d in SPLITS}
    for d in DS:
        parts[d] = {part.name: dict(indices=part.indices, y=part.y,
                                    c=(part.cp[:part.n], part.cp[part.n:]))
                    for part in frozen.products[d]}
        for phase in ('cal', 'test'):
            query, originals = upper.read_scores(d, phase)
            column = {name: originals[score_arm(name, phase)] for name in COLUMNS}
            for values in column.values():
                values.flags.writeable = False
            rows[phase, d], scores[phase, d] = query, column
        for part in parts[d].values():
            projected = []
            for phase, indices, cp in zip(('cal', 'test'), part['indices'], part['c'], strict=True):
                require(upper.mixture.same_bits(cp, concentration[phase, d][indices]),
                        f'P49 product CP31 order {d} {phase}')
                projected.append(np.column_stack([scores[phase, d][arm][indices] for arm in ENDPOINTS]))
            part['scores'] = tuple(projected)
    part, = frozen.products[K]
    exact = tuple((part.y > 0, None, None, frozen.exact.weights, num, frozen.exact.denominator)
                  for num in frozen.exact.numerators)
    require(tuple(cube.REF) == REF, 'P49 control order')
    return Bank(rows, scores, parts, concentration, frozen.references, exact)


def read_scores(dataset, phase):
    """Return original-order samples and the FP64 score vector for each named column."""
    bank = score_source()
    return bank.rows[phase, dataset], dict(bank.scores[phase, dataset])


@lru_cache(maxsize=1)
def histories():
    verify_archive()
    return (*dual.histories(), upper_scan.open_grid())


@dataclass(frozen=True)
class Inputs:
    risk: dict
    concentration: dict
    masks: dict
    bank: Bank
    datasets: dict


def prepare(prior):
    original, tails, p45 = prior
    bank = score_source()
    signed = load(original[0] / 'inputs.json')['datasets']
    require(all(load(stage[0] / 'inputs.json')['datasets'] == signed for stage in (tails, p45)),
            'P34/P39/P45 cohort identity')
    require(all(list(bank.parts[d]) == signed[d]['cats'] for d in DS), 'P49 product order')
    require(upper.mixture.same_bits(np.asarray(LEVELS), p45[2][CP]), 'P45 CP31 thresholds')
    risk, by_mask = {}, {}
    for phase, d in SPLITS:
        cp = bank.concentration[phase, d]
        suffix = f'{phase}-{d}'
        require(keyset(bank.rows[phase, d]) == signed[d][phase]
                and all(upper.mixture.same_bits(cp, stage[2][f'{CP}-{suffix}']) for stage in prior),
                f'P49 original score and CP31 order {suffix}')
        risk[phase, d] = np.stack([(tails if name in TAILS else original)[2][f'{name}-{suffix}']
                                   for name in RISK])
        require(risk[phase, d].shape == (len(RISK), len(cp))
                and risk[phase, d].dtype == np.float64 and np.isfinite(risk[phase, d]).all()
                and all(upper.mixture.same_bits(risk[phase, d][RISKS_BY_ID[name]], p45[2][f'{name}-{suffix}'])
                        for name in upper.RISK), f'P49 signed risk inputs {suffix}')
        by_mask[phase, d] = masks(cp)
    for j, name in enumerate(RISK):
        shared, _, _ = upper.rd.grid(risk, j)
        history = tails if name in TAILS else original
        require(len(shared) == STATE_COUNT and np.isposinf(shared[-1])
                and upper.mixture.same_bits(shared, history[2][name])
                and (name not in upper.RISK or upper.mixture.same_bits(shared, p45[2][name])),
                f'P49 native risk axis {name}')
    return Inputs(risk, bank.concentration, by_mask, bank, signed)


def profile(data):
    return dual.profile(data)


def axis_arrays(data):
    return {f'{feature}-{phase}-{d}': values for phase, d in SPLITS
            for feature, values in (('risk', data.risk[phase, d]), (CP, data.concentration[phase, d]),
                                    ('masks', data.masks[phase, d]))}


def mask_cells(data, j, chosen=range(WIDTH)):
    """Yield original P34 readouts and run starts for each selected CP31 level."""
    chosen = tuple(chosen)
    require(chosen and all(0 <= level < WIDTH for level in chosen)
            and tuple(sorted(set(chosen))) == chosen, 'P49 ascending CP31 sweep')
    name = RISK[j]
    grid = upper.rd.grid(data.risk, j)
    risk = {key: values[j] for key, values in data.risk.items()}
    native = data.bank.parts, {name: risk}, {name: grid}, data.bank.refs, data.bank.exact
    books = {d: Library(native, name, d) for d in DS}
    for level in chosen:
        calls = {d: book.update(LEVELS[level]) for d, book in books.items()}
        yield level, grid[0], reduce_state(books, grid[0], level), calls


def tile(data, j, validate):
    cells = []
    calls = dict.fromkeys(DS, 0)
    for level, axis, row, work in mask_cells(data, j):
        validate(RISK[j], level, axis, row)
        row['change'] += level * len(LINES) * len(axis)
        cells.append(row)
        for d in DS:
            calls[d] += work[d]
    return {key: np.concatenate([cell[key] for cell in cells]) for key in cells[0]}, axis, calls
