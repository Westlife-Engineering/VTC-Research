"""P48 mask and branch inventory, signed source rows and native risk sweep."""
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
EXT = HERE.parent
sys.path[:0] = [str(EXT / stage) for stage in (
    'operations', 'threshold_surface', 'tail_mixture', 'upper_action', 'adaptive_coverage')]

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

TAG = 'suppression-mixture'
ROOT = R / 'extension' / 'suppression_mixture'
LOCK = ROOT / 'protocol.json'
OUT = ROOT / 'results'
TAILS = ('TM0133', 'TM0148', 'TM0177', 'TM0190', 'TM0448', 'TM0426',
         'TM0711', 'TM0081', 'TM0160', 'TM0175')
RISK = (*h.RISK, *TAILS)
RISKS_BY_ID = {name: index for index, name in enumerate(RISK)}
STATE_COUNT = 16400
CODES = ('CP47', 'CP48', 'CP30')
LOWER = ('X_RO_2_LR', 'X_RO_2_FO')
UPPER = ('X_OO_8_FR', 'X_OO_8_FO', 'X_RO_8_FR')
BACKGROUNDS = ('X_RO_2_ZO', 'X_RO_2_FO', 'X_RO_2_FR', 'X_RO_2_LO', 'X_RO_2_LR',
               'ST', 'A5_side_3', 'A5_side_5')
TRIPLES = tuple(product(LOWER, UPPER, BACKGROUNDS))
LINES = tuple(range(len(TRIPLES)))
ENDPOINTS = tuple(dict.fromkeys((*LOWER, *UPPER, *BACKGROUNDS)))
COLUMNS = tuple(dict.fromkeys((*REF, *ENDPOINTS)))
ACTIONS = np.asarray([[COLUMNS.index(arm) for arm in triple] for triple in TRIPLES], np.int32)
P32 = EXT / 'adaptive_coverage' / 'results'
CP30 = ('AC0023', 'AC0071', 'AC0075')


@dataclass(frozen=True)
class Mask:
    kind: str
    threshold: float
    rule: str
    q: str
    source: str
    prior: tuple


def inventory():
    """Preserve the signed P32 gate order within each concentration code."""
    quantiles = h.csv_rows(P32 / 'quantiles.csv')
    gates = h.csv_rows(P32 / 'signals.csv')
    groups = dict.fromkeys(CODES)
    for code in groups:
        groups[code] = []
    for i, item in enumerate(quantiles):
        code = item['code']
        if code not in groups:
            continue
        threshold = float(item['threshold'])
        rows = gates[4 * i:4 * i + len(h.RISK)]
        require(tuple(row['risk'] for row in rows) == h.RISK
                and all((row['code'], row['rule'], float(row['threshold']))
                        == (code, item['rule'], threshold) for row in rows), 'P32 gate labels')
        groups[code].append(Mask(code, threshold, item['rule'], item['q'], item['source'],
                                 tuple(row['name'] for row in rows)))
    cp30 = {spec.prior[2]: spec for spec in groups['CP30']}
    require(len(groups['CP47']) == len(groups['CP48']) == 38, 'P32 mask counts')
    return (*groups['CP47'], *groups['CP48'], *(cp30[key] for key in CP30))


MASKS = inventory()
WIDTH = len(MASKS)
LEVELS = tuple(range(WIDTH))
TOTAL = len(RISK) * WIDTH * len(LINES) * STATE_COUNT
P32_LINES = {(row['low'], row['concentrated'], row['diffuse']): int(row['line'])
             for row in h.csv_rows(P32 / 'directions.csv') if row['side'] == 'concentrated'}
HISTORY_LINES = tuple((P32_LINES[triple], i) for i, triple in enumerate(TRIPLES)
                      if triple in P32_LINES)
require(TOTAL == 808454400 and WIDTH == len(set(MASKS)) == 79
        and len(ENDPOINTS) == 11 and len(RISK) == len(set(RISK)) == 13
        and set(TAILS) <= set(weighted.RISK) and len(HISTORY_LINES) == 42
        and all((i % len(BACKGROUNDS) == 7) == (triple not in P32_LINES)
                for i, triple in enumerate(TRIPLES)), 'P48 coordinate inventory')
Library, reduce_state = branch_grid._kernel(TRIPLES, ENDPOINTS)


def prior_name(risk, mask_index):
    """Original signed AC axis for a shared risk and mask coordinate."""
    return MASKS[mask_index].prior[h.RISK.index(risk)] if risk in h.RISK else None


def labels():
    return [dict(index=i, arm=f'SMD{i + 1:03}', low=lo, upper=up, other=bg,
                 prior=f'ACD{P32_LINES[lo, up, bg] + 1:03}' if (lo, up, bg) in P32_LINES else '')
            for i, (lo, up, bg) in enumerate(TRIPLES)]


def mask_labels():
    return [dict(index=i, mask=f'SMM{i + 1:03}', kind=m.kind, threshold=m.threshold,
                 rule=m.rule, q=m.q, source=m.source, **dict(zip(
                     (name.lower() for name in h.RISK), m.prior, strict=True)))
            for i, m in enumerate(MASKS)]


def masks(concentration):
    """Return Boolean image-by-mask columns in scanner order using CP >= threshold."""
    reference = concentration[CODES[0]]
    require(reference.ndim == 1 and all(
        values.shape == reference.shape and values.dtype == np.float64
        and np.isfinite(values).all() for values in (concentration[key] for key in CODES)),
        'P48 concentration observations')
    return np.column_stack([concentration[m.kind] >= m.threshold for m in MASKS])


def read_masks(grid, d, phase):
    return grid[2][f'masks-{phase}-{d}']


@lru_cache(maxsize=1)
def verify_archive():
    return archived.install()


def histories():
    verify_archive()
    return surface.open_grid(), weighted.open_grid()


@lru_cache(maxsize=1)
def p32_sources():
    """Authenticate the P32 register and bind these projected coordinates to it."""
    import arc_extract as prior

    original = prior.authenticate(True)
    stage = prior.t
    require(tuple(stage.RISK[:3]) == h.RISK
            and all(stage.ACTIONS[old] == (*TRIPLES[current], 'concentrated')
                    for old, current in HISTORY_LINES), 'P32 direction alignment')
    for i, mask in enumerate(MASKS):
        for risk in h.RISK:
            name = prior_name(risk, i)
            expected = (risk, mask.kind, mask.rule, mask.threshold)
            require(stage.SETTINGS[prior.INDEX[name]] == expected, f'P32 original gate {name}')
    return prior, original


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
    """Project the signed original FP64 rows and preserve product and sample ordering."""
    verify_archive()
    stage, source = p32_sources()
    (cache, raw, meta, _, refs, exact), _ = stage.t.support()
    require(meta == load(source[0] / 'inputs.json')['datasets'], 'P32 score input identity')
    cp = {split: {code: concentration[stage.t.CODES.index(code)] for code in CODES}
          for split, (_, concentration) in cache.items()}
    scores, parts = {}, {}
    endpoints = [COLUMNS.index(arm) for arm in ENDPOINTS]
    for d in DS:
        columns = [meta[d]['columns'].index(arm) for arm in COLUMNS]
        rows = {ph: cohort(d, ph)[1] for ph in ('cal', 'test')}
        require(all(keyset(q) == meta[d][ph] and len({r['id'] for r in q}) == len(q)
                    for ph, q in rows.items()) and list(raw[d]) == meta[d]['cats'],
                f'P32 score provenance {d}')
        covered = {ph: np.zeros(len(q), bool) for ph, q in rows.items()}
        matrices = {ph: np.empty((len(q), len(COLUMNS)), np.float64) for ph, q in rows.items()}
        parts[d] = {}
        for cat, (_, _, y, a, b, _, j, k) in raw[d].items():
            projected = []
            for ph, idx, values in (('cal', j, a), ('test', k, b)):
                expected = np.flatnonzero([row['category'] == cat for row in rows[ph]])
                require(np.array_equal(idx, expected) and values.dtype == np.float64
                        and len(idx) == len(values) and not covered[ph][idx].any(),
                        f'P32 product order {ph} {d} {cat}')
                matrices[ph][idx] = values[:, columns]
                projected.append(matrices[ph][idx][:, endpoints])
                covered[ph][idx] = True
            expected_y = np.asarray([0 if not rows['test'][i]['gold'] else
                                     1 if rows['test'][i].get('micro', False) else 2 for i in k],
                                    dtype=np.int8)
            require(np.array_equal(y, expected_y), f'P32 labels {d} {cat}')
            parts[d][cat] = dict(indices=(j, k), y=y, scores=tuple(projected))
        for ph, matrix in matrices.items():
            require(covered[ph].all() and np.isfinite(matrix).all(), f'FP64 coverage {ph} {d}')
            matrix.flags.writeable = False
            scores[ph, d] = matrix
    return Bank(cp, scores, parts, meta, refs, exact)


source = score_source


def read_scores(d, phase):
    """Return ordered original samples and a named FP64 vector for each endpoint or comparator."""
    return cohort(d, phase)[1], dict(zip(COLUMNS, score_source().scores[phase, d].T, strict=True))


@dataclass(frozen=True)
class Inputs:
    risk: dict
    concentration: dict
    masks: dict
    bank: Bank


def grid(data, j):
    """Joint and native risk states plus their right-closed index mapping."""
    return rd.grid(data.risk, j)


def prepare(prior):
    original, tails = prior
    bank = score_source()
    require(bank.datasets == load(original[0] / 'inputs.json')['datasets']
            == load(tails[0] / 'inputs.json')['datasets'], 'P32/P34/P39 cohort identity')
    risk, by_mask = {}, {}
    for ph, d in SPLITS:
        suffix = f'{ph}-{d}'
        risk[ph, d] = np.stack([(tails if name in TAILS else original)[2][f'{name}-{suffix}']
                                for name in RISK])
        by_mask[ph, d] = masks(bank.cp[ph, d])
        require(risk[ph, d].shape == (len(RISK), len(by_mask[ph, d]))
                and np.isfinite(risk[ph, d]).all(), f'risk observations {suffix}')
    data = Inputs(risk, bank.cp, by_mask, bank)
    for j, name in enumerate(RISK):
        historical = tails if name in TAILS else original
        shared, _, _ = grid(data, j)
        require(len(shared) == STATE_COUNT and np.isposinf(shared[-1])
                and mixture.same_bits(shared, historical[2][name]), f'accepted risk axis {name}')
    return data


def profile(data):
    rows = []
    for j, name in enumerate(RISK):
        shared, native, _ = grid(data, j)
        rows.append(dict(index=j, arm=name, source='P39' if name in TAILS else 'P34',
                         shared=len(shared), sha=digest([sha(data.risk[k][j].tobytes()) for k in SPLITS]),
                         **{d: len(native[d]) for d in DS}))
    return rows


def axis_arrays(data):
    return {f'{feature}-{ph}-{d}': values for ph, d in SPLITS
            for feature, values in (('risk', data.risk[ph, d]), ('masks', data.masks[ph, d]),
                                    *data.concentration[ph, d].items())}


def mask_cells(data, j, chosen=range(WIDTH)):
    """Yield one complete native row per mask and fixed risk."""
    key = RISK[j]
    axes = grid(data, j)
    risk = {split: values[j] for split, values in data.risk.items()}
    selected = {d: {cat: tuple(data.masks[ph, d][idx] for ph, idx in
                              zip(('cal', 'test'), part['indices'], strict=True))
                    for cat, part in data.bank.parts[d].items()} for d in DS}
    for level in chosen:
        # Threshold 1 on the Boolean mask retains exactly its true side.
        source = {d: {cat: dict(part, c=tuple(v[:, level] for v in selected[d][cat]))
                      for cat, part in data.bank.parts[d].items()} for d in DS}
        native = source, {key: risk}, {key: axes}, data.bank.refs, data.bank.exact
        books = {d: Library(native, key, d) for d in DS}
        calls = {d: lib.update(1) for d, lib in books.items()}
        require(all(calls[d] == len(source[d]) for d in DS), f'mask refresh {key} {level}')
        yield level, axes[0], reduce_state(books, axes[0], level), calls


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
