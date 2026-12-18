"""P45's fixed one-way action grid and private P34/P39 scanner bindings."""
from functools import lru_cache
from itertools import product
from pathlib import Path
import sys
from types import FunctionType, SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
EXT = HERE.parent
sys.path[:0] = [str(EXT / stage) for stage in ('threshold_surface', 'tail_mixture')] + [str(EXT)]

import design
from common6 import cohort, keyset
import su_grid as h
import su_run as surface
import tm_data as mixture
import tm_run as weighted
from su_grid import (AUTH, CP, DS, FIELDS, K, M, R, REF, SPLITS, V, allocate, checked_csv,
                     digest, g, hashfile, hf, load, p, rd, require, run_dir, s)

TAG = 'upper-action'
ROOT = R / 'extension' / HERE.name
LOCK = ROOT / 'protocol.json'
OUT = ROOT / 'results'
TAILS = ('TM0133', 'TM0148', 'TM0177', 'TM0190', 'TM0448')
RISK = (*TAILS, *h.RISK)
LEVELS = mixture.LEVELS
WIDTH = len(LEVELS)
STATE_COUNT = 16400
LOWER = ('X_RO_2_LR', 'X_RO_2_FO')
BACKGROUNDS = ('A5_side_3', 'A5_side_5')
SUPPRESSION = (
    ('off', 'base'),
    ('fixed', 'base'),
    ('fixed', 'rank'),
    ('linear', 'base'),
    ('linear', 'rank'),
)
WEIGHTS = (0, .25, .5, 1, 3, 6, 12, 16, 32, 64)
FACTORIAL = tuple((d, 'base', lam, b, c)
                  for d, lam, (b, c) in product(('base', 'res'), (2, 4, 8), SUPPRESSION))
EXTRA = tuple(('base', 'base', lam, 'off', 'base') for lam in WEIGHTS)
BY_FACTOR = {(row['d'], row['a'], row['lam'], row['b'], row['c']): row
             for row in design.ALL_ROWS if row['role'] in ('factorial', 'weight')
             or (row['role'] == 'regression' and row['arm'] == 'V')}
UPPER = tuple(BY_FACTOR[k]['arm'] for k in (*FACTORIAL, *EXTRA))
TRIPLES = tuple(product(LOWER, UPPER, BACKGROUNDS))
LINES = tuple(range(len(TRIPLES)))
ENDPOINTS = tuple(dict.fromkeys(arm for triple in TRIPLES for arm in triple))
COLUMNS = tuple(dict.fromkeys((*REF, *ENDPOINTS)))
ACTIONS = np.asarray([[COLUMNS.index(arm) for arm in triple] for triple in TRIPLES], np.int32)
HISTORY_LINES = tuple((i, TRIPLES.index(triple)) for i, triple in enumerate(h.TRIPLES)
                      if triple in TRIPLES)
HISTORY_AT = dict(HISTORY_LINES)
RISKS_BY_ID = {name: i for i, name in enumerate(RISK)}
TOTAL = len(RISK) * WIDTH * len(LINES) * STATE_COUNT

require(len(set(RISK)) == 8 and WIDTH == 15 and len(set(UPPER)) == 40
        and len(set(TRIPLES)) == 160 and TOTAL == 314880000, 'P45 grid cardinality')
require(set(ENDPOINTS) <= set(hf.ARMS) and UPPER[5:7] == ('ST', 'B1')
        and UPPER[8] == 'B_progress_linear_max_0p2' and UPPER[20] == 'D1_neighbors_10'
        and UPPER[30] == 'V' and BY_FACTOR[EXTRA[0]]['strength'] == 0.,
        'P26 endpoint inventory and aliases')
require(tuple(i for i, _ in HISTORY_LINES) == (2, 3, 6, 7)
        and h.g.ACTIONS[92] == ('X_RO_2_FO', 'X_OO_8_FO', 'A5_side_3', 'concentrated')
        and len(LINES) <= np.iinfo(np.uint8).max + 1
        and WIDTH * len(LINES) * STATE_COUNT <= np.iinfo(np.uint32).max,
        'P34 projection and coordinate types')


def labels():
    """Direction order used by counts, point coordinates and decision runs."""
    historical = {triple: h.LINES[i] for i, triple in enumerate(h.TRIPLES)}
    return [
        dict(index=i, arm=f'UAD{i + 1:03}', low=lo, upper=up, other=bg,
             side='concentrated', prior=f'RGD{historical[lo, up, bg] + 1:03}'
             if (lo, up, bg) in historical else '')
        for i, (lo, up, bg) in enumerate(TRIPLES)
    ]


def bind(function, namespace):
    """Reuse a native scanner function while keeping the accepted originals untouched."""
    result = FunctionType(function.__code__, namespace, function.__name__,
                          function.__defaults__, function.__closure__)
    result.__kwdefaults__ = function.__kwdefaults__
    return result


# P34's two packed halves are the L columns followed by the CP-gated U/B columns.
_primitive = dict(vars(h), __name__=__name__, LINES=LINES,
                  EIDS=np.asarray([[ENDPOINTS.index(arm) for arm in triple]
                                  for triple in TRIPLES], np.int32),
                  LOW=np.arange(len(LINES), dtype=np.int32),
                  HIGH=np.arange(len(LINES), dtype=np.int32) + len(LINES))
for _name in ('combinations', 'table', 'triggers', 'reduce_state'):
    _primitive[_name] = bind(getattr(h, _name), _primitive)


class Product(h.Product):
    update = bind(h.Product.update, _primitive)


_primitive['Product'] = Product


class Library(h.Library):
    __init__ = bind(h.Library.__init__, _primitive)
    update = bind(h.Library.update, _primitive)


reduce_state = _primitive['reduce_state']
combinations = _primitive['combinations']
_scan = dict(vars(mixture.sr), __name__=__name__, RISK=RISK, LEVELS=LEVELS, LINES=LINES,
             h=SimpleNamespace(Library=Library, reduce_state=reduce_state))
arrays = _scan['arrays'] = bind(mixture.sr.arrays, _scan)
tile = bind(mixture.sr.tile, _scan)


def histories():
    """Open the accepted risk and concentration source receipts."""
    return surface.open_grid(), weighted.open_grid()


def prepare(prior):
    """Load the accepted per-image FP64 risk values in original calibration/test order."""
    original, tails = prior
    original_meta = load(original[0] / 'inputs.json')['datasets']
    require(original_meta == load(tails[0] / 'inputs.json')['datasets'], 'P34/P39 cohort identity')
    blocks = {}
    for ph, d in SPLITS:
        suffix = f'{ph}-{d}'
        require(mixture.same_bits(original[2][f'{CP}-{suffix}'], tails[2][f'{CP}-{suffix}']),
                f'P34/P39 CP31 observations {suffix}')
        blocks[ph, d] = np.stack([(tails if name in TAILS else original)[2][f'{name}-{suffix}']
                                  for name in RISK])
    for j, name in enumerate(RISK):
        historical = tails if name in TAILS else original
        joined, _, _ = rd.grid(blocks, j)
        require(len(joined) == STATE_COUNT and mixture.same_bits(joined, historical[2][name]),
                f'accepted P45 risk axis {name}')
    return blocks


def profile(blocks):
    rows = []
    for j, name in enumerate(RISK):
        joined, native, _ = rd.grid(blocks, j)
        rows.append(dict(index=j, arm=name, source='P39' if name in TAILS else 'P34',
                         shared=len(joined), sha=digest([h.sha(blocks[k][j].tobytes()) for k in SPLITS]),
                         **{d: len(native[d]) for d in DS}))
    return rows


@lru_cache(maxsize=1)
def score_source():
    """Authenticate the same original P26 FP64 bank previously used by P40."""
    sys.path.insert(0, str(EXT / 'full_cube'))
    import fc_inputs

    frozen = fc_inputs.inputs()
    sealed = load(R / 'extension/full_cube/protocol.json')
    require(digest(sealed['definition']) == sealed['stamp']
            and fc_inputs.protocol() == sealed['definition']['protocol'],
            'P40 authenticated score protocol')
    require(tuple(fc_inputs.REF) == REF and set(ENDPOINTS) <= set(fc_inputs.HOST),
            'P40 score provenance and reference order')
    return fc_inputs, frozen


def read_scores(d, phase):
    """Return the original scorer rows and named FP64 vectors for P45 replay."""
    cube, frozen = score_source()
    _, rows = cohort(d, phase)
    select = [cube.COLUMNS.index(k) for k in COLUMNS]
    scores = np.empty((len(rows), len(COLUMNS)), np.float64)
    covered = np.zeros(len(rows), dtype=bool)
    for part in frozen.products[d]:
        cal, test = part.indices
        if phase == 'cal':
            indices, values, ids = cal, part.scores[:part.n], part.ids[:part.n]
        else:
            require(phase == 'test', 'scorer partition')
            indices, values, ids = test, part.scores[part.n:], part.ids[part.n:]
        require(not covered[indices].any() and tuple(rows[i]['id'] for i in indices) == ids,
                f'P40/P45 original score order {d} {phase} {part.name}')
        scores[indices] = values[:, select]
        covered[indices] = True
    require(covered.all() and np.isfinite(scores).all(), f'original score coverage {d} {phase}')
    return rows, dict(zip(COLUMNS, scores.T, strict=True))


def inputs(blocks, prior):
    """Project authenticated products, controls and exact KSDD2 comparator integers."""
    original, _ = prior
    cube, frozen = score_source()
    require(all(mixture.same_bits(frozen.axes[f'{name}-{ph}-{d}'],
                                  original[2][f'{name}-{ph}-{d}'])
                for ph, d in SPLITS for name in (*h.RISK, CP)), 'P40/P34 score-axis binding')
    signed = load(original[0] / 'inputs.json')['datasets']
    source = {}
    columns = [cube.COLUMNS.index(k) for k in ENDPOINTS]
    for d in DS:
        products = {}
        for part in frozen.products[d]:
            cal, test = part.indices
            scores = part.scores[:part.n, columns], part.scores[part.n:, columns]
            products[part.name] = dict(indices=(cal, test), y=part.y, scores=scores,
                                       c=(part.cp[:part.n], part.cp[part.n:]))
        require(list(products) == signed[d]['cats']
                and all(keyset(cohort(d, phase)[1]) == signed[d][phase] for phase in ('cal', 'test')),
                f'P40/P34 product and cohort order {d}')
        source[d] = products
    # P34's exact evaluator consumes the truth, weights, numerators and divisor.
    # It substitutes the current score and risk vectors during each native scan.
    part, = frozen.products[K]
    exact = tuple((part.y > 0, None, None, frozen.exact.weights, numer, frozen.exact.denominator)
                  for numer in frozen.exact.numerators)
    return source, blocks, frozen.references, exact
