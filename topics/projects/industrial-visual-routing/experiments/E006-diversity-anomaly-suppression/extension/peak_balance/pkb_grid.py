"""P57 risk margins and the selected P56 actions on the P47 native scanner."""
from dataclasses import replace
from fractions import Fraction
from functools import lru_cache
from itertools import product
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
EXT = HERE.parent
sys.path[:0] = [str(EXT / name) for name in ('policy_range', 'tail_width')]
import pr_grid as policy
import tw_grid as tails
import tw_run as p50
import du_run as p47
from du_grid import (AUTH, DS, FIELDS, K, M, R, REF, SPLITS, STATE_COUNT, V, Inputs, allocate,
                     axis_arrays, checked_csv, digest, g, h, hashfile, keyset, load, mixture, p, rd,
                     read_masks, require, run_dir, s, sha, verify_archive, weighted)
from ua_grid import bind

base = policy.base
study = tails.study
m = tails.m
TAG = 'peak-balance'
ROOT = R / 'extension' / HERE.name
OUT = ROOT / 'results'
LOCK = ROOT / 'protocol.json'
CP = 'CP31'
CP31 = (.435, .435696935861624, .44)
LEVELS = CP31
WIDTH = len(CP31)
HISTORY_MASKS = (3, 4, 5)
HISTORY_LINES = ((0, 0),)
P56_LINES = (0, 2, 3, 8, 10, 11, 16, 24)
TRIPLES = tuple(policy.TRIPLES[i] for i in P56_LINES)
LINES = tuple(range(len(TRIPLES)))
LOWER = tuple(dict.fromkeys((*base.LOWER, *(t[0] for t in TRIPLES))))
UPPER = tuple(dict.fromkeys((*base.UPPER, *(t[1] for t in TRIPLES))))
BACKGROUNDS = base.BACKGROUNDS
ENDPOINTS = (*LOWER, *UPPER, *BACKGROUNDS)
COLUMNS = tuple(dict.fromkeys((*REF, *ENDPOINTS)))
ACTIONS = np.asarray([[COLUMNS.index(arm) for arm in t] for t in TRIPLES], dtype=np.int32)

ALPHAS = (-4., -2., -1.5, -1., -.875, -.75, -.625, -.5, -.375, -.3125, -.25, -.1875,
          -.125, -.0625, 0., .0625, .125, .25, .5, .75, 1., 1.5, 2., 4.)
GAIN = mixture.GAIN
SETTINGS = tuple(product(ALPHAS, GAIN))
PEAKS = tuple(f'PKB{i + 1:04}' for i in range(len(SETTINGS)))
REFERENCES = ('TW0008', 'TW0612', 'TM0711', 'TM0190')
RISK = (*PEAKS, *REFERENCES)
RISKS_BY_ID = {name: i for i, name in enumerate(RISK)}
DESIGN = dict(zip(PEAKS, SETTINGS, strict=True))
TOTAL = len(RISK) * WIDTH * len(LINES) * STATE_COUNT


def p39_prior(a, gain):
    i = Fraction(a) * mixture.DENOMINATOR
    if 0 <= i <= mixture.DENOMINATOR and i.denominator == 1:
        return mixture.RISK[mixture.SETTINGS.index((int(i), 0, gain))]
    return None


P39 = {key: old for key, (a, gain) in DESIGN.items() if (old := p39_prior(a, gain)) is not None}
P50_SETTINGS = {setting: key for key, setting in tails.DESIGN.items()}
PRIORS = {
    key: ('P50', P50_SETTINGS[setting])
    for key, (a, gain) in DESIGN.items()
    if (setting := ('two', 0 if a == 0. else 1, a, gain)) in P50_SETTINGS
}
PRIORS.update((key, ('P50' if key.startswith('TW') else 'P47', key)) for key in REFERENCES)
require(len(DESIGN) == 360 and len(P39) == 75 and len(PRIORS) == 54 and
        sum(stage == 'P50' for stage, _ in PRIORS.values()) == 52 and
        tails.PRIOR['TW0008'] == 'TM0177' and
        all(tails.CP31[i] == base.CP31[i] == v for i, v in zip(HISTORY_MASKS, CP31, strict=True)) and
        len(ENDPOINTS) == len(set(ENDPOINTS)) == 11 and set(ENDPOINTS) <= set(policy.ENDPOINTS) and
        TRIPLES[0] == tails.TRIPLES[0] == base.TRIPLES[0] and TOTAL == 143270400, 'P57 coordinates')
Library, reduce_state = base.branch_grid._kernel(TRIPLES, ENDPOINTS)


def labels():
    rows = policy.labels()
    return [dict(rows[old], index=new, arm=f'PKBD{new + 1:03}', p56_line=old)
            for new, old in enumerate(P56_LINES)]


def mask_labels():
    return [dict(index=i, mask=f'PKBM{i + 1:02}', kind=CP, a=v, old_index=HISTORY_MASKS[i])
            for i, v in enumerate(CP31)]


def masks(cp31, cp30):
    require(cp31.ndim == 1 and cp31.shape == cp30.shape and cp31.dtype == cp30.dtype == np.float64
            and np.isfinite(cp31).all() and np.isfinite(cp30).all(), 'P57 CP31 observations')
    return cp31[:, None] >= np.asarray(CP31)


@lru_cache(maxsize=1)
def score_source():
    """Project P56 raw answer vectors and keep the six fixed comparator endpoints."""
    prior = policy.score_source()
    scores, parts = {}, {}
    indices = [policy.COLUMNS.index(name) for name in COLUMNS]
    eids = [policy.ENDPOINTS.index(name) for name in ENDPOINTS]
    for key, matrix in prior.scores.items():
        projected = matrix[:, indices]
        projected.flags.writeable = False
        scores[key] = projected
    for dataset, categories in prior.parts.items():
        parts[dataset] = {cat: dict(part, scores=tuple(a[:, eids] for a in part['scores']))
                          for cat, part in categories.items()}
    return replace(prior, scores=scores, parts=parts)


def features(query, normal, selected=RISK):
    """Use P50's ordered FP64 arithmetic, retaining P39's original triangular mixtures."""
    n = len(normal)
    require(query.shape[1:] == normal.shape[1:] == (4, 576) and n >= 12, 'P57 normal feature shape')
    x = m.risk.normalized(np.concatenate((normal, query)).astype(np.float64), n, (0, 2))
    values = x[:, m.LAYERS['four']].mean(1)
    background = values.mean(1)
    ordered = np.sort(values, axis=1)
    widths = {1, 2, 3}
    widths.update(tails.DESIGN[k][1] for k in selected if k in REFERENCES and k in tails.DESIGN)
    means = {k: ordered[:, -k:].mean(1) for k in sorted(widths) if k}
    peaks = tuple(means[k] for k in (1, 2, 3))
    top, two, _ = peaks
    output = np.empty((len(selected), len(query)), dtype=np.float64)
    for i, key in enumerate(selected):
        if key in DESIGN and key not in P39:
            a, gain = DESIGN[key]
            term = (1. - a) * two + a * top
        elif key in ('TW0008', 'TW0612') and key not in tails.PRIOR:
            b, k, a, gain = tails.DESIGN[key]
            anchor = two if b == 'two' else mixture.mix(peaks, 0, 11)
            term = (1. - a) * anchor + a * means[k]
        else:
            old = P39[key] if key in P39 else tails.PRIOR.get(key, key)
            j, l, gain = mixture.DESIGN[old]
            term = mixture.mix(peaks, j, l)
        output[i] = m.robust(term - gain * background, n)[n:]
    require(np.isfinite(output).all(), 'P57 finite product-standardized risks')
    return output


def histories():
    verify_archive()
    return {'P39': weighted.open_grid(), 'P47': p47.open_grid(), 'P50': p50.open_grid()}


def prepare(prior, selected=RISK):
    bank = score_source()
    require(bank.datasets == load(run_dir(policy.TAG) / 'inputs.json')['datasets'] and
            all(bank.datasets == load(hist[0] / 'inputs.json')['datasets'] for hist in prior.values()),
            'P57 signed cohort identity')
    stamp = study.check()
    risk, by_mask = {}, {}
    for ph, d in SPLITS:
        suffix = f'-{ph}-{d}'
        ref, query = study.cohort(d, ph)
        require(keyset(query) == bank.datasets[d][ph], 'P57 ordered query identity')
        data = study.open_column(d, ph, 'input')
        values = np.empty((len(selected), len(query)), dtype=np.float64)
        valid = np.zeros(len(query), bool)
        for cat in sorted(ref):
            ids = [i for i, row in enumerate(query) if row['category'] == cat]
            normal = study.reference(d, cat)
            require(len(ref[cat]) == len(normal) and not valid[ids].any() and
                    not {query[i]['group_id'] for i in ids} & {row['group_id'] for row in ref[cat]},
                    'P57 separate normal reference')
            values[:, ids] = features(data[ids, :4], normal, selected)
            valid[ids] = True
        cp31, cp30 = (bank.cp[ph, d][k] for k in ('CP31', 'CP30'))
        columns = masks(cp31, cp30)
        require(valid.all() and all(mixture.same_bits(cp31, hist[2]['CP31' + suffix])
                                    for hist in prior.values()), 'P57 accepted CP31 observations')
        for stage in ('P47', 'P50'):
            require(np.array_equal(columns, prior[stage][2]['masks' + suffix][:, HISTORY_MASKS]),
                    f'P57 shared mask membership {stage} {suffix}')
        for j, key in enumerate(selected):
            for stage, old in risk_parents(key):
                require(mixture.same_bits(values[j], prior[stage][2][old + suffix]),
                        f'P57 shared risk observations {key}/{stage}/{old}{suffix}')
        risk[ph, d] = values
        by_mask[ph, d] = columns
        print('P57 features', ph, d, values.shape, flush=True)
    require(study.check() == stamp, 'P57 normal archive drift')
    for j, key in enumerate(selected):
        shared, _, _ = rd.grid(risk, j)
        require(len(shared) == STATE_COUNT and np.isposinf(shared[-1]) and np.isfinite(shared[:-1]).all(),
                f'P57 complete risk axis {key}')
        for stage, old in risk_parents(key):
            require(mixture.same_bits(shared, prior[stage][2][old]), f'P57 shared axis {key}/{stage}/{old}')
    return Inputs(risk, bank.cp, by_mask, bank)


def risk_parents(key):
    if key in P39:
        yield 'P39', P39[key]
    if key in PRIORS:
        yield PRIORS[key]


def profile(data):
    seen, result = {}, []
    for j, key in enumerate(RISK):
        a, gain = DESIGN.get(key, ('', ''))
        axis, native, _ = rd.grid(data.risk, j)
        signature = digest([sha(data.risk[k][j].tobytes()) for k in SPLITS])
        first = seen.setdefault(signature, j)
        require(all(mixture.same_bits(data.risk[k][first], data.risk[k][j]) for k in SPLITS),
                'P57 repeated risk signature')
        stage, prior = PRIORS.get(key, ('', ''))
        result.append(dict(index=j, arm=key, a=a, g=gain, p39=P39.get(key, ''), prior_stage=stage,
                           prior=prior, first=RISK[first], sha=signature, shared=len(axis),
                           **{d: len(native[d]) for d in DS}))
    return result


_scope = dict(vars(base), **globals())
read_scores = _scope['read_scores'] = bind(base.read_scores, _scope)
mask_cells = _scope['mask_cells'] = bind(base.mask_cells, _scope)
mask_cells.__defaults__ = (range(WIDTH),)
tile = _scope['tile'] = bind(base.tile, _scope)


def sample_cells(data, selected, j, chosen):
    """Retain the same native kernel and bind the compact input row labels for a probe."""
    scan = bind(base.mask_cells, dict(_scope, RISK=selected))
    yield from scan(data, j, chosen)
