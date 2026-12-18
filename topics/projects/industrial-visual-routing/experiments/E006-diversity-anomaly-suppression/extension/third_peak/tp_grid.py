"""P62 third-peak risk margins on the first three P57 native lanes."""
from itertools import product
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
EXT = HERE.parent
sys.path.insert(0, str(EXT / 'peak_balance'))
import pkb_grid as p57
import pkb_run as historical
from pkb_grid import (AUTH, CP, CP31, DS, FIELDS, R, REF, SPLITS, STATE_COUNT, V, M, WIDTH,
                      Inputs, allocate, axis_arrays, bind, checked_csv, digest, g, h, hashfile, load,
                      mixture, rd, read_masks, require, run_dir, s, sha, verify_archive)

base, study, m = p57.base, p57.study, p57.m
TAG = 'third-peak'
ROOT = R / 'extension' / HERE.name
OUT = ROOT / 'results'
LOCK = ROOT / 'protocol.json'
LEVELS = CP31
HISTORY_MASKS = (0, 1, 2)
HISTORY_LINES = ((0, 0), (1, 1), (2, 2))
P56_LINES = tuple(p57.P56_LINES[old] for _, old in HISTORY_LINES)
TRIPLES = tuple(p57.TRIPLES[old] for _, old in HISTORY_LINES)
LINES = tuple(range(len(TRIPLES)))
LOWER, UPPER, BACKGROUNDS = p57.LOWER, p57.UPPER, p57.BACKGROUNDS
ENDPOINTS, COLUMNS = p57.ENDPOINTS, p57.COLUMNS
ACTIONS = p57.ACTIONS[list(LINES)]
masks = p57.masks
score_source = p57.score_source
read_scores = p57.read_scores

ALPHAS = (-.625, -.375, -.3125, -.1875, 0.)
BETAS = (-6., -3., -1.5, -.75, -.375, -.1875, -.09375, 0., .09375, .1875, .375, .75, 1.5, 3., 6.)
GAIN = (-.1875, -.0625, 0.)
SETTINGS = tuple(product(ALPHAS, BETAS, GAIN))
RISK = tuple(f'TP{i + 1:04}' for i in range(len(SETTINGS)))
RISKS_BY_ID = {name: i for i, name in enumerate(RISK)}
DESIGN = dict(zip(RISK, SETTINGS, strict=True))
P57_SETTINGS = {setting: key for key, setting in p57.DESIGN.items()}
PRIORS = {key: ('P57', P57_SETTINGS[a, gain]) for key, (a, b, gain) in DESIGN.items() if b == 0.}
TOTAL = len(RISK) * WIDTH * len(LINES) * STATE_COUNT
require(len(RISK) == 225 and len(PRIORS) == 15 and TOTAL == 33210000
        and p57.CP31 == CP31 and TRIPLES == (
            ('X_RO_2_LR', 'X_OO_8_FR', 'A5_side_3'),
            ('X_RO_2_LR', 'PRU001', 'A5_side_3'),
            ('X_RO_2_LR', 'PRU002', 'A5_side_3')),
        'P62 coordinates')
Library, reduce_state = base.branch_grid._kernel(TRIPLES, ENDPOINTS)


def labels():
    rows = p57.labels()
    return [dict(rows[old], index=new, arm=f'TPD{new + 1:03}') for new, old in HISTORY_LINES]


def mask_labels():
    return [dict(row, mask=f'TPM{i + 1:02}', old_index=HISTORY_MASKS[i])
            for i, row in enumerate(p57.mask_labels())]


def features(query, normal, selected=RISK):
    """Use the locked FP64 arithmetic and preserve the historical zero-beta evaluation."""
    n = len(normal)
    require(query.shape[1:] == normal.shape[1:] == (4, 576) and n >= 12, 'P62 normal feature shape')
    output = np.empty((len(selected), len(query)), dtype=np.float64)
    shared = [(j, PRIORS[key][1]) for j, key in enumerate(selected) if key in PRIORS]
    if shared:
        indices, keys = zip(*shared, strict=True)
        output[list(indices)] = p57.features(query, normal, keys)
    if len(shared) < len(selected):
        x = m.risk.normalized(np.concatenate((normal, query)).astype(np.float64), n, (0, 2))
        values = x[:, m.LAYERS['four']].mean(1)
        background = values.mean(1)
        ordered = np.sort(values, axis=1)
        top, two, three = (ordered[:, -width:].mean(1) for width in (1, 2, 3))
        delta = three - two
        for j, key in enumerate(selected):
            if key in PRIORS:
                continue
            a, b, gain = DESIGN[key]
            term = (1. - a) * two + a * top + b * delta - gain * background
            output[j] = m.robust(term, n)[n:]
    require(np.isfinite(output).all(), 'P62 finite product-standardized risks')
    return output


def histories():
    verify_archive()
    return {'P57': historical.open_grid()}


def prepare(prior, selected=RISK):
    bank = score_source()
    signed = prior['P57']
    axes = signed[2]
    require(bank.datasets == load(signed[0] / 'inputs.json')['datasets'], 'P62 signed cohort identity')
    stamp = study.check()
    risk, by_mask = {}, {}
    for ph, d in SPLITS:
        suffix = f'-{ph}-{d}'
        ref, query = study.cohort(d, ph)
        require(p57.keyset(query) == bank.datasets[d][ph], 'P62 ordered query identity')
        data = study.open_column(d, ph, 'input')
        values = np.empty((len(selected), len(query)), dtype=np.float64)
        valid = np.zeros(len(query), bool)
        for cat in sorted(ref):
            ids = [i for i, row in enumerate(query) if row['category'] == cat]
            normal = study.reference(d, cat)
            require(len(ref[cat]) == len(normal) and not valid[ids].any()
                    and not {query[i]['group_id'] for i in ids} & {row['group_id'] for row in ref[cat]},
                    'P62 separate normal reference')
            values[:, ids] = features(data[ids, :4], normal, selected)
            valid[ids] = True
        cp31, cp30 = (bank.cp[ph, d][name] for name in ('CP31', 'CP30'))
        columns = masks(cp31, cp30)
        require(valid.all() and mixture.same_bits(cp31, axes['CP31' + suffix])
                and mixture.same_bits(cp30, axes['CP30' + suffix])
                and np.array_equal(columns, axes['masks' + suffix]), f'P62 signed CP31 masks {suffix}')
        for j, key in enumerate(selected):
            if key in PRIORS:
                old = PRIORS[key][1]
                require(mixture.same_bits(values[j], axes[old + suffix]), f'P62 shared risks {key}/{old}{suffix}')
        risk[ph, d] = values
        by_mask[ph, d] = columns
        print('P62 features', ph, d, values.shape, flush=True)
    require(study.check() == stamp, 'P62 normal archive drift')
    for j, key in enumerate(selected):
        shared, _, _ = rd.grid(risk, j)
        require(len(shared) == STATE_COUNT and np.isposinf(shared[-1]) and np.isfinite(shared[:-1]).all(),
                f'P62 complete risk axis {key}')
        if key in PRIORS:
            old = PRIORS[key][1]
            require(mixture.same_bits(shared, axes[old]), f'P62 shared axis {key}/{old}')
    return Inputs(risk, bank.cp, by_mask, bank)


def profile(data):
    seen, result = {}, []
    for j, key in enumerate(RISK):
        a, b, gain = DESIGN[key]
        axis, native, _ = rd.grid(data.risk, j)
        signature = digest([sha(data.risk[k][j].tobytes()) for k in SPLITS])
        first = seen.setdefault(signature, j)
        require(all(mixture.same_bits(data.risk[k][first], data.risk[k][j]) for k in SPLITS),
                'P62 repeated risk signature')
        stage, prior = PRIORS.get(key, ('', ''))
        result.append(dict(index=j, arm=key, a=a, g=gain, p39=p57.P39.get(prior, ''), prior_stage=stage,
                           prior=prior, first=RISK[first], sha=signature, shared=len(axis),
                           **{d: len(native[d]) for d in DS}, b=b))
    return result


_scope = dict(vars(base), **globals())
mask_cells = _scope['mask_cells'] = bind(base.mask_cells, _scope)
mask_cells.__defaults__ = (range(WIDTH),)
tile = _scope['tile'] = bind(base.tile, _scope)


def sample_cells(data, selected, j, chosen):
    scan = bind(base.mask_cells, dict(_scope, RISK=selected))
    yield from scan(data, j, chosen)
