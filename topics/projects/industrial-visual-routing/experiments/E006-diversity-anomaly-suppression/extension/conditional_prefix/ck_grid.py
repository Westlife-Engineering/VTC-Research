"""P59 integer prefix gates with signed low-side policies and fixed background cuts."""
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
EXT = HERE.parent
sys.path[:0] = [str(EXT / name) for name in ('prefix_boundary', 'normal_switch')]
import kb_grid as kb
import ns_grid as ns
from kb_grid import (AUTH, AXIS, CP31, DS, FIELDS, Inputs, K, M, R, REF, RISK, RISKS_BY_ID, SPLITS,
                     STATE_COUNT, THRESHOLDS, V, WIDTH, allocate, axis_arrays, base, bind, branch_grid,
                     cc, checked_csv, digest, g, h, hashfile, keyset, load, mixture, p, read_masks,
                     require, run_dir, s, surface, verify_archive, visual, weighted)

TAG = 'conditional-prefix'
ROOT = R / 'extension' / HERE.name
OUT = ROOT / 'results'
LOCK = ROOT / 'protocol.json'
PRIMARY = (
    ('TM0148', (1.257, 1.26, 1.27, 1.275), 119),
    ('TM0177', (1.2972, 1.30, 1.301), 28),
    ('TM0190', (1.31, 1.32, 1.33), 88),
    ('TM0175', (1.30,), 119),
    ('TM0711', (1.205,), 119),
)
CP_CUTS = (0.435, 0.435696935861624, 0.44)
LOW_POLICIES = {
    119: ('CP31', 0.435696935861624, 'X_RO_2_FO', 'lt'),
    28: ('MS0297', 0.75, 'X_RO_2_FO', 'ge'),
    88: ('TM0711', 0., 'X_RO_2_FO', 'ge'),
}
SETTINGS = tuple((signal, t, cut, low_id) for signal, cuts, low_id in PRIMARY
                 for t in cuts for cut in CP_CUTS)
PAIRS = tuple((f'CK{i:02d}_FR', f'CK{i:02d}_FO') for i in range(len(SETTINGS)))
LOWER = UPPER = tuple(arm for pair in PAIRS for arm in pair)
BACKGROUND = 'A5_side_3'
BACKGROUNDS = (BACKGROUND,)
TRIPLES = tuple((pair[side], pair[1 - side], BACKGROUND) for pair in PAIRS for side in (0, 1))
LINES = tuple(range(len(TRIPLES)))
ENDPOINTS = (*base.ENDPOINTS, *LOWER)
COLUMNS = tuple(dict.fromkeys((*REF, *ENDPOINTS)))
ACTIONS = np.asarray([[COLUMNS.index(arm) for arm in triple] for triple in TRIPLES], np.int32)
TOTAL = len(RISK) * WIDTH * len(TRIPLES) * STATE_COUNT
require(len(set(SETTINGS)) == 36 and len(set(TRIPLES)) == 72 and len(set(ENDPOINTS)) == 78
        and TOTAL == 207360 and CP_CUTS == CP31[3:6]
        and all(ns.GATES[k - len(ns.FIXED)] == policy for k, policy in LOW_POLICIES.items()),
        'P59 scope and P53 low-side identities')
Library, reduce_state = branch_grid._kernel(TRIPLES, ENDPOINTS)
prefixes, observed, grid = kb.prefixes, kb.observed, kb.grid
masks = kb.masks
histories = cc.histories


def labels():
    rows = []
    for i, (low, upper, other) in enumerate(TRIPLES):
        signal, t, cut, low_id = SETTINGS[i // 2]
        feature, threshold, replacement, when = LOW_POLICIES[low_id]
        rows.append(dict(index=i, arm=f'CKD{i+1:03d}', low=low, upper=upper, other=other,
                         gate=i // 2, signal=signal, t=t, u=cut, low_id=low_id,
                         low_feature=feature, low_threshold=threshold, replacement=replacement,
                         when=when, choose_fo='lt' if i % 2 else 'ge',
                         prior='P55' if low_id == 88 else 'P56'))
    return rows


def mask_labels():
    return [dict(index=0, mask='CKM01', kind='always', a=1)]


def branches(settings, axes, suffix, cp):
    """Build route predicates using the signed risk and the exact FP64 cutoffs."""
    signal, threshold, cut, low_id = settings
    cue, low_cut, _, direction = LOW_POLICIES[low_id]
    z = axes[signal + suffix]
    low_score = cp if cue == 'CP31' else axes[cue + suffix]
    replace = low_score < low_cut if direction == 'lt' else low_score >= low_cut
    return z < threshold, cp >= cut, replace


@lru_cache(maxsize=1)
def score_source():
    original = base.score_source()
    low_source = ns.score_source()
    require(original.datasets == low_source.datasets, 'P59 signed P53 cohorts')
    axes = histories()[2]
    scores, parts = {}, {}
    for (ph, dataset), values in original.scores.items():
        suffix = f'-{ph}-{dataset}'
        x = dict(zip(base.COLUMNS, values.T, strict=True))
        cp = original.cp[ph, dataset]['CP31']
        require(mixture.same_bits(cp, axes['CP31' + suffix]), 'P59 signed CP31')
        for settings, arms in zip(SETTINGS, PAIRS, strict=True):
            low, concentrated, replace_low = branches(settings, axes, suffix, cp)
            source = np.where(replace_low, x['X_RO_2_FO'], x['X_RO_2_LR'])
            archived = low_source.scores[ph, dataset][:, ns.COLUMNS.index(ns.LOWER[settings[-1]])]
            require(mixture.same_bits(source, archived), 'P59 P53 low-side FP64 answer')
            for arm, fixed in zip(arms, base.UPPER, strict=True):
                x[arm] = np.where(low, source, np.where(concentrated, x[fixed], x[BACKGROUND]))
        values = np.column_stack([x[arm] for arm in COLUMNS])
        require(values.dtype == np.float64 and np.isfinite(values).all(), 'P59 original FP64 scores')
        values.flags.writeable = False
        scores[ph, dataset] = values
    cols = [COLUMNS.index(arm) for arm in ENDPOINTS]
    for dataset in DS:
        parts[dataset] = {}
        for cat, part in original.parts[dataset].items():
            pair = tuple(scores[ph, dataset][ids][:, cols]
                         for ph, ids in zip(('cal', 'test'), part['indices'], strict=True))
            parts[dataset][cat] = dict(part, scores=pair)
    return replace(original, scores=scores, parts=parts)


def prepare(prior):
    bank = score_source()
    require(bank.datasets == load(prior[0] / 'inputs.json')['datasets'], 'P59 signed image cohorts')
    observed_features = observed()
    risk, columns = {}, {}
    for ph, dataset in SPLITS:
        feature = visual.subset(observed_features, ph, dataset, base.cohort(dataset, ph)[1])
        risk[ph, dataset] = np.ascontiguousarray(feature['prefix'].T, np.float64)
        columns[ph, dataset] = masks(bank.cp[ph, dataset]['CP31'], bank.cp[ph, dataset]['CP30'])
    return Inputs(risk, bank.cp, columns, bank)


_scope = dict(vars(kb), **globals())
_scope['rd'] = SimpleNamespace(grid=grid)
rd = kb.rd
profile = bind(kb.profile, _scope)
read_scores = _scope['read_scores'] = bind(cc.read_scores, _scope)
mask_cells = _scope['mask_cells'] = bind(base.mask_cells, _scope)
mask_cells.__defaults__ = (range(WIDTH),)
tile = _scope['tile'] = bind(base.tile, _scope)
