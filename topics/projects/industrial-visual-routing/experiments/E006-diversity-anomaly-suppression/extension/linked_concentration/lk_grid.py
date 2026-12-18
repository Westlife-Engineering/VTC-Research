"""P58 continuous CP31 thresholds with coupled and decoupled visual rules."""
from dataclasses import replace
from functools import lru_cache
from itertools import product
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
EXT = HERE.parent
sys.path[:0] = [str(EXT / name) for name in ('prefix_boundary', 'normal_switch')]
import kb_grid as prefix
import kb_run as p54
import ns_grid as normal
import ns_run as p53
from kb_grid import (AUTH, DS, FIELDS, K, M, R, REF, SPLITS, V, CP31, Inputs, allocate, axis_arrays,
                     base, bind, branch_grid, cc, checked_csv, digest, g, h, hashfile, keyset, load,
                     masks, mixture, p, read_masks, require, run_dir, s, sha, surface, verify_archive,
                     visual, weighted)

TAG = 'linked-concentration'
ROOT = R / 'extension' / HERE.name
OUT = ROOT / 'results'
LOCK = ROOT / 'protocol.json'
RISK = ('Concentration',)
RISKS_BY_ID = {name: i for i, name in enumerate(RISK)}
WIDTH = 1
LEVELS = (0,)
STATE_COUNT = 16398
PRIMARY = (('TM0190', 1.32), ('TM0177', 1.30), ('TM0160', 1.27), ('TM0175', 1.30),
           ('TM0711', 1.205), ('TM0133', 1.26))
UPPER_RULES = ((0, 0), (96, 3), (180, 4))
CENTER = CP31[4]
KINDS = ('linked', 'low_fixed', 'high_fixed', 'LR', 'FO', 'reverse')
# Each pair gives the low-risk and high-risk action on one side of the scanned CP31 gate.
BRANCHES = (
    (('FO', 'B'), ('LR', 'U')),
    (('center', 'B'), ('center', 'U')),
    (('FO', 'center'), ('LR', 'center')),
    (('LR', 'B'), ('LR', 'U')),
    (('FO', 'B'), ('FO', 'U')),
    (('LR', 'B'), ('FO', 'U')),
)
DIRECTIONS = tuple(product(PRIMARY, range(len(UPPER_RULES)), KINDS))
BACKGROUNDS = base.BACKGROUNDS


def endpoint(setting, up_id, branch):
    low, high = branch
    return setting, 0 if high == 'B' else up_id, low, high


PAIRS = tuple(tuple(endpoint(setting, up_id, branch) for branch in BRANCHES[KINDS.index(kind)])
              for setting, up_id, kind in DIRECTIONS)
BRANCH_COLUMNS = {key: f'LKE{i:03d}' for i, key in enumerate(dict.fromkeys(key for pair in PAIRS for key in pair))}
TRIPLES = tuple((*[BRANCH_COLUMNS[key] for key in pair], BACKGROUNDS[0]) for pair in PAIRS)
LINES = tuple(range(len(TRIPLES)))
ENDPOINTS = (*base.ENDPOINTS, *BRANCH_COLUMNS.values())
COLUMNS = tuple(dict.fromkeys((*REF, *ENDPOINTS)))
ACTIONS = np.asarray([[COLUMNS.index(arm) for arm in triple] for triple in TRIPLES], np.int32)
TOTAL = len(RISK) * WIDTH * len(TRIPLES) * STATE_COUNT
require(len(set(TRIPLES)) == 108 and len(ENDPOINTS) == len(set(ENDPOINTS))
        and len(COLUMNS) <= 256 and TOTAL == 1770984, 'P58 scope')
Library, reduce_state = branch_grid._kernel(TRIPLES, ENDPOINTS)


def labels():
    result = []
    for i, (((signal, t), up_id, kind), (low, upper, other)) in enumerate(zip(DIRECTIONS, TRIPLES, strict=True)):
        k, h = UPPER_RULES[up_id]
        result.append(dict(index=i, arm=f'LKD{i + 1:03d}', low=low, upper=upper, other=other,
                           signal=signal, t=t, up_id=up_id, kind=kind, k=k or '', h=h if k else '',
                           choose_fo='ge' if k else 'fixed', central=CENTER, prior=''))
    return result


def mask_labels():
    return [dict(index=0, mask='LKM01', kind='always', a=1)]


def choose(prefixes):
    require(prefixes.ndim == 2 and prefixes.shape[1] == 192 and prefixes.dtype == np.int16,
            'P58 signed prefix order')
    return (np.zeros(len(prefixes), bool), *(prefixes[:, k - 1] >= h for k, h in UPPER_RULES[1:]))


def route_columns(original, risks, cp, use_fo):
    """Project the unmodified single answers for both sides of each swept gate."""
    low = dict(zip(('LR', 'FO'), (original[arm] for arm in base.LOWER), strict=True))
    u = tuple(np.where(selected, original[base.UPPER[1]], original[base.UPPER[0]]) for selected in use_fo)
    background = original[BACKGROUNDS[0]]
    concentrated = cp >= CENTER
    low['center'] = np.where(concentrated, low['LR'], low['FO'])
    high = tuple({'B': background, 'U': selected, 'center': np.where(concentrated, selected, background)}
                 for selected in u)
    low_risk = {setting: risks[setting[0]] < setting[1] for setting in PRIMARY}
    return {arm: np.where(low_risk[setting], low[l], high[up_id][b])
            for (setting, up_id, l, b), arm in BRANCH_COLUMNS.items()}


@lru_cache(maxsize=1)
def histories():
    verify_archive()
    return p53.open_grid()


@lru_cache(maxsize=1)
def score_source():
    old = base.score_source()
    raw = cc.histories()[2]
    visual_parent = prefix.observed()
    _, p52_selected = cc.policy()
    p52_96 = cc.GATES.index(('swap_96', .75, 'ge'))
    scores, parts = {}, {}
    for key, values in old.scores.items():
        ph, d = key
        suffix = f'{ph}-{d}'
        raw_cp = old.cp[key]['CP31']
        require(mixture.same_bits(raw_cp, raw[f'CP31-{suffix}']), f'P58 signed CP31 {suffix}')
        risks = {z: raw[f'{z}-{suffix}'] for z, _ in PRIMARY}
        ordered = visual.subset(visual_parent, ph, d, base.cohort(d, ph)[1])
        selection = choose(ordered['prefix'])
        require(np.array_equal(selection[1], p52_selected[key][:, p52_96]), f'P52 96/3 selection {suffix}')
        x = dict(zip(base.COLUMNS, values.T, strict=True))
        x.update(route_columns(x, risks, raw_cp, selection))
        v = np.column_stack([x[k] for k in COLUMNS])
        require(v.dtype == np.float64 and np.isfinite(v).all(), f'P58 FP64 columns {suffix}')
        v.flags.writeable = False
        scores[key] = v
    cols = [COLUMNS.index(arm) for arm in ENDPOINTS]
    for d in DS:
        parts[d] = {}
        for cat, part in old.parts[d].items():
            pair = tuple(scores[ph, d][ids][:, cols] for ph, ids in zip(('cal', 'test'), part['indices'], strict=True))
            parts[d][cat] = dict(part, scores=pair)
    return replace(old, scores=scores, parts=parts)


def prepare(prior):
    bank = score_source()
    require(bank.datasets == load(prior[0] / 'inputs.json')['datasets'], 'P53 ordered cohorts')
    risk, columns = {}, {}
    raw = cc.histories()[2]
    for ph, d in SPLITS:
        suffix = f'{ph}-{d}'
        cp31, cp30 = (bank.cp[ph, d][name] for name in ('CP31', 'CP30'))
        require(mixture.same_bits(cp31, prior[2][f'CP31-{suffix}'])
                and all(np.array_equal(raw[f'{z}-{suffix}'] < t, prior[2][f'{z}-{suffix}'] < t)
                        for z, t in PRIMARY), f'P53 signed risk and CP31 routes {suffix}')
        risk[ph, d] = np.ascontiguousarray(cp31[None, :], dtype=np.float64)
        columns[ph, d] = masks(cp31, cp30)
    shared, _, _ = base.rd.grid(risk, 0)
    require(len(shared) == STATE_COUNT and np.isposinf(shared[-1])
            and np.isfinite(shared[:-1]).all(), 'P58 native CP31 axis')
    return Inputs(risk, bank.cp, columns, bank)


def profile(data):
    shared, native, _ = base.rd.grid(data.risk, 0)
    return [dict(index=0, arm=RISK[0], source='CP31', shared=len(shared),
                 sha=digest([sha(data.risk[key][0].tobytes()) for key in SPLITS]),
                 **{d: len(native[d]) for d in DS})]


rd = base.rd
_scope = dict(vars(base), **globals())
read_scores = _scope['read_scores'] = bind(cc.read_scores, _scope)
mask_cells = _scope['mask_cells'] = bind(base.mask_cells, _scope)
mask_cells.__defaults__ = (range(WIDTH),)
tile = _scope['tile'] = bind(base.tile, _scope)
