"""P63 inputs, exact threshold states, and separable FP64 score vectors."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / k) for k in ('matched_exchange', 'linked_concentration')]
import me_data as paired
import lk_grid as lk
import lk_index as lk_index
import lk_run as lk_scan

from me_data import DS, FORMAT, R, draw, hashfile, require

ROOT = R / 'extension' / HERE.name
TAG = 'separate-gates'
CONTEXTS = (('TM0190', 1.32), ('TM0177', 1.30))
CENTER = lk.CENTER
BOUNDS = (.433, .440)
WINDOWS = {'A': (.433, .438), 'B': (.435, .440), 'all': BOUNDS, 'center': (CENTER, CENTER)}
MODES = ('none', 'low', 'high', 'both')
BOUNDARIES = {'low': .43836752239585186, 'high': .4347716355072338}
ACTIONS = ('X_RO_2_LR', 'X_RO_2_FO', 'X_OO_8_FR', 'X_OO_8_FO', 'A5_side_3')
COLUMNS = tuple(lk_index.COLUMNS.index(a) for a in ACTIONS)
UPPER = (180, 4)
KINDS = ('linked', 'low_fixed', 'high_fixed')
require(CENTER == .435696935861624 and tuple(DS) == tuple(lk_index.DS)
        and tuple(lk_index.REF) == tuple(paired.REF) and lk_index.STATIC == paired.STATIC,
        'shared signed controls')


@dataclass
class Inputs:
    parts: list
    risks: np.ndarray
    cp: np.ndarray
    concentrated: np.ndarray
    axis: np.ndarray
    state_ids: np.ndarray
    witnesses: dict


def modes(dataset):
    return MODES if dataset == lk.M else MODES[:1]


def window_indices(axis, bounds):
    a, b = np.searchsorted(axis, bounds, side='left')
    require(0 <= a <= b < len(axis), 'closed CP31 window')
    return np.arange(a, b + 1)


def p58_lines(g):
    return tuple(lk.DIRECTIONS.index((CONTEXTS[g], lk.UPPER_RULES.index(UPPER), kind)) for kind in KINDS)


@lru_cache(maxsize=1)
def source():
    lk.verify_archive()
    grid = lk_scan.open_grid()
    lk_index.check(grid)
    return grid


def route_choices(parts, risks, cp, concentrated, g, mode, witnesses):
    """Return the current action on the CP31 < cut and CP31 >= cut branches."""
    lr, fo, fr, upper_fo, background = COLUMNS
    _, threshold = CONTEXTS[g]
    for i, part in enumerate(parts):
        low = risks[g, part.seq] < threshold
        below = np.where(low, fo, background)
        above = np.where(low, lr, np.where(concentrated[part.seq], upper_fo, fr))
        for side, witness in witnesses.items():
            if mode in (side, 'both') and i == witness['product_index']:
                local = witness['product_row']
                require(bool(low[local]) == (side == 'low')
                        and cp[witness['joint_row']] == BOUNDARIES[side]
                        and int(part.seq[local]) == witness['joint_row'], 'restored row branch and product')
                action = above[local] if cp[witness['joint_row']] >= CENTER else below[local]
                below[local] = above[local] = action
        yield low, below, above


def boundary_witnesses(d, order, parts, cp, risks, concentrated, axis, test):
    """Bind the two scoped restorations to the signed original test rows."""
    if d != lk.M:
        return {}
    witnesses = {}
    for side, boundary in BOUNDARIES.items():
        state = int(np.searchsorted(axis, boundary))
        rows = np.flatnonzero(cp == boundary)
        require(rows.shape == (1,) and axis[state] == boundary and 0 < state < len(axis) - 1
                and rows[0] >= len(order[0]), 'unique MVTec test boundary')
        row = int(rows[0])
        matches = [(i, int(local)) for i, part in enumerate(parts)
                   for local in np.flatnonzero(part.seq == row)]
        require(len(matches) == 1, 'MVTec row occurs in one product')
        i, local = matches[0]
        part = parts[i]
        test_row = local - part.n
        score_row = int(np.flatnonzero(order[1] == row).item())
        sample = test.samples[score_row]
        require(test_row >= 0 and score_row == test.products[part.category][test_row]
                and sample['category'] == part.category
                and sample['group_id'] == part.testgroups[test_row]
                and sample['id'] == lk.base.cohort(d, 'test')[1][row-len(order[0])]['id'],
                'MVTec test sample identity')
        records = []
        for g, (signal, threshold) in enumerate(CONTEXTS):
            require((risks[g, row] < threshold) == (side == 'low'), 'MVTec original risk branch')
            below = 'X_RO_2_FO' if side == 'low' else 'A5_side_3'
            above = 'X_RO_2_LR' if side == 'low' else ('X_OO_8_FO' if concentrated[row] else 'X_OO_8_FR')
            b, a = (lk_index.COLUMNS.index(name) for name in (below, above))
            scores = part.values[local, [b, a]]
            require(scores[0] != scores[1], 'MVTec active score switch')
            records.append(dict(signal=signal, risk=float(risks[g, row]), threshold=threshold,
                below=below, above=above, restored=above if boundary >= CENTER else below,
                below_score=float(scores[0]), above_score=float(scores[1])))
        witnesses[side] = dict(boundary=boundary, axis_index=state, joint_row=row,
            raw_test_row=row-len(order[0]), product_index=i, product_row=local, product=part.category,
            product_test_row=local-part.n, id=sample['id'], group=sample['group_id'],
            sha256=sample['sha256'], label=int(part.y[local-part.n]), contexts=records)
    require(witnesses['low']['joint_row'] != witnesses['high']['joint_row'], 'distinct diagnosis rows')
    return witnesses


def library(d):
    g = source()
    cal, test, order, parts, _, _ = lk_index.library(d, g, signals=False)
    original = lk.cc.histories()[2]
    cp = np.concatenate([g[2][f'CP31-{phase}-{d}'] for phase in ('cal', 'test')])
    risks = np.stack([np.concatenate([original[f'{signal}-{phase}-{d}'] for phase in ('cal', 'test')])
                      for signal, _ in CONTEXTS])
    concentrated = paired.assignments(d)[paired.RULES.index('180ge4')]
    require(cp.shape == concentrated.shape == (len(cal.samples) + len(test.samples),)
            and risks.shape == (len(CONTEXTS), len(cp)) and risks.dtype == cp.dtype == np.float64
            and np.isfinite(risks).all() and np.isfinite(cp).all(), 'ordered canonical score inputs')
    for part in parts:
        require(np.array_equal(part.values[:, COLUMNS[-1]], part.recover(part.reps[COLUMNS[-1]]))
                and np.array_equal(np.array([test.samples[k]['group_id'] for k in test.products[part.category]]),
                                   part.testgroups), 'original product scorer alignment')
    shared = g[2][lk.RISK[0]]
    states = window_indices(shared, BOUNDS).astype(np.int32)
    axis = shared[states]
    witnesses = boundary_witnesses(d, order, parts, cp, risks, concentrated, axis, test)
    return Inputs(parts, risks, cp, concentrated, axis, states, witnesses)


def gate(axis, cp, below, above):
    """Each changed column switches once. A CP31 tie stays on the >= branch."""
    crossings = np.searchsorted(axis, cp, side='right')
    changed = crossings[(below != above) & (crossings > 0) & (crossings < len(axis))]
    first = np.r_[0, np.unique(changed)]
    return np.where(cp[None, :] < axis[first, None], below, above), first


def labels_for(axis, first):
    return np.searchsorted(first, np.arange(len(axis)), side='right') - 1


def code_grid(inputs, g, mode):
    """Compress the two axes independently, first within products and then within the library."""
    axis = inputs.axis
    axes = ([], [])
    vectors = []
    choices = route_choices(inputs.parts, inputs.risks, inputs.cp, inputs.concentrated, g, mode, inputs.witnesses)
    for part, (low, below, above) in zip(inputs.parts, choices, strict=True):
        column = np.arange(len(part.seq))
        codes = []
        for keep, starts in zip((low, ~low), axes, strict=True):
            selected = column[keep]
            v, first = gate(axis, inputs.cp[part.seq[selected]],
                            part.reps[below[selected], selected], part.reps[above[selected], selected])
            starts.append(first)
            codes.append(v)
        a, b = codes
        c = np.empty((len(a) * len(b), len(column)), dtype=part.reps.dtype)
        c[:, low] = np.repeat(a, len(b), axis=0)
        c[:, ~low] = np.tile(b, (len(a), 1))
        vectors.append(c)
    first = [np.unique(np.concatenate(starts)) for starts in axes]
    low_map, high_map = [labels_for(axis, start).astype(np.int32) for start in first]
    product_ids = []
    for j, c in enumerate(vectors):
        a = labels_for(axis, axes[0][j])[first[0]]
        b = labels_for(axis, axes[1][j])[first[1]]
        ids = (a[:, None] * len(axes[1][j]) + b).astype(np.int32)
        require(np.array_equal(np.unique(ids), np.arange(len(c))), 'all exact product score vectors')
        product_ids.append(ids)
    return low_map, high_map, vectors, np.stack(product_ids)
