"""Deterministic, label-free site replacement on the original AP192 geometry."""

from collections import defaultdict
import hashlib
from itertools import product
from pathlib import Path
import sys

import numpy as np


CELLS = 576
BUDGET = 192
K = (1, 3, 6, 12, 24, 48, 96)
REMOVALS = ('critical', 'placebo', 'tail', 'random')
ADDITIONS = ('ap', 'signal')
_DESIGN = tuple(product(K, REMOVALS, ADDITIONS))
ARMS = tuple(f'SITE_{k}_{remove}_{add}' for k, remove, add in _DESIGN)


def inventory():
    """Return the arm definitions in output column order."""
    return dict(baseline='AP192', cells=CELLS, budget=BUDGET, signal_layers=[8, 16, 24],
                signal_support_prefixes=list(K), random_key='sha256(E006/P17/42 NUL ap_f32le)',
                random_order='sha256(key u16le(row)), row', arms=[
                    dict(arm=arm, k=k, remove=remove, add=add)
                    for arm, (k, remove, add) in zip(ARMS, _DESIGN)
                ])


def _check_vector(x, dtype, name):
    if (not isinstance(x, np.ndarray) or x.shape != (CELLS,) or x.dtype != dtype
            or not np.isfinite(x).all()):
        raise ValueError(f'{name} must be a finite {np.dtype(dtype).name} array of shape ({CELLS},)')


def _ap_order(ap):
    _check_vector(ap, np.float32, 'ap')
    return np.argsort(-ap, kind='stable').astype(np.int16)


def ap192_order(ap):
    """Recover the original AP192 selection order."""
    return _ap_order(ap)[:BUDGET]


def _placebo(ap, rank, baseline, critical):
    remaining = np.setdiff1d(baseline, critical, assume_unique=True)
    matched = np.empty_like(critical)
    for j, row in enumerate(critical):
        priority = np.lexsort((remaining, np.abs(rank[remaining] - rank[row]),
                               np.abs(ap[remaining] - ap[row])))
        i = priority[0]
        matched[j] = remaining[i]
        remaining = np.delete(remaining, i)
    return matched


def _prefix_counts(covered):
    values = np.cumsum(covered)
    return {str(k): int(values[k - 1]) for k in K}


def _random_prefix(ap, baseline):
    # Keep all doses and both replacement arms coupled, without access to labels or signal.
    key = hashlib.sha256(b'E006/P17/42\x00' + ap.astype('<f4', copy=False).tobytes()).digest()
    def priority(i):
        return hashlib.sha256(key + i.to_bytes(2, 'little')).digest(), i
    return np.array(sorted(baseline.tolist(), key=priority), dtype=np.int16)


def choose(ap, signal):
    """Return selection orders and JSON-compatible diagnostics in ARMS order."""
    ap_order = _ap_order(ap)
    _check_vector(signal, np.float64, 'signal')
    signal_order = np.argsort(-signal, kind='stable').astype(np.int16)
    baseline = ap_order[:BUDGET]
    inside = np.zeros(CELLS, dtype=bool)
    inside[baseline] = True
    signal_inside = signal_order[inside[signal_order]]
    signal_top = signal_order[:K[-1]]
    outside = {'ap': ap_order[BUDGET:], 'signal': signal_order[~inside[signal_order]]}
    rank = np.empty(CELLS, dtype=np.int16)
    rank[ap_order] = np.arange(CELLS, dtype=np.int16)
    random_order = _random_prefix(ap, baseline)
    ap = ap.astype(np.float64)
    baseline_ap_mass = float(ap[baseline].sum())

    orders = {}
    diagnostics = {}
    same_sets = defaultdict(list)
    for k in K:
        critical = signal_inside[:k]
        placebo = _placebo(ap, rank, baseline, critical)
        errors = np.abs(ap[critical] - ap[placebo])
        rank_distances = np.abs(rank[critical] - rank[placebo])
        dropped = {'critical': critical, 'placebo': placebo, 'tail': baseline[-k:],
                   'random': random_order[:k]}
        for remove, add in product(REMOVALS, ADDITIONS):
            arm = f'SITE_{k}_{remove}_{add}'
            removed = dropped[remove]
            added = outside[add][:k]
            keep = inside.copy()
            keep[removed] = False
            keep[added] = True
            order = ap_order[keep[ap_order]]
            orders[arm] = order
            same_sets[order.tobytes()].append(arm)
            pairs = []
            if remove == 'placebo':
                pairs = [dict(critical=int(c), placebo=int(p), ap_abs_error=float(e),
                              ap_rank_distance=int(r))
                         for c, p, e, r in zip(critical, placebo, errors, rank_distances)]
            diagnostics[arm] = dict(
                removed=removed.tolist(), added=added.tolist(),
                retained_signal_top=_prefix_counts(keep[signal_top]),
                baseline_ap_mass=baseline_ap_mass, ap_mass=float(ap[order].sum()),
                removed_ap_mass=float(ap[removed].sum()), added_ap_mass=float(ap[added].sum()),
                ap_cost=float((ap[removed] - ap[added]).sum()),
                placebo_pairs=pairs,
                placebo_ap_abs_error_sum=float(errors.sum()) if pairs else None,
            )
    for group in same_sets.values():
        for arm in group:
            diagnostics[arm]['same_set_as'] = [other for other in group if other != arm]
    return orders, diagnostics


def partition_inputs(ds, phase):
    """Read signed AP maps and recompute P11 cell signals in signed query order."""
    extension = Path(__file__).resolve().parents[1]
    for folder in ('adaptive', 'severity'):
        path = str(extension / folder)
        if path not in sys.path:
            sys.path.insert(0, path)
    from cache_maps import MAPS, open_column
    from common6 import cohort
    from normal_support import reference
    from risk import normalized

    maps = open_column(ds, phase, 'input')
    refs, query = cohort(ds, phase)
    if (MAPS != ('a0', 'a2_block8', 'a2_block16', 'a2_block24', 'ap192')
            or maps.shape != (len(query), len(MAPS), CELLS) or maps.dtype != np.float32):
        raise ValueError('unexpected signed map geometry')
    groups = defaultdict(list)
    for i, row in enumerate(query):
        groups[row['category']].append(i)
    if not groups.keys() <= refs.keys():
        raise ValueError('query product without signed references')

    signal = np.empty((len(query), CELLS), dtype=np.float64)
    for cat, indices in sorted(groups.items()):
        if {r['group_id'] for r in refs[cat]} & {query[i]['group_id'] for i in indices}:
            raise ValueError('query and normal reference groups overlap')
        normal = reference(ds, cat)
        n = len(normal)
        values = np.concatenate([normal, maps[indices, :4]]).astype(np.float64)
        signal[indices] = normalized(values, n, (0, 2))[n:, 1:4].mean(1)
    if not np.isfinite(signal).all():
        raise ValueError('nonfinite normalized signal')
    return maps[:, MAPS.index('ap192')], signal
