"""P25 comparison families, paired alarm transfers and the P22 point screens."""

from fractions import Fraction
import hashlib
from itertools import product

import numpy as np

from common6 import DS, digest, require
from control_bands import CONTROLS as ORIGINAL_CONTROLS
from extension import design
from extension.residual_scale import rs_plan
from challenger_plan import ARMS as P5
from route_statistics import alarms


AP = 'AP192'
CONTROLS = ORIGINAL_CONTROLS + P5
CONTROL_GROUPS = {'AP192': (AP,), 'all12': ORIGINAL_CONTROLS, 'all24': CONTROLS}
CONTROL_METRICS = ('micro_tp', 'fp', 'tp', 'auroc', 'ap')
AUC_TOLERANCE = 1.e-14
EPSILONS = (('minus', -1.e-6), ('zero', 0.), ('plus', 1.e-6))
STRESS_CASES = tuple(f'eps_{a}_{b}' for (a, _), (b, _) in product(EPSILONS, repeat=2))
SYNC_CASES = tuple(f'eps_{name}_{name}' for name, _ in EPSILONS)
ALARMS = ('micro_tp', 'fp', 'tp', 'high_texture_fp')
TRANSITIONS = ('plus', 'minus', 'both', 'neither')

SELECTOR = rs_plan.selector()
INVENTORY = SELECTOR.inventory()
SPECS = INVENTORY['arms'] | INVENTORY['anchors']
ZERO = 'RS000'
LEVELS = tuple(sorted((*SELECTOR.LAMBDAS, 2., 4., 8.)))
CELL = {(s['lam'], s['b'], s['c']): a for a, s in SPECS.items()}
ENDPOINTS = tuple(SPECS)
require(len(CELL) == len(ENDPOINTS) == 86 and len(set(CONTROLS)) == 24
        and CELL[(0., *design.B0)] == ZERO, 'P25 endpoint or control inventory')


def comparisons():
    adjacent = []
    for state in design.STATES:
        path = [ZERO, *(CELL[(lam, *state)] for lam in LEVELS)]
        for low, high in zip(path, path[1:]):
            adjacent.extend(((high, low), (low, high)))
    anchors = []
    suppression = []
    for arm, spec in SPECS.items():
        lam, mode, cover = (spec[field] for field in ('lam', 'b', 'c'))
        if lam != 4.:
            anchors.append((arm, CELL[4., mode, cover]))
        if (mode, cover) != design.B0:
            suppression.append((arm, CELL[(lam, *design.B0)]))
    return {'adjacent': tuple(adjacent), 'AP192': tuple((a, AP) for a in ENDPOINTS),
            'same_state_lambda4': tuple(anchors), 'same_lambda_off': tuple(suppression)}


def transfer_tables(ds, arms, query, scores, cuts, families):
    """Paired alarm transitions for every ordered pair, with product denominators."""
    lookup = {a: i for i, a in enumerate(arms)}
    flags = alarms(query, scores, arms, cuts)
    cats = np.array([r['category'] for r in query])
    positive = np.array([bool(r['gold']) for r in query])
    masks = {'micro_tp': np.array([bool(r.get('micro')) for r in query]), 'fp': ~positive,
             'tp': positive, 'high_texture_fp': ~positive & np.array([r.get('texture') == 'high' for r in query])}
    groups = {'ALL': np.ones(len(query), dtype=bool), **{c: cats == c for c in sorted(set(cats))}}
    totals, detail = [], []
    for family, pairs in families.items():
        for arm, reference in pairs:
            i, j = lookup[arm], lookup[reference]
            left, right = flags[:, i], flags[:, j]
            parts = (left & ~right, ~left & right, left & right, ~left & ~right)
            changed = scores[:, i] != scores[:, j]
            for category, members in groups.items():
                row = dict(dataset=ds, category=category, group=family, arm=arm, reference=reference,
                           images=int(members.sum()), score_changed=int(np.count_nonzero(members & changed)))
                for metric, mask in masks.items():
                    applicable = members & mask
                    row[metric + '_n'] = int(applicable.sum())
                    row.update({f'{metric}_{label}': int(np.count_nonzero(applicable & flag))
                                for label, flag in zip(TRANSITIONS, parts, strict=True)})
                (totals if category == 'ALL' else detail).append(row)
    return totals, detail


def exact_ap(scores, positive):
    """Noninterpolated AP with integer counts at the end of each exact score tie."""
    positives = np.sort(scores[positive])
    normals = np.sort(scores[~positive])
    require(len(positives) > 0 and len(normals) > 0, 'KSDD2 AP requires both classes')
    hit = len(positives) - np.searchsorted(positives, positives, side='left')
    false = len(normals) - np.searchsorted(normals, positives, side='left')
    return sum(Fraction(int(tp), int(tp + fp)) for tp, fp in zip(hit, false, strict=True)) / len(positives)


def control_details(ds, arms, query, scores, quality, endpoints=ENDPOINTS, controls=CONTROLS):
    """P22 primary conditions, paired cutoff perturbations and same-FPR supplement."""
    point = {row['arm']: row for row in quality}
    exact = {}
    if ds == 'KSDD2':
        require(len({s['category'] for s in query}) == 1, 'P22 KSDD2 exact AP assumes one product')
        y = np.array([bool(s['gold']) for s in query])
        for arm in dict.fromkeys((*endpoints, *controls)):
            exact[arm] = exact_ap(scores[:, arms.index(arm)], y)
            require(abs(float(exact[arm]) - point[arm]['ap']) < 1.e-12, 'P25 exact AP drift')
    counts = {'minus': ('micro_lower', 'fp_lower'), 'zero': ('micro_tp', 'fp'),
              'plus': ('micro_upper', 'fp_upper')}
    for arm, reference in product(endpoints, controls):
        left, right = point[arm], point[reference]
        delta = {field: left[field] - right[field] for field in (*CONTROL_METRICS, 'micro_at_05')}
        auc_ok = left['auroc'] >= right['auroc'] - AUC_TOLERANCE
        if ds == 'KSDD2':
            ap_delta = exact[arm] - exact[reference]
            passes = ap_delta > 0
            differences = {key: int(passes) for key in STRESS_CASES}
        else:
            ap_delta = None
            differences = {}
            for (a, _), (b, _) in product(EPSILONS, repeat=2):
                m0, f0 = counts[a]
                m1, f1 = counts[b]
                differences[f'eps_{a}_{b}'] = int(left[m0] > right[m1] and left[f0] <= right[f1] and auc_ok)
            passes = differences['eps_zero_zero']
        yield dict(dataset=ds, arm=arm, reference=reference, passes=int(passes),
                   exact_ap_delta=str(ap_delta) if ap_delta is not None else None,
                   same_fpr_micro_gain=int(delta['micro_at_05'] > 0), **delta, **differences)


def score_signatures(ds, arms, cal_scores, test_scores):
    def column_hash(column):
        # Both signed representations of zero are one score under the scorer.
        values = np.where(column == 0., 0., column).astype('<f8', copy=False)
        return hashlib.sha256(values.tobytes()).hexdigest()

    require(cal_scores.shape[1] == test_scores.shape[1] == len(arms), 'P25 signatures order')
    return [dict(dataset=ds, arm=arm, cal_sha256=column_hash(cal_scores[:, j]),
                 test_sha256=column_hash(test_scores[:, j])) for j, arm in enumerate(arms)]


def joint_tables(arms, signatures, controls):
    """Conjoin the same endpoint and reference across DS, marking score-equivalent labels."""
    digests = {ds: {r['arm']: r for r in signatures[ds]} for ds in DS}
    detail = {ds: {(r['arm'], r['reference']): r for r in controls[ds]} for ds in DS}
    keys = tuple(product(ENDPOINTS, CONTROLS))
    require(all(tuple(digests[ds]) == arms and tuple(detail[ds]) == keys
                for ds in DS), 'P25 cross-dataset table coverage')
    canonical, canonical_grid = {}, {}
    fingerprint = {arm: digest([[digests[ds][arm][k] for k in ('cal_sha256', 'test_sha256')]
                                for ds in DS]) for arm in arms}
    grid = set(ENDPOINTS)
    aliases = []
    for arm, signature in fingerprint.items():
        first = canonical.setdefault(signature, arm)
        if arm in grid:
            canonical_grid.setdefault(signature, arm)
        aliases.append(dict(arm=arm, score_sha256=signature, first_matching_arm=first,
                            distinct_across_all_arms=int(arm == first)))
    individual = []
    for arm, ref in keys:
        rows = [detail[ds][arm, ref] for ds in DS]
        passes = {row['dataset']: int(row['passes']) for row in rows}
        individual.append(dict(arm=arm, reference=ref, **passes, joint=int(all(passes.values())),
                               same_fpr_micro_gain=int(all(int(r['same_fpr_micro_gain']) for r in rows[:2])),
                               **{case: int(all(int(r[case]) for r in rows)) for case in STRESS_CASES}))
    by_pair = {(r['arm'], r['reference']): r for r in individual}
    for arm, ref in keys:
        equivalent = canonical_grid[fingerprint[arm]]
        current, first = by_pair[arm, ref], by_pair[equivalent, ref]
        require(all(current[k] == first[k] for k in (*DS, 'same_fpr_micro_gain', *STRESS_CASES)),
                'P25 score-equivalent endpoints disagree on point evaluation')
    grouped = []
    for arm, (group, references) in product(ENDPOINTS, CONTROL_GROUPS.items()):
        rows = [by_pair[arm, ref] for ref in references]
        passes = {ds: int(all(r[ds] for r in rows)) for ds in DS}
        cases = {case: int(all(r[case] for r in rows)) for case in STRESS_CASES}
        spec = SPECS[arm]
        row = dict(arm=arm, lam=spec['lam'], suppression=spec['b'], coverage=spec['c'], group=group,
                   controls=len(references), **passes, joint=int(all(passes.values())),
                   controls_won_jointly=sum(r['joint'] for r in rows),
                   same_fpr_micro_gain=int(all(r['same_fpr_micro_gain'] for r in rows)),
                   same_epsilon=int(all(cases[case] for case in SYNC_CASES)),
                   all_epsilon=int(all(cases.values())), **cases)
        first = canonical_grid[fingerprint[arm]]
        row.update(first_matching_endpoint=first, distinct_endpoint=int(first == arm),
                   distinct_joint=int(first == arm and row['joint']))
        grouped.append(row)
    return dict(aliases=aliases, controls_joint=individual, control_groups_joint=grouped)
