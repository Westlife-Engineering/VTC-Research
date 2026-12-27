"""Post-decision replication of M-arm, fixed-window tiny comparisons.

No file access, promotion rules or calls to transfer.paired. Resampling uses
the scalar E002 implementation with one RNG per slice, comparison and metric.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from signalops.statistics import BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, EPSILON, bootstrap_class

_GROUP = ['db', 'category', 'group']
_KEY = ['db', 'method', 'control', 'metric']
_METRICS = ['coverage', 'miss']
_TOL = 1e-12


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _pairs(candidates):
    formal = {('Q11', 'Q01'), ('Harmonic', 'Q19')}
    pairs = formal | {('Q11', 'Q19'), ('Q11', 'Q06')}
    pairs.update(('Harmonic', c) for c in ['Q11', 'Q06', 'HarmonicShift', 'HarmonicWeight'])
    for candidate in candidates:
        m = candidate['method']
        formal.update([(m, 'Q19'), (m, candidate['parent'])])
        controls = ['Q01', 'Q06', 'Harmonic', 'Q11'] + [c['parent'] for c in candidates]
        if m == 'RingPhase':
            controls += ['RingShift', 'BoxPhase', 'RingLap', 'LapEnergy', 'RingChroma']
        pairs.update((m, c) for c in controls if m != c)
    return sorted(pairs | formal), formal


def _panel(sets, methods):
    labels = sets['labels'].set_index('uid', verify_integrity=True).sort_index()
    _require(len(labels) and not labels.index.hasnans and
             not labels[_GROUP + ['stratum']].isna().any().any(), 'missing group identities')
    area = labels.width * labels.height
    positive = labels.pixels > 0
    tiny = positive & (400 * labels.pixels < area)
    _require(tiny.equals(labels.tiny) and positive.equals(labels.positive), 'incorrect image subset')
    level = np.select([tiny, positive], [1, 2], default=0)
    maximum = labels.assign(level=level).groupby(_GROUP)['level'].transform('max')
    _require(maximum.map({0:'normal', 1:'tiny', 2:'other'}).equals(labels.stratum),
             'incorrect maximum group stratum')
    m = sets['images'].loc[sets['images'].arm == 'M']
    _require(set(m.method) == set(methods) and len(set(methods)) == len(methods)
             and set(m.uid) == set(labels.index) and len(m) == len(methods)*len(labels),
             'incomplete M panel')
    wide = m.pivot(index='uid', columns='method', values=_METRICS).loc[labels.index]
    _require(wide.loc[positive].ge(0).all().all() and wide.loc[positive].le(1).all().all()
             and wide.loc[~positive].isna().all().all(), 'invalid positive denominators')
    wide.loc[~tiny] = np.nan
    return labels, wide


def _sensitivity(classes, groups, dbs):
    """Equal class then equal library means. Drop an emptied class, never a library."""
    def macro(values):
        means = []
        for db in dbs:
            part = [v for (d, _), v in values.items() if d == db]
            if not part:
                return None
            means.append(np.mean(part, axis=0))
        return np.mean(means, axis=0)

    point = macro(classes)
    substantial = {k:v for k,v in classes.items() if len(groups[k]) >= 5}
    filtered = macro(substantial)
    deleted = {}
    group_deltas = []
    if point is not None:
        for key, vals in groups.items():
            rest = classes.copy()
            del rest[key]
            adjusted = macro(rest)
            if adjusted is not None:
                deleted['/'.join(key)] = float(adjusted[2])
            if len(vals) == 1:
                if adjusted is not None:
                    group_deltas.append(float(adjusted[2]))
                continue
            # Delete each supported group, retaining all other class weights.
            n_classes = sum(db == key[0] for db, _ in classes)
            changes = (classes[key][2] - vals) / (len(vals)-1)
            group_deltas.extend((point[2] + changes / (n_classes*len(dbs))).tolist())
    result = dict(min_group_leaveout=min(group_deltas, default=None),
                  max_group_leaveout=max(group_deltas, default=None),
                  group_leaveouts=len(group_deltas), class_leaveouts=len(deleted),
                  worst_omission=min(deleted.values(), default=None),
                  exclude_small_classes=None if filtered is None else float(filtered[2]),
                  retained_classes=len(substantial),
                  retained_groups=sum(len(groups[k]) for k in substantial))
    return point, deleted, result


def _directions(values, unit):
    up = int((values > EPSILON).sum())
    down = int((values < -EPSILON).sum())
    return {unit+'_increased':up, unit+'_decreased':down, unit+'_tied':len(values)-up-down}


def _recompute(lab, values, dbs, formal):
    image = lab[_GROUP + ['stratum']].copy()
    image[['left', 'right']] = values.to_numpy(dtype=np.float64)
    image['delta'] = image.left - image.right
    tab = image.groupby(_GROUP + ['stratum'], sort=True)[['left', 'right', 'delta']].mean().reset_index()
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    classes, groups, draws = {}, {}, {d:[] for d in dbs}
    for key, frame in tab.groupby(['db', 'category'], sort=True):
        used = frame.loc[frame.delta.notna(), ['left', 'right', 'delta']].to_numpy()
        if len(used):
            classes[key] = used.mean(axis=0)
            groups[key] = used[:, 2]
            # Preserve missing groups in mixed strata, including their sampling slots.
            draws[key[0]].append(bootstrap_class(frame, rng))
    point, deleted, result = _sensitivity(classes, groups, dbs)
    obs = image.delta.dropna().to_numpy()
    g = tab.delta.dropna().to_numpy()
    c = np.array([v[2] for v in classes.values()])
    support = [len(draws[d]) for d in dbs]
    reps = (np.mean([np.mean(draws[d], axis=0) for d in dbs], axis=0)
            if min(support) else np.full(BOOTSTRAP_DRAWS, np.nan))
    valid = int(np.isfinite(reps).sum())
    changed = int((np.abs(g) > EPSILON).sum())
    low = high = lo4 = hi4 = None
    if min(support) < 2:
        status = 'too-few-classes'
    elif changed < 5:
        status = 'too-few-change-groups'
    elif valid != BOOTSTRAP_DRAWS:
        status = 'incomplete-bootstrap'
    elif np.ptp(reps) <= EPSILON:
        status = 'degenerate-bootstrap'
    else:
        a, b, a4, b4 = np.percentile(reps, [2.5, 97.5, .625, 99.375]).tolist()
        if b-a <= EPSILON:
            status = 'degenerate-interval'
        else:
            status = 'eligible'
            low, high = a, b
            if formal:
                lo4, hi4 = a4, b4
    left, right, delta = [None]*3 if point is None else point.tolist()
    result.update(candidate_mean=left, opponent_mean=right, delta=delta,
                  paired_images=len(obs), paired_groups=len(g), classes=len(c),
                  dbs=sum(n > 0 for n in support), expected_dbs=len(dbs),
                  change_groups=changed, better_classes=int((c > EPSILON).sum()),
                  worse_classes=int((c < -EPSILON).sum()), **_directions(g, 'group'),
                  **_directions(obs, 'image'), bootstrap_valid=valid, status=status,
                  ci_low=low, ci_high=high, simultaneous_low=lo4, simultaneous_high=hi4,
                  formal=formal, bonferroni_m=4 if formal else 0)
    return result, deleted


_EXTRA = {'min_group_leaveout', 'max_group_leaveout', 'group_leaveouts',
          'class_leaveouts', 'exclude_small_classes', 'retained_classes', 'retained_groups'}


def _check(key, result, deleted, reference):
    error = 0.
    for field, value in result.items():
        if field in _EXTRA:
            continue
        existing = reference[field]
        if value is None:
            match = pd.isna(existing)
        elif pd.isna(existing):
            match = False
        elif isinstance(value, float):
            diff = abs(value-float(existing))
            match = diff <= _TOL
            error = max(error, diff)
        else:
            match = existing == value
        _require(match, (key, field, 'paired comparison mismatch'))
    # Equally bad omissions may differ by a few ulps between implementations.
    omitted = reference['omitted_at_min']
    _require((not deleted and pd.isna(omitted)) or
             (omitted in deleted and abs(deleted[omitted]-result['worst_omission']) <= _TOL),
             (key, 'incorrect class omission'))
    return error


def verify(sets, decision, comparisons):
    """Verify a sealed decision's paired.csv (read using float_precision='round_trip').

    Return JSON-ready summary and M rows. Undefined estimates are None. Group
    deletions range over groups with tiny support. exclude_small_classes is
    the point difference after excluding classes with fewer than five such
    groups. These additional diagnostics never affect eligibility or selection.
    """
    stage = decision['stage']
    candidates = decision['candidates']
    _require(stage in ('A0', 'A', 'B', 'C') and decision['status'] == 'passed'
             and (stage == 'A' or len(candidates) <= 1), 'expected accepted decision')
    labels, wide = _panel(sets, decision['methods'])
    pairs, family = _pairs(candidates)
    parts = {db:(db,) for db in sorted(labels.db.unique())}
    if stage == 'C':
        _require({'real', 'visa'} <= parts.keys(), 'missing main library')
        parts['main'] = ('real', 'visa')
    source = comparisons.loc[comparisons.arm.eq('M') & comparisons.metric.isin(_METRICS)]
    index = source.set_index(_KEY, verify_integrity=True).to_dict('index')
    rows = []
    for db, dbs in parts.items():
        lab = labels.loc[labels.db.isin(dbs)]
        for m, control in pairs:
            for metric in _METRICS:
                key = db, m, control, metric
                _require(key in index, (key, 'missing paired comparison'))
                formal = stage == 'C' and db == 'main' and metric == 'coverage' and (m, control) in family
                values = wide[metric].loc[lab.index, [m, control]]
                result, deleted = _recompute(lab, values, dbs, formal)
                error = _check(key, result, deleted, index[key])
                rows.append(dict(zip(_KEY, key), arm='M', max_error=error, **result))
    return dict(stage=stage, status='passed', arm='M', rows=len(rows), pairs=len(pairs),
                bootstrap_draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED, tolerance=_TOL,
                max_error=max(row['max_error'] for row in rows)), rows
