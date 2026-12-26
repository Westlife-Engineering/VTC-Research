"""Descriptive development ranks. No calibrated thresholds or masks enter this module."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from signalops.publish import FORBIDDEN, output


_MIN_GROUPS = 5
_IDS = ['db', 'category', 'group', 'light', 'kind']
_COUNTS = ['classes', 'weak_classes', 'missing_classes',
           *(f'{key}_{unit}' for key in ('normal', 'tiny', 'covered', 'uncovered')
             for unit in ('images', 'groups'))]
_MOMENTS = ['rank', 'coverage', 'joint', 'covered_fraction',
            '_covered_mass', '_uncovered_mass', '_uncovered_fraction']
_RANGES = ['rank', 'group_rank', 'coverage', 'covered_rank', 'uncovered_rank']
_METRICS = ['rank', 'coverage', 'joint', 'coverage_rank', 'covered_fraction',
            'covered_rank', 'uncovered_rank',
            *(f'{name}_{end}' for name in _RANGES for end in ('min', 'max'))]
_LIGHT_METRICS = ['rank_delta', 'coverage_delta', 'coverage_rank_delta',
                  'rank_delta_min', 'rank_delta_max']


def _validate(images):
    required = ['arm', 'method', 'uid', *_IDS, 'score', 'coverage']
    if images.empty or set(required) - set(images):
        raise ValueError('expected a nonempty development image panel')
    for name, value in [('area', 10), ('hot', 1), ('ref', 'main')]:
        if name in images and not images[name].eq(value).fillna(False).all():
            raise ValueError(f'expected {name}={value}')
    if images[['arm', 'method', 'uid', *_IDS]].isna().any().any():
        raise ValueError('missing image or stratum identity')
    if not images.kind.isin(['normal', 'tiny', 'other']).all():
        raise ValueError('unexpected image kind')
    if not images.db.isin(['a2', 'real']).all():
        raise ValueError('unexpected database')
    if images.duplicated(['arm', 'method', 'uid']).any():
        raise ValueError('duplicate score for the same image and panel')
    roster = images[['uid', *_IDS]].drop_duplicates()
    if not roster.uid.is_unique or len(images) != len(roster)*images.arm.nunique()*images.method.nunique():
        raise ValueError('panels disagree on image identities or support')
    relevant = images.loc[images.kind.ne('other')]
    if not np.isfinite(relevant.score.to_numpy(dtype=float)).all():
        raise ValueError('missing or non-finite score')
    if not relevant.loc[relevant.kind.eq('tiny'), 'coverage'].between(0, 1).fillna(False).all():
        raise ValueError('tiny coverage missing or outside [0,1]')


def _weights(groups):
    """Weights proportional to the reciprocal number of images in each group."""
    _, ids, sizes = np.unique(groups, return_inverse=True, return_counts=True)
    return 1. / sizes[ids]


def _ranks(tiny, normal):
    # Exact score ties count half. A view-rich normal group gets one vote in total.
    t = tiny.score.to_numpy(dtype=np.float64)[:, None]
    n = normal.score.to_numpy(dtype=np.float64)[None, :]
    wins = (t > n) + .5 * (t == n)
    return np.average(wins, axis=1, weights=_weights(normal.group.to_numpy()))


def _cell(tiny, normal):
    """Compute image products before any aggregation. Keep the conditional masses."""
    c = tiny.coverage.to_numpy(dtype=float)
    hit = c > 0
    row = dict(classes=1)
    for key, subset in [('tiny', tiny), ('normal', normal),
                        ('covered', tiny[hit]), ('uncovered', tiny[~hit])]:
        row[key+'_images'] = len(subset)
        row[key+'_groups'] = subset.group.nunique()
    support = min(row['tiny_groups'], row['normal_groups'])
    row.update(weak_classes=int(support < _MIN_GROUPS), missing_classes=int(support == 0))
    if not support:
        row.update(dict.fromkeys([*_MOMENTS, *_METRICS], np.nan))
        return row, pd.Series(dtype=float)
    r = _ranks(tiny, normal)
    groups = tiny.group.to_numpy()
    weights = _weights(groups)
    by_group = pd.Series(r).groupby(groups).mean()
    values = [r, c, r*c, hit, r*hit, r*(~hit), ~hit]
    row.update(dict(zip(_MOMENTS, np.average(values, axis=1, weights=weights))))
    for key, v in zip(_RANGES, [r, by_group.to_numpy(), c, r[hit], r[~hit]]):
        row[key+'_min'] = v.min() if len(v) else np.nan
        row[key+'_max'] = v.max() if len(v) else np.nan
    return row, by_group


def _combine(rows):
    """Equal weights for classes within a database or for databases within a macro."""
    summary = {k: sum(r[k] for r in rows) for k in _COUNTS}
    for key in _MOMENTS:
        summary[key] = np.mean([r[key] for r in rows])
    for key in _RANGES:
        for end, reducer in [('min', min), ('max', max)]:
            name = key+'_'+end
            summary[name] = reducer((r[name] for r in rows if np.isfinite(r[name])), default=np.nan)
    return summary


def _public(row):
    """Form ratios at the reporting level. A weak class still enters its locked macro."""
    r = {key: row[key] for key in _COUNTS}
    r.update(dict.fromkeys(_METRICS, np.nan))
    if row['missing_classes']:
        return dict(r, status='missing_support')
    if min(row['normal_groups'], row['tiny_groups']) < _MIN_GROUPS:
        return dict(r, status='low_support')
    r.update({k: row[k] for k in _METRICS if k in row})
    if row['coverage'] > 0:
        r['coverage_rank'] = row['joint'] / row['coverage']
    for event in ('covered', 'uncovered'):
        key = event+'_rank'
        if row[event+'_groups'] >= _MIN_GROUPS:
            denom = row['covered_fraction' if event == 'covered' else '_uncovered_fraction']
            r[key] = row['_'+event+'_mass'] / denom
        else:
            r[key+'_min'] = r[key+'_max'] = np.nan
    return dict(r, status='descriptive')


def _lights(cell, ids):
    """Compare standard with each alternative using the same groups on both sides."""
    standard = cell[cell.light.eq('standard')]
    for alt in sorted(set(cell.light) - {'standard'}):
        other = cell[cell.light.eq(alt)]
        shared = {}
        for kind in ('normal', 'tiny'):
            shared[kind] = (set(standard.loc[standard.kind.eq(kind), 'group']) &
                            set(other.loc[other.kind.eq(kind), 'group']))
        records, ranks = [], []
        for light, paired, view in [('standard', alt, standard), (alt, 'standard', other)]:
            def subset(kind):
                return view[view.kind.eq(kind) & view.group.isin(shared[kind])]
            stats, means = _cell(subset('tiny'), subset('normal'))
            records.append(dict(**ids, scope='paired', light=light, paired_light=paired,
                                **_public(stats), **dict.fromkeys(_LIGHT_METRICS, np.nan)))
            ranks.append(means)
        before, after = records
        if after['status'] == 'descriptive':
            change = ranks[1] - ranks[0]
            if change.isna().any():
                raise ValueError('unpaired light comparison')
            after.update(rank_delta_min=change.min(), rank_delta_max=change.max())
            for key in ('rank', 'coverage', 'coverage_rank'):
                after[key+'_delta'] = after[key] - before[key]
        yield from records


def rank_tables(images: pd.DataFrame, out: Path) -> dict[str, pd.DataFrame]:
    """Write class, equal-database and matched-light diagnostics for each method and arm.

    R is the probability of beating a normal from the same class, with half credit
    for ties. C is the fraction of regions reaching half coverage in a tiny image.
    The four primary moments are E[R], E[C], E[CR], and E[CR]/E[C]. Covered and
    uncovered ranks condition the same image distribution on C>0 or C=0. Counts
    are pooled and a group with different views may occur in both event counts.
    Light changes are alternative minus standard, reported on the alternative row.
    """
    _validate(images)
    classes, macro, lights = [], [], []
    for (arm, method), panel in images.groupby(['arm', 'method'], observed=True):
        values = {}
        for (db, category), cell in panel.groupby(['db', 'category'], observed=True):
            ids = dict(arm=arm, method=method, db=db, category=category)
            t = cell[cell.kind.eq('tiny')]
            n = cell[cell.kind.eq('normal')]
            row, _ = _cell(t, n)
            values[db, category] = row
            classes.append(dict(**ids, scope='full', **_public(row)))
            if db == 'a2':
                lights.extend(_lights(cell, ids))
        for scope in ('full', 'without_vial'):
            databases = {}
            for db in ('a2', 'real'):
                rows = [r for (d, c), r in values.items()
                        if d == db and (scope == 'full' or (d, c) != ('a2', 'vial'))]
                if rows:
                    databases[db] = _combine(rows)
            if len(databases) == 2:
                databases['equal-db'] = _combine(list(databases.values()))
            for db, row in databases.items():
                macro.append(dict(arm=arm, method=method, db=db, scope=scope, **_public(row)))
    common = ['arm', 'method', 'db', 'scope']
    fields = ['status', *_COUNTS, *_METRICS]
    tables = {
        'rank_classes': pd.DataFrame(classes, columns=[*common, 'category', *fields]),
        'rank_macro': pd.DataFrame(macro, columns=[*common, *fields]),
        'rank_lights': pd.DataFrame(lights, columns=[*common, 'category', 'light', 'paired_light',
                                                     *fields, *_LIGHT_METRICS]),
    }
    for name, table in tables.items():
        if set(table.columns) & FORBIDDEN:
            raise ValueError('private field in rank summary')
        output(table, Path(out)/(name+'.csv'))
    return tables
