"""Paired replication of four-arm factorial contrasts on the same workpieces."""

from pathlib import Path

import numpy as np

import formal_stats as stats
from lt.score import interval
from lt.score_io import check
from quality import csv_table


METRICS = (
    'visible_joint', 'normal_fpr', 'invisible_fpr', 'visible_recall',
    'visible_type', 'visible_loc', 'visible_type_without_none', 'visible_loc_without_none',
    'threshold_visible_recall', 'threshold_normal_fpr', 'threshold_invisible_fpr',
)


def _condition_metrics(panel, arms, ids, products, states):
    by_id = {row['group_id']: row for row in panel.rows}
    check(len(by_id) == len(panel.rows) and by_id.keys() == set(ids), 'repeated workpiece IDs')
    rows = [by_id[gid] for gid in ids]
    check(all(row['visibility'] == state and row['category'] == product
              for row, state, product in zip(rows, states, products, strict=True)),
          'repeated workpiece stratum or product')

    locked = panel.thresholds if panel.split == 'dev2' else {}
    normal = states == 'normal'
    return {
        name: stats._observations(rows, panel.pred[name], panel.specs[name]['k'],
                                  normal, ids, locked.get(name))[0].metrics
        for name in arms
    }


def _effect(label, delta, products, draws, suffix=''):
    bounds = interval(stats._resampled_delta(delta, products, draws))
    return {
        f'{label}_net{suffix}': delta.sum().item() if len(delta) else None,
        f'{label}_ci95_lo{suffix}': bounds['lo'],
        f'{label}_ci95_hi{suffix}': bounds['hi'],
    }


def write_table(panels, groups, by, out, draws=2000):
    """Write repeated-interactions.csv in an existing output directory.

    Panels have passed robustness validation, with the original condition first
    or training seeds 42, 43, 44 in order. Groups map labels to (A, B, C, D)
    as in quality.interactions. Each metric has a single eligible workpiece
    population across all conditions. Net columns count metric events. CI
    columns use differences in rates, including for false-positive metrics.
    A positive FPR contrast means more alarms. Common signs and reversals
    describe the per-workpiece interaction across all conditions.
    """
    check(by in ('support', 'options', 'batch', 'seeds'), 'unknown repetition')
    labels = ('42', '43', '44') if by == 'seeds' else ('original', 'repeat')
    check(len(panels) == len(labels), 'missing condition')
    if not groups:
        return
    reference = panels[0]
    check(reference.split in ('dev1', 'dev2') and all(p.split == reference.split for p in panels),
          'repeated split')
    arms = sorted({name for names in groups.values() for name in names})
    check(all(set(arms) <= p.specs.keys() for p in panels), 'missing factorial arm')
    if reference.split == 'dev2':
        check(all(p.thresholds and p.thresholds.get(name) is not None for p in panels for name in arms),
              'missing locked dev1 threshold')
    for names in groups.values():
        check(len(names) == len(set(names)) == 4 and
              len({p.specs[name]['k'] for p in panels for name in names}) == 1, 'factorial design')

    ids = np.asarray([r['group_id'] for r in reference.rows])
    products = np.asarray([r['category'] for r in reference.rows])
    states = np.asarray([r['visibility'] for r in reference.rows])
    conditions = [_condition_metrics(p, arms, ids, products, states) for p in panels]
    eligible = {state: states == state for state in set(stats._METRICS[key] for key in METRICS)}

    def records():
        for group, names in groups.items():
            for metric in METRICS:
                use = eligible[stats._METRICS[metric]]
                strata = products[use]
                values = np.asarray([[condition[name][metric][use] for name in names]
                                     for condition in conditions], dtype=np.int8)
                first = values[:, 1] - values[:, 0]
                second = values[:, 3] - values[:, 2]
                interaction = second - first
                positive = interaction > 0
                negative = interaction < 0
                row = dict(split=reference.split, by=by, group=group, metric=metric,
                           n=len(strata), products=len(set(strata)),
                           **dict(zip(('a', 'b', 'c', 'd'), names, strict=True)),
                           positive_all=int(positive.all(axis=0).sum()),
                           negative_all=int(negative.all(axis=0).sum()),
                           reversed_sign=int((positive.any(axis=0) & negative.any(axis=0)).sum()))
                for index, label in enumerate(labels):
                    for effect, delta in (('first', first), ('second', second), ('interaction', interaction)):
                        row.update(_effect(effect, delta[index], strata, draws, f'_{label}'))
                if by == 'seeds':
                    row.update(_effect('mean_interaction', interaction.mean(axis=0), strata, draws))
                    nets = interaction.sum(axis=1)
                    row.update(mean_interaction_net=float(nets.mean()) if len(strata) else None,
                               min_interaction_net=int(nets.min()) if len(strata) else None,
                               max_interaction_net=int(nets.max()) if len(strata) else None)
                else:
                    row.update(_effect('repeat_minus_original', interaction[1] - interaction[0], strata, draws))
                yield row

    csv_table(Path(out) / 'repeated-interactions.csv', records())
