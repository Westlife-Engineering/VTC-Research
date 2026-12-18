"""Compact complete-population summaries for P51 and signed historical checks."""
from collections import Counter

import numpy as np

from common6 import DS
from ct_metrics import (AP_MODES, COHORTS, FREQ, INTERVENTIONS, JOINT, TOL, bottleneck, distinct, require, sign)
from ct_sources import LINES, SUMMARY_GROUPS


def describe(values, tolerance=0):
    signs = sign(values, tolerance)
    return dict(up=int((signs > 0).sum()), same=int((signs == 0).sum()),
                down=int((signs < 0).sum()), mean=float(values.mean()), median=float(np.median(values)),
                minimum=float(values.min()), maximum=float(values.max()))


def historical_check(selected, outputs, wins):
    """Verify original paired counts against the separately signed P42 and P47 publications."""
    if selected.stage == 'P42':
        for i, (_, gate, _, _) in enumerate(selected.coordinates):
            for j, arm in enumerate(('X_OO_8_FR', 'X_OO_8_FO')):
                row = selected.history[gate, arm]
                require(all(wins[i, j, d] == int(row[name + '_best24']) for d, name in enumerate(DS)) and
                        wins[i, j].min() == int(row['minimum']), 'P42 historical joint results')
        if not selected.smoke:
            delta = wins[:, 1] - wins[:, 0]
            require((delta[:, 0] > 0).sum() == 68 and (delta[:, 1:] < 0).all(),
                    'P42 original 83-position audit anchor')
        return
    if selected.smoke:
        return
    for g, conditions in enumerate(LINES):
        old = selected.history[conditions]
        q = np.flatnonzero(selected.coordinates[:, 0] == g)
        original = wins[q]
        minima = original.min(axis=2)
        ids = np.stack([outputs[d]['slots'][q] for d in DS], axis=2)
        figures = dict(left_strict=(minima[:, 0] > 1000).sum(), right_strict=(minima[:, 1] > 1000).sum(),
                       both_strict=(minima.min(axis=1) > 1000).sum(),
                       same_score=(ids[:, 0] == ids[:, 1]).all(axis=1).sum())
        require(all(int(old[k]) == v for k, v in figures.items()), 'P47 historical original joint counts')
        series = {'minimum': minima}
        for i, d in enumerate(DS):
            seen = outputs[d]['observed'][q]
            series[d] = original[:, :, i]
            for k, name in ((0, 'micro'), (1, 'fp'), (7, 'AUROC')) if i < 2 else ((8, 'AP'),):
                series[d + '_' + name] = seen[:, :, k]
        for metric, values in series.items():
            delta = values[:, 1].astype(np.float64) - values[:, 0]
            stats = describe(delta, TOL)
            for k in ('up', 'down'):
                require(stats[k] == int(old[f'{metric}_{k}']), f'P47 historical {metric} {k}')
            for k in ('mean', 'median'):
                reference = float(old[f'{metric}_{k}_delta'])
                require(abs(stats[k] - reference) <= TOL, f'P47 historical {metric} {k}')


def unit_indices(q, keys):
    for unit, rows in (('positions', q), ('score_pairs', q[distinct(keys[q]).first])):
        yield unit, rows


def polarity(values):
    return dict(gained=int(values[:, 0].sum()), lost=int(values[:, 1].sum()),
                net=int((values[:, 0] - values[:, 1]).sum()))


def alarm_rows(values, info):
    net = values[..., 0] - values[..., 1]
    for i, name in enumerate(INTERVENTIONS):
        for j, cohort in enumerate(COHORTS):
            read = values[:, i, j]
            yield dict(**info, cohort=cohort, intervention=name, **polarity(read),
                       **describe(net[:, i, j]), gain_and_loss=int((read > 0).all(axis=1).sum()),
                       interaction_sum=int((net[:, 2, j] - net[:, 0, j] - net[:, 1, j]).sum())
                       if i == 2 else '')


def summary_for_main(dataset, outputs, q, info):
    product_results = outputs['products']
    whole = outputs['boot']
    delta = whole[q, 1] - whole[q, 0]
    for k, metric in enumerate(('micro', 'fp')):
        full = delta[:, k]
        yield dict(**info, dataset=dataset, metric=metric, omitted='', product_mean=0.,
                   population_mean=float(full.mean() / 2000),
                   **describe(full / 2000), strict_sign_reversed=0, moved_to_tie=0, moved_from_tie=0)
        for p in product_results:
            mapped = p['pairs'].inverse[q]
            sums = p['boot'][mapped, :, k]
            pd = sums[:, 1] - sums[:, 0]
            partial = full - pd
            a, b = sign(full), sign(partial)
            yield dict(**info, dataset=dataset, metric=metric, omitted=p['category'],
                       product_mean=float(pd.mean() / 2000), population_mean=float(full.mean() / 2000),
                       **describe(partial / 2000), strict_sign_reversed=int((a * b == -1).sum()),
                       moved_to_tie=int(((a != 0) & (b == 0)).sum()),
                       moved_from_tie=int(((a == 0) & (b != 0)).sum()))


def sign_cross(a, b, tolerance):
    x, y = sign(a, tolerance), sign(b, tolerance)
    return dict(fp64_up=int((x > 0).sum()), fp64_tie=int((x == 0).sum()), fp64_down=int((x < 0).sum()),
                rounded_up=int((y > 0).sum()), rounded_tie=int((y == 0).sum()),
                rounded_down=int((y < 0).sum()), strict_reversal=int((x * y == -1).sum()),
                to_tie=int(((x != 0) & (y == 0)).sum()), from_tie=int(((x == 0) & (y != 0)).sum()))


def grouped_report(stage, g, q, outputs, wins, slots, reports):
    label = SUMMARY_GROUPS[stage][g]
    stem = dict(source=stage, group=label)
    allkeys = slots.reshape(len(slots), -1)
    for unit, idx in unit_indices(q, allkeys):
        info = dict(**stem, unit=unit, denominator=len(idx))
        choice = wins[idx]
        least = bottleneck(choice)
        delta = choice[:, 1].min(axis=1) - choice[:, 0].min(axis=1)
        reports['joint'].append(dict(**info, dataset='three_library_minimum',
                                     **describe(delta), FR_mean=float(choice[:, 0].min(1).mean()),
                                     FO_mean=float(choice[:, 1].min(1).mean())))
        for (a, b), count in sorted(Counter(zip(least[:, 0], least[:, 1], strict=True)).items()):
            mask = (least[:, 0] == a) & (least[:, 1] == b)
            reports['bottleneck'].append(dict(**info, FR_minimum_set=int(a), FO_minimum_set=int(b),
                                             positions=int(count), **describe(delta[mask])))
        for key, rows in (('same_three_library_scores', (slots[idx, 0] == slots[idx, 1]).all(1)),
                          ('FR_pass_strict', choice[:, 0].min(1) > 1000),
                          ('FO_pass_strict', choice[:, 1].min(1) > 1000)):
            reports['support'].append(dict(**info, dataset='all', product='', metric=key, count=int(rows.sum())))
    for d in DS:
        result = outputs[d]
        for unit, idx in unit_indices(q, result['slots']):
            info = dict(**stem, unit=unit, denominator=len(idx))
            a, b = result['wins'][idx].T
            pair = result['paired'][idx]
            reports['joint'].append(dict(**info, dataset=d, FR_mean=float(a.mean()), FO_mean=float(b.mean()),
                                         **describe(b - a), **dict(zip(JOINT, map(int, pair.sum(0))))))
            reports['support'].append(dict(**info, dataset=d, product='', metric='same_dataset_scores',
                                           count=int((result['slots'][idx, 0] == result['slots'][idx, 1]).sum())))
            if d == 'KSDD2':
                values = result['ap'][idx]
                for mode in range(1, len(AP_MODES)):
                    shifts = values[:, :, mode] - values[:, :, 0]
                    for precision, k in (('FP64', 0), ('one_eighth', 1)):
                        reports['rank'].append(dict(**info, dataset=d, metric='AP', intervention=AP_MODES[mode],
                                            precision=precision, FR_mean=float(values[:, k, 0].mean()),
                                            alternative_mean=float(values[:, k, mode].mean()),
                                            **describe(shifts[:, k], TOL)))
                    reports['precision'].append(dict(**info, dataset=d, intervention=AP_MODES[mode],
                                                      **sign_cross(shifts[:, 0], shifts[:, 1], TOL)))
            else:
                read = result['observed'][idx]
                for precision, j in (('FP64', 7), ('one_eighth', 10)):
                    a, b = read[:, :, j].T
                    reports['rank'].append(dict(**info, dataset=d, metric='AUROC', intervention='FO',
                                                precision=precision, FR_mean=float(a.mean()),
                                                alternative_mean=float(b.mean()), **describe(b - a, TOL)))
                reports['alarms'].extend(alarm_rows(result['events'][idx], dict(**info, dataset=d, product='')))
                reports['omission'].extend(summary_for_main(d, result, idx, info))
        n_products = np.zeros(len(q), np.int16)
        changes = {cohort: np.zeros(len(q), np.int16) for cohort in COHORTS}
        for product in result['products']:
            pairs = product['pairs']
            mapped = pairs.inverse[q]
            local = np.unique(mapped)
            for unit, idx in (('positions', mapped), ('product_score_pairs', local)):
                info = dict(**stem, unit=unit, denominator=len(idx), dataset=d, product=product['category'])
                scores = product['support'][idx]
                for k, flag in (('cal_score_changed', scores[:, 0] > 0), ('test_score_changed', scores[:, 1] > 0),
                                ('any_score_changed', (scores > 0).any(axis=1))):
                    reports['support'].append(dict(**info, metric=k, count=int(flag.sum())))
                if d != 'KSDD2':
                    reports['alarms'].extend(alarm_rows(product['events'][idx], info))
                    a, b = product['cuts'][idx].T
                    reports['thresholds'].append(dict(**info, FR_mean=float(a.mean()), FO_mean=float(b.mean()),
                                                       **describe(b - a),
                                                       bitwise_changed=int((a.view(np.uint64) != b.view(np.uint64)).sum()),
                                                       mean_multiplicity=len(q) / len(local),
                                                       max_multiplicity=int(np.bincount(mapped)[local].max())))
            n_products += (product['support'][mapped] > 0).any(axis=1)
            if d != 'KSDD2':
                for j, cohort in enumerate(COHORTS):
                    changes[cohort] += (product['events'][mapped, 2, j] > 0).any(axis=1)
            if d != 'KSDD2':
                group_freq_rows(reports, stem, d, product, g)
        for unit, idx in unit_indices(np.arange(len(q)), result['slots'][q]):
            info = dict(**stem, unit=unit, dataset=d, product='', denominator=len(idx))
            for metric, values in [('products_with_changed_score', n_products),
                                   *[('products_with_' + k + '_alarm_changes', v) for k, v in changes.items()
                                     if d != 'KSDD2']]:
                for support, count in sorted(Counter(values[idx]).items()):
                    reports['product_support'].append(dict(**info, metric=metric, products=int(support),
                                                           count=int(count)))


def group_freq_rows(reports, stem, dataset, product, g):
    cal, test = product['cal_freq'][g], product['test_freq'][g]
    dimensions = [('cal', 'cal', cal, 1)] + [('test', cohort, f, len(f.values[0])) for cohort, f in
                                             zip(COHORTS, test, strict=True)]
    for phase, cohort, freq, n in dimensions:
        for k in range(n):
            for u, name in enumerate(('positions', 'product_score_pairs')):
                values = freq.values[u, k]
                reports['group_support'].append(dict(**stem, dataset=dataset, product=product['category'],
                    phase=phase, cohort=cohort, event=FREQ[k],
                    unit=name, original_groups=int(freq.eligible.sum()), groups_with_event=int((values > 0).sum()),
                    total_group_events=int(values.sum()), maximum=int(values.max())))


def low_crossing(selected, outputs, wins, slots, groups):
    loc = selected.coordinates[:, 1:]
    keys = np.ravel_multi_index(loc.T, (13, 112, 16400))
    minima = bottleneck(wins)
    rows, transitions = [], []
    for a, b in ((0, 2), (1, 3)):
        left, right = groups[a], groups[b]
        _, i, j = np.intersect1d(keys[left], keys[right], return_indices=True, assume_unique=True)
        pair = np.column_stack((left[i], right[j]))
        if not len(pair):
            continue
        unique = slots[pair].reshape(len(pair), -1)
        reads = {'minimum_joint': wins.min(2)}
        for k, d in enumerate(DS):
            reads[d + '_joint'] = wins[:, :, k]
            raw = outputs[d]['observed']
            for j, name in ((0, 'micro'), (1, 'fp'), (7, 'AUROC'), (10, 'rounded_AUROC')) if k < 2 else (
                    (8, 'AP'), (11, 'rounded_AP')):
                reads[d + '_' + name] = raw[:, :, j]
        for unit, n in (('positions', np.arange(len(pair))), ('score_quadruples', distinct(unique).first)):
            matched = pair[n]
            before, after = matched.T
            info = dict(source=selected.stage, window=3 if a == 0 else 5, unit=unit,
                        denominator=len(matched))
            sets = minima[matched].reshape(len(matched), 4)
            switched = (sets[:, :2] != sets[:, 2:]).any(axis=1)
            for metric, values in reads.items():
                margin = values[:, 1].astype(np.float64) - values[:, 0]
                x, y = sign(margin[before], TOL), sign(margin[after], TOL)
                reverse = x * y == -1
                rows.append(dict(**info, metric=metric, LR_up=int((x > 0).sum()), FO_up=int((y > 0).sum()),
                                 LR_down=int((x < 0).sum()), FO_down=int((y < 0).sum()),
                                 strict_reversals=int(reverse.sum()),
                                 reversal_with_different_minimum_set=int((reverse & switched).sum()),
                                 reversal_without_different_minimum_set=int((reverse & ~switched).sum())))
                if metric == 'minimum_joint':
                    code = np.column_stack((sets, x, y))
                    values, counts = np.unique(code, axis=0, return_counts=True)
                    for row, count in zip(values, counts, strict=True):
                        m0, m1, m2, m3, s0, s1 = map(int, row)
                        transitions.append(dict(**info, LR_FR_least=m0, LR_FO_least=m1, FO_FR_least=m2,
                                                FO_FO_least=m3, LR_delta_sign=s0, FO_delta_sign=s1,
                                                count=int(count)))
    return rows, transitions


def publish_reports(out, selected, outputs, wins, slots, groups):
    names = ('joint', 'bottleneck', 'support', 'alarms', 'omission', 'rank', 'precision',
             'thresholds', 'product_support', 'group_support')
    reports = {name: [] for name in names}
    out.table('original_scan', selected.scope)
    for g, q in enumerate(groups):
        if len(q):
            grouped_report(selected.stage, g, q, outputs, wins, slots, reports)
    for name, rows in reports.items():
        if rows:
            out.table(name, rows)
    if selected.stage == 'P47':
        cross, transitions = low_crossing(selected, outputs, wins, slots, groups)
        if cross:
            out.table('low_background_crossing', cross)
            out.table('low_background_minimum_sets', transitions)
