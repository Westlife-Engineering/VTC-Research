"""P28c interval attribution from the signed interval replay, using CPU only.

Scenario bits and image indices retain the interval conventions. ALL contains
the 638 distinct interval states. CQ01855 is a separate witness to one of them.
"""
from argparse import ArgumentParser
from csv import DictReader
from dataclasses import dataclass
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import ta_interval as interval
from analysis6 import checked_csv
from common6 import digest, hashfile, load, require


HERE = Path(__file__).resolve().parent
DEST = interval.DEST.parent / 'breakdown'
TABLES = HERE / 'results/breakdown'
SIGNED_INTERVAL = '6fbc482e1fc851585ef18495cb8dca836d784814ebf3284d17f8c57e8750f407'
WITNESS = 'CQ01855'
ALL = 'ALL'
SCENARIOS = range(16)
CLASSES = interval.BLOCKS[1:]
RANK_METRICS = ('auc', 'ap', 'rounded_auc', 'rounded_ap')
RANK_COLUMNS = [interval.TRAITS.index(k) for k in RANK_METRICS]
FLOAT_TOL = 1e-12
SINGLE_FIELDS = ('tested', 'changed', 'min_after', 'max_after', 'direction_changed',
                 'reached_zero', 'strictly_flipped', 'positive_to_zero', 'positive_to_negative')
PATH_FIELDS = ('delta', 'cut_only', 'test_only', 'cut_on_test', 'test_on_cut', 'interaction',
               *[f'{kind}_{direction}' for direction in ('rescue', 'loss')
                 for kind in ('cut_sufficient', 'test_sufficient', 'either_sufficient',
                              'joint_required', 'rerouted', 'changed_score')])


@dataclass
class Scope:
    ids: np.ndarray
    rows: list
    indices: np.ndarray
    groups: dict
    duplicate: tuple
    receipt: dict


def read_signed_table(path, info):
    require(path.stat().st_size == info['bytes'] and hashfile(path) == info['sha256'],
            'signed table ' + str(path))
    with path.open(newline='') as stream:
        rows = list(DictReader(stream))
    require(len(rows) == info['rows'], 'signed table row count ' + str(path))
    return rows


def physical_state(row):
    return tuple(row[k] for k in ('cell', 'row', 'side', 'low', 'high', 'state'))


def read_scope(smoke):
    receipt = load(interval.DEST / 'accepted.json')
    signature = receipt.pop('sha256')
    require(signature == SIGNED_INTERVAL == digest(receipt) and receipt['states'] == 639
            and receipt['representative_states'] == 14 and receipt['witness'] == WITNESS
            and not receipt['smoke'] and tuple(receipt['library_order']) == interval.DS,
            'signed P28c interval receipt')
    axes = receipt['axes']
    require(axes['blocks'] == list(interval.BLOCKS) and axes['traits'] == list(interval.TRAITS)
            and axes['movements'] == list(interval.COUNT_NAMES) and axes['alarm_reference_scenario'] == 0
            and axes['bitorder'] == 'little', 'signed interval axes')
    states = read_signed_table(interval.TABLES / 'states.csv', receipt['state_table'])
    scenarios = read_signed_table(interval.TABLES / 'scenarios.csv', receipt['scenario_table'])
    require(scenarios == [dict(scenario=str(s), **{k: 'W' if s & (1 << b) else 'G'
                                                 for b, k in enumerate(interval.BLOCKS)})
                          for s in SCENARIOS], 'scenario bit order')
    group = np.array([row['group'] for row in states])
    case = np.array([row['case'] for row in states])
    ids = np.array([row['id'] for row in states])
    in_interval = group == 'better'
    witnesses = np.flatnonzero(case == WITNESS)
    require(len(set(ids)) == 639 and in_interval.sum() == 638
            and len(set(case[in_interval])) == 13 and len(witnesses) == 1
            and np.array_equal(witnesses, np.flatnonzero(group == 'grid')), 'case census')
    require(len({physical_state(states[i]) for i in np.flatnonzero(in_interval)}) == 638,
            'distinct native interval states')
    witness = int(witnesses[0])
    match = [i for i in np.flatnonzero(in_interval)
             if physical_state(states[i]) == physical_state(states[witness])]
    require(len(match) == 1, 'witness is in the interval')
    later = interval.DEST / 'states.npz'
    require(hashfile(later) == receipt['joint'], 'signed joint interval')
    with np.load(later, allow_pickle=False) as archive:
        require(np.array_equal(ids, archive['state']) and archive['improve'].all()
                and archive['W_full'].all(), 'state order and accepted outcome')
    keep = np.arange(len(states))
    if smoke:
        keep = np.flatnonzero([r['representative'] == '1' or j == match[0]
                               for j, r in enumerate(states)])
    groups = {ALL: np.flatnonzero(in_interval[keep])}
    groups.update({k: np.flatnonzero(case[keep] == k) for k in sorted(set(case))})
    require(len(groups[ALL]) == (14 if smoke else 638) and all(len(g) for g in groups.values()),
            'smoke or full interval coverage')
    duplicate = tuple(int(np.searchsorted(keep, i)) for i in (match[0], witness))
    return Scope(ids[keep], states, keep, groups, duplicate, receipt)


def rank_contributions(metrics):
    """Average marginal increments over the six test-class insertion orders."""
    require(metrics.shape[1] == 16 and np.array_equal(metrics[:, ::2], metrics[:, 1::2]),
            'ranking is calibration invariant')
    effects = np.zeros((*metrics[:, 0].shape, 3), dtype=np.float64)
    for order in permutations(range(3)):
        previous = 0
        for label in order:
            following = previous | (2 << label)
            effects[..., label] += metrics[:, following] - metrics[:, previous]
            previous = following
    effects /= 6
    require(np.allclose(effects.sum(-1), metrics[:, 14] - metrics[:, 0],
                        rtol=0, atol=FLOAT_TOL), 'three-class ranking contributions add to W minus G')
    return effects


def one_replacement_cuts(old, new):
    """Exact product 95th-percentile cutoff after replacing each W score by its G score."""
    ordered = np.sort(old)
    k = (95 * len(old) + 99) // 100 - 1
    removed = np.searchsorted(ordered, old, side='left')
    lower = ordered[k - 1 + (removed < k)] if k else -np.inf
    upper = ordered[k + (removed <= k)] if k + 1 < len(old) else np.inf
    return np.clip(new, lower, upper)


def one_image_effects(cal_g, cal_w, test_g, test_w, cuts, cal_product, micro_product):
    """Revert one calibration image and refit, or revert one micro test image at fixed cutoff."""
    calibration = np.zeros((len(cal_g), 2, cal_g.shape[1]), dtype=np.int32)
    test = np.empty((len(test_g), 2, test_g.shape[1]), dtype=np.int32)
    for x in range(2):
        cutoff = cuts[:, x, micro_product]
        test[:, x] = (test_g > cutoff).astype(np.int32) - (test_w > cutoff)
    for product in range(cuts.shape[-1]):
        c = np.flatnonzero(cal_product == product)
        q = np.flatnonzero(micro_product == product)
        if not len(q):
            continue
        for i, (old, new) in enumerate(zip(cal_w[:, c], cal_g[:, c], strict=True)):
            changed = old != new
            if not changed.any():
                continue
            replacement = one_replacement_cuts(old, new)[changed]
            for j, source in enumerate((test_g, test_w)):
                ordered = np.sort(source[i, q])
                calibration[i, j, c[changed]] = (
                    np.searchsorted(ordered, cuts[i, 1, product], side='right')
                    - np.searchsorted(ordered, replacement, side='right'))
    return calibration, test


def unpack(array, n):
    return np.unpackbits(array, axis=-1, count=n, bitorder='little').astype(bool)


def signed_npz(path, sha256):
    require(hashfile(path) == sha256, 'signed archive ' + str(path))
    return np.load(path, allow_pickle=False)


def expand_counts(values):
    # The signed tp includes micro and other anomalies. Add their strict other count.
    return np.concatenate((values, values[..., 2:3] - values[..., :1]), axis=-1)


def load_library(dataset, scope):
    cfg = scope.receipt['libraries'][dataset]
    root = interval.DEST / dataset
    for name, info in cfg['tables'].items():
        path = interval.TABLES / dataset / (name + '.csv')
        require(path.stat().st_size == info['bytes'] and hashfile(path) == info['sha256'],
                'signed library table ' + str(path))
    with signed_npz(root / 'cohort.npz', cfg['files']['cohort.npz']) as source:
        cohort = {k: source[k] for k in ('products', 'labels', 'cal_product', 'test_product',
                                         'cal_ids', 'test_ids')}
    labels, cal_product, test_product = (cohort[k] for k in ('labels', 'cal_product', 'test_product'))
    micro = labels == 1
    products = cohort['products']
    require(np.isin(labels, [0, 1, 2]).all() and len(set(cohort['cal_ids'])) == len(cal_product)
            and len(set(cohort['test_ids'])) == len(labels) and len(labels) == len(test_product)
            and set(cal_product) == set(test_product) == set(range(len(products))),
            'signed cohort axes ' + dataset)
    size = scope.receipt['rows_per_archive']
    archive_names = [f'{i:04d}.npz' for i in range(0, len(scope.rows), size)]
    require(set(cfg['files']) == {*archive_names, 'cohort.npz'}, 'signed shard coverage ' + dataset)
    chunks, duplicate_record = [], {}
    canonical, witness = scope.duplicate
    native_rows = scope.indices[[canonical, witness]]
    duplicate_fields = ('cal_G', 'cal_W', 'test_G', 'test_W', 'cuts',
                        'H_cal_mask', 'W_cal_mask', 'H_test_mask', 'W_test_mask')
    for i, name in enumerate(archive_names):
        start = i * size
        positions = scope.indices[(scope.indices >= start) & (scope.indices < start + size)] - start
        if not len(positions):
            continue
        with signed_npz(root / name, cfg['files'][name]) as source:
            expected = np.array([r['id'] for r in scope.rows[start:start + size]])
            require(np.array_equal(source['states'], expected), 'signed shard state order ' + name)
            for native in native_rows[(start <= native_rows) & (native_rows < start + size)]:
                duplicate_record[native] = [source[k][native - start] for k in duplicate_fields]
            chunks.append(read_chunk(source, positions, cohort))
    data = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    require(all(np.array_equal(a, b) for a, b in zip(*(duplicate_record[i] for i in native_rows), strict=True))
            and all(np.array_equal(v[canonical], v[witness]) for v in data.values()),
            'witness scores, routes and readings equal its native interval state ' + dataset)
    return data, cohort


def read_chunk(source, positions, cohort):
    labels, c_product, q_product = (cohort[k] for k in ('labels', 'cal_product', 'test_product'))
    product = source['product'][positions]
    library = source['library'][positions]
    movements = source['movements'][positions]
    cuts = source['cuts'][positions]
    cal_g, cal_w, test_g, test_w = (source[name][positions] for name in
                                  ('cal_G', 'cal_W', 'test_G', 'test_W'))
    alerts_full = unpack(source['test_alarms'], len(labels))
    for prefix, change in (('rescue', alerts_full & ~alerts_full[:, :1]),
                           ('lost', ~alerts_full & alerts_full[:, :1])):
        offsets, indices = interval.indices(change)
        require(np.array_equal(offsets, source[prefix + '_offsets']) and
                np.array_equal(indices, source[prefix + '_indices']), 'signed per-image alarm indices')
    alerts = alerts_full[positions]
    switches = []
    for phase, size in (('cal', len(c_product)), ('test', len(labels))):
        h, w = [unpack(source[f'{arm}_{phase}_mask'][positions], size) for arm in ('H', 'W')]
        require(not (w & ~h).any(), 'W routes only within H')
        switches.append(h & ~w)
    cal_switch, test_switch = switches
    cal_diff, test_diff = cal_g != cal_w, test_g != test_w
    require(not (cal_diff & ~cal_switch).any() and not (test_diff & ~test_switch).any(),
            'only actual route switches can change scores')
    for s in SCENARIOS:
        use_w = (s & (2 << labels)) != 0
        values = np.where(use_w, test_w, test_g)
        require(np.array_equal(alerts[:, s], values > cuts[:, s & 1, q_product]),
                'signed strict alert at scenario ' + str(s))
    gain, loss = alerts & ~alerts[:, :1], ~alerts & alerts[:, :1]
    for j in range(product.shape[2]):
        c = c_product == j
        np.testing.assert_array_equal(cuts[:, :, j], np.column_stack(
            [interval.cutpoints(scores[:, c])[0] for scores in (cal_g, cal_w)]))
        for label in range(3):
            selected = (q_product == j) & (labels == label)
            g, l = gain[:, :, selected].sum(-1), loss[:, :, selected].sum(-1)
            alarms = alerts[:, :, selected].sum(-1)
            both = alarms - g
            np.testing.assert_array_equal(movements[:, :, j, label],
                                          np.stack((both, selected.sum() - alarms - l, g, l), axis=-1))
    micro = labels == 1
    interval.readings_equal(interval.combine(product, int(micro.sum()), factor=True), library,
                            'library is weighted product rollup')
    delta = expand_counts(product)
    for label, col in enumerate((1, 0, len(interval.TRAITS))):
        np.testing.assert_array_equal(delta[..., col], movements[..., label, 0] + movements[..., label, 2])
    cal_single, test_single = one_image_effects(cal_g, cal_w, test_g[:, micro], test_w[:, micro],
                                              cuts, c_product, q_product[micro])
    require(not (cal_single.astype(bool) & ~cal_diff[:, None]).any()
            and not (test_single.astype(bool) & ~test_diff[:, None, micro]).any(),
            'a single-image effect requires a score change')
    paths = micro_paths(alerts[:, :, micro], test_switch[:, micro], test_diff[:, micro])
    np.testing.assert_array_equal(paths[..., 0], library[:, :, 0] - library[:, :1, 0])
    return dict(library=expand_counts(library), product=delta, movements=movements, gain=gain, loss=loss,
                cal_switch=cal_switch, test_switch=test_switch, cal_diff=cal_diff, test_diff=test_diff,
                paths=paths, cal_single=cal_single, test_single=test_single)


def micro_paths(alert, switched, changed_score):
    counts = alert.sum(-1)
    result = np.empty((*counts.shape, len(PATH_FIELDS)), dtype=np.int32)
    for s in SCENARIOS:
        base, cut, test, actual = (alert[:, j] for j in (0, s & 1, s & ~1, s))
        net, c, t = [counts[:, j] - counts[:, 0] for j in (s, s & 1, s & ~1)]
        fields = [net, c, t, net - t, net - c, net - c - t]
        for move in (actual & ~base, ~actual & base):
            c_cross, t_cross = cut != base, test != base
            sections = (c_cross & ~t_cross, ~c_cross & t_cross, c_cross & t_cross,
                        ~c_cross & ~t_cross)
            groups = [np.sum(move & k, axis=1) for k in sections]
            require(np.array_equal(np.sum(groups, axis=0), move.sum(1)),
                    'micro path partition covers each alarm movement')
            if s & 4:
                require(not (move & t_cross & ~changed_score).any(),
                        'fixed-cut crossing requires a rerouted score')
            fields.extend([*groups, (move & switched & bool(s & 4)).sum(1),
                           (move & changed_score & bool(s & 4)).sum(1)])
        result[:, s] = np.column_stack(fields)
    return result


def single_stats(effect, switch, baseline, active):
    """Count local sign/zero changes among eligible one-image W-to-G substitutions."""
    if not active:
        effect = effect[:, :0]
        switch = switch[:, :0]
    after = baseline[:, None] + effect
    return np.column_stack((
        switch.sum(1), (effect != 0).sum(1),
        np.minimum(np.min(after, axis=1, initial=np.iinfo(np.int32).max), baseline),
        np.maximum(np.max(after, axis=1, initial=np.iinfo(np.int32).min), baseline),
        ((np.sign(after) != np.sign(baseline[:, None])) & switch).sum(1),
        ((baseline[:, None] != 0) & (after == 0) & switch).sum(1),
        ((baseline[:, None] * after < 0) & switch).sum(1),
        ((baseline[:, None] > 0) & (after == 0) & switch).sum(1),
        ((baseline[:, None] > 0) & (after < 0) & switch).sum(1)))


def stat_fields(values, prefix, tolerance=0.):
    return {f'{prefix}_{metric}': value for metric, value in (
        ('mean', np.mean(values)), ('min', np.min(values)), ('max', np.max(values)),
        ('positive_states', np.sum(values > tolerance)), ('negative_states', np.sum(values < -tolerance)),
        ('zero_states', np.sum(np.abs(values) <= tolerance)))}


def scenario_rows(common, values, counts, movements):
    traits = (*interval.TRAITS, 'other_tp')
    delta = values - values[:, :1]
    reference = {f'{k}_G_mean': m for k, m in zip(traits, values[:, 0].mean(axis=0), strict=True)}
    for scenario in SCENARIOS:
        row = dict(**common, scenario=scenario, **counts, **reference)
        for j, trait in enumerate(traits):
            row.update(stat_fields(delta[:, scenario, j], trait + '_delta', FLOAT_TOL if j in RANK_COLUMNS else 0.))
        fields = (('normal_new_fp', 'normal_removed_fp'), ('micro_rescues', 'micro_losses'),
                  ('other_rescues', 'other_losses'))
        for label, (gain, loss) in enumerate(fields):
            row[gain], row[loss] = movements[:, scenario, label, 2:].sum(axis=0)
        yield row


def rank_rows(common, metrics, contribution):
    total = metrics[:, 15] - metrics[:, 0]
    for j, key in enumerate(RANK_METRICS):
        for label, kind in enumerate(CLASSES):
            yield dict(**common, metric=key, stratum=kind, total_delta_mean=total[:, j].mean(),
                       **stat_fields(contribution[:, j, label], 'contribution', FLOAT_TOL))


def summarize(dataset, scope, table, product, values, movements, denominator, contribution):
    for key, group in scope.groups.items():
        if not len(group):
            continue
        common = dict(dataset=dataset, case=key, product=product, states=len(group))
        counts = {f'{k}_images': n for k, n in zip(CLASSES, denominator, strict=True)}
        table['scenarios'].extend(scenario_rows(common, values[group], counts, movements[group]))
        table['ranks'].extend(rank_rows(common, values[group][..., RANK_COLUMNS], contribution[group]))


def summary_library(dataset, scope, table, data, cohort, product_contribution, library_contribution):
    labels, index = cohort['labels'], cohort['test_product']
    counts = np.bincount(labels, minlength=3)
    summarize(dataset, scope, table, ALL, data['library'], data['movements'].sum(axis=2),
              counts, library_contribution)
    for j, product in enumerate(cohort['products']):
        summarize(dataset, scope, table, product, data['product'][:, :, j], data['movements'][:, :, j],
                  np.bincount(labels[index == j], minlength=3), product_contribution[:, j])
    return counts


def append_images(rows, common, fields, freq, ids, indices, products, strata):
    varying = np.flatnonzero(np.any(freq != 0, axis=0))
    for j in varying:
        rows.append(dict(**common, image_index=indices[j], image_id=ids[j], product=products[j],
                         stratum=strata[j], **dict(zip(fields, freq[:, j], strict=True))))


def summarize_images(dataset, scope, tables, data, cohort):
    labels = cohort['labels']
    test_ids, cal_ids = cohort['test_ids'], cohort['cal_ids']
    test_products, cal_products = (cohort['products'][cohort[f'{ph}_product']]
                                  for ph in ('test', 'cal'))
    test_strata = np.asarray(CLASSES)[labels]
    micro = np.flatnonzero(labels == 1)
    sources = [
        ('cal', cal_ids, np.arange(len(cal_ids)), cal_products, ['calibration'] * len(cal_ids)),
        ('test', test_ids[micro], micro, test_products[micro], test_strata[micro]),
    ]
    directions = ('rescue_states', 'loss_states')
    for case, positions in scope.groups.items():
        common = dict(dataset=dataset, case=case, states=len(positions))
        for s in SCENARIOS:
            freq = np.stack([data[k][positions, s].sum(axis=0) for k in ('gain', 'loss')])
            append_images(tables['image_alarms'], dict(**common, scenario=s), directions,
                          freq, test_ids, np.arange(len(test_ids)), test_products, test_strata)
        for phase, ids, products, strata in (
            ('cal', cal_ids, cal_products, ['calibration'] * len(cal_ids)),
            ('test', test_ids, test_products, test_strata),
        ):
            freq = np.stack([data[f'{phase}_{k}'][positions].sum(axis=0) for k in ('switch', 'diff')])
            append_images(tables['image_routes'], dict(**common, phase=phase),
                          ('rerouted_states', 'changed_score_states'), freq, ids, np.arange(len(ids)),
                          products, strata)
        for s in (1, 4, 5):
            baseline = data['paths'][positions, s, :1]
            for phase, ids, indices, products, strata in sources:
                active = bool(s & (1 if phase == 'cal' else 4))
                if not active:
                    continue
                bit = int(bool(s & 4)) if phase == 'cal' else s & 1
                effect = data[phase + '_single'][positions, bit]
                after = baseline + effect
                freq = np.stack([mask.sum(axis=0) for mask in (
                    effect != 0, effect > 0, effect < 0, (baseline != 0) & (after == 0),
                    baseline * after < 0, (baseline > 0) & (after == 0), (baseline > 0) & (after < 0))])
                append_images(tables['micro_single_image'], dict(**common, micro_scenario=s, phase=phase),
                              ('changed_states', 'increased_micro_states', 'decreased_micro_states',
                               'reached_zero_states', 'strictly_flipped_states', 'positive_to_zero_states',
                               'positive_to_negative_states'), freq, ids, indices, products, strata)


def summarize_micro(dataset, scope, tables, data, cohort):
    paths = data['paths']
    baseline = paths[..., 0]
    sources = (
        ('cal', data['cal_single'], data['cal_switch'], 1),
        ('test', data['test_single'], data['test_switch'][:, cohort['labels'] == 1], 4),
    )
    stats = np.stack([
        np.stack([single_stats(effects[:, int(bool(s & 4)) if phase == 'cal' else s & 1],
                               switches, baseline[:, s], bool(s & active_bit)) for s in SCENARIOS], axis=1)
        for phase, effects, switches, active_bit in sources
    ], axis=2)
    either = stats.sum(axis=2)
    either[..., 2] = stats[..., 2].min(axis=2)
    either[..., 3] = stats[..., 3].max(axis=2)
    stats = np.concatenate((stats, either[:, :, None]), axis=2)
    phases = ('cal', 'test', 'either')
    paths_table = tables['micro_paths']
    single_table = tables['micro_single']
    for case, positions in scope.groups.items():
        for s in SCENARIOS:
            common = dict(dataset=dataset, case=case, scenario=s, states=len(positions))
            row = dict(**common, **{f'{k}_total': paths[positions, s, j].sum()
                                    for j, k in enumerate(PATH_FIELDS)}, **stat_fields(baseline[positions, s], 'delta'))
            for j, key in enumerate(PATH_FIELDS[1:6], start=1):
                row.update(stat_fields(paths[positions, s, j], key))
            paths_table.append(row)
            for j, phase in enumerate(phases):
                a = stats[positions, s, j]
                row = dict(**common, phase=phase, min_after=a[:, 2].min(), max_after=a[:, 3].max())
                for k in (0, 1, 4, 5, 6, 7, 8):
                    row[SINGLE_FIELDS[k] + '_images_total'] = a[:, k].sum()
                    row[SINGLE_FIELDS[k] + '_states'] = np.count_nonzero(a[:, k])
                single_table.append(row)
    return stats


def csr_effects(a, indices):
    changes = a != 0
    offsets, local = interval.indices(changes)
    return offsets, indices[local], a[changes]


def pool_summary(scope, tables, libraries):
    values, movements, denominator, nproducts = zip(*libraries, strict=True)
    total = np.sum(values, axis=0)
    for j in RANK_COLUMNS:
        total[..., j] = sum(v[..., j] * n for v, n in zip(values, nproducts, strict=True)) / sum(nproducts)
    for j in (9, 12):
        total[..., j] = (sum(v[..., j] * n[1] for v, n in zip(values, denominator, strict=True))
                         / sum(n[1] for n in denominator))
    contribution = rank_contributions(total[..., RANK_COLUMNS])
    summarize('all_libraries', scope, tables, ALL, total, np.sum(movements, axis=0),
              np.sum(denominator, axis=0), contribution)


def run(scope, dest, table_dir, verify, smoke):
    names = ('scenarios', 'ranks', 'micro_paths', 'micro_single', 'image_alarms', 'image_routes',
             'micro_single_image')
    tables = {name: [] for name in names}
    files, libraries = {}, []
    for dataset in interval.DS:
        data, cohort = load_library(dataset, scope)
        product_contribution = rank_contributions(data['product'][..., RANK_COLUMNS])
        library_contribution = rank_contributions(data['library'][..., RANK_COLUMNS])
        np.testing.assert_allclose(product_contribution.mean(axis=1), library_contribution,
                                   atol=FLOAT_TOL, rtol=0)
        counts = summary_library(dataset, scope, tables, data, cohort, product_contribution, library_contribution)
        libraries.append((data['library'], data['movements'].sum(2), counts, len(cohort['products'])))
        stats = summarize_micro(dataset, scope, tables, data, cohort)
        summarize_images(dataset, scope, tables, data, cohort)
        evidence = dict(state=scope.ids, product=cohort['products'],
                        product_rank_contribution=product_contribution,
                        library_rank_contribution=library_contribution, micro_path=data['paths'],
                        micro_single=stats)
        for phase, indices in (('cal', np.arange(len(cohort['cal_ids']))),
                               ('test', np.flatnonzero(cohort['labels'] == 1))):
            for k, a in zip(('offsets', 'indices', 'effects'), csr_effects(data[phase + '_single'], indices),
                            strict=True):
                evidence[f'{phase}_single_{k}'] = a
        name = dataset + '.npz'
        files[name] = interval.write_array(dest / name, evidence, verify, smoke)
        print(dataset, len(scope.ids), 'states', flush=True)
    pool_summary(scope, tables, libraries)
    # A rare substitution can be absent even in the full interval. Keep a header for that case.
    signed_tables = {}
    for name, rows in tables.items():
        path = table_dir / (name + '.csv')
        if rows:
            signed_tables[name] = checked_csv(path, rows, verify)
        else:
            signed_tables[name] = empty_image_table(path, verify, name)
    axes = dict(
        rank_metrics=list(RANK_METRICS), rank_strata=list(CLASSES), micro_path_fields=list(PATH_FIELDS),
        micro_single_sources=['cal', 'test', 'either'], micro_single_fields=list(SINGLE_FIELDS),
        table_reference='all-G scenario 0 at the identical state and product',
        scenario_bits=list(interval.BLOCKS), rank_delta_units='score fraction',
        rank_delta_sign_tolerance=FLOAT_TOL, alarm_units='strict raw counts',
        product_micro05_units='interpolated hits',
        library_micro05_units='interpolated hits / pooled micro count',
        pool_rank_rule='unweighted mean over all products across libraries',
        ALL='distinct interval states only; witness reported separately',
        image_alarms='nonzero alarm entry/exit frequencies versus G; normal entry is a new false positive',
        image_routes='nonzero H-to-L switch frequencies under W; scenario use is governed by the relevant bit',
        micro_path='exclusive classifications for each moved micro alarm: cutoff alone, test score alone, either alone, both required',
        micro_single='one routed W image restored to G; cal restores and refits one product cutoff; test holds cutoff fixed',
        micro_single_range='includes original delta and every allowed one-image replacement',
        cal_CSR='offsets over state-major and then G/W micro test scores; W calibration; signed change in micro hits',
        test_CSR='offsets over state-major and then G/W cutoff; W micro test scores; signed change in micro hits',
        micro_single_image='micro_scenario uses only bits 0 and 2, independent of normal and other test-score sources',
        image_index='zero based in the signed interval cohort for that dataset and phase',
    )
    manifest = dict(
        source_signature=SIGNED_INTERVAL, source_manifest=hashfile(interval.DEST / 'accepted.json'),
        scripts={k: hashfile(HERE / k) for k in ('ta_breakdown.py', 'test_ta_breakdown.py')},
        tables=signed_tables, archives=files, axes=axes, smoke=smoke,
        distinct_states=len(scope.groups[ALL]), witness=scope.ids[scope.duplicate[1]],
        witness_duplicates=scope.ids[scope.duplicate[0]],
        cases={k: len(v) for k, v in scope.groups.items()},
    )
    output = interval.write_json(dest / 'accepted.json', dict(**manifest, sha256=digest(manifest)), verify, smoke)
    print('P28c breakdown', len(scope.groups[ALL]), 'interval states and isolated witness', output, flush=True)


def empty_image_table(path, verify, name):
    frequency_columns = {
        'micro_single_image': ('micro_scenario', 'phase', 'changed_states', 'increased_micro_states',
                               'decreased_micro_states', 'reached_zero_states', 'strictly_flipped_states',
                               'positive_to_zero_states', 'positive_to_negative_states'),
        'image_alarms': ('scenario', 'rescue_states', 'loss_states'),
        'image_routes': ('phase', 'rerouted_states', 'changed_score_states'),
    }
    headers = ('dataset', 'case', 'states', 'image_index', 'image_id', 'product', 'stratum',
               *frequency_columns[name])
    contents = (','.join(headers) + '\n').encode()
    if not verify and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as stream:
            stream.write(contents)
    require(path.read_bytes() == contents, 'empty frequency table ' + str(path))
    return dict(rows=0, bytes=len(contents), sha256=hashfile(path))


def main():
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--verify', action='store_true', help='recompute all tables and compare with the receipt')
    mode.add_argument('--smoke', action='store_true', help='build and verify a signed subset entirely in /tmp')
    args = parser.parse_args()
    scope = read_scope(args.smoke)
    if args.smoke:
        with TemporaryDirectory(prefix='e006-ta-breakdown-', dir='/tmp') as tmp:
            root = Path(tmp)
            for verify in (False, True):
                run(scope, root / 'evidence', root / 'tables', verify, True)
    else:
        run(scope, DEST, TABLES, args.verify, False)


if __name__ == '__main__':
    main()
