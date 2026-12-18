"""Publish compact P4 tables from existing receipts without rerunning statistics."""

import argparse
from collections import Counter, defaultdict
import csv
from itertools import product
import io
import math
import os

import numpy as np

from analysis6 import checked_csv, keyed, tabulate
from common6 import DS, EXTERNAL, R, cohort, digest, hashfile, keyset, load, require, run_dir, sha
import grid as g
from contrasts import _inventory
from effects import OBS
import evidence_retention as retention
import prepare
import resample
import retention_run

ARM_ORDER = {arm: j for j, arm in enumerate(g.ARMS)}
REFERENCES = (*g.TARGETS, 'low', 'high')
ANCHORS = (*g.TARGETS, 'ST', 'AN')
METRICS = OBS[:-1]
COUNT_METRICS = ('micro_tp', 'fp', 'tp')
LIMITS = ('delta', 'low', 'high', 'joint_low', 'joint_high')
CONTEXTS = ('fixed', 'high_mean', 'low_mean', 'high_given_AP', 'high_given_low',
            'low_given_AP', 'low_given_high')
EFFECTS = {v.description['effect_id']: v.description
           for v in _inventory({v: j for j, v in enumerate(g.COORD.values())})}
STRATA = ('normal', 'micro', 'positive')
TRANSITIONS = tuple(f'{k}_{direction}' for k in STRATA for direction in ('plus', 'minus'))
EPSILON_FIELDS = ('micro_lower', 'micro_upper', 'fp_lower', 'fp_upper', 'same_epsilon_strict')
ROBUSTNESS = (*EPSILON_FIELDS, 'high_texture_fp')
SCREENS = tuple(anchor + suffix for anchor in ANCHORS for suffix in ('_strict', '_passes'))
SUMMARY_FIELDS = ('dataset', 'reference', 'metric', 'n', 'radius', 'valid', 'larger', 'smaller',
                  'positive_bound', 'negative_bound')
PREFIX_FIELDS = tuple(f'{metric}_{k}' for k in retention.RANKS
                      for metric in ('hit', 'all_cells', 'mean_area'))
TRANSFER_FIELDS = ('gain', 'loss', 'gain_more', 'gain_same', 'gain_less', 'loss_more', 'loss_same',
                   'loss_less', 'gain_reference_full_missed', 'loss_retained_but_missed')
PARTITION_FIELDS = ('mass_low', 'mass_high', 'low', 'high', 'cross', 'same_delta', 'cross_delta')
QUALITY_FIELDS = ('dataset', 'category', 'arm', *STRATA, *OBS, 'micro_tp_at_05',
                  *SCREENS, 'low_strict', 'high_strict', *TRANSITIONS, *ROBUSTNESS)
THRESHOLD_FIELDS = ('dataset', 'category', 'arm', 'n', 'rank', 'status', 'reason', 'cutoff',
                    'ties', 'ties_rate', 'false_positives', 'fpr')
CONTEXT_FIELDS = ('context', 'dataset', 'effect_id', 'section', 'order',
                  'factor_1', 'from_1', 'to_1', 'factor_2', 'from_2', 'to_2',
                  'metric', 'point', 'low', 'high', 'valid', 'backgrounds', 'background_min',
                  'background_max', 'background_negative', 'background_zero',
                  'background_positive', 'background_undefined', 'direction_flip',
                  'joint_low', 'joint_high', 'joint_radius', 'family_size', 'family_valid')
SINGLE_AXES = ('D', 'A', 'lambda', 'beta', 'C', 'activation')
COUNT_PRODUCTS = {'VisA': 12, 'MVTec': 15, 'KSDD2': 1}
MAX_CSV_BYTES = 5_000_000
TOL = 2.e-12


def interval_fields(metrics):
    return tuple(f'{m}_{k}' for m in metrics for k in LIMITS)


def source_specs(categories):
    category_keys = {(c, a) for c in categories for a in g.ARMS}
    switches = set(g.PATHS)
    multi = {a for a in g.CROSS if g.PROBES[a]['n_changed'] > 1}
    transfer_keys = {(a, g.AP) for a in retention.COVERED}
    transfer_keys.update(product(g.PATHS, ('low', 'high')))
    quality_fields = QUALITY_FIELDS + (('omitted_strict',) if len(categories) > 1 else ())
    return {
        'quality': (quality_fields, ('arm',), set(g.ARMS)),
        'by_product': (('dataset', 'category', 'arm', *resample.RAW), ('category', 'arm'), category_keys),
        'thresholds': (THRESHOLD_FIELDS, ('category', 'arm'), category_keys),
        'partition': (('dataset', 'arm', *PARTITION_FIELDS), ('arm',), set(g.ARMS)),
        **{'vs_' + ref: (('dataset', 'arm', 'reference', *interval_fields(OBS)), ('arm',), switches)
           for ref in REFERENCES},
        'families': (SUMMARY_FIELDS, ('reference', 'metric'), set(product(REFERENCES, OBS))),
        'nonadditivity': (('dataset', 'arm', 'single_count', *interval_fields(METRICS)), ('arm',), multi),
        'nonadditive_families': (SUMMARY_FIELDS, ('reference', 'metric'),
                                 set(product(('additive_high',), METRICS))),
        'contexts': (CONTEXT_FIELDS, ('context', 'effect_id', 'metric'),
                     set(product(CONTEXTS, EFFECTS, METRICS))),
        'retention_prefix': (('dataset', 'arm', 'micro', 'micro_tp', 'retained_but_missed', *PREFIX_FIELDS),
                             ('arm',), set(retention.COVERED)),
        'retention_transfers': (('dataset', 'arm', 'comparator', 'reference', 'micro', *TRANSFER_FIELDS),
                                ('arm', 'comparator'), transfer_keys),
    }


def signed_rows(path, signature, ds, fields, keys, expected):
    """Authenticate the exact bytes parsed and check the full declared key universe."""
    require(set(signature) == {'sha256', 'bytes', 'rows'} and signature['rows'] == len(expected),
            f'{path}: receipt row count or fields')
    raw = path.read_bytes()
    require(len(raw) == signature['bytes'] and sha(raw) == signature['sha256'],
            f'{path}: signed bytes or SHA-256 mismatch')
    reader = csv.DictReader(io.TextIOWrapper(io.BytesIO(raw), encoding='utf-8', newline=''))
    require(len(reader.fieldnames or ()) == len(fields) and set(reader.fieldnames or ()) == set(fields),
            f'{path}: unexpected columns')
    cache = {}
    for row in reader:
        require(None not in row and None not in row.values() and row['dataset'] == ds,
                f'{path}: malformed or foreign row')
        identity = tuple(row[k] for k in keys) if len(keys) > 1 else row[keys[0]]
        require(identity not in cache, f'{path}: duplicate row {identity}')
        cache[identity] = row
    require(cache.keys() == expected, f'{path}: missing or unexpected keys')
    return cache


def seal_stamp():
    """Check the P4 source seal locally without replay, kernels or Git."""
    seal = load(prepare.LOCK)
    spec = seal['spec']
    require(seal['stamp'] == digest(spec) and spec['inventory'] == g.inventory() and
            spec['sources'] == prepare.inputs() and (spec['seed'], spec['reps']) == (42, 2000),
            'P4 seal or frozen sources changed')
    return seal['stamp']


class Accepted:
    def __init__(self, ds, stamp):
        self.ds = ds
        self.sources = []
        stat_dir = run_dir(resample.name(ds))
        stat_path = stat_dir / 'accepted.json'
        effect_path = stat_dir / 'analysis/accepted.json'
        retention_path = run_dir(retention_run.tag(ds)) / 'accepted.json'
        stat_hash, effect_hash = hashfile(stat_path), hashfile(effect_path)
        stat, effects, coverage = (load(p) for p in (stat_path, effect_path, retention_path))
        self.categories = tuple(stat['categories'])
        require(self.categories and len(set(self.categories)) == len(self.categories) and
                tuple(sorted(self.categories)) == self.categories and 'ALL' not in self.categories,
                f'{ds}: unexpected product categories')
        require(stat['run'] == stat_dir.name and stat['spec'] == resample.sources(ds, stamp) and
                stat['order'] == digest(list(g.ARMS)) and stat['columns'] == len(g.ARMS) and
                stat['slices'] == len(resample.BATCHES) and
                set(stat['receipts']) == {str(begin) for begin, _ in resample.BATCHES},
                f'{ds}: unbound bootstrap receipt')
        for begin, end in resample.BATCHES:
            path = stat_dir / 'tiles' / str(begin) / 'accepted.json'
            tile = load(path)
            require(stat['receipts'][str(begin)] == hashfile(path) and tile['stamp'] == stamp and
                    (tile['start_column'], tile['end_column']) == (begin, end) and
                    tile['labels'] == digest(list(g.ARMS[begin:end])) and
                    set(tile['files']) == {'draws', 'products'}, f'{ds}: tile receipt {begin}')
        test_path = run_dir(prepare.tag('test', ds)) / 'accepted.json'
        cal_path = run_dir(prepare.tag('cal', ds)) / 'accepted.json'
        self.test = load(test_path)
        self.cal = load(cal_path)
        for phase, rec in (('cal', self.cal), ('test', self.test)):
            require(rec['stamp'] == stamp and rec['dataset'] == ds and rec['phase'] == phase and
                    rec['arms'] == list(g.ARMS) and rec['cuts'] == stat['spec']['cuts'],
                    f'{ds}: unbound {phase} receipt')
        require(effects['stamp'] == stamp and effects['statistics'] == stat_hash and
                coverage['spec'] == dict(retention=retention_run.check(), parent=stamp, analysis=effect_hash,
                                         test=hashfile(test_path)),
                f'{ds}: unbound effects or retention receipt')
        self.specs = source_specs(self.categories)
        require(set(effects['files']).isdisjoint(coverage['tables']) and
                set(effects['files']) | set(coverage['tables']) == self.specs.keys(),
                f'{ds}: incomplete set of signed tables')
        self.tables = {}
        for receipt, tables in ((effect_path, effects['files']), (retention_path, coverage['tables'])):
            for name, signature in tables.items():
                self.tables[name] = (receipt.parent / (name + '.csv'), signature)
                self.sources.append(dict(dataset=ds, table=name, path=self.relative(self.tables[name][0]),
                                         keys='+'.join(self.specs[name][1]), rows=signature['rows'],
                                         bytes=signature['bytes'], sha256=signature['sha256'],
                                         receipt=self.relative(receipt), receipt_sha256=hashfile(receipt),
                                         statistics_receipt=self.relative(stat_path),
                                         statistics_sha256=stat_hash, protocol=stamp))
        self.sources.sort(key=lambda row: row['table'])
        self.stamp = stamp

    @staticmethod
    def relative(path):
        return path.relative_to(R).as_posix()

    def read(self, name):
        path, signature = self.tables[name]
        return signed_rows(path, signature, self.ds, *self.specs[name])

    def risk(self):
        _, query = cohort(self.ds, 'test')
        parts = Counter()
        extremes = defaultdict(set)
        state = prepare.state('test', self.ds, self.stamp)
        require(len(query) == len(state) == self.test['images'] and
                self.test['order'] == keyset(query) and set(state[:, 0]) <= {0, 1},
                f'{self.ds}: unbound risk rows')
        for row, (high, lo, hi, _, _) in zip(query, state, strict=True):
            category = row['category']
            parts[category, int(high), 'normal' if not row['gold'] else 'positive'] += 1
            parts[category, int(high), 'micro'] += bool(row.get('micro'))
            extremes[category].add((g.COMBINED[lo], g.COMBINED[hi]))
        require(set(extremes) == set(self.categories) and all(len(v) == 1 for v in extremes.values()),
                f'{self.ds}: gate products or endpoint identity')
        gate_dir = g.RUN / 'risk' / prepare.tag('test', self.ds)
        bank = gate_dir.parent / 'complete.json'
        bank_hash = hashfile(bank)
        require(bank_hash == self.test['decisions'], f'{self.ds}: unbound risk bank')
        rows = []
        for c in self.categories:
            lo, hi = next(iter(extremes[c]))
            rows.append(dict(dataset=self.ds, category=c, normal_low_arm=lo, normal_high_arm=hi,
                             **{f'{metric}_{side}': parts[c, k, metric]
                                for metric in STRATA for k, side in enumerate(('low', 'high'))},
                             gate_receipt=self.relative(gate_dir / 'gate.json'),
                             gate_receipt_sha256=hashfile(gate_dir / 'gate.json'),
                             bank_sha256=bank_hash))
        return rows


def num(value):
    result = float(value)
    require(math.isfinite(result), f'nonfinite value: {value}')
    return result


def count(value):
    result = num(value)
    require(result.is_integer() and result >= 0, f'invalid count: {value}')
    return int(result)


def close(a, b):
    return math.isclose(a, b, rel_tol=0, abs_tol=TOL)


def public_float(value):
    return format(value, '.12g')


def project(row, fields):
    return {k: row[k] for k in fields}


def group(arm):
    if arm in g.PROBES:
        path = g.PROBES[arm]
        if path['group'] != 'grid':
            return 'external'
        return 'single' if path['n_changed'] == 1 else 'multi'
    return 'witness' if arm in (*g.SUPPORT, g.LOW, g.HIGH) else 'static'


def inventory():
    rows = []
    for arm in g.ARMS:
        row = dict(arm=arm, family=group(arm))
        if arm in g.PROBES:
            path = g.PROBES[arm]
            row.update(project(path, ('group', 'low', 'high', 'changes', 'n_changed', 'active_pair')))
            row.update(low_added=int(path['low'] in g.ADDED), high_added=int(path['high'] in g.ADDED))
        else:
            row.update(group=('grid' if arm in g.GRID else '192_host' if arm in g.HOST else
                              '192_external' if arm in EXTERNAL else
                              'witness' if arm in (*g.SUPPORT, g.LOW, g.HIGH) else 'control'),
                       added=int(arm in g.ADDED))
            if arm in g.COORD:
                row.update(g.relabel(g.COORD[arm]))
        rows.append(row)
    return rows


def quality_rows(source):
    quality = source.read('quality')
    totals = tuple(count(quality[g.AP][k]) for k in STRATA)
    limits = dict(zip(STRATA, totals, strict=True))
    require(limits['normal'] + limits['positive'] == source.test['images'],
            f'{source.ds}: test denominators')
    typed = {}
    for arm in g.ARMS:
        row = quality[arm]
        require(row['category'] == 'ALL' and tuple(count(row[k]) for k in STRATA) == totals,
                f'{source.ds}: inconsistent denominators for {arm}')
        r = {m: num(row[m]) for m in (*OBS, 'micro_tp_at_05')}
        r.update({m: count(row[m]) for m in (*COUNT_METRICS, *TRANSITIONS, *ROBUSTNESS, *SCREENS,
                                            'low_strict', 'high_strict')})
        r['omitted_strict'] = count(row['omitted_strict']) if 'omitted_strict' in row else None
        require(0 <= r['micro_tp'] <= limits['micro'] <= limits['positive'] and
                r['micro_tp'] <= r['tp'] <= limits['positive'] and r['fp'] <= limits['normal'] and
                all(0 <= r[m] <= 1 for m in ('auroc', 'ap', 'micro_at_05')) and
                close(r['micro_tp_at_05'], r['micro_at_05'] * limits['micro']) and
                all(r[m] in (0, 1) for m in (*SCREENS, 'low_strict', 'high_strict')) and
                r['micro_upper'] <= r['micro_tp'] <= r['micro_lower'] <= limits['micro'] and
                r['fp_upper'] <= r['fp'] <= r['fp_lower'] <= limits['normal'] and
                r['high_texture_fp'] <= r['fp'] and 0 <= r['same_epsilon_strict'] <= 3 and
                (r['omitted_strict'] is None or r['omitted_strict'] <= len(source.categories)),
                f'{source.ds}: invalid quality row {arm}')
        typed[arm] = r
    base = typed[g.AP]
    for arm, r in typed.items():
        for stratum, metric in zip(STRATA, ('fp', 'micro_tp', 'tp'), strict=True):
            gain, loss = (r[stratum + '_' + change] for change in ('plus', 'minus'))
            require(gain - loss == r[metric] - base[metric] and
                    loss <= base[metric] and gain + base[metric] <= limits[stratum],
                    f'{source.ds}: AP192 transition mismatch {arm}/{stratum}')
    return typed, limits


def static_refs(ds, quality):
    """Same-budget fixed host point estimates, with a dataset-specific primary rule."""
    def highest(pool, ordering):
        return max(pool, key=lambda a: tuple(s * quality[a][k] for k, s in ordering) + (-ARM_ORDER[a],))

    budget = tuple(a for a in g.HOST if quality[a]['fp'] <= quality[g.AP]['fp'])
    if ds == 'KSDD2':
        primary = highest(g.HOST, (('ap', 1), ('auroc', 1), ('fp', -1)))
    else:
        primary = highest(budget, (('micro_tp', 1), ('auroc', 1), ('ap', 1)))
    refs = {'primary': (primary, len(g.HOST) if ds == 'KSDD2' else len(budget))}
    for metric in OBS:
        refs['min_fp' if metric == 'fp' else 'max_' + metric] = (
            highest(g.HOST, ((metric, -1 if metric == 'fp' else 1),)), len(g.HOST))
    return primary, [
        dict(dataset=ds, selection=label, arm=a, eligible=n, posthoc=1,
             **project(quality[a], OBS)) for label, (a, n) in refs.items()]


def strict(candidate, reference, rank_tolerance=0):
    return int(candidate['micro_tp'] > reference['micro_tp'] and candidate['fp'] <= reference['fp'] and
               candidate['auroc'] >= reference['auroc'] - rank_tolerance)


def interval(row, metric, radius):
    point, lower, upper, joint_low, joint_high = (
        num(row[f'{metric}_{k}']) for k in LIMITS)
    require(lower <= upper and close(joint_low, point - radius) and close(joint_high, point + radius),
            f'broken interval for {row["arm"]}/{metric}')
    signs = (point > 0, point < 0, point > radius, point < -radius)
    return point, int(joint_low > 0) - int(joint_high < 0), signs


def compare(ds, quality, primary):
    base, strongest = quality[g.AP], quality[primary]
    rows = []
    robustness = []
    for a in g.ARMS:
        q = quality[a]
        probe = g.PROBES.get(a)
        for ref in ANCHORS:
            # Match the frozen overall quality screens, including AUROC tolerance.
            require(q[ref + '_strict'] == strict(q, quality[ref], 4 * np.finfo(float).eps),
                    f'{ds}: signed screen mismatch {a}/{ref}')
        for side in ('low', 'high'):
            require(q[side + '_strict'] == (strict(q, quality[probe[side]]) if probe else 0),
                    f'{ds}: signed endpoint screen mismatch {a}/{side}')
        epsilon_passes = sum(q[m] > base[m] and q[f] <= base[f] and q['auroc'] >= base['auroc']
                             for m, f in (('micro_lower', 'fp_lower'), ('micro_tp', 'fp'),
                                          ('micro_upper', 'fp_upper')))
        require(q['same_epsilon_strict'] == epsilon_passes, f'{ds}: signed epsilon mismatch {a}')
        row = dict(dataset=ds, arm=a, family=group(a), strongest_static=primary,
                   posthoc_static=1, **project(q, (*OBS, 'micro_tp_at_05', *SCREENS)),
                   static_strict=strict(q, strongest),
                   low_strict=q['low_strict'] if probe else None,
                   high_strict=q['high_strict'] if probe else None,
                   both_endpoints_strict=(q['low_strict'] * q['high_strict']) if probe else None)
        for ref, target in (('AP192', base), ('static', strongest)):
            for m in OBS:
                delta = q[m] - target[m]
                row[f'{ref}_{m}_delta'] = delta if m in COUNT_METRICS else public_float(delta)
        rows.append(row)
        robustness.append(dict(dataset=ds, arm=a, **project(q, ROBUSTNESS), **project(q, TRANSITIONS),
                               omitted_strict=q['omitted_strict']))
    return rows, robustness


def verify_family(summary, signals, expected):
    totals = np.sum(signals, axis=0)
    require(count(summary['n']) == expected == len(signals) and count(summary['valid']) == resample.REPS and
            [int(x) for x in totals] == [count(summary[k]) for k in
                                       ('larger', 'smaller', 'positive_bound', 'negative_bound')],
            f'family count mismatch {summary["reference"]}/{summary["metric"]}')


def paired(source, quality):
    families = source.read('families')
    endpoints = {a: dict(dataset=source.ds, arm=a, low=g.PROBES[a]['low'], high=g.PROBES[a]['high'])
                 for a in g.PATHS}
    for ref in REFERENCES:
        rows = source.read('vs_' + ref)
        for metric in OBS:
            family = families[ref, metric]
            radius = num(family['radius'])
            require(radius >= 0, f'{source.ds}: invalid radius {ref}/{metric}')
            signals = []
            for arm in g.PATHS:
                row = rows[arm]
                anchor = endpoints[arm][ref] if ref in ('low', 'high') else ref
                delta, sign, signal = interval(row, metric, radius)
                require(row['reference'] == ref and close(delta, quality[arm][metric] - quality[anchor][metric]),
                        f'{source.ds}: signed point estimate mismatch {arm}/{ref}/{metric}')
                signals.append(signal)
                if ref in ('low', 'high'):
                    endpoints[arm][f'{ref}_{metric}_delta'] = int(delta) if metric in COUNT_METRICS else public_float(delta)
                    endpoints[arm][f'{ref}_{metric}_joint_sign'] = sign
            verify_family(family, signals, len(g.PATHS))
    for row in endpoints.values():
        q = quality[row['arm']]
        lo, hi = quality[row['low']], quality[row['high']]
        for m in OBS:
            best = min(lo[m], hi[m]) if m == 'fp' else max(lo[m], hi[m])
            delta = q[m] - best
            row[f'best_endpoint_{m}_delta'] = delta if m in COUNT_METRICS else public_float(delta)
        row['both_endpoints_strict'] = q['low_strict'] * q['high_strict']
    return list(endpoints.values()), list(families.values())


def interactions(source, quality):
    raw = source.read('nonadditivity')
    families = source.read('nonadditive_families')
    rows, signals = [], defaultdict(list)
    for a in g.CROSS:
        if a not in raw:
            continue
        p = g.PROBES[a]
        row = raw[a]
        single_arms = [g.NAMES[p['low'], b] for _, b in g.neighboring(p['low'], p['high'])]
        require(len(single_arms) == count(row['single_count']) == p['n_changed'],
                f'{source.ds}: nonadditivity order {a}')
        result = dict(dataset=source.ds, arm=a, low=p['low'], high=p['high'],
                      changes=p['changes'], single_count=len(single_arms))
        for m in METRICS:
            radius = num(families['additive_high', m]['radius'])
            delta, sign, signal = interval(row, m, radius)
            q0 = quality[p['low']][m]
            expected = quality[a][m] - q0 - sum(quality[b][m] - q0 for b in single_arms)
            require(radius >= 0 and close(delta, expected), f'{source.ds}: nonadditivity delta {a}/{m}')
            signals[m].append(signal)
            result[m + '_point'] = int(delta) if m in COUNT_METRICS else public_float(delta)
            result[m + '_joint_sign'] = sign
        rows.append(result)
    for m in METRICS:
        verify_family(families['additive_high', m], signals[m], len(raw))
    return rows, list(families.values())


def context_rows(source):
    raw = source.read('contexts')
    rows, radii = [], defaultdict(set)
    for mode, effect, metric in product(CONTEXTS, EFFECTS, METRICS):
        row = raw[mode, effect, metric]
        spec = EFFECTS[effect]
        require(all(row[k] == ('' if v is None else str(v)) for k, v in spec.items()) and
                count(row['valid']) == resample.REPS and num(row['low']) <= num(row['high']) and
                count(row['backgrounds']) ==
                sum(count(row['background_' + s]) for s in ('negative', 'zero', 'positive', 'undefined')) and
                row['direction_flip'] == str(bool(count(row['background_positive']) and count(row['background_negative']))),
                f'{source.ds}: invalid context {mode}/{effect}/{metric}')
        joint = ('joint_low', 'joint_high', 'joint_radius', 'family_size', 'family_valid')
        if spec['order'] == 2:
            lo, hi, radius, size, valid = (num(row[k]) for k in joint)
            require(radius >= 0 and close(lo, num(row['point']) - radius) and
                    close(hi, num(row['point']) + radius) and size == 73 and valid == resample.REPS,
                    f'{source.ds}: invalid contextual simultaneous interval {mode}/{effect}/{metric}')
            radii[mode, metric].add(radius)
        else:
            require(all(not row[k] for k in joint), f'{source.ds}: unexpected first-order joint band')
        rows.append(row)
    require(all(len(r) == 1 for r in radii.values()), f'{source.ds}: different contextual radii')
    return rows


def rank_partition(source, quality, risk):
    raw = source.read('partition')
    ap = raw[g.AP]
    mass = {}
    for side in ('low', 'high'):
        mass[side] = math.fsum(row[f'normal_{side}'] * row[f'positive_{side}'] /
                              ((row['normal_low'] + row['normal_high']) *
                               (row['positive_low'] + row['positive_high'])) for row in risk) / len(risk)
    mass['cross'] = 1 - mass['low'] - mass['high']
    rows = []
    for a in g.ARMS:
        r = raw[a]
        values = {k: num(r[k]) for k in PARTITION_FIELDS}
        require(all(close(values['mass_' + s], mass[s]) for s in ('low', 'high')) and
                all(-TOL <= values[s] <= mass[s] + TOL for s in ('low', 'high', 'cross')) and
                close(sum(values[s] for s in ('low', 'high', 'cross')), quality[a]['auroc']) and
                close(values['same_delta'], values['low'] + values['high'] - num(ap['low']) - num(ap['high'])) and
                close(values['cross_delta'], values['cross'] - num(ap['cross'])),
                f'{source.ds}: invalid rank partition {a}')
        rows.append(dict(r, mass_cross=public_float(mass['cross'])))
    return rows


def evidence_rows(source, quality, totals):
    prefix = source.read('retention_prefix')
    transfers = source.read('retention_transfers')
    out = []
    for arm in retention.COVERED:
        row = prefix[arm]
        micro = count(row['micro'])
        tp, missed = (count(row[k]) for k in ('micro_tp', 'retained_but_missed'))
        require(micro == totals['micro'] and tp == quality[arm]['micro_tp'] and
                missed <= min(micro - tp, count(row['all_cells_192'])),
                f'{source.ds}: retention denominator {arm}')
        previous = (0, 0, 0)
        for k in retention.RANKS:
            hit, full = (count(row[f'{m}_{k}']) for m in ('hit', 'all_cells'))
            area = num(row[f'mean_area_{k}']) if micro else 0
            require(0 <= full <= hit <= micro and -TOL <= area <= 1 + TOL and
                    all(old <= new + TOL for old, new in zip(previous, (hit, full, area), strict=True)) and
                    (micro > 0 or row[f'mean_area_{k}'] == ''),
                    f'{source.ds}: retention prefix order {arm}/{k}')
            previous = (hit, full, area)
        for side in ((g.AP, 'low', 'high') if arm in g.PROBES else (g.AP,)):
            r = transfers[arm, side]
            ref = g.AP if side == g.AP else g.PROBES[arm][side]
            d = {k: count(r[k]) for k in TRANSFER_FIELDS}
            require(r['reference'] == ref and count(r['micro']) == micro and
                    d['gain'] - d['loss'] == tp - quality[ref]['micro_tp'] and
                    d['gain'] <= tp and d['loss'] <= micro - tp and
                    d['gain_reference_full_missed'] <= min(d['gain'], count(prefix[ref]['retained_but_missed'])) and
                    d['loss_retained_but_missed'] <= min(d['loss'], missed) and
                    all(d[k] == sum(d[f'{k}_{s}'] for s in ('more', 'same', 'less')) for k in ('gain', 'loss')),
                    f'{source.ds}: retention transfer {arm}/{side}')
            if side == g.AP:
                require(d['gain'] == quality[arm]['micro_plus'] and d['loss'] == quality[arm]['micro_minus'],
                        f'{source.ds}: AP192 retention transfer mismatch {arm}')
            out.append(r)
    return [prefix[a] for a in retention.COVERED], out


def factor_levels(a, b, factor):
    if factor == 'activation':
        return [('/'.join(g.COORD[x][3:]) if g.COORD[x][3] != 'off' else 'off') for x in (a, b)]
    col = g.FACTORS.index(factor)
    return [g.COORD[x][col] for x in (a, b)]


def switch_tables(quality, endpoints):
    singles, external = [], []
    for r in endpoints:
        a = r['arm']
        p = g.PROBES[a]
        point = dict(**r, group=p['group'], **project(quality[a], OBS),
                     AP192_strict=quality[a]['AP192_strict'])
        if p['n_changed'] == 1:
            factor = p['changes']
            x, y = factor_levels(p['low'], p['high'], factor)
            singles.append(dict(factor=factor, from_level=x, to_level=y, **point))
        elif p['group'] != 'grid':
            external.append(point)
    require(len(singles) == 738 and len(external) == 854 and
            set(r['factor'] for r in singles) == set(SINGLE_AXES), 'switch table inventory')
    return singles, external


def subsets(arm):
    yield ('all', 'all')
    family = group(arm)
    yield ('family', family)
    if arm not in g.PROBES:
        return
    p = g.PROBES[arm]
    if family == 'external':
        yield ('external_group', p['group'])
    else:
        yield ('number_changed', str(p['n_changed']))
        yield ('factors_changed', p['changes'])
        if family == 'single':
            old, new = factor_levels(p['low'], p['high'], p['changes'])
            yield ('single_direction', f'{p["changes"]}:{old}>{new}')


def summaries(ds, comparison, quality, endpoint_rows, interactions, partitions, prefixes, transfers,
              categories):
    endpoints = {r['arm']: r for r in endpoint_rows}
    multi = {r['arm']: r for r in interactions}
    rank = {r['arm']: r for r in partitions}
    retained = {r['arm']: r for r in prefixes}
    micro_transfers = keyed(transfers, 'arm', 'comparator')
    members = defaultdict(list)
    for r in comparison:
        for key in subsets(r['arm']):
            members[key].append(r)
    summary = []
    for (scope, key), rows in sorted(members.items()):
        arms = [r['arm'] for r in rows]
        traced = [retained[a] for a in arms if a in retained]
        result = dict(dataset=ds, scope=scope, group=key, n=len(rows), n_traced=len(traced))
        for k in ('AP192_strict', 'static_strict', 'both_endpoints_strict'):
            result[k + '_n'] = sum(bool(r[k]) for r in rows)
        result.update(epsilon_all_n=sum(quality[a]['same_epsilon_strict'] == 3 for a in arms),
                      leave_one_all_n=sum(quality[a]['omitted_strict'] is not None and
                                          quality[a]['omitted_strict'] == len(categories) for a in arms))
        for m in OBS:
            delta = [quality[a][m] - quality[g.AP][m] for a in arms]
            result[f'{m}_mean_AP192_delta'] = public_float(math.fsum(delta) / len(rows))
            result[f'{m}_higher_than_AP192_n'] = sum(x > 0 for x in delta)
            result[f'{m}_lower_than_AP192_n'] = sum(x < 0 for x in delta)
            best = [num(endpoints[a][f'best_endpoint_{m}_delta']) for a in arms if a in endpoints]
            result[f'{m}_better_than_both_endpoints_n'] = sum(x < 0 if m == 'fp' else x > 0 for x in best)
        for k in ('same_delta', 'cross_delta'):
            result[f'mean_{k}'] = public_float(math.fsum(num(rank[a][k]) for a in arms) / len(rows))
        for m in METRICS:
            mixed = [multi[a][m + '_joint_sign'] for a in arms if a in multi]
            result[f'{m}_nonadditive_joint_positive_n'] = mixed.count(1)
            result[f'{m}_nonadditive_joint_negative_n'] = mixed.count(-1)
        for role in (g.AP, 'low', 'high'):
            evidence = [micro_transfers[a, role] for a in arms if (a, role) in micro_transfers]
            result[f'n_{role}_micro_transfers'] = len(evidence)
            for metric in ('gain', 'loss', 'gain_reference_full_missed', 'loss_retained_but_missed'):
                result[f'{role}_{metric}_sum'] = sum(count(r[metric]) for r in evidence)
        for k in ('hit_192', 'all_cells_192', 'mean_area_192', 'retained_but_missed'):
            values = [num(r[k]) for r in traced if r[k] != '']
            result[f'mean_{k}'] = public_float(math.fsum(values) / len(values)) if values else None
        summary.append(result)
    return summary


def product_rows(source, quality, risk, primary):
    selected = set((*g.CONTROLS, primary))
    test_risk = {row['category']: row for row in risk}
    by_product = source.read('by_product')
    summaries = []
    rows = []
    totals = defaultdict(Counter)
    for c in source.categories:
        base = {m: num(by_product[c, g.AP][m]) for m in resample.RAW}
        by_static = {m: num(by_product[c, primary][m]) for m in METRICS}
        expected_counts = {m: test_risk[c][m + '_low'] + test_risk[c][m + '_high'] for m in STRATA}
        require(all(base[k] == v for k, v in expected_counts.items()), f'{source.ds}: {c} test denominators')
        buckets = defaultdict(list)
        fixed, both_endpoints = {}, {}
        for a in g.ARMS:
            r = by_product[c, a]
            for m in STRATA:
                require(count(r[m]) == expected_counts[m], f'{source.ds}: {c} denominator {m}/{a}')
            values = {m: num(r[m]) for m in resample.RAW}
            require(values['micro_tp'].is_integer() and values['tp'].is_integer() and values['fp'].is_integer() and
                    0 <= values['micro_tp'] <= min(values['tp'], values['micro']) and
                    0 <= values['tp'] <= values['positive'] and 0 <= values['fp'] <= values['normal'] and
                    all(0 <= values[m] <= 1 for m in ('auroc', 'ap')) and
                    0 <= values['micro_tp_at_05'] <= values['micro'] + TOL and
                    0 <= values['tp_at_05'] <= values['positive'] + TOL,
                    f'{source.ds}: malformed product metrics {c}/{a}')
            totals[a].update(values)
            if a in g.PROBES:
                p = g.PROBES[a]
                both_endpoints[a] = all(strict(values, fixed[p[side]]) for side in ('low', 'high'))
            else:
                fixed[a] = values
            for key in subsets(a):
                buckets[key].append((a, values))
            if a in selected:
                rows.append(dict(r, **{f'AP192_{m}_delta': public_float(values[m] - base[m])
                                      for m in (*METRICS, 'micro_tp_at_05')}))
        for (scope, key), items in sorted(buckets.items()):
            info = dict(dataset=source.ds, category=c, scope=scope, group=key, n=len(items),
                        **expected_counts, AP192_micro_tp=base['micro_tp'], AP192_fp=base['fp'],
                        AP192_auroc=base['auroc'], AP192_ap=base['ap'])
            info['AP192_strict_n'] = sum(strict(r, base) for _, r in items)
            info['static_strict_n'] = sum(strict(r, by_static) for _, r in items)
            info['both_endpoints_strict_n'] = sum(both_endpoints.get(a, False) for a, _ in items)
            for m in (*METRICS, 'micro_tp_at_05'):
                delta = [r[m] - base[m] for _, r in items]
                info[f'{m}_mean_AP192_delta'] = public_float(math.fsum(delta) / len(items))
                info[f'{m}_min_AP192_delta'] = public_float(min(delta))
                info[f'{m}_max_AP192_delta'] = public_float(max(delta))
            summaries.append(info)
    for a, total in totals.items():
        require(all(close(total[m], quality[a][m]) for m in (*COUNT_METRICS, 'micro_tp_at_05')) and
                all(close(total[m] / len(source.categories), quality[a][m]) for m in ('auroc', 'ap')),
                f'{source.ds}: product totals disagree {a}')
    del by_product

    thresholds = source.read('thresholds')
    sizes = {}
    for c in source.categories:
        sizes[c] = count(thresholds[c, g.AP]['n'])
        for a in g.ARMS:
            r = thresholds[c, a]
            n, rank, ties, fp = (count(r[k]) for k in ('n', 'rank', 'ties', 'false_positives'))
            num(r['cutoff'])
            require(r['status'] == 'available' and r['reason'] == '' and n == sizes[c] and
                    1 <= ties <= n and rank == (95 * n + 99) // 100 and fp <= n // 20 and
                    close(num(r['ties_rate']), ties / n) and close(num(r['fpr']), fp / n),
                    f'{source.ds}: invalid calibration row {c}/{a}')
    require(sum(sizes.values()) == source.cal['images'] and len(thresholds) == source.cal['thresholds'],
            f'{source.ds}: calibration denominators')
    for r in rows:
        cut = thresholds[r['category'], r['arm']]
        r.update({f'cal_{k}': cut[k] for k in ('n', 'rank', 'cutoff', 'ties', 'false_positives')})
    return rows, summaries


def dataset_tables(source):
    ds = source.ds
    quality, totals = quality_rows(source)
    primary, references = static_refs(ds, quality)
    comparison, robustness = compare(ds, quality, primary)
    endpoints, families = paired(source, quality)
    nonadditivity, nonadditive_families = interactions(source, quality)
    singles, external = switch_tables(quality, endpoints)
    risk = source.risk()
    partitions = rank_partition(source, quality, risk)
    prefix, transfers = evidence_rows(source, quality, totals)
    products, product_summary = product_rows(source, quality, risk, primary)
    rows = dict(
        cohort=[dict(dataset=ds, **totals, products=len(source.categories))],
        static_references=references, comparison=comparison, robustness=robustness,
        endpoint_comparison=endpoints, single_switches=singles, external_switches=external,
        nonadditivity=nonadditivity, family_bands=families + nonadditive_families,
        contexts=context_rows(source), partition=partitions, risk_by_product=risk,
        retention_prefix=prefix, retention_transfers=transfers,
        product_comparison=products, product_summary=product_summary,
        family_summary=summaries(ds, comparison, quality, endpoints, nonadditivity, partitions, prefix,
                                 transfers, source.categories),
        source_tables=source.sources,
    )
    return rows


def cross_tables(cache):
    screens = ('AP192_strict', 'static_strict', 'both_endpoints_strict')
    ap_deltas = ('AP192_ap_delta', 'static_ap_delta')
    rows = []
    members = defaultdict(list)
    for a in g.ARMS:
        row = dict(arm=a, family=group(a))
        for ds in DS:
            r = cache[ds][a]
            for k in ('AP192_strict', 'static_strict', 'both_endpoints_strict', 'AP192_micro_tp_delta',
                      'AP192_fp_delta', 'AP192_auroc_delta', 'AP192_ap_delta', 'static_ap_delta'):
                row[f'{ds}_{k}'] = r[k]
        for k in screens:
            vals = [cache[ds][a][k] for ds in DS]
            row[f'{k}_datasets'] = None if None in vals else sum(vals)
        for k in ap_deltas:
            row[f'{k}_positive_datasets'] = sum(num(row[f'{ds}_{k}']) > 0 for ds in DS)
        rows.append(row)
        for key in subsets(a):
            members[key].append(row)
    summary = []
    for (scope, key), group_rows in sorted(members.items()):
        row = dict(scope=scope, group=key, n=len(group_rows))
        for k in screens:
            for ds in DS:
                row[f'{ds}_{k}_n'] = sum(bool(r[f'{ds}_{k}']) for r in group_rows)
            for n in range(len(DS) + 1):
                row[f'{k}_{n}_datasets_n'] = sum(r[f'{k}_datasets'] == n for r in group_rows)
        for k in ap_deltas:
            for ds in DS:
                row[f'{ds}_{k}_positive_n'] = sum(num(r[f'{ds}_{k}']) > 0 for r in group_rows)
            for n in range(len(DS) + 1):
                row[f'{k}_positive_{n}_datasets_n'] = sum(r[f'{k}_positive_datasets'] == n for r in group_rows)
        summary.append(row)
    return dict(cross_dataset=rows, cross_summary=summary)


def write_tables(root, tables, verify):
    """Preflight sizes and any existing CSV before the checked_csv write pass."""
    for name, rows in tables.items():
        path = root / (name + '.csv')
        raw = tabulate(rows)
        require(len(raw) <= MAX_CSV_BYTES, f'{path}: {len(raw)} B exceeds compact publication limit')
        if path.exists() or verify:
            require(hashfile(path) == sha(raw), f'table changed: {path}')
    for name, rows in tables.items():
        path = root / (name + '.csv')
        print(path.relative_to(g.OUT.parent), checked_csv(path, rows, verify), flush=True)


def publish(datasets, verify):
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU only. Source runtime.sh first.')
    stamp = seal_stamp()
    sources = [Accepted(ds, stamp) for ds in datasets]
    cache = {}
    for source in sources:
        require(len(source.categories) == COUNT_PRODUCTS[source.ds], f'{source.ds}: incorrect product count')
        tables = dataset_tables(source)
        write_tables(g.OUT / source.ds, tables, verify)
        if len(sources) == len(DS):
            cache[source.ds] = keyed(tables['comparison'], 'arm')
        del tables
    shared = {'inventory': inventory()}
    if len(sources) == len(DS):
        shared.update(cross_tables(cache))
    write_tables(g.OUT, shared, verify)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', action='append', choices=DS,
                        help='publish this dataset; repeat for multiple; default publishes all three')
    parser.add_argument('--verify', action='store_true', help='compare with existing CSV without writing')
    args = parser.parse_args()
    datasets = tuple(ds for ds in DS if args.dataset is None or ds in args.dataset)
    publish(datasets, args.verify)


if __name__ == '__main__':
    main()
