"""P24b anchor measurements and KSDD2 within-band replay.

The P24 product scorer, precision, and receipt axes come from
../switch_effects/{se_cases,se_compute,se_metrics,se_read}.py. Its input
scores/risk are rebuilt via ../gate_limits/rebuild.py, its normal leave-one-out
reference via ../centering/center.py, and its score metrics via
../transmission/thresholds.py. It checks selections against
../switch_effects/results/all_controls.csv. KSDD2 deletion uses
../high_side/high_metrics.py and the signs and tolerance documented in
../two_sides/ts_metrics.py.

``measure(endpoints, rows)`` returns flat numeric arrays and the anchor index.
Anchor rows are gate-major, then in the supplied 30-endpoint order. Directions
are forward/reverse. Precisions are original/nearest 1/8 with strict alarms.
Products follow signed P24 order, with dataset blocks VisA, MVTec, KSDD2 and
sorted products within each. The 24 controls and 12 methods follow P24 REF and
METHODS, respectively. All ranking numbers are on the 0–1 scale.

* ``observed``, ``cut``, ``counts``, ``shift``, ``within``, ``pair``, ``alarms``,
  ``controls``, and ``control_cuts`` have a leading product axis and otherwise
  the axes in ../switch_effects/API.md. ``inclusive`` adds per-method rounded
  inclusive alarms [product, anchor, direction, micro/normal/positive];
  ``control_inclusive`` is [product, control, micro/normal/positive].
* ``pooled_observed``, ``pooled_controls``, and ``wins`` have a leading dataset
  axis. ``wins`` and ``joint_wins`` end with [anchor, direction, precision,
  method, control], with no dataset axis for the joint array. ``readout_wins``
  replaces the precision axis of ``joint_wins`` with the 12 P23b rules
  (alarm criterion, then V/M AUROC precision, then K AP precision fastest).
  ``omit`` and ``omit_ok`` add a product axis to the shape of ``joint_wins``
  and replace the control axis with 3 margins or omit it, respectively.
  KSDD2 leaves the whole-product margins undefined. ``product_dataset`` and
  ``product_micro`` give per-product dataset index and micro denominator.
* Anchor ``ks_`` arrays start [anchor, direction]. ``preference`` and
  ``omit_mean`` append [precision, low/high, AP/AUROC]. ``omit_extrema`` and
  ``omit_extrema_index`` add a final min/max axis. ``omit`` appends [precision,
  test image, AP/AUROC], with each image omitted from its own band; its band
  is in ``ks_high`` [anchor, test image]. ``ks_test_index`` maps image positions
  to the original dataset; ``ks_labels`` preserves the P24 three truth types.
  Extrema ties use first original image; undefined values use NaN, undefined
  indices -1. ``ks_stage`` appends the axis STAGES.
* ``replay_`` arrays use the 459 supplied P24 rows in their original order,
  with the same trailing axes as the KSDD2 summaries and only the forward
  orientation. ``replay_index`` is the zero-based P24 case index.
  ``replay_groups`` is membership [case, se_cases.GROUPS]; ``replay_group_counts``
  is [se_cases.GROUPS, (total, *STAGES)] using the original origin rows.
"""
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / name) for name in ('switch_effects', 'high_side')]

import high_metrics as hm
import se_cases as se
import se_compute as sc
import se_metrics as sm
import se_read as sr
from common6 import keyset
from thresholds import metrics

ANCHORS = (
    ('CT4152@1.2', 'mean4', 1.2, 'X_RO_2_FO'),
    ('CT4152@1.3185722755431564', 'mean4', 1.3185722755431564, 'X_RO_2_FO'),
    ('CT4017/CT4062@2.6691400856807252', 'MS0165', 2.6691400856807252, 'X_RO_2_ZO'),
)
STAGES = ('both_sides', 'high_ap_omissions', 'all_omissions')
REPLAY_SUMMARY = ('preference', 'omit_mean', 'omit_extrema', 'omit_extrema_index', 'stage')
REQUIRED_OVERLAPS = {'SE0126', 'SE0147', 'SE0421', 'SE0423'}
W = sm.METHODS.index('W')


def _anchor_rows(endpoints, rows):
    positions = {}
    for index, row in enumerate(rows):
        key = row['signal'], row['t'], row['low'], row['high']
        se.require(key not in positions, 'duplicate P24 direction at a signed threshold')
        positions[key] = index
    anchors = []
    for label, signal, threshold, low in ANCHORS:
        for high in endpoints:
            forward = positions.get((signal, threshold, low, high), -1)
            reverse = positions.get((signal, threshold, high, low), -1)
            anchors.append(dict(index=len(anchors), anchor=label, signal=signal, t=threshold,
                                low=low, high=high, p24_index=forward,
                                p24_reverse_index=reverse))
    return anchors


def _overlaps(anchors):
    for i, row in enumerate(anchors):
        for direction, key in enumerate(('p24_index', 'p24_reverse_index')):
            if row[key] >= 0:
                yield i, direction, row[key]


def _signed_p24(rows):
    root = se.run_dir(sc.TAG)
    receipt = se.load(root / 'accepted.json')
    lock = se.load(se.LOCK)
    se.require(lock['stamp'] == se.digest(lock['design']) == receipt['stamp']
               and se.digest(rows) == lock['design']['cases']
               and receipt['run'] == root.name and receipt['config'] == se.hashfile(root / 'config.json')
               and len(receipt['pieces']) == receipt['products'] == 28
               and receipt['cases'] == len(rows) == 459, 'P24 receipt or case order drift')
    for name, entry in receipt['tables'].items():
        se.require(entry['sha256'] == se.hashfile(se.OUT / (name + '.csv')), 'P24 design table ' + name)
    links = se.csv_rows(se.OUT / 'origins.csv')
    return root, receipt, links


def _same(actual, prior, name):
    se.require(np.array_equal(actual, prior, equal_nan=True), 'P24 mismatch: ' + name)


def _product_fields(dataset, names, bank):
    static = np.asarray([se.s.STATIC.index(name) for name in names])
    cal = se.w.read(dataset, 'cal')
    test = se.w.read(dataset, 'test')
    se.require(not any(row['gold'] for row in cal[0])
               and not {row['group_id'] for row in cal[0]} & {row['group_id'] for row in test[0]},
               'calibration overlap')
    for product in sorted({row['category'] for row in cal[0]}):
        normal, aliases = bank[dataset, product]
        fields = dict(normal=normal[:, static], center=np.stack((
            normal.mean(0)[static], np.quantile(normal[:, static], .95, axis=0))))
        meta = dict(dataset=dataset, product=product, columns=list(names),
                    aliases=dict(zip(se.s.ALIAS, (se.s.STATIC[j] for j in aliases), strict=True)))
        for phase, (rows, risk, scores) in (('cal', cal), ('test', test)):
            take = np.flatnonzero([row['category'] == product for row in rows])
            sample = [rows[i] for i in take]
            fields[phase + '_index'] = take
            for alias, index in zip(se.s.ALIAS, aliases, strict=True):
                _same(scores[alias][take], scores[se.s.STATIC[index]][take], alias)
            fields[phase + '_scores'] = np.stack([scores[name][take] for name in names])
            fields[phase + '_risk'] = np.stack([risk[signal][take] for signal in se.SIGNALS])
            if phase == 'test':
                fields['labels'] = np.array([0 if not row['gold'] else 1 if row.get('micro', False)
                                             else 2 for row in sample], dtype=np.int32)
            meta[phase] = dict(order=keyset(sample),
                               rows=[{key: row[key] for key in sc.ROLES} for row in sample])
        yield meta, fields


def _gate(fields, row, phase):
    return fields[phase + '_risk'][se.SIGNALS.index(row['signal'])] >= row['t']


def _inclusive(score, cut, labels):
    alarm = sm.merge(score) >= sm.merge(cut)[..., None]
    return np.stack([alarm[..., truth].sum(-1) for truth in (labels == 1, labels == 0, labels > 0)],
                    axis=-1)


def _orientation(fields, indices, ca, ta):
    low, high, _ = indices
    shift = fields['center'][:, high] - fields['center'][:, low]
    cal = fields['cal_scores'][indices]
    test = fields['test_scores'][indices]
    result = sm.detail(cal, test, fields['labels'], ca, ta, shift, metrics)
    result['inclusive'] = _inclusive(sm.columns(test, ta, shift, False), result['cut'][0], fields['labels'])
    return result


def _product_metrics(fields, names, anchors):
    result = sc.originals(fields, names)
    result['control_inclusive'] = _inclusive(fields['test_scores'][:len(se.REF)], result['control_cuts'],
                                              fields['labels'])
    ap = names.index('AP192')
    calculated = []
    for row in anchors:
        ca, ta = (_gate(fields, row, phase) for phase in ('cal', 'test'))
        low, high = (names.index(row[key]) for key in ('low', 'high'))
        f = _orientation(fields, [low, high, ap], ca, ta)
        r = _orientation(fields, [high, low, ap], ca, ta)
        _same(f['observed'][:, [0, 1, 3]], r['observed'][:, [1, 0, 3]], 'orientation endpoints')
        _same(f['counts'], r['counts'], 'orientation counts')
        _same(f['shift'], -r['shift'], 'orientation shifts')
        calculated.append((f, r))
    result.update({key: np.stack([np.stack([f[key], r[key]]) for f, r in calculated])
                   for key in calculated[0][0]})
    sm.calibration_effect(result['observed'])
    for i in (4, 7):
        obs = result['observed']
        sm.factorial(obs[..., 0, :], obs[..., i, :], obs[..., i + 1, :], obs[..., W, :])
    return result


def _absolute(y, score):
    result = np.full(2, np.nan)
    if y.any() and not y.all():
        result[0] = hm.average_precision(y, score)
        pos = y == 1
        result[1] = .5 + .5 * np.sign(score[pos, None] - score[None, ~pos]).mean()
    return result


def _omitted_endpoint(y, score):
    n_pos = int(y.sum())
    if min(n_pos, len(y) - n_pos) >= 2:
        point, omitted, _ = hm.endpoint(y, score)
        return point, omitted
    point = _absolute(y, score)
    indices = np.arange(len(y))
    omitted = np.full((len(y), 2), np.nan)
    if np.isfinite(point).all():
        for i in indices:
            keep = indices != i
            omitted[i] = _absolute(y[keep], score[keep])
    return point, omitted


def _preference(labels, low, high, gate):
    """Compute levels and paired deletion differences on the fixed bands."""
    y = (labels > 0).astype(np.int8)
    reference = np.stack((low, high))
    point = np.full((2, 2, 2), np.nan)
    removed = np.full((2, len(y), 2), np.nan)
    mean = np.full_like(point, np.nan)
    extrema = np.full((*point.shape, 2), np.nan)
    positions = np.full(extrema.shape, -1, dtype=np.int32)
    for mode, scores in enumerate((reference, sm.merge(reference))):
        for side in range(2):
            take = np.flatnonzero(gate == side)
            levels, own = _omitted_endpoint(y[take], scores[side, take])
            against, other = _omitted_endpoint(y[take], scores[1 - side, take])
            point[mode, side] = levels - against
            delta = own - other
            removed[mode, take] = delta
            for metric, change in enumerate(delta.T):
                valid = np.flatnonzero(np.isfinite(change))
                if valid.size:
                    values = change[valid]
                    extremes = [values.argmin(), values.argmax()]
                    mean[mode, side, metric] = values.mean()
                    extrema[mode, side, metric] = values[extremes]
                    positions[mode, side, metric] = take[valid[extremes]]
    both = (point > hm.AP_TOL).all()
    high_ap = gate.any() and (removed[:, gate, 0] > hm.AP_TOL).all()
    all_omissions = (removed > hm.AP_TOL).all()
    return dict(preference=point, omit=removed, omit_mean=mean, omit_extrema=extrema,
                omit_extrema_index=positions, stage=np.asarray([both, both and high_ap, both and all_omissions]))


def _signed_preference(within):
    expected = within[..., 1, :] - within[..., 0, :]
    expected[..., 0, :] *= -1
    return expected[..., ::-1]


def _ks_scopes(fields, names, anchors, rows, anchor_within, prior_within):
    result = {}
    scores = fields['test_scores']
    for prefix, source, dirs in (('ks_', anchors, 2), ('replay_', rows, 1)):
        keys = (*REPLAY_SUMMARY, 'omit') if dirs == 2 else REPLAY_SUMMARY
        joined = {key: [] for key in keys}
        high = []
        for i, row in enumerate(source):
            gate = _gate(fields, row, 'test')
            endpoints = [scores[names.index(row[key])] for key in ('low', 'high')]
            data = [_preference(fields['labels'], endpoints[d], endpoints[1 - d], gate) for d in range(dirs)]
            expected = _signed_preference(anchor_within[i] if dirs == 2 else prior_within[i, :1])
            se.require(np.allclose(np.stack([item['preference'] for item in data]), expected,
                                   atol=hm.AP_TOL, rtol=0, equal_nan=True), 'KSDD2 within-band mismatch')
            for key in keys:
                joined[key].append(np.stack([item[key] for item in data]) if dirs == 2 else data[0][key])
            if dirs == 2:
                high.append(gate)
        result.update({prefix + key: np.stack(values) for key, values in joined.items()})
        if dirs == 2:
            result.update(ks_high=np.stack(high), ks_test_index=fields['test_index'], ks_labels=fields['labels'])
    return result


def _compare_product(folder, prior, meta, fields, result, overlaps):
    se.require(all(prior[k] == meta[k] for k in ('dataset', 'product', 'aliases', 'cal', 'test')),
               'P24 product or image order mismatch')
    with np.load(folder / 'input.npz', allow_pickle=False) as saved:
        for key in ('cal_index', 'test_index', 'labels', 'cal_risk', 'test_risk'):
            _same(fields[key], saved[key], key)
        common = [name for name in prior['columns'] if name in meta['columns']]
        old, new = ([item['columns'].index(name) for name in common] for item in (prior, meta))
        for key in ('cal_scores', 'test_scores'):
            _same(fields[key][new], saved[key][old], key)
        for key in ('normal', 'center'):
            _same(fields[key][:, new], saved[key][:, old], key)
    prior_within = None
    with np.load(folder / 'effects.npz', allow_pickle=False) as saved:
        for key in ('controls', 'control_cuts'):
            _same(result[key], saved[key], key)
        for key in ('observed', 'cut', 'counts', 'shift', 'within', 'pair', 'alarms'):
            values = saved[key]
            for new, direction, old in overlaps:
                swap = [direction, 1 - direction]
                _same(result[key][new, swap], values[old], key)
            if key == 'within' and meta['dataset'] == se.K:
                prior_within = values
    return prior_within


def _joint_readouts(observed, controls, inclusive, control_inclusive, k_wins):
    exact = []
    for alarm in range(3):
        alarm_rate = observed[:, :, :, alarm, :, :2] if alarm < 2 else inclusive[..., :2]
        control_rate = controls[:, alarm, :, :2] if alarm < 2 else control_inclusive[..., :2]
        good = ((alarm_rate[..., 0, None] > control_rate[:, None, None, None, :, 0])
                & (alarm_rate[..., 1, None] <= control_rate[:, None, None, None, :, 1]))
        for rank in range(2):
            auc = observed[:, :, :, rank, :, 3, None] >= controls[:, None, None, None, rank, :, 3] - sr.TOL
            vm = (good & auc).all(0)
            for ap in range(2):
                exact.append(vm & k_wins[:, :, ap])
    return np.stack(exact, axis=2)


def _summarize(products, fields, names, anchors, dataset, micro):
    observed, controls, wins = [], [], []
    omit = np.full((*products['observed'].shape[:-1], 3), np.nan)
    omit_ok = np.zeros(omit.shape[:-1], dtype=bool)
    incl, ctl_incl = [], []
    for j, name in enumerate(se.DS):
        take = dataset == j
        n = int(take.sum())
        denom = int(micro[take].sum())
        se.require(n == {se.V: 12, se.M: 15, se.K: 1}[name] and denom == sr.DENS[name],
                   'product counts or micro denominators')
        obs = sm.pool(products['observed'][take].sum(0), n, denom)
        ctl = sm.pool(products['controls'][take].sum(0), n, denom)
        observed.append(obs)
        controls.append(ctl)
        if name == se.K:
            wins.append(sr.exact_k(obs, ctl, anchors, fields, names))
        else:
            wins.append(sr.wins(obs, ctl[None, None, :, None, :, :]))
            omit[take] = sr.omission(products['observed'][take], products['controls'][take, None, None, :, None])
            omit_ok[take] = se.pr.rs.ok(omit[take])
            incl.append(products['inclusive'][take].sum(0))
            ctl_incl.append(products['control_inclusive'][take].sum(0))
    observed, controls, wins = map(np.stack, (observed, controls, wins))
    joint = wins.all(0)
    readouts = _joint_readouts(observed[:2], controls[:2], np.stack(incl), np.stack(ctl_incl), wins[2])
    _same(readouts[:, :, 0], joint[:, :, 0], 'original joint selection')
    _same(readouts[:, :, 7], joint[:, :, 1], 'rounded strict joint selection')
    return dict(pooled_observed=observed, pooled_controls=controls, wins=wins, joint_wins=joint,
                readout_wins=readouts, omit=omit, omit_ok=omit_ok, product_dataset=dataset, product_micro=micro)


def _audit_anchors(result, anchors, rows, overlaps):
    joint = result['joint_wins']
    obs = result['pooled_observed']
    ctl = result['pooled_controls']
    dataset = result['product_dataset']
    expected = {(row['case'], row['direction'], row['precision']): row
                for row in se.csv_rows(se.OUT / 'all_controls.csv')}
    se.require(len(expected) == len(rows) * 4, 'P24 joint selection table cardinality')
    for i, direction, old in overlaps:
        row = rows[old]
        anchor = anchors[i]
        for d, dname in enumerate(se.DS):
            v = obs[d, i, direction, :, W]
            if dname == se.K:
                values = dict(original_ap=v[0, 4], merged_ap=v[1, 4])
            else:
                incl = result['inclusive'][dataset == d, i, direction, W].sum(0)
                values = dict(original_micro=v[0, 0], original_fp=v[0, 1], original_auc=v[0, 3],
                              strict_micro=v[1, 0], strict_fp=v[1, 1], merged_auc=v[1, 3],
                              inclusive_micro=incl[0], inclusive_fp=incl[1])
                count = result['omit_ok'][dataset == d, i, direction, 0, W].sum()
                se.require(count == row[dname[0] + '_omit'], 'P24 anchor omission selection ' + row['case'])
            for name, value in values.items():
                se.require(abs(value - row[dname + '_' + name]) <= sr.TOL,
                           'P24 anchor pooled observation ' + row['case'] + ' ' + name)
        rule = result['readout_wins'][i, direction, :, W].all(-1) @ se.p.BITS
        iso = (obs[:2, i, direction, 0, W, 5] > ctl[:2, 0, :, 5].max(-1)).all()
        se.require(rule == row['rule'] and iso == bool(row['iso']), 'P24 anchor rule or same-FPR mismatch')
        for old_dir, way in enumerate(sc.DIRECTIONS):
            for h, mode in enumerate(sm.PRECISION):
                prior = expected[row['case'], way, mode]
                se.require(prior['arm'] == row['arm'] and prior['signal'] == anchor['signal']
                           and float(prior['t']) == anchor['t'], 'P24 selection row identity')
                for m, method in enumerate(sm.METHODS):
                    mask = joint[i, direction ^ old_dir, h, m]
                    se.require(se.ev.string(mask @ se.ev.BITS) == prior[method + '_mask']
                               and mask.sum() == int(prior[method]), 'P24 anchor control selection ' + method)


def _replay_groups(rows, links, stages):
    groups = sr.groups(rows, links)
    membership = np.zeros((len(rows), len(se.GROUPS)), dtype=bool)
    totals = []
    for j, group in enumerate(se.GROUPS):
        take = groups[group]
        membership[take, j] = True
        totals.append([len(take), *stages[take].sum(0)])
    counts = np.asarray(totals, dtype=np.int32)
    se.require(np.array_equal(counts[se.GROUPS.index('official'), :3], [358, 62, 59])
               and np.array_equal(counts[se.GROUPS.index('slack'), :3], [18, 10, 10]),
               'P24 replay high-side AP deletion cross-check')
    return dict(replay_index=np.arange(len(rows), dtype=np.int32), replay_groups=membership,
                replay_group_counts=counts)


def measure(endpoints, rows):
    """Rebuild the fixed products, verify overlap with P24, and return arrays in PLAN order."""
    endpoints = tuple(endpoints)
    se.require(len(set(endpoints)) == len(endpoints) == 30
               and all(low in endpoints for _, _, _, low in ANCHORS), 'invalid anchor endpoint set')
    for case in rows:
        pair = se.g.PROBES[case['arm']]
        se.require(all(case[k] == pair[k] for k in ('low', 'high')), 'P24 static endpoint drift')
    anchors = _anchor_rows(endpoints, rows)
    overlaps = list(_overlaps(anchors))
    se.require(REQUIRED_OVERLAPS <= {rows[i]['case'] for _, _, i in overlaps}, 'missing signed anchors')
    root, receipt, links = _signed_p24(rows)
    names = tuple(dict.fromkeys((*se.REF, *endpoints, *(row[k] for row in rows for k in ('low', 'high')))))
    measured = set(endpoints) | {row[k] for row in rows for k in ('low', 'high')}
    involved = [i for i, name in enumerate(names) if name in measured]
    bank = se.s.library()
    products, datasets, micros = [], [], []
    ks = None
    for d, dataset in enumerate(se.DS):
        for meta, fields in _product_fields(dataset, names, bank):
            se.require(np.isfinite(fields['normal'][:, involved]).all(), 'missing normal reference')
            i = len(products)
            folder, prior = sr.product(root, i, receipt['pieces'][i])
            product = _product_metrics(fields, names, anchors)
            signed_within = _compare_product(folder, prior, meta, fields, product, overlaps)
            products.append(product)
            datasets.append(d)
            micros.append((fields['labels'] == 1).sum())
            if dataset == se.K:
                se.require(ks is None and signed_within is not None, 'KSDD2 product order')
                ks = fields, signed_within
    se.require(len(products) == receipt['products'] and ks is not None, 'missing P24 products')
    fields, signed_within = ks
    arrays = {name: np.stack([item[name] for item in products]) for name in products[0]}
    arrays.update(_summarize(arrays, fields, names, anchors, np.asarray(datasets), np.asarray(micros)))
    _audit_anchors(arrays, anchors, rows, overlaps)
    arrays.update(_ks_scopes(fields, names, anchors, rows, arrays['within'][-1], signed_within))
    arrays.update(_replay_groups(rows, links, arrays['replay_stage']))
    return arrays, anchors
