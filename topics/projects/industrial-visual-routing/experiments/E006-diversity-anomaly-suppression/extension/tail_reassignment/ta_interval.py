"""P28c exhaustive interval replay and 16 score-source interventions.

Scenario bit 0 chooses W calibration, bits 1–3 choose W test scores for
normal, micro and other-positive images. Unset bits choose G. Alarm movements
use strict raw thresholds and compare each scenario with scenario 0 (all G).
Image indices are zero based in the signed P28 cohort order of each phase.
"""

from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import dataclass
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'concentration'))
import cp_replay as replay
from cp_replay import DS, REF, TOL, choices, co, cr, hashfile, install, load, p, read, require, run_dir
from cp_run import cd
import cp_reduce as red
from common6 import digest, encode, keyset, put
from statistics6 import calibrate
from thresholds import metrics

DEST = cd.R / 'extension/tail_reassignment/interval'
TABLES = HERE / 'results/interval'
STAMP = '957e9920e3ac2c8c8f64742591c65c51db649ae858b0bf122cb001afe4461463'
REPLAY_STAMP = 'ae63a5020baeaca24929288f3f9c22753bb02f29c95a850457df2df3c02f96c9'
TRAITS = (*co.DESCRIPTION, *co.RANKS)
BLOCKS = ('calibration', 'normal', 'micro', 'other')
COUNT_NAMES = ('both', 'neither', 'gain', 'loss')
BATCH = 32


@dataclass(frozen=True)
class State:
    case: str
    group: str
    cell: str
    row: int
    side: int
    low: str
    high: str
    state: int
    first: int
    last: int
    left: float
    right: float
    threshold: float
    representative: bool
    route: int

    @property
    def key(self):
        return f'{self.case}-{self.state:05d}'


def route_masks(trigger, concentration, threshold, side):
    above = concentration >= threshold[:, None]
    return trigger & np.where(side[:, None] == 0, above, ~above)


def run_values(start, values, line, state, width):
    pos = np.searchsorted(start, line * width + state, side='right') - 1
    require(np.all(pos >= 0), 'invalid run-length lookup')
    return values[pos]


def expected_points(rows, scan, panel, mask_bank):
    """Expand signed better intervals and pull the W/G readings at native states."""
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['cell']].append(row)
    points = []
    expected = {d: defaultdict(list) for d in DS}
    decision = defaultdict(list)
    receipts = {}
    for cell, members in grouped.items():
        directory, receipt, shared, native = red.ab(STAMP, cell, scan['grid'][cell])
        reduced = red.read(cell, panel)
        require(np.array_equal(reduced['axis'], shared), 'P28 reduced axis ' + cell)
        ids, counts = red.support(red.KEYS.index(cell), mask_bank)
        for a, b in cd.CHUNKS:
            selected = [row for row in members if a <= int(row['row']) < b]
            if not selected:
                continue
            _, archive = red.piece(directory, receipt, a, b)
            receipts[f'{cell}/{a:04d}'] = receipt['pieces'][str(a)]
            with archive as f:
                joint_first, joint_values = f['joint_first'], f['joint_values']
                extra_first, extra_values = f['extra_first'], f['extra_values']
                quality = {d: (f[d + '_counts'], f[d + '_rank']) for d in DS}
                levels = {d: (f[d + '_first'], f[d + '_values']) for d in DS}
                originals = f['line'].astype(np.int64) * len(shared) + f['state']
                diagnoses = f['diagnoses']
                failures = {d: f[d + '_failure'] for d in DS[:2]}
                for row in selected:
                    j, side = int(row['row']), red.SIDE.index(row['side'])
                    first, last, rep = (int(row[k]) for k in ('first', 'last', 'state'))
                    require(cd.PAIRS[j] == (row['low'], row['high']) and
                            row['arm'] == f'HF{cd.DIRECTIONS[j] + 1:05d}' and
                            cell == row['gate'] + '-' + row['code'] and
                            last - first + 1 == int(row['states']) and
                            row['better'] == row['full'] == row['raw'] == '1', 'P28 branch identity')
                    bound = choices.interval(shared, first, last)
                    require(bound[:2] == (float(row['left']), float(row['right'])) and
                            first <= rep <= last and np.searchsorted(shared, float(row['t'])) == rep and
                            (row['group'] != 'better' or bound[2:] == (float(row['t']), rep)), 'P28 interval')
                    if row['group'] == 'better':
                        cut = np.asarray([j + side * red.NR, red.IMPROVE, first, last])
                        require(np.sum(np.all(reduced['cuts'] == cut, axis=1)) == 1, 'P28 maximal better interval')
                    require(ids.shape == counts.shape == (2, len(shared)) and
                            int(counts[0, 0]) == int(row['triggered']) and counts[side, rep] == int(row['upper']) and
                            int(row['route']) == int(red.masks.route(np.int32(j), ids[side, rep])), 'P28 route count')
                    state = np.arange(first, last + 1)
                    line = j - a + side * (b - a)
                    gate = 0 if side == 0 else len(shared) - 1
                    for role, index in (('W', state), ('G', np.full(len(state), gate))):
                        joint = run_values(joint_first, joint_values, line, index, len(shared))
                        is_raw = joint[:, 3] == cd.ev.FULL
                        found = np.searchsorted(originals, line * len(shared) + index)
                        require(np.array_equal(is_raw, (np.r_[originals, -1][found] ==
                                line * len(shared) + index)), 'P28 raw state index')
                        diag = np.zeros((len(index), len(co.FILTERS)), bool)
                        diag[is_raw] = diagnoses[found[is_raw]]
                        extra = run_values(extra_first, extra_values, line, index, len(shared))
                        require((role == 'W' and np.all(diag[:, -1] & extra[:, 2] & extra[:, 3])) or
                                (role == 'G' and np.all(is_raw == int(row['base24'])) and
                                 np.all(diag[:, -1] == int(row['base_full']))), 'P28 full and improved intervals')
                        for k, value in (('joint', joint), ('diagnoses', diag), ('extra', extra)):
                            decision[f'{role}_{k}'].append(value)
                        for d in DS:
                            x = np.searchsorted(native[d], shared[index])
                            ct, rank = quality[d]
                            expected[d][f'{role}_readings'].append(np.column_stack((ct[line, x], rank[line, x])))
                            expected[d][f'{role}_levels'].append(run_values(*levels[d], line, x, len(native[d])))
                            if d in failures:
                                fail = np.zeros(len(index), np.uint16)
                                fail[is_raw] = failures[d][found[is_raw]]
                                expected[d][f'{role}_failure'].append(fail)
                    for i in state:
                        lo, hi, threshold, k = choices.interval(shared, i, i)
                        require(k == i, 'P28 state representative')
                        if i == rep:
                            threshold = float(row['t'])
                        route = int(red.masks.route(np.int32(j), ids[side, i]))
                        points.append(State(row['case'], row['group'], cell, j, side, row['low'], row['high'],
                                            int(i), first, last, lo, hi, threshold, i == rep, route))
                    decision['triggered'].append(np.full(len(state), counts[0, 0]))
                    decision['upper'].append(counts[side, state])
    order = sorted(range(len(points)), key=lambda i: (points[i].case, points[i].state))
    def ordered(values):
        return {name: np.concatenate(chunks)[order] for name, chunks in values.items()}
    return [points[i] for i in order], {d: ordered(expected[d]) for d in DS}, ordered(decision), receipts


def load_scope(smoke):
    stamp, replay_stamp = cr.check(), replay.check()
    require((stamp, replay_stamp) == (STAMP, REPLAY_STAMP), 'signed P28 release')
    rows, columns, aliases = choices.inventory(stamp)
    scan = red.check(stamp)
    panel = load(red.BUNDLE / 'accepted.json')
    require(panel['spec'] == red.spec(stamp) and panel['total'][red.IMPROVE] == 638,
            'P28 better census')
    subset = [row for row in rows if row['group'] == 'better' or row['case'] == 'CQ01855']
    require(len(subset) == 14 and subset[-1]['case'] == 'CQ01855' and subset[-1]['group'] == 'grid' and
            float(subset[-1]['t']) == .35 and sum(int(row['states']) for row in subset) == 639, 'P28 interval scope')
    points, expected, decision, scan_parts = expected_points(subset, scan, panel, red.masks.read(stamp))
    require(len(points) == len({p.key for p in points}) == 639 and sum(p.representative for p in points) == 14,
            'P28 state census')
    if smoke:
        take = [i for i, pt in enumerate(points) if pt.representative or
                (pt.case == 'CQ01843' and pt.state in (pt.first, pt.last))]
        points = [points[i] for i in take]
        expected = {d: {k: v[take] for k, v in a.items()} for d, a in expected.items()}
        decision = {k: v[take] for k, v in decision.items()}
    lookup = {row['case']: i for i, row in enumerate(rows)}
    names = tuple(row['arm'] for row in columns)
    require(names[:len(REF)] == REF and len(set(names)) == len(names), 'P28 control order')
    alias = {k: [names.index(aliases[lookup[pt.case]][k]) for pt in points if pt.representative] for k in ('W', 'G')}
    bank = choices.BANK / 'mask.npz'
    with np.load(bank, allow_pickle=False) as f:
        stops = np.r_[0, f['stops']]
        selected = f['selected'][[lookup[pt.case] for pt in points if pt.representative]]
    recorded = {ph: selected[:, stops[i]:stops[i+1]] for i, ph in enumerate(red.masks.ORDER)}
    return points, expected, decision, names, alias, recorded, scan_parts


def cutpoints(cal):
    size = cal.shape[1]
    order = (95 * size + 99) // 100 - 1
    cuts = np.partition(cal, order, axis=1)[:, order]
    counts = np.column_stack(((cal < cuts[:, None]).sum(1), (cal == cuts[:, None]).sum(1),
                              (cal > cuts[:, None]).sum(1)))
    require(np.all((counts[:, 0] <= order) & (counts[:, :2].sum(1) > order) &
                   (counts[:, 2] <= size // 20)), 'strict 95th percentile')
    return cuts, counts


def reading(test, cutoff, labels, rounded=None, ranks=None):
    """One-column-set P28 measurements with product-level 5% interpolated counts."""
    if rounded is None:
        rounded = p.merge(test)
    merged = p.merge(cutoff)
    alert = test > cutoff[:, None]
    strict = rounded > merged[:, None]
    inclusive = rounded >= merged[:, None]
    require(np.array_equal(strict, test > cutoff[:, None] + 1.e-6) and
            np.array_equal(inclusive, test > cutoff[:, None] - 1.e-6), 'P28 rounding boundaries')
    if ranks is None:
        raw = metrics(test, cutoff, labels)
        m = metrics(rounded, merged, labels)
        ranks = np.column_stack((raw[:, 3:], m[:, 3:]))
    counts = np.column_stack([a[:, mask].sum(1) for a, mask in
                              ((alert, labels == 1), (alert, labels == 0), (alert, labels > 0),
                               (inclusive, labels == 1), (inclusive, labels == 0),
                               (strict, labels == 1), (strict, labels == 0))])
    ties = np.column_stack([(test[:, labels == k] == cutoff[:, None]).sum(1) for k in range(3)])
    return np.column_stack((counts, ranks)), alert, ties


def product_cross(g_cal, w_cal, g_test, w_test, labels):
    """Replay both independently fitted cutoffs for each of the eight test mixes."""
    size = len(g_cal)
    g_cut, g_ref = cutpoints(g_cal)
    w_cut, w_ref = cutpoints(w_cal)
    values = np.empty((size, 16, len(TRAITS)))
    alerts = np.empty((size, 16, len(labels)), bool)
    ties = np.empty((size, 16, 3), np.int32)
    for scenario in range(0, 16, 2):
        test = np.where((scenario & (2 << labels)) > 0, w_test, g_test)
        rounded = p.merge(test)
        for side, cutoff in enumerate((g_cut, w_cut)):
            idx = scenario + side
            ranks = values[:, scenario, 7:] if side else None
            values[:, idx], alerts[:, idx], ties[:, idx] = reading(test, cutoff, labels, rounded, ranks)
    return values, alerts, ties, np.column_stack((g_cut, w_cut)), np.stack((g_ref, w_ref), axis=1)


def combine(product, micro, factor=False):
    """Macro AUROC/AP, pooled interpolated micro hits divided by micro count."""
    n = product.shape[2 if factor else 1]
    total = product.sum(axis=2 if factor else 1)
    total[..., [7, 8, 10, 11]] /= n
    total[..., [9, 12]] /= micro
    return total


def indices(change):
    row = change.reshape(-1, change.shape[-1])
    offsets = np.r_[0, np.cumsum(row.sum(1), dtype=np.int64)]
    return offsets, np.nonzero(row)[1].astype(np.int32)


def transitions(alerts, products, labels):
    baseline = alerts[:, :1]
    gain, loss = alerts & ~baseline, ~alerts & baseline
    g_ptr, g_ids = indices(gain)
    l_ptr, l_ids = indices(loss)
    both, neither = alerts & baseline, ~alerts & ~baseline
    movements = np.stack([np.stack([
        np.stack([a[..., take[labels[take] == k]].sum(-1) for a in (both, neither, gain, loss)], axis=-1)
        for k in range(3)], axis=-2) for take in products], axis=2).astype(np.int32)
    denom = np.array([np.bincount(labels[take], minlength=3) for take in products])
    require(np.all(movements.sum(-1) == denom) and not movements[:, 0, ..., 2:].any(), 'alarm transition totals')
    return movements, g_ptr, g_ids, l_ptr, l_ids


def arrays_equal(v, ref, detail):
    require(np.array_equal(v, ref), detail)


def readings_equal(v, ref, detail):
    require(np.array_equal(v[..., :7], ref[..., :7]) and
            np.allclose(v[..., 7:], ref[..., 7:], atol=TOL, rtol=0), detail)


def exact_ap(test, labels, controls, observed, reference, merged):
    estimate = observed[:, 11 if merged else 8]
    ref = reference[:, 11 if merged else 8]
    bits = cd.ev.masks(ref, 'gt')(estimate)
    close = np.any(np.abs(estimate[:, None] - ref) <= cd.ev.EPS, axis=1)
    if close.any():
        positive = labels > 0
        span = math.lcm(*range(1, len(labels) + 1))
        weights = [0] + [span // i for i in range(1, len(labels) + 1)]
        base = p.merge(controls) if merged else controls
        nums = [cd.ev.num(v, positive, weights) for v in base]
        for j in np.flatnonzero(close):
            v = p.merge(test[j]) if merged else test[j]
            num = cd.ev.num(v, positive, weights)
            require(abs(num / (span * int(positive.sum())) - estimate[j]) <= cd.ev.EPS, 'KSDD2 rational AP')
            bits[j] = sum(1 << k for k, ref_num in enumerate(nums) if num > ref_num)
    return bits


def compare_controls(d, observed, product, tests, labels, control, controls_product, controls_test):
    if d == cd.K:
        levels = np.column_stack([exact_ap(tests, labels, controls_test, observed, control, merged)
                                  for merged in (False, True)])
        raw = levels[:, 0]
        omit = np.ones((len(observed), 0), bool)
        spare = iso = adverse = np.ones(len(observed), bool)
    else:
        reference = dict(alarm=control[:, [0, 1, 5, 6, 3, 4]].reshape(len(REF), 3, 2).transpose(1, 2, 0),
                         auc=control[:, [7, 10]].T)
        q = observed[:, None]
        levels = p.levels(reference, q[:, :, :7], q[:, :, 7:10], q[:, :, 10:])[:, 0]
        raw = levels[:, 0] & levels[:, 3]
        best_micro = reference['alarm'][:, 0].max(axis=1)
        best_fp = reference['alarm'][:, 1].min(axis=1)
        spare = np.all((observed[:, [0, 5, 3]] > best_micro + 1) &
                       (observed[:, [1, 6, 4]] < best_fp), axis=1)
        adverse = (observed[:, 5] > best_micro.max()) & (observed[:, 4] <= best_fp.min())
        iso = observed[:, 9] > control[:, 9].max()
        count = product.shape[1]
        current = product[:, :, [0, 1, 7]]
        reference = controls_product[:, :, [0, 1, 7]]
        limits = reference.sum(axis=1, keepdims=True) - reference
        limits[:, :, 2] /= count - 1
        values = current.sum(axis=1, keepdims=True) - current
        values[:, :, 2] /= count - 1
        held = np.stack((values[:, :, 0] - limits[:, :, 0].max(axis=0),
                         limits[:, :, 1].min(axis=0) - values[:, :, 1],
                         values[:, :, 2] - limits[:, :, 2].max(axis=0)), axis=-1)
        omit = red.pr.rs.ok(held)
    return dict(levels=levels, packed=p.pack(levels[:, None], d)[:, :, 0].T, raw=raw, spare=spare,
                adverse=adverse, iso=iso, omit=omit)


def signed_readout(d, names, alias, cal_ids, test_ids):
    root = run_dir(replay.source(d))
    path = root / 'readout.npz'
    meta = load(root / 'accepted.json')
    require(meta['stamp'] == REPLAY_STAMP and meta['run'] == root.name and meta['dataset'] == d and
            meta['config'] == hashfile(root / 'config.json') and meta['archive'] == hashfile(path) and
            meta['columns'] == list(names) and meta['cal'] == keyset(cal_ids) and
            meta['test'] == keyset(test_ids), 'P28 signed replay ' + d)
    take = np.r_[np.arange(len(REF)), alias['G'], alias['W']]
    with np.load(path, allow_pickle=False) as f:
        result = dict(cal=f['cal'][:, take].T, test=f['test'][:, take].T, labels=f['labels'],
                      cuts=f['cuts'][:, take].T, quality=f['quality'][take],
                      product=f['products'][:, :, take].transpose(2, 0, 1),
                      raw=f['raw'][take], full=f['full'][take])
    return result, meta['products'], hashfile(root / 'accepted.json')


def phase(d, ph, evidence, points, recorded):
    q, _, answers = read(d, ph)
    prefix = f'{ph}-{d}'
    trigger = evidence[f'{prefix}-trigger']
    concentration = evidence[f'{prefix}-values']
    require(trigger.shape == (len(cd.GATES), len(q)) and trigger.dtype == np.bool_ and
            concentration.shape == (len(q), len(cd.cm.NAMES)) and concentration.dtype == np.float64 and
            np.isfinite(concentration).all() and np.all((concentration >= 0) & (concentration <= 1)),
            'P28 input axes ' + prefix)
    h = trigger[[cd.NAMES.index(pt.cell.split('-')[0]) for pt in points]]
    c = concentration[:, [cd.cm.NAMES.index(pt.cell.split('-')[1]) for pt in points]].T
    selected = route_masks(h, c, np.array([pt.threshold for pt in points]), np.array([pt.side for pt in points]))
    arrays_equal(selected[[pt.representative for pt in points]], recorded[ph, d], 'P28 signed midpoint mask ' + prefix)
    lo = np.stack([answers[k] for k in dict.fromkeys(pt.low for pt in points)])
    hi = np.stack([answers[k] for k in dict.fromkeys(pt.high for pt in points)])
    low = {k: j for j, k in enumerate(dict.fromkeys(pt.low for pt in points))}
    high = {k: j for j, k in enumerate(dict.fromkeys(pt.high for pt in points))}
    a, b = lo[[low[pt.low] for pt in points]], hi[[high[pt.high] for pt in points]]
    controls = np.stack([answers[k] for k in REF])
    for label, value in (('L', lo), ('U', hi), ('controls', controls)):
        p.resolution(value, f'{prefix} {label}')
    return q, controls, np.where(h, b, a), np.where(selected, b, a), h, selected


def write_array(path, arrays, verify, smoke):
    if verify:
        with np.load(path, allow_pickle=False) as f:
            require(set(f.files) == set(arrays), 'array names ' + str(path))
            for k, a in arrays.items():
                b = f[k]
                require(a.dtype == b.dtype and np.array_equal(a, b), f'{path} array {k}')
        return hashfile(path)
    if smoke:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **arrays)
        return hashfile(path)
    return p.compress(path, arrays, False)


def write_json(path, payload, verify, smoke):
    if verify or path.exists():
        require(encode(load(path)) == encode(payload), 'manifest mismatch ' + str(path))
    elif smoke:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(encode(payload) + b'\n')
    else:
        put(path, payload)
    return hashfile(path)


def control_reference(d, cats, cal_ids, test_ids, cal, test, ci, qi, labels, prior):
    actual = calibrate(d, cal_ids, cal.T, arm_ids=REF)
    cuts = np.array([[actual.cuts[k][name] for k in cats] for name in REF])
    output = []
    for j, (c, t) in enumerate(zip(ci, qi, strict=True)):
        threshold, _ = cutpoints(cal[:, c])
        arrays_equal(threshold, cuts[:, j], 'E006 control cutoff')
        output.append(reading(test[:, t], threshold, labels[t])[0])
    product = np.stack(output, axis=1)
    combined = combine(product, int((labels == 1).sum()))
    n = len(REF)
    for name, value in (('cal', cal), ('test', test), ('cuts', cuts)):
        arrays_equal(value, prior[name][:n], 'P28 24 control ' + name)
    readings_equal(combined, prior['quality'][:n], 'P28 24 readings ' + d)
    require(not actual.missing and set(actual.cuts) == set(cats), 'E006 control coverage')
    return combined, product, cuts


def batch_metrics(d, cats, ci, qi, labels, cal, test, controls, expected):
    gc, wc, gt, wt = *cal, *test
    alert = np.empty((len(gc), 16, len(labels)), bool)
    pieces = []
    for c, t in zip(ci, qi, strict=True):
        values, alarms, *meta = product_cross(gc[:, c], wc[:, c], gt[:, t], wt[:, t], labels[t])
        alert[:, :, t] = alarms
        pieces.append((values, *meta))
    product, ties, cuts, ref = [np.stack(a, axis=2) for a in zip(*pieces, strict=True)]
    total = combine(product, int((labels == 1).sum()), factor=True)
    movements, g_ptr, g_ids, l_ptr, l_ids = transitions(alert, qi, labels)
    delta = total[:, :, [1, 0, 2]] - total[:, :1, [1, 0, 2]]
    delta[..., 2] -= delta[..., 1]
    arrays_equal(movements[..., 2].sum(2) - movements[..., 3].sum(2), delta,
                 'alarm changes agree with normal/micro/other totals ' + d)
    checks = {}
    for role, scenario, x in (('G', 0, gt), ('W', 15, wt)):
        observations = total[:, scenario]
        readings_equal(observations, expected[f'{role}_readings'], 'P28 state metrics ' + d + ' ' + role)
        result = compare_controls(d, observations, product[:, scenario], x, labels, *controls)
        arrays_equal(result['levels'], expected[f'{role}_levels'], 'P28 state control bits ' + d + ' ' + role)
        if d != cd.K:
            raw = result['raw'] == cd.ev.FULL
            fail = np.sum((~result['omit']).astype(np.uint16) << np.arange(len(cats), dtype=np.uint16),
                          axis=1, dtype=np.uint16)
            audit = expected[f'{role}_audit']
            require(raw[audit].all(), 'P28 joint success implies local raw success')
            arrays_equal(fail[audit], expected[f'{role}_failure'][audit], 'P28 omit-product bits ' + d + ' ' + role)
        checks[role] = result
    g, w = total[:, 0], total[:, 15]
    improve = (w[:, 8] > g[:, 8] + TOL if d == cd.K else
               (w[:, 0] > g[:, 0]) & (w[:, 1] <= g[:, 1]) & (w[:, 7] >= g[:, 7] - TOL))
    payload = dict(library=total, product=product, test_ties=ties, cuts=cuts, calibration_ranks=ref,
                   test_alarms=np.packbits(alert, axis=-1, bitorder='little'), movements=movements,
                   rescue_offsets=g_ptr, rescue_indices=g_ids, lost_offsets=l_ptr, lost_indices=l_ids,
                   cal_G=gc, cal_W=wc, test_G=gt, test_W=wt, improve=improve)
    return payload, checks


def library(d, scope, root, table, verify, smoke):
    points, expectations, decision, names, aliases, recorded, _ = scope
    run = run_dir(cd.TAG)
    stamp = load(run / 'inputs.json')
    path = run / 'inputs.npz'
    require(stamp['stamp'] == STAMP and stamp['run'] == run.name and stamp['config'] == hashfile(run / 'config.json')
            and stamp['indicators'] == hashfile(path), 'signed P28 indicators')
    with np.load(path, allow_pickle=False) as f:
        cal, test = (phase(d, ph, f, points, recorded) for ph in ('cal', 'test'))
    cs, c24, cg, cw, ch, cm = cal
    ts, t24, tg, tw, th, tm = test
    for ph, rows in (('cal', cs), ('test', ts)):
        require(stamp['order'][f'{ph}-{d}'] == keyset(rows), 'P28 exact endpoint order')
    require(not any(v['gold'] for v in cs) and {v['id'] for v in cs}.isdisjoint(v['id'] for v in ts) and
            {v['group_id'] for v in cs}.isdisjoint(v['group_id'] for v in ts), 'E006 split isolation')
    prior, cats, source = signed_readout(d, names, aliases, cs, ts)
    labels = np.array([0 if not v['gold'] else 1 if v.get('micro', False) else 2 for v in ts], np.int8)
    arrays_equal(labels, prior['labels'], 'P28 test severity')
    require((labels == 1).sum() == cd.hf.DEN[d] and cats == sorted({v['category'] for v in cs}) ==
            sorted({v['category'] for v in ts}), 'P28 product and micro inventory')
    cal_cat = np.array([cats.index(v['category']) for v in cs], np.int16)
    test_cat = np.array([cats.index(v['category']) for v in ts], np.int16)
    ci = [np.flatnonzero(cal_cat == j) for j in range(len(cats))]
    qi = [np.flatnonzero(test_cat == j) for j in range(len(cats))]
    control, controls_product, c24_cuts = control_reference(d, cats, cs, ts, c24, t24, ci, qi, labels, prior)
    reps = np.flatnonzero([pt.representative for pt in points])
    signed = dict(G=slice(len(REF), len(REF) + len(reps)), W=slice(len(REF) + len(reps), None))
    for role, a, b in (('G', cg, tg), ('W', cw, tw)):
        arrays_equal(a[reps], prior['cal'][signed[role]], f'{d} midpoint {role} cal scores')
        arrays_equal(b[reps], prior['test'][signed[role]], f'{d} midpoint {role} test scores')
    fixed = dict(control_names=np.asarray(REF), control_readings=control, control_product=controls_product,
                 control_cuts=c24_cuts, products=np.asarray(cats), labels=labels, cal_product=cal_cat,
                 test_product=test_cat, cal_ids=np.array([r['id'] for r in cs]), test_ids=np.array([r['id'] for r in ts]),
                 cal_groups=np.array([r['group_id'] for r in cs]), test_groups=np.array([r['group_id'] for r in ts]))
    files = {'cohort.npz': write_array(root / 'cohort.npz', fixed, verify, smoke)}
    decisions = defaultdict(list)
    detail, product_detail = [], []
    for start in range(0, len(points), BATCH):
        batch = slice(start, min(start + BATCH, len(points)))
        expected = {k: v[batch] for k, v in expectations[d].items()}
        expected.update({f'{role}_audit': decision[f'{role}_diagnoses'][batch, 0] for role in ('G', 'W')})
        result, checks = batch_metrics(d, cats, ci, qi, labels, (cg[batch], cw[batch]),
                                       (tg[batch], tw[batch]), (control, controls_product, t24), expected)
        rel = np.flatnonzero((reps >= batch.start) & (reps < batch.stop))
        for role, scenario, arm in (('G', 0, 0), ('W', 15, 1)):
            ref = signed[role]
            local = reps[rel] - batch.start
            readings_equal(result['library'][local, scenario], prior['quality'][ref][rel], d + ' midpoint ' + role)
            arrays_equal(result['cuts'][local, arm], prior['cuts'][ref][rel], d + ' midpoint cutoff ' + role)
            measured = result['product'][local, scenario][:, :, [0, 1, 2, 9, 7, 8]]
            historical = prior['product'][ref][rel][:, :, [0, 1, 2, 3, 5, 6]]
            require(np.array_equal(measured[..., :3], historical[..., :3]) and
                    np.allclose(measured[..., 3:], historical[..., 3:], atol=TOL, rtol=0),
                    d + ' P28 midpoint product readout ' + role)
            qc = checks[role]
            for k, a in qc.items():
                result[f'{role}_{k}'] = a
                decisions[f'{role}_{k}'].append(a)
            raw = qc['raw'] == cd.ev.FULL
            full = (qc['packed'][:, -1] == p.ALL) & qc['spare'] & qc['iso'] & qc['omit'].all(axis=1)
            arrays_equal(raw[local], prior['raw'][ref][rel], d + ' midpoint raw control pass ' + role)
            arrays_equal(full[local], prior['full'][ref][rel], d + ' midpoint full control pass ' + role)
        for a, b, name in ((ch, th, 'H'), (cm, tm, 'W')):
            result[name + '_cal_mask'] = np.packbits(a[batch], axis=1, bitorder='little')
            result[name + '_test_mask'] = np.packbits(b[batch], axis=1, bitorder='little')
        selections = points[batch]
        result['states'] = np.array([pt.key for pt in selections])
        result['threshold'] = np.array([pt.threshold for pt in selections])
        file = f'{start:04d}.npz'
        files[file] = write_array(root / file, result, verify, smoke)
        decisions['improve'].append(result['improve'])
        for i, pt in enumerate(selections):
            for j, reading_ in enumerate(result['library'][i]):
                detail.append(dict(state=pt.key, scenario=j, **dict(zip(TRAITS, reading_, strict=True))))
            for k, category in enumerate(cats):
                for label, kind in enumerate(BLOCKS[1:]):
                    both, neither, gain, loss = result['movements'][i, 15, k, label]
                    product_detail.append(dict(state=pt.key, product=category, stratum=kind,
                                               both=both, neither=neither, gain=gain, loss=loss,
                                               net=gain-loss, direction=int(np.sign(gain-loss))))
    tab = {'scenario_readings': cd.checked_csv(table / 'scenario_readings.csv', detail, verify),
           'W_vs_G_alarms': cd.checked_csv(table / 'W_vs_G_alarms.csv', product_detail, verify)}
    files = dict(source=source, input_orders={'cal': keyset(cs), 'test': keyset(ts)}, files=files, tables=tab)
    summary = {k: np.concatenate(v) for k, v in decisions.items()}
    print(d, 'verified' if verify else 'calculated', len(points), 'states', flush=True)
    return summary, np.stack((ch.sum(1) + th.sum(1), cm.sum(1) + tm.sum(1))), files


def verify_joint(all_libraries, decision):
    gains = np.logical_and.reduce([v['improve'] for v in all_libraries])
    out = dict(improve=gains)
    for role in ('G', 'W'):
        packed = np.bitwise_and.reduce([v[f'{role}_packed'] for v in all_libraries])
        bits = np.bitwise_and.reduce([v[f'{role}_raw'] for v in all_libraries])
        joint = np.column_stack((packed, bits))
        arrays_equal(joint, decision[f'{role}_joint'], 'P28 all-library 12 scenario bits and raw comparisons ' + role)
        raw = bits == cd.ev.FULL
        merged = packed[:, -1] == p.ALL
        spare = merged & np.logical_and.reduce([v[f'{role}_spare'] for v in all_libraries])
        adverse = np.logical_and.reduce([v[f'{role}_adverse'] for v in all_libraries])
        iso = np.logical_and.reduce([v[f'{role}_iso'] for v in all_libraries])
        omit = np.logical_and.reduce([v[f'{role}_omit'].all(1) for v in all_libraries])
        full = spare & iso & omit
        diag = np.column_stack((raw, merged, spare, iso, omit, adverse, merged & iso, spare & iso,
                                merged & omit, spare & omit, merged & iso & omit, full)) & raw[:, None]
        arrays_equal(diag, decision[f'{role}_diagnoses'], 'P28 all-library diagnoses ' + role)
        out.update({f'{role}_raw': raw, f'{role}_full': full, f'{role}_readings': packed, f'{role}_diagnoses': diag})
    new = out['W_full'] & ~out['G_full']
    extra = np.column_stack((out['W_raw'] & ~out['G_raw'], new, gains, out['W_full'] & gains))
    arrays_equal(extra, decision['W_extra'], 'P28 new and improved states')
    require(np.all(out['W_full'] & gains), 'every selected P28 state passes full and improves G')
    return out


def state_rows(points, actual, verified):
    for i, pt in enumerate(points):
        yield dict(id=pt.key, case=pt.case, group=pt.group, cell=pt.cell, row=pt.row, side=red.SIDE[pt.side],
                   low=pt.low, high=pt.high, state=pt.state, first=pt.first, last=pt.last,
                   left=str(pt.left), right=str(pt.right), u=str(pt.threshold), representative=int(pt.representative),
                   route=pt.route, triggered=actual[0, i], upper=actual[1, i],
                   W_raw=int(verified['W_raw'][i]), W_full=int(verified['W_full'][i]),
                   G_raw=int(verified['G_raw'][i]), G_full=int(verified['G_full'][i]),
                   improve_G=int(verified['improve'][i]))


def process(scope, root, tables, verify, smoke):
    points, _, decision, _, _, _, scan_parts = scope
    results = [library(d, scope, root / d, tables / d, verify, smoke) for d in DS]
    libraries, counts, proof = tuple(zip(*results, strict=True))
    actual = np.sum(counts, axis=0)
    arrays_equal(actual, np.stack((decision['triggered'], decision['upper'])), 'P28 global gate counts')
    verified = verify_joint(libraries, decision)
    states = cd.checked_csv(tables / 'states.csv', list(state_rows(points, actual, verified)), verify)
    scenario_rows = [dict(scenario=s, **{k: 'W' if s & (1 << j) else 'G' for j, k in enumerate(BLOCKS)})
                     for s in range(16)]
    scenarios = cd.checked_csv(tables / 'scenarios.csv', scenario_rows, verify)
    archived = {'scan_' + name: value for name, value in decision.items()}
    joint = write_array(root / 'states.npz', dict(**verified, **archived, state=np.array([pt.key for pt in points])),
                        verify, smoke)
    files = ('ta_interval.py', 'test_ta_interval.py', '../concentration/cp_replay.py', '../concentration/cp_reduce.py',
             '../concentration/cp_run.py', '../gate_precision/precision.py', '../transmission/thresholds.py',
             '../../statistics6.py')
    axes = dict(blocks=list(BLOCKS), traits=list(TRAITS), product_count_5pct=['micro05', 'rounded_micro05'],
                library_recall_5pct=['micro05', 'rounded_micro05'], labels=list(BLOCKS[1:]),
                movements=list(COUNT_NAMES), calibration_ranks=['below', 'equal', 'above'],
                cutoff_source=['G', 'W'], image_index='zero based signed phase order', bitorder='little',
                rescue_loss_spans='CSR offsets in flattened state-major, scenario-minor order',
                alarm_reference_scenario=0, diagnoses=list(co.FILTERS))
    meta = dict(P28=STAMP, P28_replay=REPLAY_STAMP, inputs=hashfile(run_dir(cd.TAG) / 'accepted.json'),
                replay_inventory=hashfile(choices.BANK / 'accepted.json'), source_shards=scan_parts,
                script_files={k: hashfile(HERE / k) for k in files}, axes=axes, library_order=list(DS),
                libraries=dict(zip(DS, proof, strict=True)), joint=joint, state_table=states, scenario_table=scenarios,
                states=len(points), representative_states=sum(bool(pt.representative) for pt in points),
                witness='CQ01855', rows_per_archive=BATCH, smoke=smoke)
    fingerprint = write_json(root / 'accepted.json', dict(**meta, sha256=digest(meta)), verify, smoke)
    print('P28c interval', len(points), 'states', fingerprint, flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--verify', action='store_true', help='recompute and compare every array and CSV')
    group.add_argument('--smoke', action='store_true', help='replay a small real subset and verify in /tmp')
    opts = parser.parse_args()
    install()
    scope = load_scope(opts.smoke)
    if opts.smoke:
        with TemporaryDirectory(prefix='e006-ta-interval-', dir='/tmp') as temporary:
            root = Path(temporary)
            process(scope, root / 'arrays', root / 'tables', False, True)
            process(scope, root / 'arrays', root / 'tables', True, True)
    else:
        process(scope, DEST, TABLES, opts.verify, False)


if __name__ == '__main__':
    main()
