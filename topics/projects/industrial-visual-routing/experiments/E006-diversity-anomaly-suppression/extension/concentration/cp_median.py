"""P28 frozen per-product normal-reference median control, using CPU score replay."""

from argparse import ArgumentParser
import fcntl
from itertools import islice
import multiprocessing as mp
import os

import numpy as np

import cp_data as cd
import cp_masks as masks
import cp_reduce as reduced
import cp_run as cr
from analysis6 import tabulate
from common6 import encode, put, sha
from cp_data import DS, V, M, K, p, ev, hf, co, pr, REF, TOL, require, hashfile, load

DEST = cd.ROOT / 'normal_median'
TABLES = cd.OUT / 'normal_median'
PANELS = (*cr.cc.PANEL, 'worse_H', 'same_H', 'mixed_H', 'lost24', 'lost_full')
RAW = PANELS.index('raw')
FULL = PANELS.index('spare_iso_omit')
NR = len(cd.PAIRS)
SIZE = 128
TRAITS = (*co.DESCRIPTION, *co.RANKS)
LEFT, RIGHT = cd.COLUMNS.T
CP15 = cd.cm.NAMES.index('CP15')
CTX = None


def select(gates, values, reference):
    """True is U, false is L. Equality belongs to the concentrated side."""
    above = values >= reference
    return np.stack((gates & above, gates & ~above))


def frozen_inputs(stamp):
    root = cd.run_dir(cd.TAG)
    receipt = reduced.check(stamp)
    inputs = load(root / 'inputs.json')
    path = root / 'inputs.npz'
    require(inputs['stamp'] == stamp and inputs['run'] == root.name
            and inputs['indicators'] == hashfile(path)
            and inputs['config'] == hashfile(root / 'config.json')
            and all(hashfile(cd.OUT / (k + '.csv')) == v['sha256']
                    for k, v in inputs['tables'].items()), 'sealed P28 inputs')
    require(tuple(row['gate'] for row in cd.csv_rows(cd.OUT / 'gates.csv')) == cd.NAMES
            and tuple(row['code'] for row in cd.csv_rows(cd.OUT / 'signals.csv')) == cd.cm.NAMES,
            'sealed H and CP axes')
    order = cd.csv_rows(cd.OUT / 'directions.csv')
    require([(row['low'], row['high'], int(row['index'])) for row in order]
            == [(a, b, idx) for (a, b), idx in zip(cd.PAIRS, cd.DIRECTIONS, strict=True)],
            'row identity')
    gate, raw, medians, slices, products = [], [], [], {}, {}
    product_median = {}
    offset = 0
    sources = {(row['phase'], row['dataset'], row['category']): row
               for row in cd.csv_rows(cd.OUT / 'sources.csv')}
    with np.load(path, allow_pickle=False) as bank:
        for ph, d in masks.ORDER:
            refs, cohort = cd.cohort(d, ph)
            prefix = f'{ph}-{d}'
            x, m, h = (bank[f'{prefix}-{k}'] for k in ('values', 'median', 'trigger'))
            n = len(cohort)
            require(inputs['order'][prefix] == cd.keyset(cohort)
                    and x.shape == m.shape == (n, len(cd.cm.NAMES))
                    and x.dtype == m.dtype == np.float64
                    and np.isfinite(x).all() and np.isfinite(m).all()
                    and np.all((x >= 0) & (x <= 1)) and np.all((m >= 0) & (m <= 1))
                    and h.shape == (len(cd.GATES), n) and h.dtype == np.bool_
                    and h[-1].all(), 'image order and feature range ' + prefix)
            require(ph != 'cal' or all(not row['gold'] for row in cohort), 'calibration normals')
            for cat in sorted(refs):
                row = sources[ph, d, cat]
                support = bank[f'{d}-{cat}-support']
                take = np.flatnonzero([r['category'] == cat for r in cohort])
                require(cd.keyset(refs[cat]) == row['normal_order']
                        and cd.keyset([cohort[j] for j in take]) == row['query_order']
                        and int(row['images']) == len(take)
                        and {r['group_id'] for r in refs[cat]}.isdisjoint(
                            cohort[j]['group_id'] for j in take)
                        and support.shape == (len(refs[cat]), len(cd.cm.NAMES))
                        and len(support) == int(row['normal'])
                        and support.dtype == np.float64 and np.isfinite(support).all()
                        and sha(support.tobytes()) == row['reference'], 'normal support ' + cat)
                middle = np.median(support, axis=0)
                require(np.array_equal(m[take], np.broadcast_to(middle, (len(take), len(middle)))),
                        'sealed median ' + cat)
                require(np.array_equal(product_median.setdefault((d, cat), middle), middle),
                        'same normal reference across phases ' + cat)
                products[ph, d, cat] = take
            gate.append(h)
            raw.append(x)
            medians.append(m)
            slices[ph, d] = slice(offset, offset + n)
            offset += n
    require(offset == masks.N, 'P28 image inventory')
    return receipt, hashfile(path), np.concatenate(gate, 1), np.vstack(raw), np.vstack(medians), slices, products, product_median


def route_axes(stamp, h, value, med, slices):
    """Build label-free routes and check the old scalar-grid support and endpoints."""
    bank = masks.read(stamp)
    rows = cd.csv_rows(cd.OUT / 'masks.csv')
    require(tuple(row['key'] for row in rows) == reduced.KEYS, 'P28 mask order')
    pick = np.empty((*masks.DIMS, 2, masks.N), bool)
    phase = np.empty((*masks.DIMS, 2, len(slices)), np.int32)
    equality = np.empty((*masks.DIMS, len(slices)), np.int32)
    packed_h = np.packbits(h, axis=-1, bitorder='little')
    for flat, (i, j) in enumerate(np.ndindex(masks.DIMS)):
        row = rows[flat]
        axis = np.r_[np.unique(value[h[i], j]), np.inf]
        ids, count = reduced.support(flat, bank)
        n = int(h[i].sum())
        require(len(axis) == ids.shape[-1] == int(row['length'])
                and len(axis) == bank['sizes'][i, j]
                and int(row['trigger']) == n
                and sha(axis.astype('<f8', copy=False).tobytes()) == row['axis_sha256']
                and ids[0, 0] == ids[1, -1] == bank['original'][i] == int(row['arm0'])
                and ids[0, -1] == ids[1, 0] == (bank['original'][-1] ^ 1)
                and np.array_equal(count[:, (0, -1)], [[n, 0], [0, n]]), 'P28 scalar axis support')
        pick[i, j] = select(h[i], value[:, j], med[:, j])
        require(np.array_equal(pick[i, j, 0] | pick[i, j, 1], h[i])
                and not np.any(pick[i, j, 0] & pick[i, j, 1]), 'exact side complement')
        for k, loc in enumerate(slices.values()):
            phase[i, j, :, k] = pick[i, j, :, loc].sum(1)
            equality[i, j, k] = (h[i, loc] & (value[loc, j] == med[loc, j])).sum()
    packed = np.packbits(pick, axis=-1, bitorder='little')
    require(np.array_equal(packed[:, :, 0] ^ packed[:, :, 1],
                           np.broadcast_to(packed_h[:, None], packed[:, :, 0].shape)), 'packed routes')
    return pick, packed, packed_h, phase, equality


def ranked(positive, negative, micro):
    """Descending tied blocks. The leading dimension enumerates routed scores."""
    pc, nc = positive.cumsum(1), negative.cumsum(1)
    n, total = nc[:, -1], pc[:, -1]
    auc2 = (positive * (2 * (n[:, None] - nc) + negative)).sum(1)
    precision = np.divide(pc, pc + nc, out=np.zeros(pc.shape, np.float64), where=(pc + nc) != 0)
    ap = (positive * precision).sum(1) / total
    boundary = (np.arange(len(n)), (nc > n[:, None] // 20).argmax(1))
    m_before = micro.cumsum(1)[boundary] - micro[boundary]
    f_before = nc[boundary] - negative[boundary]
    at5 = m_before + (.05 * n - f_before) / negative[boundary] * micro[boundary]
    return np.column_stack((auc2 / (2. * n * total), ap, at5))


def rank_scores(scores, label, bins=None):
    """Use bounded histograms for compact alphabets, otherwise sort each selected row."""
    rows, n = scores.shape
    if bins is None:
        indices = np.argsort(-scores, axis=1, kind='stable')
        ordered = np.take_along_axis(scores, indices, axis=1)
        start = np.column_stack((np.ones(rows, bool), ordered[:, 1:] != ordered[:, :-1]))
        group = np.cumsum(start, axis=1) - 1
        labels = label[indices]
        bins = n
    else:
        group = scores
        labels = np.broadcast_to(label, scores.shape)
    group = group + np.arange(rows)[:, None] * bins
    hist = [np.bincount(group[mask], minlength=rows * bins).reshape(rows, bins)
            for mask in (labels > 0, labels == 0, labels == 1)]
    return ranked(*hist)


def read_product(cal, test, labels, compact, merged, cal_gate, test_gate, lo, hi):
    cal_score = np.where(cal_gate, cal[hi], cal[lo])
    test_score = np.where(test_gate, test[hi], test[lo])
    order = (95 * cal_score.shape[1] + 99) // 100 - 1
    cut = np.partition(cal_score, order, axis=1)[:, order]
    merged_cut = p.merge(cut)
    rounded = np.where(test_gate, merged[0][hi], merged[0][lo])
    rounded_values = merged[1][rounded]
    exact = test_score > cut[:, None]
    inclusive = rounded_values >= merged_cut[:, None]
    strict = rounded_values > merged_cut[:, None]
    require(np.array_equal(inclusive, test_score > (cut[:, None] - 1.e-6))
            and np.array_equal(strict, test_score > (cut[:, None] + 1.e-6)),
            'merged cutoff order and sides')
    all_counts = np.column_stack([alarm[:, labels == target].sum(1) if target != 2
                                  else alarm[:, labels > 0].sum(1)
                                  for alarm, target in ((exact, 1), (exact, 0), (exact, 2),
                                                        (inclusive, 1), (inclusive, 0),
                                                        (strict, 1), (strict, 0))])
    if compact is None:
        raw_rank = rank_scores(test_score, labels)
    else:
        raw_ids, bins = compact
        raw_rank = rank_scores(np.where(test_gate, raw_ids[hi], raw_ids[lo]), labels, bins)
    merged_rank = rank_scores(rounded, labels, len(merged[1]))
    return all_counts, np.column_stack((raw_rank, merged_rank)), cut


def encode_scores(test):
    raw = np.unique(test)
    rounded = np.unique(p.merge(raw))[::-1]
    raw_idx = None
    if len(raw) <= test.shape[1]:
        raw_idx = ((len(raw) - 1 - np.searchsorted(raw, test)).astype(np.int32), len(raw))
    merged_idx = (len(rounded) - 1 - np.searchsorted(rounded[::-1], p.merge(test))).astype(np.int32)
    return raw_idx, (merged_idx, rounded)


def exact_ap(ref, estimates, test, labels, test_gate, lo, hi, exact, merged):
    """Use the signed P26 integer AP scorer for every 1e-12 near-comparison."""
    y, _, _, weights, controls, den = exact
    require(np.array_equal(y, labels > 0), 'exact AP label order')
    sorted_ref = np.sort(ref)
    where = np.searchsorted(sorted_ref, estimates)
    padded = np.r_[sorted_ref, np.inf]
    near = np.minimum(abs(padded[where] - estimates), abs(padded[where - 1] - estimates)) <= ev.EPS
    flags = ev.masks(ref, 'gt')(estimates)
    old = flags.copy()
    for j in np.flatnonzero(near):
        score = np.where(test_gate, test[hi[j]], test[lo[j]])
        if merged:
            score = p.merge(score)
        num = ev.num(score, y, weights)
        require(abs(num / den - estimates[j]) <= ev.EPS, 'rational AP')
        flags[j] = sum(1 << k for k, benchmark in enumerate(controls) if num > benchmark)
    return flags, near, ev.pop(old ^ flags)


def compare_h(counts, ranks, old):
    """Same directed endpoints, each strategy separately calibrated on its own normal scores."""
    wins, losses, same = [], [], []
    for d in DS:
        q, a = counts[d], ranks[d]
        c, b = old[d + '_counts'], old[d + '_rank']
        if d == K:
            wins.append(a[:, 1] > b[:, 1] + TOL)
            losses.append(b[:, 1] > a[:, 1] + TOL)
            same.append(np.abs(a[:, 1] - b[:, 1]) <= TOL)
        else:
            wins.append((q[:, 0] > c[:, 0]) & (q[:, 1] <= c[:, 1]) & (a[:, 0] >= b[:, 0] - TOL))
            losses.append((c[:, 0] > q[:, 0]) & (c[:, 1] <= q[:, 1]) & (b[:, 0] >= a[:, 0] - TOL))
            same.append((q[:, :2] == c[:, :2]).all(1) & (np.abs(a[:, 0] - b[:, 0]) <= TOL))
    w, l, s = (np.stack(x, axis=-1) for x in (wins, losses, same))
    return w, l, s


def evaluate(route, data, ref, exact, slices, ends=cd.COLUMNS):
    lo, hi = ends.T
    n = len(lo)
    levels, counts, ranks, results, contributions = {}, {}, {}, {}, {}
    for d in DS:
        products = data[d]
        counts[d] = np.zeros((n, 7), np.int16)
        ranks[d] = np.zeros((n, 6), np.longdouble)
        cuts = np.empty((n, len(products)), np.float64)
        parts = np.empty((n, len(products), 3), np.float64)
        for k, (label, cal, test, compact, merged, ci, ti) in enumerate(products.values()):
            gate_c, gate_t = route[slices['cal', d]][ci], route[slices['test', d]][ti]
            for a in range(0, n, SIZE):
                part = slice(a, a + SIZE)
                q, r, u = read_product(cal, test, label, compact, merged, gate_c, gate_t,
                                       lo[part], hi[part])
                counts[d][part] += q.astype(np.int16)
                ranks[d][part] += r
                cuts[part, k] = u
                parts[part, k] = np.column_stack((q[:, :2], r[:, 0]))
        ranks[d][:, (0, 1, 3, 4)] /= len(products)
        ranks[d][:, (2, 5)] /= hf.DEN[d]
        ranks[d] = ranks[d].astype(np.float64)
        contributions[d] = parts
        if d == K:
            exact_flags = [exact_ap(ref[d]['ap'][j], ranks[d][:, 1 + 3*j], test, label,
                                    gate_t, lo, hi, exact[j], bool(j)) for j in range(2)]
            levels[d], results['near_ap'], results['ap_flips'] = (
                np.column_stack(cols) for cols in zip(*exact_flags, strict=True))
        else:
            q, r = counts[d][:, None], ranks[d][:, None]
            levels[d] = p.levels(ref[d], q, r[:, :, :3], r[:, :, 3:])[:, 0]
        results[d + '_counts'] = counts[d]
        results[d + '_rank'] = ranks[d]
        results[d + '_cuts'] = cuts
        results[d + '_bits'] = levels[d]
    return decisions(results, counts, ranks, levels, contributions, ref)


def decisions(results, counts, ranks, levels, contributions, ref):
    joint = levels[K][:, 0].copy()
    readings = p.pack(levels[K][:, None], K)[:, :, 0].T.copy()
    for d in (V, M):
        joint &= levels[d][:, 0] & levels[d][:, 3]
        readings &= p.pack(levels[d][:, None], d)[:, :, 0].T
    require(np.array_equal((readings & p.BOTH) == p.BOTH, readings == p.ALL)
            and all(np.array_equal((joint & bit) == bit, readings[:, j] & p.RAW != 0)
                    for j, bit in enumerate(ev.GROUPS.values())), '24 controls and twelve readings')
    n = len(joint)
    orig = joint == ev.FULL
    merged = readings[:, -1] == p.ALL
    spare, adverse, iso, omit = merged.copy(), orig.copy(), orig.copy(), orig.copy()
    for d in (V, M):
        q, r = counts[d], ranks[d]
        base = ref[d]['alarm']
        for j, (micro, fp) in enumerate(((0, 1), (5, 6), (3, 4))):
            spare &= (q[:, micro] > base[j, 0].max() + 1) & (q[:, fp] < base[j, 1].min())
        adverse &= (q[:, 5] > base[:, 0].max()) & (q[:, 4] <= base[:, 1].min())
        iso &= r[:, 2] > ref[d]['iso'].max()
        x = contributions[d]
        control = ref[d]['omission']
        left = control.sum(0) - control
        rem = x.sum(1, keepdims=True) - x
        rem[:, :, 2] /= len(control) - 1
        left[:, :, 2] /= len(control) - 1
        held = pr.rs.margins(rem, left)
        passed = pr.rs.ok(held)
        omit &= passed.all(1)
        products = np.arange(passed.shape[1], dtype=np.uint16)
        results[d + '_failure'] = np.sum((~passed) * (np.uint16(1) << products), axis=1,
                                        dtype=np.uint16)
    diagnoses = np.column_stack((orig, merged, spare, iso, omit, adverse, merged & iso,
                                 spare & iso, merged & omit, spare & omit, merged & iso & omit,
                                 spare & iso & omit))
    host = (joint & cr.cc.reduction.ONE_HOST) == cr.cc.reduction.ONE_HOST
    still = 27 - ev.pop(results[V + '_failure'].astype(np.uint32)) - ev.pop(
        results[M + '_failure'].astype(np.uint32))
    near = orig & (still >= 26)
    prefix = np.column_stack(((joint & ev.GROUPS['AP192']) == ev.GROUPS['AP192'],
                              (joint & ev.GROUPS['previous']) == ev.GROUPS['previous'],
                              diagnoses, near, merged & near, spare & near, spare & iso & near, host))
    require(prefix.shape == (n, len(cr.cc.reduction.PANEL)), 'P28 diagnostics order')
    results.update(joint=joint, readings=readings, diagnoses=diagnoses, base_panels=prefix,
                   retained=still.astype(np.uint8))
    return results


def signed_h(key, result, fixed, receipt, stamp):
    """Read the H-on and fixed-L boundaries, original bits and deletion bits of one signed cell."""
    folder, doc, axis, native = reduced.ab(stamp, key, receipt['grid'][key])
    for a, b in cd.CHUNKS:
        _, raw = reduced.piece(folder, doc, a, b)
        with raw as f:
            ix = np.arange(a, b)
            n = len(ix)
            for d in DS:
                q = f[d + '_counts']
                s = f[d + '_rank']
                require(np.array_equal(result[d + '_counts'][ix], q[:n, 0])
                        and np.allclose(result[d + '_rank'][ix], s[:n, 0], atol=TOL, rtol=0)
                        and np.array_equal(q[:n, -1], fixed[d][LEFT[ix], :7])
                        and np.allclose(s[:n, -1], fixed[d][LEFT[ix], 7:], atol=TOL, rtol=0),
                        'signed H and L scores ' + key + ' ' + d)
                slot = np.arange(n) * len(native[d])
                at = np.searchsorted(f[d + '_first'], slot, side='right') - 1
                require(np.array_equal(result[d + '_bits'][ix], f[d + '_values'][at]),
                        'signed H raw bits ' + key + ' ' + d)
            at = np.searchsorted(f['joint_first'], np.arange(n) * len(axis), side='right') - 1
            panel = f['joint_values'][at]
            require(np.array_equal(result['joint'][ix], panel[:, -1])
                    and np.array_equal(result['readings'][ix], panel[:, :-1]), 'signed H 12 readings ' + key)
            good = f['state'] == 0
            verified = good & (f['line'] < n)
            loc = a + f['line'][verified]
            require(np.array_equal(np.flatnonzero(result['base_panels'][ix, RAW]) + a, loc)
                    and np.array_equal(result['diagnoses'][loc], f['diagnoses'][verified])
                    and all(np.array_equal(result[d + '_failure'][loc], f[d + '_failure'][verified])
                            for d in (V, M)), 'signed H diagnosis ' + key)
    return hashfile(folder / 'accepted.json')


def parent_scores(order, product_index, gates, slices):
    original, _, meta, fixed, ref, _, _, exact = hf.evidence()
    query_gates = {(ph, d): {'trigger': gates[:, loc]} for (ph, d), loc in slices.items()}
    cr.cp_probe.validate(original, query_gates)
    products = {}
    for d in DS:
        h = meta[d]
        require(h['columns'][:len(hf.ARMS)] == list(hf.ARMS)
                and all(h[ph] == order[f'{ph}-{d}'] for ph in ('cal', 'test')),
                'signed endpoint order ' + d)
        products[d] = {}
        for cat, (_, _, label, cal, test, _, ci, ti) in original[d].items():
            require(np.array_equal(ci, product_index['cal', d, cat])
                    and np.array_equal(ti, product_index['test', d, cat]), 'route/product alignment ' + cat)
            prepared = encode_scores(test.T)
            products[d][cat] = (label, cal.T.copy(), test.T.copy(), *prepared, ci, ti)
    return products, fixed, ref, exact


def receipt_file(path, record, verify):
    body = encode(record) + b'\n'
    if not verify and not path.exists():
        put(path, record)
    require(path.read_bytes() == body, 'changed receipt ' + str(path))
    return sha(body)


def baseline(i):
    gate, _, products, fixed, ref, exact, slices, source, stamp, verify, _ = CTX
    key = cr.name(i, CP15)
    points = evaluate(gate[i], products, ref, exact, slices)
    proof = signed_h(key, points, fixed, source, stamp)
    return i, proof, points


def add_comparisons(points, prev):
    w, l, same = compare_h({d: points[d + '_counts'] for d in DS},
                           {d: points[d + '_rank'] for d in DS}, prev)
    win, loss, tie = (a.all(1) for a in (w, l, same))
    require(not np.any((win & loss) | (win & tie) | (loss & tie)), 'same-H outcomes')
    raw = points['base_panels'][:, RAW]
    full = points['base_panels'][:, FULL]
    past_raw = prev['base_panels'][:, RAW]
    past_full = prev['base_panels'][:, FULL]
    points['panel'] = np.column_stack((points['base_panels'], raw & ~past_raw, full & ~past_full,
                                       win, full & win, loss, tie, ~(win | loss | tie),
                                       past_raw & ~raw, past_full & ~full))
    points['H_library'] = np.stack((w, l, same), axis=-1)


def solve(job):
    i, j = job
    gate, pick, products, _, ref, exact, slices, _, stamp, verify, old = CTX
    name = cr.name(i, j)
    path = DEST / 'cells' / (name + '.npz')
    prior = path.with_suffix('.json')
    scope = dict(stamp=stamp, gate=cd.NAMES[i], cp=cd.cm.NAMES[j])
    if prior.exists() and not verify:
        record = load(prior)
        require(record['scope'] == scope and record['archive'] == hashfile(path), 'resume ' + name)
    else:
        points = []
        for row in pick[i, j]:
            result = evaluate(row, products, ref, exact, slices)
            if np.array_equal(row, gate[i]):
                require(all(np.array_equal(result[k], old[i][k]) for k in result), 'H-equal median route')
            add_comparisons(result, old[i])
            points.append(result)
        out = {k: np.stack([x[k] for x in points]) for k in points[0]}
        archive = p.compress(path, out, verify)
        record = dict(scope=scope, archive=archive)
        receipt_file(prior, record, verify)
    return name, record['archive']


def table(path, rows, verify):
    raw = tabulate(rows)
    require(len(raw) < 4_800_000, 'CSV size ' + path.name)
    if not path.exists() and not verify:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as stream:
            stream.write(raw)
    require(hashfile(path) == sha(raw), 'changed CSV ' + path.name)
    return dict(rows=len(rows), bytes=len(raw), sha256=sha(raw))


def numbered(records, width, verify):
    it = iter(records)
    files = {}
    for j in range(len(records) // width + 1):
        rows = list(islice(it, width))
        if rows:
            key = f'passing-{j+1:03}.csv'
            files[key] = table(TABLES / key, rows, verify)
    require(sum(x['rows'] for x in files.values()) == len(records), 'all original-24 rows')
    return files


def summarize(proofs, phase, equality, slices, old, verify):
    summary, passing = [], []
    direction = np.zeros((2, NR, len(PANELS)), np.int32)
    witnesses = {cd.PAIRS.index(cd.PROBE), cd.PAIRS.index(cd.PROBE[::-1])}
    focus = []
    for i, j in np.ndindex(masks.DIMS):
        key = cr.name(i, j)
        path = DEST / 'cells' / (key + '.npz')
        require(hashfile(path) == proofs[key], 'cell output ' + key)
        with np.load(path, allow_pickle=False) as data:
            panel = data['panel']
            joint = data['joint']
            readings = data['readings'][:, :, -1]
            retained = data['retained']
            fail = {d: data[d + '_failure'] for d in (V, M)}
            chosen = phase[i, j]
            active = int(chosen.sum())
            direction += panel
            for k, side in enumerate(cr.cc.DIRECTION):
                raw = panel[k, :, RAW]
                count = chosen[k]
                use = int(count.sum())
                coord = {f'U_{ph}_{d}': int(v) for (ph, d), v in zip(slices, count, strict=True)}
                coord.update({f'equal_{ph}_{d}': int(v) for (ph, d), v in
                              zip(slices, equality[i, j], strict=True)})
                row = dict(gate=cd.NAMES[i], cp=cd.cm.NAMES[j], side=side, directions=NR, **coord,
                           same_route_as_H=int(use == active), fixed_L=int(use == 0),
                           middle=int(20 * min(use, active - use) >= active))
                row.update(zip(PANELS, panel[k].sum(0).tolist(), strict=True))
                for stem, val, n in (('controls', ev.pop(joint[k]), 25),
                                     ('readings', ev.pop(readings[k, raw].astype(np.uint32)), 13),
                                     ('retained', retained[k, raw], 28)):
                    row.update({f'{stem}_{q}': int(v) for q, v in enumerate(np.bincount(val, minlength=n))})
                row.update({f'beat_{arm}': int(((joint[k] & (1 << t)) != 0).sum())
                            for t, arm in enumerate(REF)})
                summary.append(row)
                for a in np.union1d(np.flatnonzero(raw), sorted(witnesses) if j == CP15 else []):
                    a = int(a)
                    item = dict(gate=cd.NAMES[i], cp=cd.cm.NAMES[j], side=side, row=a,
                                low=cd.PAIRS[a][0], high=cd.PAIRS[a][1],
                                controls=int(joint[k, a]), readings=int(readings[k, a]),
                                omission_VisA=int(fail[V][k, a]),
                                omission_MVTec=int(fail[M][k, a]),
                                H_raw=int(old[i]['base_panels'][a, RAW]),
                                H_full=int(old[i]['base_panels'][a, FULL]),
                                **{name: int(panel[k, a, PANELS.index(name)]) for name in
                                   ('raw', 'all12', 'spare', 'iso', 'omit27', 'spare_iso_omit',
                                    'improve_H', 'worse_H', 'same_H', 'mixed_H')})
                    if raw[a]:
                        passing.append(item)
                    if j == CP15 and a in witnesses:
                        focus.append(item)
    directions = [dict(side=side, row=i, index=cd.DIRECTIONS[i], low=pair[0],
                       high=pair[1], reverse=int(masks.REVERSE[i]),
                       **dict(zip(PANELS, direction[k, i].tolist(), strict=True)))
                  for k, side in enumerate(cr.cc.DIRECTION) for i, pair in enumerate(cd.PAIRS)]
    files = {f'{name}.csv': table(TABLES / (name + '.csv'), rows, verify)
             for name, rows in (('distribution', summary), ('directions', directions), ('cp15_lambda', focus))}
    files.update(numbered(passing, 10_000, verify))
    totals = direction.sum((0, 1))
    require(len(passing) == totals[RAW] and len(focus) == len(cd.NAMES) * 4, 'summary coverage')
    require(int(totals.sum()) == sum(sum(row[name] for name in PANELS) for row in summary),
            'summary incidence')
    return files, dict(zip(PANELS, totals.tolist(), strict=True))


def run(workers, verify):
    global CTX
    cd.install()
    stamp = cr.check()
    source, inputs, gates, values, refs, slices, idx, median = frozen_inputs(stamp)
    routes, packed, packed_h, phase, equality = route_axes(stamp, gates, values, refs, slices)
    base = cd.run_dir(cd.TAG)
    order = load(base / 'inputs.json')['order']
    products, fixed, ref, exact = parent_scores(order, idx, gates, slices)
    spec = dict(stamp=stamp, program=hashfile(__file__), tests=hashfile(cd.HERE / 'test_cp_median.py'),
                inputs=inputs,
                p28=hashfile(base / 'accepted.json'), mask=hashfile(masks.DEST / 'accepted.json'),
                gates=list(cd.NAMES), codes=list(cd.cm.NAMES), sides=list(cr.cc.DIRECTION),
                direction=list(cd.DIRECTIONS), column=list(TRAITS), phase_order=[list(k) for k in slices],
                query_order={f'{ph}-{d}': order[f'{ph}-{d}'] for ph, d in slices},
                products={d: list(rows) for d, rows in products.items()}, controls=list(REF),
                rules=list(p.RULES), panels=list(PANELS), reference='sealed product median, equality selects U on concentrated side')
    spec_hash = receipt_file(DEST / 'protocol.json', spec, verify)
    axes = dict(routes=packed, H=packed_h, use=phase, equality=equality, lo=LEFT, hi=RIGHT,
                reverse=masks.REVERSE, images=np.array([s.stop - s.start for s in slices.values()]),
                medians=np.stack([median[d, cat] for d in DS for cat in products[d]]),
                direction=np.asarray(cd.DIRECTIONS, dtype=np.int32))
    axis_hash = p.compress(DEST / 'axes.npz', axes, verify)
    CTX = gates, routes, products, fixed, ref, exact, slices, source, stamp, verify, None
    fork = mp.get_context('fork')
    with fork.Pool(min(workers, len(cd.NAMES))) as pool:
        checkpoints = list(pool.imap(baseline, range(len(cd.NAMES))))
    require([i for i, _, _ in checkpoints] == list(range(len(cd.NAMES))), 'H order')
    old = [pt for _, _, pt in checkpoints]
    baseline_hash = p.compress(DEST / 'baseline.npz',
                               {k: np.stack([x[k] for x in old]) for k in old[0]}, verify)
    old_hashes = {cd.NAMES[i]: proof for i, proof, _ in checkpoints}
    CTX = gates, routes, products, fixed, ref, exact, slices, source, stamp, verify, old
    proofs = {}
    with fork.Pool(workers) as pool:
        for n, (key, proof) in enumerate(pool.imap_unordered(solve, cr.JOBS, chunksize=1), 1):
            require(key not in proofs, 'repeated cell')
            proofs[key] = proof
            if n == 1 or n % 48 == 0 or n == len(cr.JOBS):
                print(n, len(cr.JOBS), key, flush=True)
    require(set(proofs) == set(reduced.KEYS), 'all H × CP cells')
    tables, totals = summarize(proofs, phase, equality, slices, old, verify)
    require(cr.check() == stamp, 'P28 protocol changed')
    receipt_file(DEST / 'accepted.json', dict(protocol=spec_hash, axes=axis_hash, old=old_hashes,
                 H=baseline_hash, cells=proofs, tables=tables, counts=totals,
                 states=len(proofs) * len(cr.cc.DIRECTION) * NR), verify)
    print('verified' if verify else 'accepted', dict(totals), flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    require(args.workers > 0 and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU workers only')
    if args.verify:
        run(args.workers, True)
    else:
        DEST.mkdir(parents=True, exist_ok=True)
        with (DEST / 'run.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(args.workers, False)


if __name__ == '__main__':
    main()
