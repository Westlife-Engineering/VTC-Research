"""P31 paired calibration/test substitutions on the union of complete ST/A5 positions."""

from argparse import ArgumentParser
import fcntl
import multiprocessing as mp
import os
from pathlib import Path
import time

import numpy as np

import rg_data as g
import rg_extract as ex
import rg_tables as tables
from authority import END
from switch_kernel import sweep

DEST = g.ROOT / 'effects'
CENSUS = g.PANEL[ex.FULL]
METRICS = tables.FEATURES
CORNERS = ('neither', 'calibration_only', 'test_only', 'both')
EFFECTS = ('calibration_only', 'test_only', 'both', 'interaction', 'calibration_average', 'test_average')
WINDOWS = tables.A_LABELS[1:]
BITS = np.array([1, 2, 4, 8], dtype=np.uint8)
ALARM_COLS = [1, 2, 3, 7, 8, 9, 10]
EARLY = ('RG0001', 'RG0002', 'RG0056')
SOURCES = ('PLAN.md', 'REPLAY.md', 'rg_effects.py', 'test_rg_effects.py', 'rg_data.py',
           'rg_extract.py', 'rg_tables.py', '../gate_limits/switch_kernel.py')
AXIS_FIELDS = ('joint', 'line', 'state', 'counts')
READ_FIELDS = (*ex.SPLIT_FIELDS, *ex.MASK_FIELDS,
               *(f'{d}_{key}' for d in g.DS for key in ('counts', 'rank')),
               *(f'{d}_minimum' for d in (g.V, g.M)))
_CONTEXT = None


def union(line, state, size, quartet=tables.QUARTET):
    """One row per (quartet, joint state), with native complete-point indexes or -1."""
    route = np.full(max(int(quartet.max()), int(line.max(initial=0))) + 1, -1, dtype=np.int64)
    route[quartet] = np.arange(quartet.size).reshape(quartet.shape)
    selected = np.flatnonzero(route[line] >= 0)
    group, arm = np.divmod(route[line[selected]], 4)
    positions, inverse = np.unique(group * size + state[selected], return_inverse=True)
    indices = np.full((len(positions), 4), -1, dtype=np.int64)
    indices[inverse, arm] = selected
    g.require(np.count_nonzero(indices >= 0) == len(selected), 'duplicate complete point')
    return *np.divmod(positions, size), indices


def substitution(values):
    """The last two axes are the four corners and metric."""
    neither, cal, test, both = np.moveaxis(values, -2, 0)
    c, t, total = cal - neither, test - neither, both - neither
    interaction = total - c - t
    out = np.stack((c, t, total, interaction, c + interaction / 2, t + interaction / 2), axis=-2)
    g.require(np.allclose(out[..., 4, :] + out[..., 5, :], total, rtol=0, atol=g.TOL),
              'P31 factorial closure')
    return out


def check_census(name, axis, group, native, expected):
    mode = ((native >= 0) * BITS).sum(axis=1).astype(np.uint8)
    size = len(axis['joint'])
    histogram = np.bincount(mode, minlength=16)
    histogram[0] = len(tables.QUARTET) * size - len(group)
    per_direction = np.zeros(tables.QUARTET.shape, dtype=np.int64)
    np.add.at(per_direction, group, native >= 0)
    g.require(np.array_equal(per_direction, axis['counts'][tables.QUARTET, ex.FULL])
              and len(axis['line']) == axis['counts'][:, ex.FULL].sum()
              and np.array_equal(histogram, expected),
              'P31 original complete counts and pair census ' + name)
    return mode, histogram


def panorama(parent):
    """Authenticate each signed P31 panorama table used for the census."""
    receipt, proof = ex.signed_json(tables.RECEIPTS / 'accepted.json')
    g.require(receipt['source'] == parent and receipt['axes'] == list(g.NAMES)
              and receipt['panels'] == list(g.PANEL)
              and receipt['exact_pattern_bits_lsb_first'] == list(tables.A_LABELS),
              'P31 same panorama and extraction')
    axes = {}
    shards = sorted(name for name in receipt['tables'] if name.startswith('crossing_axes-'))
    g.require(bool(shards), 'P31 signed crossing census')
    for name in shards:
        path = tables.PUBLISHED / (name + '.csv')
        rec = receipt['tables'][name]
        ex.match_file(path, rec['sha256'], rec['bytes'])
        rows = g.csv_rows(path)
        g.require(len(rows) == rec['rows'], 'P31 panorama row count')
        for row in rows:
            if row['rule'] != CENSUS:
                continue
            name = row['axis']
            g.require(name not in axes, 'P31 duplicate panorama axis')
            axes[name] = np.array([int(row[f'pattern_{i:04b}']) for i in range(16)], dtype=np.int64)
            summary = tables.pattern_row({}, axes[name])
            g.require(all(int(row[key]) == value for key, value in summary.items()),
                      'P31 signed panorama pair counts')
    g.require(set(axes) == set(g.NAMES), 'P31 complete panorama coverage')
    return axes, proof


def routed(matrix, concentrated, cols, other_concentrated):
    """Separate fixed L from the high-risk U/B split for each of the four A values."""
    low, upper, *variants = cols
    use_b = concentrated == other_concentrated
    high = np.where(use_b[:, None], matrix[:, variants], matrix[:, upper, None])
    active = np.column_stack((matrix[:, low], high))
    return active, use_b


def rank_and_alarms(cal, test, zc, zt, y, z):
    """Reuse the P31 physical scorer for the four diagonal policies, including 1/8 precision."""
    lo = np.zeros(4, dtype=np.int32)
    hi = np.arange(1, 5, dtype=np.int32)
    right, raw = sweep(zc, zt, y, cal, test, lo, hi)
    right_merge, merged = sweep(zc, zt, y, g.p.merge(cal), g.p.merge(test), lo, hi)
    idx = np.searchsorted(right, z)
    raw, merged = raw[:, idx].transpose(1, 0, 2), merged[:, idx].transpose(1, 0, 2)
    g.require(np.array_equal(right, right_merge)
              and np.array_equal(merged[..., 0], g.p.merge(raw[..., 0]))
              and np.array_equal(merged[..., 1:3], raw[..., 9:11]), 'P31 score precision')
    return raw, merged


def mixed(raw, test, zt, labels, z):
    """Strict alarm counts at either calibrated cutoff on either aligned test score set."""
    out = np.empty((len(z), 3, 4, 2), dtype=np.int32)
    out[:, :, 0] = raw[:, :1, 1:3]
    out[:, :, 3] = raw[:, 1:, 1:3]
    for start in range(0, len(z), 128):
        batch = slice(start, start + 128)
        high = zt[None, :] >= z[batch, None]
        ref = np.where(high, test[None, :, 1], test[None, :, 0])
        alt = np.where(high[..., None], test[None, :, 2:], test[None, :, 0, None])
        c = raw[batch, :, 0]
        alarm_cal = ref[..., None] > c[:, None, 1:]
        alarm_test = alt > c[:, None, :1]
        for j, mask in enumerate((labels == 1, labels == 0)):
            out[batch, :, 1, j] = alarm_cal[:, mask].sum(axis=1)
            out[batch, :, 2, j] = alarm_test[:, mask].sum(axis=1)
    return out


def exact_k(test, risk, z, quality, exact):
    """Use the same rational AP boundary checks as the original scan."""
    passed = np.ones(quality.shape[:2], dtype=bool)
    for j, matrix in enumerate((test, g.p.merge(test))):
        truth, _, _, weights, controls, denom = exact[j]
        limit = max(controls)
        ap = quality[..., 8 + j * 3]
        difference = ap - limit / denom
        keep = difference > 0
        rows, arms = np.nonzero(abs(difference) <= g.ev.EPS)
        local = np.searchsorted(np.unique(risk), z)
        cache = {}
        for i, arm in zip(rows, arms, strict=True):
            key = (local[i], arm)
            if key not in cache:
                score = np.where(risk >= z[i], matrix[:, 1 + arm], matrix[:, 0])
                num = g.ev.num(score, truth, weights)
                g.require(abs(num / denom - ap[i, arm]) <= g.TOL, 'P31 exact KSDD2 AP')
                cache[key] = num > limit
            keep[i, arm] = cache[key]
        passed &= keep
    return passed


def other_pass(quality, partial, ref):
    counts = quality[..., [0, 1, 5, 6, 3, 4]].reshape(*quality.shape[:2], 3, 2)
    margin = ((counts[..., 0] >= ref['alarm'][:, 0].max(axis=-1) + 2)
              & (counts[..., 1] <= ref['alarm'][:, 1].min(axis=-1) - 1)).all(axis=-1)
    rank = (quality[..., [7, 10]] >= ref['auc'].max(axis=-1) - g.TOL).all(axis=-1)
    iso = quality[..., 9] > ref['iso'].max()
    n = partial.shape[0]
    base = ref['omission']
    controls = base.sum(axis=0) - base
    totals = partial.sum(axis=0)
    minimum = np.full((*quality.shape[:2], 3), np.inf)
    omit = np.ones(quality.shape[:2], dtype=bool)
    for product, remain in zip(partial, controls, strict=True):
        held = totals - product
        held[..., 0] -= remain[:, 0].max()
        held[..., 1] = remain[:, 1].min() - held[..., 1]
        held[..., 2] /= n - 1
        held[..., 2] -= (remain[:, 2] / (n - 1)).max()
        minimum = np.minimum(minimum, held)
        omit &= g.pr.rs.ok(held)
    return margin & rank & iso & omit, minimum


def product_effects(d, products, columns, ref, exact, axis, quartet_row, z):
    """All products contribute to their library totals for every position and corner."""
    row = tables.BACKGROUNDS[quartet_row]
    cols = [columns.index(a) for a in (row['low'], row['upper'], *g.BKG)]
    other_concentrated = row['side'] == 'diffuse'
    quality = np.zeros((len(z), 4, len(ex.COUNTS) + len(ex.RANKS)), dtype=np.longdouble)
    mix = np.zeros((len(z), 3, 4, 2), dtype=np.int32)
    partial = np.empty((len(products), len(z), 4, 3))
    changes = np.zeros((len(z), 3, 3), dtype=np.int32)
    for product, (_, _, y, a, b, _, i, j) in enumerate(products.values()):
        zc, zt = axis[f'cal-{d}'][i], axis[f'test-{d}'][j]
        cp = [axis[f'{phase}-{d}-concentrated'][ix] for phase, ix in (('cal', i), ('test', j))]
        cal, cal_b = routed(a, cp[0], cols, other_concentrated)
        test, test_b = routed(b, cp[1], cols, other_concentrated)
        raw, merged = rank_and_alarms(cal, test, zc, zt, y, z)
        quality += np.concatenate((raw[..., ALARM_COLS], raw[..., 4:7], merged[..., 4:7]), axis=-1)
        partial[product] = raw[..., [1, 2, 4]]
        changes[..., 2] += raw[..., 1:, 0] != raw[..., :1, 0]
        for p, (score, risk, on) in enumerate(((cal, zc, cal_b), (test, zt, test_b))):
            for k in range(3):
                changed = score[:, k + 2].view(np.uint64) != score[:, 1].view(np.uint64)
                events = np.sort(risk[on & changed])
                changes[:, k, p] += len(events) - np.searchsorted(events, z)
        if d != g.K:
            mix += mixed(raw, test, zt, y, z)
    quality[..., [7, 8, 10, 11]] /= len(products)
    quality[..., [9, 12]] /= g.hf.DEN[d]
    quality = quality.astype(np.float64)
    if d == g.K:
        passed = exact_k(test, zt, z, quality, exact)
        minimum = None
        ref, alt = quality[:, :1, 8], quality[:, 1:, 8]
        ref = np.broadcast_to(ref, alt.shape)
        corners = np.stack((ref, ref, alt, alt), axis=-1)[..., None]
    else:
        passed, minimum = other_pass(quality, partial, ref)
        ref, alt = quality[:, :1, 7], quality[:, 1:, 7]
        ref = np.broadcast_to(ref, alt.shape)
        rank = np.stack((ref, ref, alt, alt), axis=-1)[..., None]
        corners = np.concatenate((mix, rank), axis=-1)
    return quality, passed, minimum, corners, changes


def evaluate(name, axis, group, state, native, products, meta, refs, exact):
    z = axis['joint'][state]
    corners, changes = [], []
    pass_by_library = []
    for d in g.DS:
        out = np.empty((len(state), 3, 4, 1 if d == g.K else 3))
        change = np.empty((len(state), 3, 3), dtype=np.int32)
        all_pass = np.empty(native.shape, dtype=bool)
        for grp in np.unique(group):
            sel = np.flatnonzero(group == grp)
            quality, passed, minimum, out[sel], change[sel] = product_effects(
                d, products[d], meta[d]['columns'], refs[d], exact, axis, grp, z[sel])
            observed = native[sel]
            present = observed >= 0
            take = observed[present]
            g.require(np.array_equal(quality[present, :len(ex.COUNTS)], axis[d + '_counts'][take])
                      and np.allclose(quality[present, len(ex.COUNTS):], axis[d + '_rank'][take],
                                      rtol=0, atol=g.TOL),
                      f'P31 full readout identity {name}/{grp}/{d}')
            if minimum is not None:
                g.require(np.allclose(minimum[present], axis[d + '_minimum'][take], rtol=0, atol=g.TOL),
                          f'P31 omission margin identity {name}/{grp}/{d}')
            all_pass[sel] = passed
        corners.append(out)
        changes.append(change)
        pass_by_library.append(all_pass)
    passed = np.logical_and.reduce(pass_by_library)
    g.require(np.array_equal(passed, native >= 0), 'P31 independently measured full pass ' + name)
    corners = np.concatenate(corners, axis=-1)
    change = np.stack(changes, axis=-2)
    g.require(np.array_equal(corners[:, :, 0, [2, 5, 6]], corners[:, :, 1, [2, 5, 6]])
              and np.array_equal(corners[:, :, 2, [2, 5, 6]], corners[:, :, 3, [2, 5, 6]]),
              'P31 threshold-independent rankings')
    return corners, change


def stats(corners, mode, changed):
    effects = substitution(corners)
    z = np.array([0, 0, g.TOL, 0, 0, g.TOL, g.TOL])
    sign = np.sign(effects) * (abs(effects) > z)
    shape = effects.shape[1:]
    return (len(mode), effects.sum(axis=0),
            effects.min(axis=0) if len(mode) else np.zeros(shape),
            effects.max(axis=0) if len(mode) else np.zeros(shape),
            (sign > 0).sum(axis=0), (sign < 0).sum(axis=0),
            np.bincount(mode, minlength=16), (changed > 0).sum(axis=0))


def aggregate(totals, key, values):
    if key not in totals:
        totals[key] = values
        return
    n, total, small, large, pos, neg, mode, changes = totals[key]
    m, add, low, high, up, down, patterns, altered = values
    totals[key] = (n + m, total + add, np.minimum(small, low), np.maximum(large, high),
                   pos + up, neg + down, mode + patterns, changes + altered)


def groups(name, group, mode, corners, changed):
    for a in tables.axis_groups(name):
        for (factor, label), positions in tables.CROSS_GROUPS.items():
            if factor != 'all' and a[0] not in ('all', 'risk'):
                continue
            keep = np.isin(group, positions)
            if keep.any():
                yield (a, (factor, label)), stats(corners[keep], mode[keep], changed[keep])


def summary(totals):
    for (a, direction), (n, total, lo, hi, pos, neg, modes, changes) in sorted(totals.items()):
        where = tables.factor_key(a, direction)
        membership = tables.pattern_row({}, modes)
        for j, window in enumerate(WINDOWS):
            w = dict(window=window, positions=n, ST_full=int(membership['original']),
                     A5_full=int(membership[window]), both_full=int(membership[window + '_with_original']),
                     A5_only=int(membership[window + '_gained']), ST_only=int(membership[window + '_lost']))
            for k, effect in enumerate(EFFECTS):
                for i, metric in enumerate(METRICS):
                    yield dict(**where, **w, effect=effect, metric=metric, mean=total[j, k, i] / n,
                               minimum=lo[j, k, i], maximum=hi[j, k, i], positive=pos[j, k, i],
                               negative=neg[j, k, i], zero=n - pos[j, k, i] - neg[j, k, i])


def change_summary(totals):
    for (a, direction), (n, *_, changed) in sorted(totals.items()):
        where = tables.factor_key(a, direction)
        for w, arr in zip(WINDOWS, changed, strict=True):
            for d, (cal, test, threshold) in zip(g.DS, arr, strict=True):
                yield dict(**where, window=w, dataset=d, positions=n, calibration_scores_changed=cal,
                           test_scores_changed=test, any_product_threshold_changed=threshold)


def run_axis(name):
    extract, receipt, expected, dest, verify, products, meta, refs, exact = _CONTEXT
    clock = time.monotonic()
    fields = (*AXIS_FIELDS, *READ_FIELDS) if expected[name][1:].any() else AXIS_FIELDS
    axis = ex.read_axis(extract, name, receipt, fields)
    group, state, native = union(axis['line'], axis['state'], len(axis['joint']))
    mode, census = check_census(name, axis, group, native, expected[name])
    row = dict(**tables.axis_metadata(name), **tables.pattern_row({}, census),
               complete_all_directions=len(axis['line']), compared_quartets=len(np.unique(group)))
    if not len(group):
        return row, None, (), 0.
    corners, changed = evaluate(name, axis, group, state, native, products, meta, refs, exact)
    path = dest / 'points' / (name + '.npz')
    proof = g.p.compress(path, dict(quartet=group.astype(np.uint8), state=state.astype(np.uint16),
                       native=native.astype(np.int32), full=mode, joint_right=axis['joint'][state],
                       corners=corners, changed=changed), verify)
    return row, dict(sha256=proof, bytes=path.stat().st_size, positions=len(group)), tuple(
        groups(name, group, mode, corners, changed)), time.monotonic() - clock


def run(workers, verify, smoke, dest):
    global _CONTEXT
    g.install()
    g.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'source E006 runtime.sh')
    start = time.monotonic()
    extract, receipt = ex.check()
    parent = g.hashfile(extract / 'accepted.json')
    g.require(g.load(extract / 'accepted.json') == receipt, 'P31 extraction provenance')
    expected, panorama_proof = panorama(parent)
    sources = {k: g.hashfile(g.HERE / k) for k in SOURCES}
    _, products, meta, _, refs, exact = g.support()[0]
    names = smoke if smoke is not None else g.NAMES
    g.require(time.time() < END or verify, 'P31 time limit')
    if not verify:
        dest.mkdir(parents=True, exist_ok=True)
    rows, proofs, collected = [], {}, {}
    with (dest / 'run.lock').open('r' if verify else 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _CONTEXT = extract, receipt, expected, dest, verify, products, meta, refs, exact
        try:
            with mp.get_context('fork').Pool(workers) as pool:
                for i, (row, proof, groups0, seconds) in enumerate(pool.imap(run_axis, names), 1):
                    rows.append(row)
                    if proof is not None:
                        proofs[row['axis']] = proof
                    for key, values in groups0:
                        aggregate(collected, key, values)
                    if i <= 3 or i % 25 == 0 or i == len(names):
                        print('effects', i, len(names), row['axis'], int(row['any_pass']),
                              row['compared_quartets'], round(seconds, 2), flush=True)
        finally:
            _CONTEXT = None
        count = sum(int(row['any_pass']) for row in rows)
        overall = collected.get((('all', 'all'), ('all', 'all')))
        g.require(count == sum(rec['positions'] for rec in proofs.values())
                  == (0 if overall is None else overall[0]), 'P31 union summary coverage')
        if smoke is None:
            g.require(sum(row['complete_all_directions'] for row in rows) == receipt['stats'][CENSUS],
                      'P31 full axis extraction coverage')
        g.require(parent == g.hashfile(extract / 'accepted.json')
                  and panorama_proof == g.hashfile(tables.RECEIPTS / 'accepted.json')
                  and sources == {k: g.hashfile(g.HERE / k) for k in SOURCES}, 'P31 effect sources')
        signatures = tables.write_tables(dest, Reports(rows, collected), verify)
        manifest = dict(source=parent, panorama=panorama_proof, sources=sources, axes=list(names),
                        smoke=smoke is not None, corners=list(CORNERS), metrics=list(METRICS),
                        variants=list(g.BKG), windows=list(WINDOWS), effects=list(EFFECTS),
                        changed_fields=['calibration_scores', 'test_scores', 'product_thresholds'],
                        datasets=list(g.DS), points=proofs, tables=signatures, positions=count,
                        rank_zero_tolerance=g.TOL, selection=CENSUS, cutoff='ceil(.95*n), strict >',
                        position_weight='one per axis/L/U/direction/joint state')
        tables.save_receipt(dest / 'accepted.json', manifest, verify)
    print('accepted', verify, count, len(proofs), round(time.monotonic() - start, 2), dest, flush=True)


class Reports:
    def __init__(self, rows, totals):
        self.rows, self.totals = rows, totals

    def tables(self):
        yield 'axes', self.rows
        yield 'effects', summary(self.totals)
        yield 'changes', change_summary(self.totals)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--workers', type=int, default=2)
    cli.add_argument('--verify', action='store_true', help='recompute and compare signed output bytes')
    cli.add_argument('--smoke', nargs='*', metavar='RGNNNN', help='only replay listed accepted axes')
    cli.add_argument('--scratch', type=Path, help='smoke destination below the E006 tmp directory')
    arg = cli.parse_args()
    if not 1 <= arg.workers <= 8:
        cli.error('--workers must be between 1 and 8')
    if arg.smoke is None:
        if arg.scratch is not None:
            cli.error('--scratch applies to --smoke')
        dest = DEST
        names = None
    else:
        names = tuple(arg.smoke or EARLY)
        if len(set(names)) != len(names) or not set(names) <= set(g.NAMES):
            cli.error('provide unique accepted P31 axis identifiers')
        if arg.scratch is None or g.R / 'tmp' not in arg.scratch.resolve().parents:
            cli.error('--smoke requires --scratch below the E006 tmp directory')
        dest = arg.scratch.resolve()
    run(arg.workers, arg.verify, names, dest)
