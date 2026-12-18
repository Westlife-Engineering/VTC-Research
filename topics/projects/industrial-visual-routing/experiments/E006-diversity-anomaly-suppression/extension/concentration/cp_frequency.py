"""P28 matched-frequency replay of 13 improving subsegments and the 0.35 witness.

Run from concentration/ with the E006 runtime sourced:
    "$PY" -B ../operations/control.py run cp_frequency.py --workers 8
Add --verify to recompute and compare every archived array, receipt and CSV.
Draw 0 is the signed assignment. Draws 1–511 sample group assignments with
replacement at the observed number of U images in each product and split.
Readouts are descriptive because the cases were selected on these test images.
"""

from argparse import ArgumentParser
from bisect import bisect_right
from collections import defaultdict
import fcntl
from functools import lru_cache
from itertools import accumulate, chain
from math import comb, lcm
import multiprocessing as mp
import os
import random
import sys
from zipfile import ZipFile

import numpy as np

import cp_replay as replay
from common6 import keyset

DS, K = replay.DS, replay.K
REF = replay.REF
require, load, hashfile, digest = replay.require, replay.load, replay.hashfile, replay.digest
p, ev, TOL = replay.p, replay.cd.ev, replay.TOL
DEST = replay.ROOT / 'frequency'
TABLES = replay.OUT / 'frequency'
SEED, PERMUTATIONS = 42, 511
PHASES = ('cal', 'test')
ROLES = ('W', 'Bm', 'G')
FLAGS = ('raw', 'stable', 'spare', 'iso', 'omit', 'full')
OUTCOMES = ('gain', 'loss', 'same', 'mixed')
QUALITY = (*replay.co.DESCRIPTION, *replay.co.RANKS)
KEYS = ('cuts', 'labels', 'products', 'quality', 'omissions', *FLAGS)
LAST_AXIS = ('cuts', 'products', *PHASES)
ALL_CONTROLS = (1 << len(REF)) - 1
CONTEXT = None


def scope(rows):
    better = [i for i, row in enumerate(rows) if row['group'] == 'better']
    witness = [i for i, row in enumerate(rows) if row['group'] == 'grid'
               and row['gate'] == 'H03' and row['code'] == 'CP30' and row['arm'] == 'HF04152'
               and float(row['t']) == .35 and float(row['offset']) == 0.]
    selected = better + witness
    require(len(better) == 13 and len(witness) == 1
            and all(rows[i]['better'] == rows[i]['full'] == rows[i]['raw'] == '1' for i in selected)
            and len({rows[i]['case'] for i in selected}) == len(selected), 'P28 frequency scope')
    return selected


def choose_groups(groups, selected, draws, rng):
    """Sample uniformly conditional on the exact weighted total of selected images."""
    sizes = sorted(groups, reverse=True)
    counts = [len(groups[size]) for size in sizes]
    images = [size * count for size, count in zip(sizes, counts, strict=True)]
    capacity = list(accumulate(reversed(images)))[::-1] + [0]

    @lru_cache(None)
    def transitions(i, total):
        size, n = sizes[i], counts[i]
        lo = max(0, (total - capacity[i + 1] + size - 1) // size)
        hi = min(n, total // size)
        options, weights = [], []
        for k in range(lo, hi + 1):
            remaining = total - k * size
            tails = ways(i + 1, remaining)
            if tails:
                options.append(k)
                weights.append(comb(n, k) * tails)
        return options, list(accumulate(weights))

    def ways(i, total):
        if i == len(sizes):
            return int(total == 0)
        _, cumulative = transitions(i, total)
        return cumulative[-1] if cumulative else 0

    possible = ways(0, selected)
    require(possible > 0, 'impossible group frequency')
    for _ in range(draws):
        total = selected
        picks = []
        for i, size in enumerate(sizes):
            options, cumulative = transitions(i, total)
            branch = bisect_right(cumulative, rng.randrange(cumulative[-1])) if len(options) > 1 else 0
            k = options[branch]
            picks.extend(rng.sample(groups[size], k))
            total -= k * size
        yield picks


def assignments(rows, h, actual, draws, rng):
    """Keep H fixed. Group membership uses only the rows eligible inside H."""
    require(h.shape == actual.shape == (len(rows),)
            and h.dtype == actual.dtype == np.bool_ and not (actual & ~h).any(), 'mask eligibility')
    products = defaultdict(lambda: defaultdict(list))
    for j, row in enumerate(rows):
        groups = products[row['category']]
        if h[j]:
            groups[row['group_id']].append(j)

    routes = np.zeros((draws + 1, len(rows)), dtype=bool)
    routes[0] = actual
    audit = []
    for product in sorted(products):
        members = products[product]
        groups = defaultdict(list)
        for name in sorted(members):
            group = members[name]
            require(np.all(actual[group] == actual[group[0]]), 'split W choice in H group ' + name)
            groups[len(group)].append(group)
        eligible = np.flatnonzero(h & np.fromiter((r['category'] == product for r in rows), bool))
        selected = int(actual[eligible].sum())
        for i, picks in enumerate(choose_groups(groups, selected, draws, rng), 1):
            routes[i, list(chain.from_iterable(picks))] = True
        require((routes[:, eligible].sum(1) == selected).all(), 'shuffle changed product frequency')
        audit.append(dict(product=product, H_images=len(eligible), H_groups=len(members),
                          multirow_H_groups=sum(len(g) > 1 for g in members.values()),
                          U_images=selected, L_images=len(eligible) - selected,
                          original_U_groups=sum(bool(actual[g[0]]) for g in members.values())))
    require(not routes[:, ~h].any() and np.array_equal(routes[0], actual), 'original and H support')
    return routes, audit


def read_columns(path, key, indices):
    """Select columns without loading the signed 10,752-column calibration matrix."""
    with ZipFile(path) as archive, archive.open(key + '.npy') as stream:
        version = np.lib.format.read_magic(stream)
        readers = {(1, 0): np.lib.format.read_array_header_1_0, (2, 0): np.lib.format.read_array_header_2_0}
        require(version in readers, 'score archive NPY version')
        shape, fortran, dtype = readers[version](stream)
        require(len(shape) == 2 and not fortran and dtype == np.float64
                and all(0 <= i < shape[1] for i in indices), 'signed score matrix')
        matrix = np.empty((shape[0], len(indices)), dtype=dtype)
        for begin in range(0, shape[0], 128):
            end = min(begin + 128, shape[0])
            n = (end - begin) * shape[1]
            data = stream.read(n * dtype.itemsize)
            require(len(data) == n * dtype.itemsize, 'truncated score archive')
            matrix[begin:end] = np.frombuffer(data, dtype=dtype).reshape(end - begin, shape[1])[:, indices]
        require(not stream.read(1), 'oversized score archive')
    return matrix


def signed_inventory():
    """Bind the signed replay and its inputs with the recorded direct parent hashes."""
    seal = load(replay.LOCK)
    design = seal['design']
    require(seal['stamp'] == digest(design)
            and design['files'] == {k: hashfile(replay.HERE / k) for k in replay.FILES}
            and design['nominations'] == hashfile(replay.BANK / 'accepted.json')
            and all(hashfile(replay.run_dir(k) / 'accepted.json') == v for k, v in design['parents'].items()),
            'signed P28 replay plan')
    inputs = replay.run_dir(replay.TAG)
    receipt = load(inputs / 'accepted.json')
    meta = load(inputs / 'inputs.json')
    require(receipt['run'] == meta['run'] == inputs.name
            and receipt['stamp'] == meta['stamp'] == design['protocol']
            and receipt['inputs'] == hashfile(inputs / 'inputs.json')
            and meta['config'] == hashfile(inputs / 'config.json')
            and meta['indicators'] == hashfile(inputs / 'inputs.npz'), 'signed P28 indicators')
    rows, columns, aliases = replay.choices.inventory(design['protocol'])
    require([r['case'] for r in rows] == [r['case'] for r in aliases], 'replay case aliases')
    names = [column['arm'] for column in columns]
    require(names[:len(REF)] == list(REF) and len(names) == len(set(names)), 'original control order')
    lookup = {key: j for j, key in enumerate(names)}
    cases = [(rows[i], {r: lookup[aliases[i][r]] for r in (*ROLES, 'L', 'U')}, i) for i in scope(rows)]
    return seal['stamp'], inputs, meta, names, cases


def signed_library(d, inputs, bank, stamp, names, cases):
    inputs_dir, meta = inputs
    folder = replay.run_dir(replay.source(d))
    record, config = load(folder / 'accepted.json'), load(folder / 'config.json')
    path = folder / 'readout.npz'
    require(record['run'] == config['run'] == folder.name
            and record['stamp'] == config['scope']['stamp'] == stamp
            and record['dataset'] == config['scope']['dataset'] == d
            and record['columns'] == names
            and record['config'] == hashfile(folder / 'config.json')
            and record['archive'] == hashfile(path), 'signed replay ' + d)
    columns = sorted(set(range(len(REF))) | {i for _, alias, _ in cases for i in alias.values()})
    col = {source: j for j, source in enumerate(columns)}
    local = {row['case']: {role: col[i] for role, i in mapping.items()} for row, mapping, _ in cases}
    with np.load(path, allow_pickle=False) as f:
        require(set(f.files) == set((*KEYS, *PHASES)), 'signed readout fields')
        original = {}
        for name in KEYS:
            a = f[name]
            original[name] = a if name == 'labels' else a[..., columns] if name in LAST_AXIS else a[columns]
    queries, selectors = {}, {}
    case_indices = [i for _, _, i in cases]
    with np.load(replay.BANK / 'mask.npz', allow_pickle=False) as masks:
        bounds = np.r_[0, masks['stops']]
        selected = masks['selected'][case_indices]
    signed_masks = {}
    with np.load(inputs_dir / 'inputs.npz', allow_pickle=False) as markers:
        for ph in PHASES:
            _, rows = replay.cd.cohort(d, ph)
            prefix = f'{ph}-{d}'
            require(meta['order'][prefix] == record[ph] == keyset(rows), 'signed query order ' + prefix)
            h, values = (markers[f'{prefix}-{k}'] for k in ('trigger', 'values'))
            require(h.shape == (len(replay.NAMES), len(rows)) and h.dtype == np.bool_
                    and values.shape == (len(rows), len(replay.cm.NAMES)), 'signed indicators ' + prefix)
            j = replay.masks.ORDER.index((ph, d))
            left, right = bounds[j:j + 2]
            require(right - left == len(rows) and selected.dtype == np.bool_, 'signed mask order ' + prefix)
            signed_masks[ph] = {row['case']: mask[left:right] for (row, _, _), mask
                                in zip(cases, selected, strict=True)}
            selectors[ph] = h, values
            queries[ph] = rows
            original[ph] = read_columns(path, ph, columns)
    products = sorted({r['category'] for r in queries['cal']})
    require(products == record['products'] == sorted({r['category'] for r in queries['test']}),
            'signed product order ' + d)
    means = np.stack([bank[d, cat][0].mean(0) for cat in products])
    product_ids = {ph: np.asarray([products.index(r['category']) for r in queries[ph]]) for ph in PHASES}
    library = dict(d=d, selectors=selectors, signed_masks=signed_masks,
                   original=original, queries=queries, local=local,
                   means=means, products=products, product_ids=product_ids)
    proof = dict(run=folder.name, receipt=hashfile(folder / 'accepted.json'), archive=record['archive'],
                 order={ph: record[ph] for ph in PHASES}, thresholds=record['thresholds'],
                 columns=columns)
    return library, proof


def build_phase(library, case, ph, masks):
    mapping = library['local'][case['case']]
    signed = library['original'][ph]
    h = library['selectors'][ph][0][replay.NAMES.index(case['gate'])]
    mid = len(REF) + 1
    scores = np.empty((len(h), mid + len(masks) * 2), dtype=np.float64)
    scores[:, :len(REF)] = signed[:, :len(REF)]
    left, right = signed[:, mapping['L']], signed[:, mapping['U']]
    shift = (library['means'][:, replay.s.STATIC.index(case['high'])]
             - library['means'][:, replay.s.STATIC.index(case['low'])])[library['product_ids'][ph]]
    scores[:, len(REF)] = np.where(h, right, left)
    scores[:, mid::2] = np.where(masks.T, right[:, None], left[:, None])
    scores[:, mid + 1::2] = left[:, None] + np.where(masks.T, shift[:, None], 0.)
    return scores


def check_original(library, case, cal, test, result, at):
    cols = [*range(len(REF)), *(library['local'][case][role] for role in ROLES)]
    indices = np.r_[np.arange(len(REF)), at]
    fresh = dict(**result, cal=cal, test=test)
    original = library['original']
    for name in fresh:
        if name == 'labels':
            got, want = fresh[name], original[name]
        elif name in LAST_AXIS:
            got, want = fresh[name][..., indices], original[name][..., cols]
        else:
            got, want = fresh[name][indices], original[name][cols]
        require(got.dtype == want.dtype and np.array_equal(got, want),
                f'original P28 readout changed for {library["d"]} {case} {name}')


def strict_ap_bits(scores, labels, expected):
    """P26/P28 integer tie resolution within 1e-12 of any signed control."""
    truth = labels > 0
    denominator = lcm(*range(1, len(labels) + 1))
    weights = [0] + [denominator // j for j in range(1, len(labels) + 1)]
    den = denominator * int(truth.sum())
    control = expected[:len(REF)]
    numerators = [ev.num(scores[:, j], truth, weights) for j in range(len(REF))]
    require(np.max(np.abs(np.asarray([num / den for num in numerators]) - control)) <= ev.EPS,
            'signed KSDD2 comparator AP')
    estimates = expected[len(REF):]
    bits = ev.masks(control, 'gt')(estimates)
    near = np.any(np.abs(estimates[:, None] - control) <= ev.EPS, axis=1)
    for j in np.flatnonzero(near):
        value = ev.num(scores[:, len(REF) + j], truth, weights)
        require(abs(value / den - estimates[j]) <= ev.EPS, 'rational KSDD2 AP')
        bits[j] = sum(1 << k for k, ref in enumerate(numerators) if value > ref)
    return bits, near


def decisions(d, result, scores, indices):
    quality = result['quality']
    legacy = np.stack([result[key][indices] for key in FLAGS], axis=-1)
    flags = legacy.copy()
    if d == K:
        raw, n0 = strict_ap_bits(scores, result['labels'], quality[:, 8])
        rounded, n1 = strict_ap_bits(p.merge(scores), result['labels'], quality[:, 11])
        bits = np.column_stack((raw, raw & rounded))
        near = np.column_stack((n0, n1))
        did_pass = bits == ALL_CONTROLS
        flags = did_pass[(indices - len(REF))[..., None], [0, 1, 1, 0, 0, 1]]
    else:
        base = quality[:len(REF)]
        acts = quality[len(REF):, None]
        alarms = [(acts[:, :, m] > base[:, m]) & (acts[:, :, f] <= base[:, f])
                  for m, f in ((0, 1), (3, 4), (5, 6))]
        raw_auc = acts[:, :, 7] >= base[:, 7] - TOL
        merged_auc = acts[:, :, 10] >= base[:, 10] - TOL
        masks = np.stack((alarms[0] & raw_auc, np.logical_and.reduce(alarms) & raw_auc & merged_auc), axis=1)
        bits = (masks * (1 << np.arange(len(REF), dtype=np.uint32))).sum(axis=2, dtype=np.uint32)
        near = np.zeros(bits.shape, dtype=bool)
        require(np.array_equal((bits == ALL_CONTROLS)[indices - len(REF)], flags[..., :2]),
                'control comparison')
    return flags, legacy, bits[indices - len(REF)], near[indices - len(REF)]


def versus_gate(d, quality):
    """Same-arm H comparison uses the original P28 auxiliary tolerance."""
    delta = quality - quality[:, 2:3]
    if d == K:
        gain, loss = delta[..., 8] > TOL, delta[..., 8] < -TOL
        same = ~(gain | loss)
    else:
        m, f, a = (delta[..., j] for j in (0, 1, 7))
        gain = (m > 0) & (f <= 0) & (a >= -TOL)
        loss = (m < 0) & (f >= 0) & (a <= TOL)
        same = (m == 0) & (f == 0) & (np.abs(a) <= TOL)
    return delta, np.stack((gain, loss, same, ~(gain | loss | same)), axis=-1)


def score_case(library, row, permutations=PERMUTATIONS):
    d, case = library['d'], row['case']
    routes, score, h_masks, audit = {}, {}, {}, []
    for ph in PHASES:
        h, values = library['selectors'][ph]
        h = h[replay.NAMES.index(row['gate'])]
        z = values[:, replay.cm.NAMES.index(row['code'])]
        above = z >= float(row['t'])
        actual = h & (above if row['side'] == 'concentrated' else ~above)
        require(np.array_equal(actual, library['signed_masks'][ph][case]), 'signed assignment ' + case)
        seed = np.random.SeedSequence(SEED, spawn_key=(int(case[2:]), DS.index(d), PHASES.index(ph)))
        rng = random.Random(seed.generate_state(4).astype('<u4').tobytes())
        routes[ph], counts = assignments(library['queries'][ph], h, actual, permutations, rng)
        h_masks[ph] = h
        audit.extend(dict(case=case, dataset=d, split=ph, **r) for r in counts)
        score[ph] = build_phase(library, row, ph, routes[ph])
    draws = np.arange(permutations + 1)
    gate = len(REF)
    indices = np.column_stack((gate + 1 + 2 * draws, gate + 2 + 2 * draws, np.full_like(draws, gate)))
    names = (*REF, 'G', *(f'{role}{j:03}' for j in draws for role in ROLES[:2]))
    cols = [dict(mode='Bm' if k.startswith('Bm') else 'W') for k in names]
    _, result = replay.metrics(d, names, cols, *((library['queries'][ph], score[ph]) for ph in PHASES))
    check_original(library, case, score['cal'], score['test'], result, indices[0])
    flags, legacy, bits, near = decisions(d, result, score['test'], indices)
    quality = result['quality'][indices]
    delta, outcomes = versus_gate(d, quality)
    require(flags[0, 0, FLAGS.index('full')] and outcomes[0, 0, 0], 'signed original W ' + d + ' ' + case)
    arrays = dict(quality=quality, cuts=result['cuts'].T[indices],
                  products=result['products'].transpose(2, 0, 1)[indices],
                  omissions=result['omissions'][indices], labels=result['labels'],
                  flags=flags, replay_flags=legacy, controls=bits, exact_ap_near=near,
                  minus_G=delta, versus_G=outcomes, reference_quality=result['quality'][:gate],
                  reference_cuts=result['cuts'][:, :gate], reference_products=result['products'][..., :gate],
                  reference_omissions=result['omissions'][:gate])
    for ph in PHASES:
        arrays[ph + '_U'] = np.packbits(routes[ph], axis=-1, bitorder='little')
        arrays[ph + '_H'] = np.packbits(h_masks[ph], bitorder='little')
    return arrays, audit


def archive(path, arrays, verify):
    if not verify:
        return p.compress(path, arrays, False)
    with np.load(path, allow_pickle=False) as old:
        require(set(old.files) == set(arrays), 'archive fields changed ' + str(path))
        for name, actual in arrays.items():
            expected = old[name]
            require(expected.dtype == actual.dtype and np.array_equal(expected, actual),
                    'archive array changed ' + str(path) + ' ' + name)
    return hashfile(path)


def solve(task):
    d, i = task
    libraries, cases, verify = CONTEXT
    row = cases[i][0]
    case = row['case']
    arrays, audit = score_case(libraries[d], row)
    key = archive(DEST / d / (case + '.npz'), arrays, verify)
    print('replayed', case, d, flush=True)
    return (d, case), (key, audit, arrays['flags'], arrays['versus_G'], arrays['quality'])


def summary(case, dataset, flags, outcomes):
    for i, role in enumerate(ROLES):
        counts = dict(zip((*FLAGS, *OUTCOMES), (*flags[:, i].T, *outcomes[:, i].T), strict=True))
        for key in ('raw', 'full'):
            j = FLAGS.index(key)
            current, gate = flags[:, i, j], flags[:, 2, j]
            counts[key + '_gain_over_G'] = current & ~gate
            counts[key + '_loss_against_G'] = gate & ~current
            counts[key + '_net_over_G'] = current.astype(np.int8) - gate.astype(np.int8)
        for name, values in counts.items():
            yield dict(case=case, dataset=dataset, role=role, condition=name,
                       original=int(values[0]), permuted=int(values[1:].sum()),
                       permutations=len(values) - 1, including_original=int(values.sum()))


def effects(case, dataset, quality):
    for left, right in ((0, 2), (1, 2), (0, 1)):
        for name, delta in zip(QUALITY, (quality[:, left] - quality[:, right]).T, strict=True):
            values = delta[1:]
            yield dict(case=case, dataset=dataset, arm=ROLES[left], comparator=ROLES[right],
                       metric=name, original=float(delta[0]), permuted_mean=float(values.mean()),
                       permuted_min=float(values.min()), permuted_max=float(values.max()),
                       permutations=len(values))


def tables(cases, readouts, verify):
    case_rows, strata, counts, differences = [], [], [], []
    for row, _, _ in cases:
        case = row['case']
        case_rows.append(row)
        results, outcomes = [], []
        for d in DS:
            _, audit, flags, against, quality = readouts[d, case]
            strata.extend(audit)
            results.append(flags)
            outcomes.append(against)
            counts.extend(summary(case, d, flags, against))
            differences.extend(effects(case, d, quality))
        require(sum(r['H_images'] for r in strata if r['case'] == case) == int(row['triggered'])
                and sum(r['U_images'] for r in strata if r['case'] == case) == int(row['upper']),
                'signed total H and U ' + case)
        joint = np.logical_and.reduce(results)
        joint_outcome = np.logical_and.reduce(outcomes)[..., :3]
        joint_outcome = np.concatenate((joint_outcome, ~joint_outcome.any(-1, keepdims=True)), axis=-1)
        counts.extend(summary(case, 'joint', joint, joint_outcome))
    return {key: replay.checked_csv(TABLES / (key + '.csv'), rows, verify)
            for key, rows in (('cases', case_rows), ('strata', strata), ('summary', counts),
                              ('effects', differences))}


def run(workers, verify):
    global CONTEXT
    stamp, inputs, meta, names, cases = signed_inventory()
    bank = replay.s.library()
    libraries, proofs = {}, {}
    for d in DS:
        libraries[d], proofs[d] = signed_library(d, (inputs, meta), bank, stamp, names, cases)
    normal = replay.run_dir(replay.s.NORMAL)
    proof = dict(stamp=stamp, authorization=replay.AUTH, replay=hashfile(replay.LOCK),
                 choices=hashfile(replay.BANK / 'accepted.json'),
                 indicators=meta['indicators'], normal=hashfile(normal / 'accepted.json'),
                 libraries=proofs, cases=[row['case'] for row, _, _ in cases],
                 files={name: hashfile(replay.HERE / name) for name in
                        ('cp_frequency.py', 'test_cp_frequency.py', 'REPLAY.md', '../operations/control.py')},
                 seed=SEED, permutations=PERMUTATIONS, roles=list(ROLES), libraries_order=list(DS),
                 quality=list(QUALITY), flags=list(FLAGS), outcomes=list(OUTCOMES), controls=list(REF),
                 bits=['raw', 'stable'], ap_near=['raw', 'rounded'], products=list(replay.RAW),
                 selection='SeedSequence(42) by case number/library/split, Python Random within sorted products/groups',
                 rule='uniform subset of H groups at exact U image count, with replacement',
                 bitorder='little', python=sys.version.split()[0], numpy=np.__version__)
    replay.s.rs.fixed(DEST / 'protocol.json', proof, verify)
    CONTEXT = libraries, cases, verify
    jobs = [(d, j) for j in range(len(cases)) for d in DS]
    try:
        if workers == 1:
            results = dict(map(solve, jobs))
        else:
            with mp.get_context('fork').Pool(min(workers, len(jobs))) as pool:
                results = dict(pool.imap(solve, jobs))
    finally:
        CONTEXT = None
    require(len(results) == len(jobs), 'all library and case readouts')
    receipts = tables(cases, results, verify)
    archives = {f'{d}/{case}': value[0] for (d, case), value in results.items()}
    replay.s.rs.fixed(DEST / 'accepted.json',
                      dict(protocol=hashfile(DEST / 'protocol.json'), archives=archives, tables=receipts), verify)
    print('verified' if verify else 'accepted', len(archives), 'frequency archives', flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--verify', action='store_true')
    opts = parser.parse_args()
    require(opts.workers > 0 and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU workers only')
    if opts.verify:
        run(opts.workers, True)
    else:
        DEST.mkdir(parents=True, exist_ok=True)
        with (DEST / 'run.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(opts.workers, False)


if __name__ == '__main__':
    main()
