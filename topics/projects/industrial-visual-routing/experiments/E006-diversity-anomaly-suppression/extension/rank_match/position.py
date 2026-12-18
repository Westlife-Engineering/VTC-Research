"""P15e. Condition the P15d forward-minus-reverse AP contrast on AP192 ranks."""
import argparse
from collections import Counter, defaultdict
from itertools import product
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / 'ap_expectation')]

import expectation_run as ap
from analysis6 import checked_csv
from authority import AUTH, END, GUARD, allocate
from common6 import PLAN, R, csv_rows, digest, hashfile, keyset, load, put, require, run_dir
from normal_support import stable_array

last, prior, p = ap.last, ap.prior, ap.p
DS = ('KSDD2', 'VisA', 'MVTec')
PRODUCTS = dict(zip(DS, (1, 12, 15), strict=True))
LEVELS = (1, 2, 4, 8, 'exact')
KINDS = ('actual', 'removed', 'only')
ROUTES = ('forward', 'reverse')
SIDES = ('normal', 'anomaly', 'both', 'interaction')
TRUTH = ('normal', 'micro', 'other')
LIMIT = 4096
TOL = 1.e-12
SEED = (42, 15, 5)
NAME = 'rank-match-'
LOCK = R / 'extension/rank_match/protocol.json'
OUT = HERE / 'results'
FILES = ('PLAN.md', 'IMPLEMENTATION.md', 'position.py', 'test_position.py',
         '../operations/control.py', '../operations/context.py', '../authority.py', '../../runtime.sh')
PAYLOAD = None


def parent_tags(ds):
    return (ap.NAME + ds, last.NAME + ds, prior.NAME + ds, p.tag('test', ds),
            'adaptive-normal-responses')


def parent_hashes(ds):
    return {tag: hashfile(run_dir(tag) / 'accepted.json') for tag in parent_tags(ds)}


def protocol(path):
    record = load(path)
    require(digest(record['spec']) == record['stamp'], f'protocol digest {path}')
    return record


def lineage():
    """Check the historical chain without calling the archive or any Git command."""
    a, c, b, e = [protocol(path) for path in (ap.LOCK, last.LOCK, prior.LOCK, p.LOCK)]
    spec = a['spec']
    require(spec['prior'] == c['stamp'] and c['spec']['parent'] == b['stamp']
            and b['spec']['prior'] == e['stamp'], 'historical protocols disagree')
    require(spec['library'] == hashfile(ap.LIB)
            and spec['source'] == {name: hashfile(ap.HERE / name) for name in ap.FILES},
            'P15d kernel or source drift')
    require(KINDS == tuple(spec['kinds']) == ap.KINDS and LIMIT == ap.LIMIT == prior.REP + 1
            and ap.VARY[:2] == ROUTES and ap.LEVELS[-1] == 3
            and tuple(p.GROUP)[-1] == 'cdf' and p.DOSES[-1] == 1.
            and p.ARMS.index('AP192') == p.HOST[p.ANCHOR], 'P15d design drift')
    return a, c, b, e


def form():
    ancestors = lineage()
    parents = {}
    for ds in DS:
        tags = parent_tags(ds)
        values = parent_hashes(ds)
        a, c, b, e = [load(run_dir(tag) / 'accepted.json') for tag in tags[:4]]
        a_stamp, c_stamp, b_stamp, e_stamp = [record['stamp'] for record in ancestors]
        require(a['scope']['stamp'] == a_stamp and c['scope']['stamp'] == c_stamp
                and b['scope']['stamp'] == b_stamp and e['stamp'] == e_stamp,
                f'receipt scope {ds}')
        require(a['scope']['receipts'] == ancestors[0]['spec']['parents'][ds]
                and all(a['scope']['receipts'][tag] == values[tag] for tag in tags[1:4])
                and e['parents'][tags[-1]] == values[tags[-1]], f'receipt chain {ds}')
        parents[ds] = values
    return dict(
        source={name: hashfile(HERE / name) for name in FILES},
        authorization=AUTH, parents=parents,
        protocol={str(path.relative_to(R)): hashfile(path)
                  for path in (ap.LOCK, last.LOCK, prior.LOCK, p.LOCK)},
        library=hashfile(ap.LIB), products=PRODUCTS, levels=list(LEVELS), truth=list(TRUTH),
        kinds=list(KINDS), routes=list(ROUTES), sides=list(SIDES), assignments=LIMIT,
        seed=list(SEED), tail_tolerance=TOL, python=sys.version, numpy=np.__version__,
    )


def checked_file(root, receipt, name):
    path = root / name
    require(hashfile(path) == receipt['files'][name]['sha256'], f'upstream file drift {path}')
    return path


def strata(score, labels):
    """Keep every exact FP64 tie intact in all four midpoint-rank partitions."""
    require(score.shape == labels.shape and score.ndim == 1 and score.dtype == np.float64
            and np.isfinite(score).all() and np.isin(labels, range(len(TRUTH))).all(),
            'invalid AP192 rank inputs')
    rank = np.empty(len(score), dtype=np.float64)
    bands = np.empty((len(LEVELS), len(score)), dtype=np.int32)
    for truth in range(len(TRUTH)):
        ix = np.flatnonzero(labels == truth)
        if not ix.size:
            continue
        _, block, sizes = np.unique(score[ix], return_inverse=True, return_counts=True)
        upper = np.cumsum(sizes)
        lower = upper - sizes
        midpoint_twice = (lower + upper)[block]
        rank[ix] = (midpoint_twice + 1.) / 2.
        for j, level in enumerate(LEVELS[:-1]):
            bands[j, ix] = (level * midpoint_twice) // (2 * len(ix))
        bands[-1, ix] = block
    return rank, bands


def classes(labels, band, allow):
    _, index = np.unique(np.column_stack((labels, band)), axis=0, return_inverse=True)
    return np.where(allow, index, -1)


def validate_masks(masks, high, groups, limit):
    require(masks.shape == (limit, len(high)) and masks.dtype == np.bool_
            and np.array_equal(masks[0], high)
            and np.all(masks[:, groups == -1] == high[groups == -1]), 'mask or locked row drift')
    for group in np.unique(groups[groups >= 0]):
        ix = np.flatnonzero(groups == group)
        require((masks[:, ix].sum(axis=1) == high[ix].sum()).all(), 'changed risk count')


def pack_sides(masks, normal):
    """Store normal-only, anomaly-only and both using the very same draw."""
    both = np.packbits(masks, axis=-1)
    normal_bits = np.packbits(normal)
    anomaly_bits = np.packbits(~normal)
    actual = both[:, :1]
    return np.stack(((both & normal_bits) | (actual & anomaly_bits),
                     (both & anomaly_bits) | (actual & normal_bits), both), axis=2)


def integrate(plans, bank, mask):
    result = np.empty((len(plans), len(ROUTES)), dtype=np.float64)
    for j, route in enumerate(ROUTES):
        law = ap.probabilities(mask, bank, route)
        for k, plan in enumerate(plans):
            result[k, j] = plan.evaluate(law)[0]
    return result


def interaction(route_ap):
    """Return the three directional contrasts and their paired interaction."""
    delta = route_ap[..., 0] - route_ap[..., 1]
    normal, anomaly, both = np.moveaxis(delta, -2, 0)
    cross = (both - normal) - (anomaly - both[:, :1])
    require(np.array_equal(cross[:, 0], np.zeros_like(cross[:, 0])), 'nonzero actual interaction')
    return np.concatenate((delta, cross[:, :, None]), axis=2)


def support(labels, bands, high, allow, masks, score):
    """Expose empty bins, pure-risk bins and repeated rows in the recorded cells."""
    for j, level in enumerate(LEVELS):
        changed = np.count_nonzero(masks[j, 1:] != high, axis=0)
        for truth, name in enumerate(TRUTH):
            same_truth = labels == truth
            if level == 'exact':
                bin_ids = np.unique(bands[j, same_truth])
            else:
                bin_ids = range(level)
            for band in bin_ids:
                rows = same_truth & (bands[j] == band)
                open_rows = rows & allow
                eligible = int(open_rows.sum())
                eligible_high = int(np.count_nonzero(open_rows & high))
                eligible_low = eligible - eligible_high
                mixed = eligible_high > 0 and eligible_low > 0
                original_high = int(np.count_nonzero(rows & high))
                original_low = int(np.count_nonzero(rows & ~high))
                yield dict(level=level, truth=name, bin=int(band),
                           score_min=float(score[rows].min()) if rows.any() else '',
                           score_max=float(score[rows].max()) if rows.any() else '',
                           rows=original_high + original_low, high=original_high, low=original_low,
                           locked=int(np.count_nonzero(rows & ~allow)),
                           eligible=eligible, eligible_high=eligible_high, eligible_low=eligible_low,
                           exchangeable=eligible if mixed else 0,
                           exchangeable_high=eligible_high if mixed else 0,
                           exchangeable_low=eligible_low if mixed else 0,
                           expected_changed=2. * eligible_high * eligible_low / eligible if mixed else 0.,
                           sampled_changed=float(changed[rows].sum() / (masks.shape[1] - 1)))


COUNT_FIELDS = ('rows', 'high', 'low', 'locked', 'eligible', 'eligible_high', 'eligible_low',
                'exchangeable', 'exchangeable_high', 'exchangeable_low', 'expected_changed',
                'sampled_changed')


def count_rows(ds, cat, cells, products):
    for level, part in product(LEVELS, (*TRUTH, 'anomaly', 'both')):
        names = TRUTH if part == 'both' else TRUTH[1:] if part == 'anomaly' else (part,)
        rows = [c for c in cells if c['level'] == level and c['truth'] in names]
        yield dict(dataset=ds, category=cat, products=products, level=level, part=part,
                   partitions=len(rows), nonempty=sum(c['rows'] > 0 for c in rows),
                   exchangeable_partitions=sum(c['exchangeable'] > 0 for c in rows),
                   **{name: sum(c[name] for c in rows) for name in COUNT_FIELDS})


def summarize(ds, cat, values, tables, coverage):
    """One empirical maximum over the 60 paired, unstandardized deviations."""
    require(values.shape[0] == len(LEVELS) and values.shape[2:] == (len(SIDES), len(KINDS))
            and values.shape[1] > 1 and np.isfinite(values).all(), 'summary shape')
    center = values.mean(axis=1, keepdims=True)
    deviation = np.abs(values - center)
    maximum = deviation.max(axis=(0, 2, 3))
    radius = float(np.quantile(maximum, .95, method='higher'))
    total = len(maximum)
    for j, k, b in product(range(len(LEVELS)), range(len(SIDES)), range(len(KINDS))):
        v = values[j, :, k, b]
        actual, random = float(v[0]), v[1:]
        mean = float(random.mean())
        d = deviation[j, 0, k, b]
        left, right = np.quantile(random, [.025, .975])
        hits = int(np.count_nonzero(deviation[j, :, k, b] >= d - TOL))
        joint = int(np.count_nonzero(maximum >= d - TOL))
        support_n = coverage[LEVELS[j], SIDES[k]]
        tables.append(dict(dataset=ds, category=cat, level=LEVELS[j], side=SIDES[k], kind=KINDS[b],
                           actual=actual, random_mean=mean, gap=actual-mean, q025=float(left), q975=float(right),
                           center=float(center[j, 0, k, b]), deviation=float(d), all_draws=total,
                           trials=total-1, tail_count=hits, joint_count=joint, tail=hits/total,
                           joint_tail=joint/total, joint_radius=radius,
                           family=len(LEVELS)*len(SIDES)*len(KINDS), exchangeable=support_n))
    return center[:, 0], maximum


def coverage_for(cells):
    result = {}
    for level in LEVELS:
        matched = [c for c in cells if c['level'] == level]
        normal = sum(c['exchangeable'] for c in matched if c['truth'] == 'normal')
        anomaly = sum(c['exchangeable'] for c in matched if c['truth'] != 'normal')
        joint = normal + anomaly if normal and anomaly else 0
        for side, value in zip(SIDES, (normal, anomaly, normal + anomaly, joint), strict=True):
            result[level, side] = value
    return result


def source_data(ds, spec):
    tags = parent_tags(ds)
    a_root, c_root, b_root, e_root, _ = [run_dir(tag) for tag in tags]
    for tag in tags:
        require(hashfile(run_dir(tag) / 'accepted.json') == spec['parents'][ds][tag],
                f'input changed {tag}')
    a, c, b, e = [load(root / 'accepted.json') for root in (a_root, c_root, b_root, e_root)]
    rows, scores, meta = p.data('test', ds, e['stamp'])
    require(scores.dtype == np.float64, 'AP192 must use original FP64 scores')
    products = {v['category']: v for v in csv_rows(checked_file(b_root, b, 'products.csv'))}
    cats = sorted({r['category'] for r in rows})
    require(cats == sorted(products) and len(cats) == PRODUCTS[ds], 'wrong products')
    group_size = Counter(t['group_id'] for t in rows)
    for ordinal, cat in enumerate(cats):
        idx = np.flatnonzero([row['category'] == cat for row in rows])
        items = [rows[k] for k in idx]
        require(products[cat]['keyset'] == keyset(items), f'P15b row identity {ds}/{cat}')
        def read(root, rec, name):
            return np.load(checked_file(root, rec, name), mmap_mode='r', allow_pickle=False)
        mask = read(c_root, c, f'masks-3-{cat}.npy')
        draw = read(a_root, a, f'draws-{cat}.npy')
        actual = read(a_root, a, f'actual-{cat}.npy')
        require(draw.shape == (len(ap.LEVELS), len(KINDS), LIMIT, len(ap.PATHS))
                and draw.dtype == actual.dtype == np.float64
                and np.array_equal(draw[-1, :, 0], actual), f'P15d assignment identity {ds}/{cat}')
        anchor = np.take(draw[-1], [ap.PATHS.index(route) for route in ROUTES], axis=-1).transpose(1, 0, 2)
        probability = meta['probability'][idx, -1, -1]
        require(probability.shape == (len(idx), 2, 19)
                and np.isfinite(probability).all() and probability.min() >= 0.
                and np.max(abs(probability.mean(axis=1) - 1./19)) < 1.e-13, 'P15d cdf law')
        bank = (None, probability[:, 0], probability[:, 1])
        labels = prior.labels(items)
        high = meta['risk'][idx] >= 2.
        allow = np.array([group_size[row['group_id']] == 1 for row in items])
        score = scores[idx, p.ARMS.index('AP192')]
        mu = p.normal_response(ds, cat).mean(axis=0)
        endpoints = prior.variants(scores, idx, mu)
        require(tuple(endpoints) == KINDS and 0 < np.count_nonzero(labels) < len(labels), 'AP endpoints')
        plans = tuple(ap.ExpectedAP(endpoints[kind], labels > 0) for kind in KINDS)
        yield cat, (ordinal, plans, bank, mask, anchor, labels, high, allow, score, keyset(items))


def prepare(ds, cat, loaded):
    ordinal, plans, bank, old, anchor, labels, high, allow, score, order = loaded
    ranks, bands = strata(score, labels)
    require(old.shape == (LIMIT, len(high)) and old.dtype == np.bool_, 'P15c mask layout')
    masks = np.empty((len(LEVELS), LIMIT, len(high)), dtype=np.bool_)
    for j, level in enumerate(LEVELS):
        groups = classes(labels, bands[j], allow)
        if j == 0:
            masks[j] = old
            require(np.array_equal(masks[j], old), 'P15c mask drift')
        else:
            masks[j] = last.shuffle(high, groups, [*SEED, j, DS.index(ds), ordinal])
        validate_masks(masks[j], high, groups, LIMIT)
    cells = [dict(dataset=ds, category=cat, **row)
             for row in support(labels, bands, high, allow, masks, score)]
    rows = [dict(dataset=ds, category=cat, row=i, keyset=order, truth=TRUTH[labels[i]],
                 high=int(high[i]), singleton=int(allow[i]), ap192=float(score[i]), midrank=float(ranks[i]),
                 **{f'bin_{level}': int(bands[j, i]) for j, level in enumerate(LEVELS)})
            for i in range(len(labels))]
    return plans, bank, masks, anchor, labels, cells, rows


def check_anchor(calculated, anchor):
    np.testing.assert_allclose(calculated, anchor, atol=TOL, rtol=0.)
    np.testing.assert_allclose(calculated[..., 0] - calculated[..., 1],
                               anchor[..., 0] - anchor[..., 1], atol=TOL, rtol=0.)


def preflight(spec):
    suite = unittest.defaultTestLoader.loadTestsFromName('test_position')
    tests = unittest.TextTestRunner(verbosity=2).run(suite)
    require(tests.wasSuccessful() and not tests.skipped and tests.testsRun >= 7, 'P15e mock preflight')
    for ds in DS:
        for cat, loaded in source_data(ds, spec):
            plans, bank, masks, anchor, _, cells, rows = prepare(ds, cat, loaded)
            sample = [0, LIMIT//2, LIMIT-1]
            integrated = np.stack([integrate(plans, bank, masks[0, i]) for i in sample])
            check_anchor(integrated, anchor[sample])
            cover = coverage_for(cells)
            print('static', ds, cat, 'rows', len(rows), 'exact exchangeable',
                  cover['exact', 'both'], 'exact interaction', cover['exact', 'interaction'], flush=True)
    require(form() == spec, 'preflight source drift')
    return tests.testsRun


def pool_setup(payload):
    global PAYLOAD
    PAYLOAD = payload


def chunk(task):
    cat, first, last_index = task
    plans, bank, unique = PAYLOAD[cat]
    start = time.process_time()
    masks = np.unpackbits(unique[first:last_index], axis=1, count=plans[0].shape[0]).astype(bool)
    return task, np.stack([integrate(plans, bank, mask) for mask in masks]), time.process_time()-start


def save_array(path, array, verify):
    return dict(shape=list(array.shape), dtype=str(array.dtype), sha256=stable_array(path, array, verify))


def collect(ds, folder, spec, workers, verify):
    products = {}
    tables = defaultdict(list)
    files = {}
    jobs = []
    payload = {}
    for cat, loaded in source_data(ds, spec):
        plans, bank, masks, anchor, labels, cells, rows = prepare(ds, cat, loaded)
        packed = pack_sides(masks, labels == 0)
        flat = packed.reshape(-1, packed.shape[-1])
        unique, inverse = np.unique(flat, axis=0, return_inverse=True)
        inverse = inverse.reshape(packed.shape[:-1])
        results = np.full((len(unique), len(KINDS), len(ROUTES)), np.nan)
        products[cat] = (results, inverse, anchor, cells)
        payload[cat] = (plans, bank, unique)
        count = len(labels)
        step = 64 if count >= 500 else 192 if count >= 120 else 384
        jobs.extend((cat, i, min(i+step, len(unique))) for i in range(0, len(unique), step))
        tables['cells'].extend(cells)
        tables['rows'].extend(rows)
        name = f'masks-{cat}.npy'
        files[name] = save_array(folder / name, masks, verify)
        print(ds, cat, 'assignments', len(flat), 'distinct masks', len(unique), flush=True)
    jobs.sort(key=lambda job: -payload[job[0]][0][0].shape[0])
    cpu = 0.
    start = time.monotonic()
    with mp.get_context('fork').Pool(workers, initializer=pool_setup, initargs=(payload,)) as pool:
        for j, (task, result, seconds) in enumerate(pool.imap_unordered(chunk, jobs, chunksize=1), 1):
            if not verify:
                require(time.time() < END, 'execution target elapsed')
            cat, lo, hi = task
            target = products[cat][0][lo:hi]
            require(np.isnan(target).all() and np.isfinite(result).all()
                    and np.all((result > 0.) & (result <= 1. + TOL)), 'invalid integral result')
            target[:] = result
            cpu += seconds
            if j % 16 == 0 or j == len(jobs):
                print(ds, j, len(jobs), 'elapsed', round(time.monotonic()-start, 2), 'worker CPU',
                      round(cpu, 2), flush=True)

    ap_arrays = []
    delta_arrays = []
    macro_coverage = Counter()
    for cat, (unique, inverse, anchor, cells) in products.items():
        require(np.isfinite(unique).all(), 'missing AP results')
        route_ap = unique[inverse]
        check_anchor(route_ap[0, :, SIDES.index('both')], anchor)
        expected_actual = np.broadcast_to(anchor[0], route_ap[:, 0].shape)
        check_anchor(route_ap[:, 0], expected_actual)
        delta = interaction(route_ap)
        coverage = coverage_for(cells)
        macro_coverage.update(coverage)
        counts = list(count_rows(ds, cat, cells, 1))
        for row in counts:
            row['interaction_supported'] = int(coverage[row['level'], 'interaction'] > 0)
        tables['counts'].extend(counts)
        center, maximum = summarize(ds, cat, delta, tables['summary'], coverage)
        for stem, array in (('ap', route_ap), ('delta', delta), ('center', center), ('maximum', maximum)):
            name = f'{stem}-{cat}.npy'
            files[name] = save_array(folder / name, array, verify)
        ap_arrays.append(route_ap)
        delta_arrays.append(delta)
        print(ds, cat, 'P15c masks and P15d route AP aligned', LIMIT, flush=True)

    macro_ap = np.mean(ap_arrays, axis=0)
    macro_delta = np.mean(delta_arrays, axis=0)
    np.testing.assert_allclose(interaction(macro_ap), macro_delta, atol=TOL, rtol=0.)
    all_counts = list(count_rows(ds, 'ALL', tables['cells'], len(products)))
    for row in all_counts:
        row['interaction_supported'] = int(macro_coverage[row['level'], 'interaction'] > 0)
    tables['counts'].extend(all_counts)
    center, maximum = summarize(ds, 'ALL', macro_delta, tables['summary'], macro_coverage)
    for stem, array in (('ap', macro_ap), ('delta', macro_delta), ('center', center), ('maximum', maximum)):
        name = f'{stem}-ALL.npy'
        files[name] = save_array(folder / name, array, verify)
    require(len(products) == PRODUCTS[ds] and len(tables['summary']) == 60*(len(products)+1),
            'incomplete comparison inventory')
    return tables, files, cpu


def check():
    mark = protocol(LOCK)
    require(mark['spec'] == form(), 'P15e dependency drift')
    return mark


def run(verify, workers):
    mark = check()
    spec = mark['spec']
    all_tables = defaultdict(list)
    for ds in DS:
        parents = [run_dir(tag).name for tag in parent_tags(ds)]
        scope = dict(stamp=mark['stamp'], dataset=ds, receipts=spec['parents'][ds])
        start = time.time()
        if not verify:
            require(start < END, 'execution target elapsed')
        tag = NAME + ds
        folder = run_dir(tag) if verify else allocate(tag, parents, **scope)
        cfg = load(folder / 'config.json')
        require(cfg['scope'] == scope and cfg['run'] == folder.name and cfg['parents'] == parents
                and cfg['plan'] == PLAN and cfg['authorization'] == AUTH and cfg['budgets'] == GUARD
                and mark['sealed'] <= cfg['created'] < END, 'invalid registration')
        tables, files, cpu = collect(ds, folder, spec, workers, verify)
        for name, rows in tables.items():
            files[name + '.csv'] = checked_csv(folder / (name + '.csv'), rows, verify)
            all_tables[name].extend(rows)
        receipt = dict(files=files, scope=scope, configuration=hashfile(folder / 'config.json'), run=folder.name)
        require(parent_hashes(ds) == scope['receipts'], 'changed parent input')
        dest = folder / 'accepted.json'
        if not verify and not dest.exists():
            put(dest, dict(**receipt, start=start, sealed=time.time(), workers=workers, worker_cpu=cpu),
                pretty=True)
        require(all(load(dest)[k] == v for k, v in receipt.items()), 'acceptance drift')
        all_tables['receipts'].append(dict(dataset=ds, run=folder.name, stamp=mark['stamp'],
                                          evidence=hashfile(dest), files=len(files)))
        print('verified', ds, folder.name, len(files), round(time.time()-start, 2), flush=True)
    require(check() == mark, 'protocol drift during calculation')
    for name in ('summary', 'counts', 'receipts'):
        print(name, checked_csv(OUT / (name + '.csv'), all_tables[name], verify), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('static', 'seal', 'run'))
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and args.workers > 0, 'CPU run required')
    require(not args.verify or args.mode == 'run', '--verify applies to run')
    if args.mode == 'run':
        run(args.verify, args.workers)
    else:
        if args.mode == 'seal':
            require(not LOCK.exists() and time.time() < END, 'already sealed or expired')
        spec = form()
        tests = preflight(spec)
        if args.mode == 'seal':
            put(LOCK, dict(spec=spec, stamp=digest(spec), sealed=time.time(), tests=tests), pretty=True)
            print('sealed', check()['stamp'], flush=True)
        else:
            print('static', digest(spec), 'tests', tests, flush=True)


if __name__ == '__main__':
    main()
