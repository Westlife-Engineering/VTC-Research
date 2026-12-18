"""P22 CPU-only comparison over every shared threshold state of the signed P13 routes."""
import argparse
from collections import defaultdict
from itertools import product
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

DIR = Path(__file__).resolve().parent
EXT = DIR.parent
TRANSMISSION = EXT / 'transmission'
CHALLENGERS = EXT / 'challengers'
sys.path[:0] = [str(EXT), str(TRANSMISSION), str(EXT / 'adaptive')]

from analysis6 import checked_csv, keyed
from common6 import DS, R, csv_rows, digest, hashfile, keyset, load, require, run_dir
from control_bands import CONTROLS
from normal_support import stable_array
from policy_run import fixed
import thresholds as th

OUT = DIR / 'results' / 'continuous'
RUN = R / 'extension' / 'pressure' / 'continuous'
TOL = 1.e-14
GRID_TOL = 1.e-12
MICRO, FP, TP, AUC, AP, MICRO_AT_05 = range(len(th.NAMES))
METRICS = tuple(
    (k, j, f'{ds}_{th.NAMES[j]}')
    for k, ds in enumerate(DS)
    for j in ((MICRO, FP, AUC) if ds != 'KSDD2' else (AP,))
)


def checked_hash(path, sha256):
    require(hashfile(path) == sha256, f'SHA-256 mismatch: {path}')
    return sha256


def signed(path, sha256=None):
    if sha256 is not None:
        checked_hash(path, sha256)
    require(not path.stat().st_mode & 0o222, f'unsealed receipt: {path}')
    return load(path)


def protocol(path, source_dir, expected=None, study=False):
    receipt = signed(path, expected)
    spec = receipt['spec']
    stamp = receipt['stamp']
    require(digest(spec) == stamp, f'protocol digest: {path}')
    design = spec['study'] if study else spec
    for name, fingerprint in design['sources' if study else 'files'].items():
        checked_hash(source_dir / name, fingerprint)
    return stamp, design


def report(ds, group, stamp, assessment_sha, report_sha, arms):
    """Follow the assessment's report, registration, parent and batch signatures."""
    tag = f'{group}-assess-{ds}'
    root = run_dir(tag)
    assessment = signed(root / 'accepted.json', assessment_sha)
    config = signed(root / 'config.json', assessment['registered'])
    design = assessment['config']
    expect = {name: checked_hash(run_dir(name) / 'accepted.json', sha)
              for name, sha in design['parents'].items()}
    require(config['tag'] == tag and config['run'] == assessment['run'] == root.name
            and config['scope']['design'] == design
            and set(config['parents']) == {run_dir(name).name for name in expect}
            and design['dataset'] == ds and design['stamp'] == stamp
            and tuple(design['arms']) == arms, f'assessment identity: {tag}')
    done = signed(root / 'report' / 'accepted.json', report_sha)
    require(done['stamp'] == stamp and done['source'] == assessment_sha
            and 'quality' in done['files'] and 'by_product' in done['files'],
            f'report identity: {tag}')
    require({int(x) for x in assessment['batches']} == set(range(0, len(arms), design['block'])),
            f'batch coverage: {tag}')
    for index, fingerprint in assessment['batches'].items():
        folder = root / 'batches' / f'{int(index):05}'
        batch = signed(folder / 'accepted.json', fingerprint)
        require(set(batch['arrays']) == {'draws', 'summary'}, f'batch coverage: {folder}')
        for name, sha in batch['arrays'].items():
            checked_hash(folder / f'{name}.npy', sha)
    for name, signature in done['files'].items():
        path = root / 'report' / (name + '.csv')
        checked_hash(path, signature['sha256'])
        require(path.stat().st_size == signature['bytes'], f'bytes: {path}')
    rows = csv_rows(root / 'report' / 'quality.csv')
    require(len(rows) == done['files']['quality']['rows'] and tuple(row['arm'] for row in rows) == arms
            and all(row['dataset'] == ds and row['category'] == 'ALL' for row in rows),
            f'quality identity: {tag}')
    return root, assessment, done, keyed(rows, 'arm')


def step_receipt(ds, phase, stamp, routes, witness, keys):
    tag = f'continuum-{phase}-{ds}'
    root = run_dir(tag)
    receipt = signed(root / 'accepted.json', witness['calibration' if phase == 'cal' else 'states'])
    channel = f'channel-{phase}-{ds}'
    parents = [channel]
    if phase == 'test':
        parents.append(f'continuum-cal-{ds}')
    config = signed(root / 'config.json')
    children = {p: signed(run_dir(p) / 'accepted.json', receipt['parents'][p]) for p in parents}
    require(receipt['run'] == root.name == witness['cal' if phase == 'cal' else 'test']
            and receipt['phase'] == phase and receipt['dataset'] == ds and receipt['stamp'] == stamp
            and receipt['keys'] == keys[channel] == children[channel]['order']
            and config['tag'] == tag and config['run'] == root.name
            and config['scope'] == dict(protocol=stamp, phase=phase, dataset=ds, inputs=receipt['parents'])
            and set(receipt['parents']) == set(parents)
            and config['parents'] == [run_dir(p).name for p in parents]
            and all(v['sealed'] <= config['created'] for v in children.values())
            and config['created'] <= receipt['sealed'], f'step identity: {tag}')
    names = [f'{s}-{m}.npy' for s, m in routes]
    expected = {f'{i:02d}-{name}' for i in range(len(receipt['categories'])) for name in names}
    if phase == 'test':
        expected.update('all-' + name for name in names)
    require(set(receipt['files']) == expected, f'step file coverage: {tag}')
    for name, fingerprint in receipt['files'].items():
        checked_hash(root / name, fingerprint)
    require(receipt['product_states'] == int(witness['normal_states' if phase == 'cal' else 'product_states'])
            and receipt['pooled_states'] == (int(witness['pooled']) if phase == 'test' else 0),
            f'step state totals: {tag}')
    return root, receipt


def scores(rows, arms, fields=th.NAMES):
    return np.asarray([[float(rows[arm][metric]) for metric in fields] for arm in arms])


def bounds(controls):
    """Componentwise requirements for beating every selected static arm."""
    return np.column_stack((controls[..., MICRO].max(axis=1), controls[..., FP].min(axis=1),
                            controls[..., AUC].max(axis=1), controls[..., AP].max(axis=1)))


def pass_flags(values, limits):
    out = ((values[..., MICRO] > limits[:, 0]) & (values[..., FP] <= limits[:, 1])
           & (values[..., AUC] >= limits[:, 2] - TOL))
    out[:, -1] = values[:, -1, AP] > limits[-1, 3]
    return out


def joined(tables):
    require(len(tables) == len(DS) and all(
        table.ndim == 2 and table.shape[1] == 1 + len(th.NAMES) and len(table) > 0
        and np.isfinite(table[:-1, 0]).all() and table[-1, 0] == np.inf
        and (np.diff(table[:, 0]) > 0).all() and np.isfinite(table[:, 1:]).all()
        for table in tables), 'invalid dataset step table')
    grid = np.unique(np.concatenate([table[:, 0] for table in tables]))
    values = np.stack([table[th.at(table[:, 0], grid), 1:] for table in tables], axis=1)
    return grid, values


def number(value):
    return float(value) if np.isfinite(value) else 'inf' if value > 0 else '-inf'


def extrema(values):
    if not len(values):
        return {}
    return {f'{name}_{end}': float(fn(values[:, k, j]))
            for k, j, name in METRICS for end, fn in (('min', np.min), ('max', np.max))}


def summarize(grid, mask, indices):
    ranges = list(th.ranges(grid, mask))
    return dict(passing_states=int(mask.sum()), passing_grid=int(mask[indices].sum()),
                regions=len(ranges), total_width=number(sum(right - left for left, right, _, _ in ranges))), ranges


def pressure(values, limits, strict, ap_ok=None):
    micro = values[:, :-1, MICRO]
    auc = values[:, :-1, AUC]
    ap = values[:, -1, AP]
    micro_ok = micro > limits[:-1, 0] if strict else micro >= limits[:-1, 0]
    if ap_ok is None:
        ap_ok = ap > limits[-1, 3] if strict else ap >= limits[-1, 3]
    eligible = (micro_ok & (auc >= limits[:-1, 2] - TOL)).all(axis=1) & ap_ok
    return eligible, (values[:, :-1, FP] - limits[:-1, 1]).astype(np.int64)


def ap_numerator(score, labels, multiplier):
    """Exact tied AP with the common denominator LCM(1,...,n) * positive_count."""
    order = np.argsort(-score, kind='stable')
    ranked = score[order]
    end = np.r_[np.flatnonzero(ranked[1:] != ranked[:-1]), len(order) - 1]
    total = labels[order].cumsum()[end]
    block = np.diff(total, prepend=0)
    return sum(int(inc * cum) * multiplier[e + 1]
               for e, inc, cum in zip(end, block, total, strict=True) if inc)


def k_sources(stamp, arms, static_receipt):
    """Read the signed KSDD2 answer matrix and use the original P13 events."""
    import continuum as source

    ds = DS[-1]
    study = source.study
    q, matrix, _ = study.data('test', ds, stamp)
    map_tag = study.prior.maps.tag('test', ds)
    map_path = run_dir(map_tag) / 'accepted.json'
    map_seal = signed(map_path)
    features = study.prior.maps.fields('test', ds, map_seal['stamp'])
    labels = np.array([r['gold'] for r in q], dtype=np.int64)
    require(set(r['category'] for r in q) == {'surface'} and set(labels) == {0, 1},
            'KSDD2 AP scope')
    denominator = math.lcm(*range(1, len(q) + 1))
    multiplier = [0, *(denominator // rank for rank in range(1, len(q) + 1))]
    denominator *= int(labels.sum())
    signed_raw = {}
    static_scores = {}
    for name in (f'extra-test-{ds}', f'challenge-test-{ds}'):
        folder = run_dir(name)
        rec = signed(folder / 'accepted.json', static_receipt['config']['parents'][name])
        fingerprint = checked_hash(folder / 'scores.npy', rec['scores_sha256'])
        x = np.load(folder / 'scores.npy', mmap_mode='r', allow_pickle=False)
        require(rec['order'] == keyset(q) and x.shape == (len(q), len(rec['arms'])),
                f'KSDD2 raw score alignment: {name}')
        for j, a in enumerate(rec['arms']):
            if a in arms:
                require(np.array_equal(static_scores.setdefault(a, x[:, j]), x[:, j]),
                        f'KSDD2 duplicate raw arm differs: {a}')
        signed_raw[name + '_scores_sha256'] = fingerprint
    for a in CONTROLS:
        np.testing.assert_array_equal(static_scores[a], matrix[:, study.design.ARMS.index(a)])
    choices = source.p.endpoints(source.normal_response(ds, 'surface'))[0]
    panels = {route: (events, scores) for route, events, scores, raw_label in
              source.curves(q, matrix, features, 'surface', choices)
              if np.array_equal(raw_label > 0, labels > 0)}
    reference = [ap_numerator(static_scores[arm], labels, multiplier) for arm in arms]
    signed_raw['shape-test-KSDD2_receipt_sha256'] = hashfile(map_path)
    signed_raw['channel-test-KSDD2_scores_sha256'] = load(run_dir(f'channel-test-{ds}')/'accepted.json')['scores']
    return panels, labels, multiplier, denominator, reference, matrix, study.design.ARMS, signed_raw


def exact_ap_flags(t, points, events, answers, compare, champion, labels, multiplier, denominator):
    """Only potentially roundoff-sensitive comparisons need the exact numerator."""
    strict = points[:, None] > compare
    weak = points[:, None] >= compare
    close = np.abs(points[:, None] - compare) <= GRID_TOL
    use = np.flatnonzero(close.any(axis=1))
    if not len(use):
        return strict, weak
    last_inf = t[use[-1]] == np.inf
    evaluate = t[use] if last_inf else np.r_[t[use], np.inf]
    cache = {}
    for sl, picked in th.batches(events, answers, evaluate):
        for index, score in zip(use[sl], picked):
            key = score.tobytes()
            num = cache.get(key)
            if num is None:
                num = ap_numerator(score, labels, multiplier)
                cache[key] = num
            require(abs(num / denominator - points[index]) <= GRID_TOL,
                    f'KSDD2 exact AP disagrees with signed AP at t={t[index]}')
            for j in np.flatnonzero(close[index]):
                strict[index, j] = num > champion[j]
                weak[index, j] = num >= champion[j]
    return strict, weak


def pareto(pairs):
    """Return distinct nondominated nonnegative count pairs, lexicographically ordered."""
    out = []
    best = np.inf
    for a, b in np.unique(pairs, axis=0):
        if b < best:
            out.append((int(a), int(b)))
            best = b
    return out


def verify_grid(ds, route, tables, arms, thresholds, book, products, published):
    data = tables[0]
    points = data[th.at(data[:, 0], thresholds), 1:]
    expected = scores(book, arms)
    np.testing.assert_array_equal(points[:, :3], expected[:, :3])
    error = float(np.abs(points - expected).max())
    require(error <= GRID_TOL, f'signed dataset grid: {ds} {route}')
    old = book['AP192']
    old_mask = ((points[:, MICRO] > float(old['micro_tp'])) & (points[:, FP] <= float(old['fp']))
                & (points[:, AUC] >= float(old['auroc']) - 4 * np.finfo(float).eps))
    np.testing.assert_array_equal(old_mask, [int(book[a]['AP192_strict']) for a in arms])
    for a, threshold in zip(arms, thresholds, strict=True):
        row = published[ds, a]
        require((row['signal'], row['mode']) == route and float(row['t']) == threshold
                and all(float(row[k]) == float(book[a][k]) for k in th.NAMES),
                f'published P13 grid: {ds} {a}')
    local_error = 0.
    for category, table in zip(products, tables[1:], strict=True):
        points = table[th.at(table[:, 0], thresholds), 1:]
        rows = {a: products[category][a] for a in arms}
        expected = scores(rows, arms, (*th.NAMES[:-1], 'micro_tp_at_05'))
        np.testing.assert_array_equal(points[:, :3], expected[:, :3])
        local_error = max(local_error, float(np.abs(points - expected).max()))
    require(local_error <= GRID_TOL, f'signed product grid: {ds} {route}')
    return error, local_error


def published_static_receipts(ds):
    path = CHALLENGERS / 'results/evaluation' / ds / 'receipts.csv'
    kinds = {'statistics_seal', 'statistics_accepted', 'report_accepted', 'report_quality'}
    return keyed((row for row in csv_rows(path) if row['kind'] in kinds), 'kind')


def run(verify):
    start = time.monotonic()
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'source the CPU-only E006 runtime')
    p13 = TRANSMISSION / 'results'
    paths = keyed(csv_rows(p13 / 'paths.csv'), 'dataset')
    receipts = keyed(csv_rows(p13 / 'receipts.csv'), 'dataset')
    published = keyed(csv_rows(p13 / 'curves.csv'), 'dataset', 'arm')
    p5 = published_static_receipts(DS[0])
    lock13 = R / 'extension/transmission/protocol.json'
    lock5 = R / 'extension/challengers/statistics.json'
    stamp13, p13_spec = protocol(lock13, TRANSMISSION, study=True)
    stamp5, p5_spec = protocol(lock5, CHALLENGERS, p5['statistics_seal']['sha256'])
    inv = p13_spec['paths']
    thresholds = np.asarray(inv['T'])
    grid_arms = {(r['signal'], r['mode'], r['threshold']): r['arm'] for r in inv['paths']
                 if r['group'] == 'switch'}
    routes = tuple(product(inv['signals'], inv['modes']))
    require(len(routes) == 56 and len(thresholds) == 33 and np.all(np.diff(thresholds) > 0)
            and len(grid_arms) == len(routes) * len(thresholds)
            and len(published) == len(DS) * len(grid_arms), 'P13 grid inventory')
    roster = tuple(p5_spec['arms'])
    references = (*CONTROLS, *roster[-12:])
    require(len(roster) == len(set(roster)) == 231 and len(references) == len(set(references)) == 24
            and set(references) <= set(roster) and 'AP192' in CONTROLS, 'P22 reference inventory')
    books, product_books, sources, tabs = [], [], [], defaultdict(list)
    for ds in DS:
        p5_refs = published_static_receipts(ds)
        require(receipts[ds]['protocol'] == stamp13
                and p5_refs['report_quality']['protocol'] == stamp5, f'seal stamps: {ds}')
        channel, c_stats, c_report, c_book = report(
            ds, 'channel', stamp13, receipts[ds]['estimates'], receipts[ds]['tables'], tuple(inv['arms']))
        static, s_stats, s_report, s_book = report(
            ds, 'static', stamp5, p5_refs['statistics_accepted']['sha256'],
            p5_refs['report_accepted']['sha256'], roster)
        unshifted = s_report['files']['quality']
        require(unshifted['sha256'] == p5_refs['report_quality']['sha256']
                and unshifted['rows'] == int(p5_refs['report_quality']['rows'])
                and channel.name == receipts[ds]['run'], f'published receipt identity: {ds}')
        cal, c_steps = step_receipt(ds, 'cal', stamp13, routes, paths[ds], p13_spec['keys'])
        test, t_steps = step_receipt(ds, 'test', stamp13, routes, paths[ds], p13_spec['keys'])
        require(c_steps['categories'] == t_steps['categories'] == c_stats['categories'] == s_stats['categories']
                and c_stats['config']['parents'][f'channel-cal-{ds}'] == c_steps['parents'][f'channel-cal-{ds}']
                and c_stats['config']['parents'][f'channel-test-{ds}'] == t_steps['parents'][f'channel-test-{ds}'],
                f'incompatible assessment and continuous inputs: {ds}')
        points = scores(s_book, references)
        require(np.isfinite(points).all() and (points[:, :3] == points[:, :3].astype(int)).all(),
                f'invalid static quality: {ds}')
        np.testing.assert_array_equal(points[:len(CONTROLS)], scores(c_book, CONTROLS))
        for j, arm in enumerate(references):
            row = s_book[arm]
            require(all(row[k] == c_book['AP192'][k] for k in ('normal', 'positive', 'micro')),
                    f'different test populations: {ds} {arm}')
            tabs['references'].append(dict(dataset=ds, arm=arm, group='control' if arm in CONTROLS else 'P5',
                                           **{k: row[k] for k in ('normal', 'positive', 'micro', *th.NAMES)}))
        tabs['inputs'].append(dict(dataset=ds, p13_protocol=stamp13, p5_protocol=stamp5,
             continuum_cal_run=cal.name, continuum_cal_sha256=paths[ds]['calibration'],
             continuum_test_run=test.name, continuum_test_sha256=paths[ds]['states'],
             continuum_cal_files=len(c_steps['files']), continuum_test_files=len(t_steps['files']),
             channel_assess_run=channel.name, channel_assess_sha256=receipts[ds]['estimates'],
             channel_report_sha256=receipts[ds]['tables'], channel_quality_sha256=c_report['files']['quality']['sha256'],
             channel_product_sha256=c_report['files']['by_product']['sha256'], static_assess_run=static.name,
             static_assess_sha256=p5_refs['statistics_accepted']['sha256'],
             static_report_sha256=p5_refs['report_accepted']['sha256'], static_quality_sha256=unshifted['sha256']))
        books.append((c_book, points))
        locals_ = csv_rows(channel / 'report/by_product.csv')
        require(len(locals_) == c_report['files']['by_product']['rows']
                and all(row['dataset'] == ds for row in locals_), f'product report identity: {ds}')
        grouped = keyed(locals_, 'category', 'arm')
        product_books.append({cat: {a: grouped[cat, a] for a in grid_arms.values()}
                              for cat in t_steps['categories']})
        sources.append(test)
        if ds == DS[-1]:
            k_panels, k_labels, multiplier, denominator, exact_refs, k_matrix, k_arms, k_raw = k_sources(
                stamp13, references, s_stats)
            tabs['inputs'][-1].update(k_raw)
            np.testing.assert_allclose([v / denominator for v in exact_refs], points[:, AP],
                                       atol=GRID_TOL, rtol=0.)
        print(ds, 'signed inputs verified', 'wall', round(time.monotonic() - start, 2), flush=True)

    controls = np.stack([points for _, points in books])
    comparisons = {'AP192': (references.index('AP192'),), 'all12': tuple(range(len(CONTROLS))),
                   'all24': tuple(range(len(references))), **{arm: (i,) for i, arm in enumerate(references)
                                                              if arm != 'AP192'}}
    requirements = {name: bounds(controls[:, ids]) for name, ids in comparisons.items()}
    require(len(k_panels) == len(routes), 'KSDD2 source route coverage')
    compare = np.array([limits[-1, 3] for limits in requirements.values()])
    champion = [max(exact_refs[j] for j in ids) for ids in comparisons.values()]
    all24 = tuple(comparisons).index('all24')
    counts = np.zeros(len(DS), dtype=np.int64)
    files = {}
    frontier = {False: defaultdict(list), True: defaultdict(list)}
    dataset_ranges = []
    for signal, mode in routes:
        route = signal, mode
        meta = dict(signal=signal, mode=mode)
        name = f'{signal}-{mode}.npy'
        arms = [grid_arms[signal, mode, t] for t in thresholds]
        panels = []
        for k, ds in enumerate(DS):
            products = product_books[k]
            root = sources[k]
            panels.append(np.load(root / ('all-' + name), mmap_mode='r', allow_pickle=False))
            locals_ = [np.load(root / f'{j:02d}-{name}', mmap_mode='r', allow_pickle=False)
                       for j in range(len(products))]
            count = len(panels[-1])
            counts[k] += count
            error, local_error = verify_grid(ds, route, [panels[-1], *locals_], arms, thresholds,
                                             books[k][0], products, published)
            tabs['audit'].append(dict(**meta, dataset=ds, native_states=count, grid_points=len(arms),
                 product_grid_points=len(arms)*len(products), max_grid_error=error,
                 max_product_grid_error=local_error))
        grid, values = joined(panels)
        indices = th.at(grid, thresholds)
        native_indices = {ds: th.at(grid, table[:, 0]) for ds, table in zip(DS, panels, strict=True)}
        expected_grid = np.stack([scores(book, arms) for book, _ in books], axis=1)
        k_native = panels[-1]
        k_joined = th.at(k_native[:, 0], grid)
        events, answers = k_panels[route]
        k_exact, k_weak = exact_ap_flags(k_native[:, 0], k_native[:, 1 + AP], events, answers, compare,
                                          champion, k_labels, multiplier, denominator)
        signed_ap = expected_grid[:, -1, AP]
        grid_exact, _ = exact_ap_flags(thresholds, signed_ap, events, answers, compare,
                                        champion, k_labels, multiplier, denominator)
        np.testing.assert_array_equal(k_exact[k_joined[indices]], grid_exact)
        for j in np.flatnonzero((np.abs(signed_ap[:, None] - compare) <= GRID_TOL).any(axis=1)):
            chosen = (events >= thresholds[j]).sum(1)
            np.testing.assert_array_equal(answers[np.arange(len(k_labels)), chosen],
                                          k_matrix[:, k_arms.index(arms[j])])
        files[name] = stable_array(RUN / name, np.column_stack((grid, values.reshape(len(grid), -1))), verify)
        tabs['routes'].append(dict(**meta, states=len(grid), **{f'{d}_native_states': len(t)
                    for d, t in zip(DS, panels, strict=True)}, **extrema(values)))
        for j, (comparator, limits) in enumerate(requirements.items()):
            flags = pass_flags(values, limits)
            expected_flags = pass_flags(expected_grid, limits)
            raw_k = flags[:, -1].copy()
            flags[:, -1] = k_exact[k_joined, j]
            grid_changed = expected_flags[:, -1] != grid_exact[:, j]
            expected_flags[:, -1] = grid_exact[:, j]
            np.testing.assert_array_equal(flags[indices], expected_flags)
            changed = raw_k != flags[:, -1]
            if changed.any() or grid_changed.any():
                native_raw = k_native[:, 1 + AP] > compare[j]
                tabs['ap_roundoff'].append(dict(**meta, comparison=comparator,
                    raw_only_joined=int((changed & raw_k).sum()),
                    exact_only_joined=int((changed & ~raw_k).sum()),
                    raw_only_native=int((native_raw & ~k_exact[:, j]).sum()),
                    exact_only_native=int((~native_raw & k_exact[:, j]).sum()),
                    signed_grid_changed=int(grid_changed.sum()),
                    raw_step_grid_changed=int(changed[indices].sum()),
                    shared_changed=int((changed & flags[:, :-1].all(axis=1)).sum()),
                    max_abs_raw_ap_margin=float(np.abs(values[changed, -1, AP] - compare[j]).max(initial=0.))))

            scopes = [*zip(DS, flags.T, strict=True), ('all', flags.all(axis=1))]
            for scope, mask in scopes:
                summary, regions = summarize(grid, mask, indices)
                native = dict(native_passing_states=int(mask[native_indices[scope]].sum())) if scope in DS else {}
                tabs['counts'].append(dict(**meta, comparison=comparator, scope=scope, states=len(grid),
                                           **summary, **native, **(extrema(values[mask]) if scope == 'all' else {})))
                for region, (left, right, a, b) in enumerate(regions, 1):
                    row = dict(**meta, comparison=comparator, scope=scope, region=region,
                               left_open=number(left), right_closed=number(right), width=number(right-left),
                               states=b-a+1)
                    if scope == 'all':
                        tabs['ranges'].append(dict(**row, **extrema(values[a:b+1])))
                    else:
                        dataset_ranges.append(row)
        for strict, results in frontier.items():
            k_pass = k_exact if strict else k_weak
            eligible, extra = pressure(values, requirements['all24'], strict, k_pass[k_joined, all24])
            extra = np.maximum(extra, 0)
            for pair in pareto(extra[eligible]):
                mask = eligible & np.all(extra == pair, axis=1)
                summary, regions = summarize(grid, mask, indices)
                results[pair].append(dict(**meta, **summary, first_left_open=number(regions[0][0]),
                     first_right_closed=number(regions[0][1]), **extrema(values[mask])))
    require(np.array_equal(counts, [int(paths[ds]['pooled']) for ds in DS]), 'pooled P13 totals')
    for strict, results in frontier.items():
        best = pareto(np.asarray(list(results), dtype=int).reshape(-1, 2))
        for pair in best:
            for row in results[pair]:
                tabs['fp_frontier'].append(dict(require_strict_micro_ap=int(strict),
                      VisA_extra_fp=pair[0], MVTec_extra_fp=pair[1], **row))
    output = {name: checked_csv(OUT / (name + '.csv'), rows, verify) for name, rows in tabs.items()}
    if dataset_ranges:
        output['dataset_ranges'] = checked_csv(RUN / 'dataset_ranges.csv', dataset_ranges, verify)
    fixed(RUN / 'accepted.json', dict(datasets=list(DS), arms=list(references),
          p13_protocol_file=hashfile(lock13), p5_protocol_file=hashfile(lock5),
          code={name: hashfile(DIR / name) for name in ('continuous.py', 'test_continuous.py')},
          state_columns=['right_closed', *[f'{ds}_{key}' for ds in DS for key in th.NAMES]],
          arrays=files, tables=output), verify)
    print('verified' if verify else 'signed', len(routes), sum(r['states'] for r in tabs['routes']),
          {name: len(rows) for name, rows in tabs.items()}, 'wall', round(time.monotonic()-start, 2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true')
    run(parser.parse_args().verify)
