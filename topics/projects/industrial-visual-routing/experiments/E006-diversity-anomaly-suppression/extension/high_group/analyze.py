"""Seal, compute and replay the CPU-only P14f diagnostics."""
import argparse
from collections import defaultdict
from importlib.metadata import version
from itertools import product
import os
from pathlib import Path
import platform
import resource
import sys
import time
import unittest
import uuid

import numpy as np

from analysis6 import checked_csv, keyed, tabulate
from common6 import PLAN, R, cohort, csv_rows, digest, hashfile, keyset, load, publish, put, require, run_dir, sha
import counterfactual as cf

DIR = Path(__file__).resolve().parent
ROOT = R / 'extension/high_group'
LOCK = ROOT / 'protocol.json'
OUT = DIR / 'results'
sys.path.insert(0, str(DIR.parent / 'pair_exchange'))
import examine as pair
from authority import AUTH, END, GUARD, allocate

p, p14, swap = pair.p, pair.prev.study, pair.swap
DATASET, CATEGORY = 'KSDD2', 'surface'
TAG = 'high-group-KSDD2'
P14D = pair.NAME + DATASET
P14A = pair.prev.NAME + DATASET
P14T = p.tag('test', DATASET)
PARENTS = (P14D, *pair.parents(DATASET), p.TAG)
Q = p.PATHS.index('Q10')
V, S = swap.V, swap.S
KEY = 'surface-random-39'
N, M = 1004, 39
AUDIT_METRICS = ('auroc', 'auroc_inside', 'auroc_outside', 'ap', 'ap_inside')
AUDIT_COLS = tuple(cf.METRICS.index(k) for k in AUDIT_METRICS)
AUDIT_DRAWS = (0, cf.REPS // 2, cf.REPS - 1)
FILES = ('PLAN.md', 'analyze.py', 'counterfactual.py', 'test_counterfactual.py',
         '../authority.py', '../../runtime.sh', '../../analysis6.py', '../../common6.py')
TABLES = ('arms', 'pairs', 'effects', 'permutations', 'checks')
EPS = 1e-12


def dependencies():
    return {tag: hashfile(run_dir(tag) / 'accepted.json') for tag in PARENTS}


def versions():
    return dict(python=platform.python_version(), numpy=np.__version__, sklearn=version('scikit-learn'))


def spec():
    require(p.RECORDS[Q] == ('model', 'RM1025', 'MS0025') and Q == pair.Q and
            p.FORMULA[V] == 'V' and p.FORMULA[S] == 'SETS_VLM', 'Q10 or endpoint order changed')
    previous_stamp = pair.check()
    return dict(sources={f: hashfile(DIR / f) for f in FILES}, authorization=AUTH,
                p14d=previous_stamp, p14=load(pair.LOCK)['spec']['prior'], inputs=dependencies(),
                p14_report=hashfile(run_dir(P14A) / 'report/accepted.json'),
                versions=versions(), dataset=DATASET, category=CATEGORY, route='Q10',
                normal_reference_columns=list(p.FORMULA), normal_v=V, normal_s=S, normal_anchor=p.ANCHOR,
                output_order=dict(arms=list(cf.ARMS), precisions=list(cf.PRECISIONS),
                                  schemes=list(cf.SCHEMES), shifts=list(cf.SHIFTS),
                                  pair_cells=list(cf.PAIRS), metrics=list(cf.METRICS)),
                effects={key: list(value) for key, value in cf.EFFECTS.items()},
                total=N, group_size=M, positive=110, group_positive=35, group_negative=4,
                seed=cf.SEED, generator='NumPy PCG64', repetitions=cf.REPS, tails_atol=cf.TAIL_EPS,
                sklearn_draws=list(AUDIT_DRAWS), batch_size=cf.BATCH)


def check():
    control = load(LOCK)
    require(control['spec'] == spec() and control['stamp'] == digest(control['spec']),
            'P14f protocol drift')
    return control


def seal():
    require(not LOCK.exists() and time.time() < END, 'already sealed or authorization expired')
    before = spec()
    tests = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromName('test_counterfactual'))
    require(tests.wasSuccessful() and tests.testsRun >= 8 and not tests.skipped
            and before == spec() and time.time() < END, 'failed P14f preflight')
    stamp = digest(before)
    put(LOCK, dict(spec=before, stamp=stamp, sealed=time.time(), tests=tests.testsRun), pretty=True)
    require(check()['stamp'] == stamp, 'seal mismatch')
    print('sealed', stamp, flush=True)


def open_run(control, verify):
    inputs = dependencies()
    require(inputs == control['spec']['inputs'], 'parent receipt drift')
    parents = [run_dir(tag).name for tag in PARENTS]
    scope = dict(dataset=DATASET, category=CATEGORY, stamp=control['stamp'], inputs=inputs)
    if not verify:
        require(time.time() < END, 'execution authorization expired')
    folder = run_dir(TAG) if verify else allocate(TAG, parents, **scope)
    config = load(folder / 'config.json')
    require(config['scope'] == scope and config['parents'] == parents and config['tag'] == TAG and
            config['run'] == folder.name and config['plan'] == PLAN and config['authorization'] == AUTH and
            config['budgets'] == GUARD and control['sealed'] <= config['created'] < END and
            all(load(run_dir(k) / 'accepted.json')['sealed'] <= config['created'] for k in PARENTS),
            'P14f registration or parent chronology')
    return folder, scope, config


def signed_table(folder, key, info):
    path = folder / (key + '.csv')
    require(path.stat().st_size == info['bytes'] and hashfile(path) == info['sha256'], 'table hash ' + key)
    rows = csv_rows(path)
    require(len(rows) == info['rows'], 'table length ' + key)
    return rows


def write_table(path, rows, verify):
    data = tabulate(rows)
    stamp = sha(data)
    if not verify and not path.exists():
        temp = path.with_name('.' + path.name + '.' + uuid.uuid4().hex)
        with temp.open('xb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        temp.chmod(0o400)
        publish(temp, path)
    require(hashfile(path) == stamp, 'table replay ' + path.name)
    return dict(rows=len(rows), bytes=len(data), sha256=stamp)


def save_array(folder, key, values, verify):
    path = folder / (key + '.npy')
    h = p.stable_array(path, values, verify)
    return dict(shape=list(values.shape), dtype=values.dtype.str, bytes=path.stat().st_size, sha256=h)


def group(control, folder, scope, config, verify):
    """Seal membership from original Q10 routes and compare signed P14/P14d choices."""
    query = cohort(DATASET, 'test')[1]
    ix, eligible = p.region(query, CATEGORY)
    labels = np.asarray([q['gold'] for q in query])
    require(len(query) == N and np.array_equal(ix, np.arange(N)) and
            len({q['id'] for q in query}) == N and eligible.all() and
            np.isin(labels, [0, 1]).all() and labels.sum() == 110 and
            all(q['split'] == 'test' and q['official'] == 'test' for q in query),
            'test image identity, labels or eligibility changed')
    labels = labels.astype(bool)
    order = keyset(query)
    p14_root = run_dir(P14T)
    receipt14 = load(p14_root / 'accepted.json')
    path = p14_root / 'routing.json'
    route14 = load(path)
    require(receipt14['routes'] == hashfile(path) and route14['order'] == order and
            route14['stamp'] == control['spec']['p14'] and route14['run'] == p14_root.name,
            'P14 routing provenance')
    routes14 = p14.from_file(p14_root, 'route-' + CATEGORY, route14['routes'])
    require(routes14.shape == (len(p.SUB), p.REPEATS + 1, N), 'P14 assignment shape')
    q10 = routes14[Q * len(p.MODES):(Q + 1) * len(p.MODES), 0]
    native = q10[0].copy()
    require(np.all(q10 == native) and np.isin(native, np.arange(len(p.FORMULA))).all(),
            'P14 Q10 original assignment differs')
    inside = native == V
    members = np.flatnonzero(inside)
    require(cf.populations(labels, inside) == (35, 75, 4, 890) and (native == S).sum() == 822,
            'fixed group composition changed')

    pair_root, pair_scope = pair.group(P14D, DATASET, control['spec']['p14d'], True, pair.parents(DATASET))
    receipt = load(pair_root / 'accepted.json')
    path = pair_root / 'routing.json'
    route = load(path)
    require(receipt['run'] == route['run'] == pair_root.name and
            receipt['order'] == route['order'] == order and route['stamp'] == pair_scope['stamp'] and
            all(receipt[k] == val for k, val in pair_scope.items()) and
            receipt['routing'] == hashfile(path) and route['native'] == digest(native.tolist()) and
            load(pair_root / 'config.json')['created'] <= route['sealed'] <= receipt['sealed'],
            'P14d routing provenance')
    p14d_order = p14.from_file(pair_root, KEY, route['orders'])
    require(p14d_order.shape == (pair.REPS, 3, M) and np.all(p14d_order[:, 1] == -1) and
            np.all(np.sort(p14d_order[:, 0], axis=1) == members), 'P14d k=39 donors differ')
    swapped = native.copy()
    swapped[inside] = S
    require(np.all(swap.exchange(native, p14d_order, 'V', 'to_s') == swapped),
            'P14d k=39 one-way assignments differ')

    negative = np.flatnonzero(~labels[members])
    roster = [{'case': 'full', 'drop_group_index': -1, 'drop_query_index': -1}]
    for i, pos in enumerate(negative, 1):
        roster.append(dict(case=f'drop_{i}', drop_group_index=int(pos), drop_query_index=int(members[pos])))
    label_digest = digest(labels.astype(int).tolist())
    marks = p.fixed(folder / 'group.json', dict(**scope, run=folder.name, order=order, label_digest=label_digest,
                    members=members.tolist(), member_order=keyset([query[i] for i in members]),
                    route_digest=digest(native.tolist()), roster=roster,
                    pair_orders_hash=route['orders'][KEY]), verify)
    require(config['created'] <= marks['sealed'] < END, 'group seal chronology')
    return query, labels, inside, native, swapped, marks, receipt


def input_values(control, layout):
    query, labels, inside, native, swapped, marks, receipt = layout
    checks = []
    qq, scores, past = p14.data('test', DATASET, control['spec']['p14'])
    require(keyset(qq) == marks['order'] and past['sealed'] <= marks['sealed'] and
            scores.dtype == np.float64 and scores.shape == (N, len(p.ARMS)),
            'P14 score matrix provenance')
    rows = np.arange(N)
    observed = scores[:, p.ARMS.index('Q10_actual')].copy()
    require(np.array_equal(observed, scores[rows, p.HOST[native]]), 'P14 Q10 baseline differs from selected endpoint')
    endpoints = scores[inside][:, p.HOST[[V, S]]].copy()
    references = p.normal_response(DATASET, CATEGORY)
    require(references.shape == (32, len(p.FORMULA)) and references.dtype == np.float64 and
            {s['group_id'] for s in cohort(DATASET, 'cal')[0][CATEGORY]}.isdisjoint(
                q['group_id'] for q in query), 'normal reference drift or test overlap')
    mean = references.mean(axis=0, dtype=np.float64)
    delta = mean[V] - mean[S]
    centers = dict(mu_v=float(mean[V]), mu_s=float(mean[S]), mu_anchor=float(mean[p.ANCHOR]))
    legacy_delta = (mean[V] - mean[p.ANCHOR]) - (mean[S] - mean[p.ANCHOR])
    require(np.isfinite(delta) and np.array_equal(observed[inside], endpoints[:, 0]),
            'native V responses differ')
    assignments = np.stack((native, swapped))
    panel = p.responses(scores[:, :len(p.ALL)], assignments, mean)
    raw_pair = p14.from_file(run_dir(P14D), 'metrics-' + KEY, receipt['metrics'])
    require(raw_pair.shape == (1, len(swap.DIRECTIONS), len(p.KINDS), pair.REPS, len(swap.STAT)) and
            np.isfinite(raw_pair).all(), 'P14d k=39 raw metric shape')
    curve = keyed(signed_table(run_dir(P14D), 'curve', receipt['files']['curve']),
                  'category', 'design', 'k', 'target', 'direction', 'kind', 'metric')
    prior = keyed(pair.prev.rs.read(P14A, 'by_product', control['spec']['p14']), 'category', 'arm')
    base = cf.independent_metrics(observed, labels, inside)[[0, 3]]
    dr = swap.DIRECTIONS.index('to_s')
    source = prior[CATEGORY, 'Q10_actual']
    require((int(float(source['normal'])), int(float(source['positive']))) == (894, 110), 'P14 class counts')
    for kind in ('actual', 'restore'):
        arm = p.KINDS.index(kind)
        legacy = panel[arm][1]
        expected_group = endpoints[:, 1] if kind == 'actual' else endpoints[:, 1] + legacy_delta
        require(np.array_equal(panel[arm][0], observed) and
                np.array_equal(legacy[~inside], observed[~inside]) and
                np.array_equal(legacy[inside], expected_group), 'P14d k=39 score replay')
        value = cf.independent_metrics(legacy, labels, inside)[[0, 3]]
        for j, metric in enumerate(swap.STAT):
            signed = raw_pair[0, dr, arm, :, j]
            tab = curve[CATEGORY, 'random', '39', 'V', 'to_s', kind, metric]
            errors = (abs(base[j] - float(source[metric])), abs(base[j] - float(tab['reference'])),
                      np.max(np.abs(signed - value[j])), abs(value[j] - float(tab['mean'])),
                      abs(value[j] - base[j] - float(tab['delta'])))
            require(max(errors) <= EPS and int(tab['reps']) == pair.REPS, 'P14/P14d k=39 metric witness')
            checks.append(dict(check='P14_P14d_witness', kind=kind, metric=metric, raw_draws=len(signed),
                               baseline=float(base[j]), recomputed=float(value[j]),
                               signed=float(tab['mean']), max_abs_error=float(max(errors))))
        new = observed.copy()
        new[inside] = endpoints[:, 1] if kind == 'actual' else endpoints[:, 1] + delta
        for precision in cf.PRECISIONS:
            earlier, direct = (legacy, new) if precision == 'fp64' else map(cf.rounded, (legacy, new))
            old_metric = cf.rank_metrics(earlier[None], labels, inside)[0][0]
            new_metric = cf.rank_metrics(direct[None], labels, inside)[0][0]
            checks.append(dict(check='direct_vs_anchor', kind=kind, precision=precision,
                               changed_values=int(np.count_nonzero(earlier != direct)),
                               max_abs_error=float(np.max(np.abs(earlier - direct))),
                               **centers, delta_direct=float(delta), delta_from_anchor=float(legacy_delta),
                               auroc_direct_minus_legacy=float(new_metric[0] - old_metric[0]),
                               ap_direct_minus_legacy=float(new_metric[7] - old_metric[7])))
    # The observed S arm is the archived S score; the permutation recipe reconstructs it from an increment.
    identity = endpoints[:, 0] + (endpoints[:, 1] - endpoints[:, 0])
    for name, extra in zip(cf.SHIFTS, (0., delta), strict=True):
        direct = cf.with_group(observed, inside, (endpoints[:, 1] + extra)[None])[0]
        reconstructed = cf.with_group(observed, inside, (identity + extra)[None])[0]
        for precision in cf.PRECISIONS:
            left, right = (direct, reconstructed) if precision == 'fp64' else map(cf.rounded, (direct, reconstructed))
            old_metric = cf.rank_metrics(left[None], labels, inside)[0][0]
            new_metric = cf.rank_metrics(right[None], labels, inside)[0][0]
            checks.append(dict(check='identity_reconstruction', kind=name, precision=precision,
                               changed_values=int(np.count_nonzero(left != right)),
                               max_abs_error=float(np.max(np.abs(left - right))),
                               auroc_reconstruction_minus_direct=float(new_metric[0] - old_metric[0]),
                               ap_reconstruction_minus_direct=float(new_metric[7] - old_metric[7])))
    return observed, endpoints, references, delta, centers, checks


def sklearn_audit(native, labels, inside, chosen, shuffled, point, dist):
    worst = 0.
    count = 0
    for prec in range(len(cf.PRECISIONS)):
        records = [(chosen[k], point[prec, k]) for k in range(len(cf.ARMS))]
        records.extend((shuffled[s, d, i], dist[prec, s, d, i])
                       for s, d, i in product(range(len(cf.SCHEMES)), range(len(cf.SHIFTS)), AUDIT_DRAWS))
        outside = native if prec == 0 else cf.rounded(native)
        for scores, expected in records:
            score = scores if prec == 0 else cf.rounded(scores)
            full = cf.with_group(outside, inside, score[None])[0]
            error = np.max(np.abs(cf.independent_metrics(full, labels, inside) - expected[list(AUDIT_COLS)]))
            worst = max(worst, float(error))
            count += 1
    require(worst <= EPS, 'sklearn rank audit')
    return count, worst


def case_tables(tables, meta, labels, inside, pts, wins, dist, perm_wins, reference):
    pop = cf.populations(labels, inside)
    pairs = cf.denominators(pop)
    require(np.all(wins[:, :, 1] == wins[:, :1, 1]) and
            np.all(perm_wins[..., 1] == wins[:, 0, 1, None, None, None]) and
            np.all(wins >= 0) and np.all(perm_wins >= 0) and
            np.all(wins <= 2 * pairs) and np.all(perm_wins <= 2 * pairs), 'fixed outside and valid pair counts')
    for j, precision in enumerate(cf.PRECISIONS):
        cfg = dict(**meta, precision=precision)
        for i, arm in enumerate(cf.ARMS):
            tables['arms'].append(dict(**cfg, arm=arm, n=len(labels), positive_inside=pop[0],
                                       positive_outside=pop[1], negative_inside=pop[2], negative_outside=pop[3],
                                       **dict(zip(cf.METRICS, pts[j, i], strict=True))))
            for c, pair_cell in enumerate(cf.PAIRS):
                win2, den = int(wins[j, i, c]), int(pairs[c])
                tables['pairs'].append(dict(**cfg, arm=arm, pair_cell=pair_cell, denominator=den,
                                            twice_wins=win2, wins=win2 / 2, cell_auroc=win2 / (2 * den),
                                            library_contribution=win2 / (2 * int(pairs[-1]))))
        effects = cf.contrasts(pts[j])
        for effect, transition in effects.items():
            for m, metric in enumerate(cf.METRICS):
                row = dict(**cfg, contrast=effect, metric=metric, observed=float(transition[m]))
                if reference:
                    row['change_vs_full'] = float(transition[m] - reference[j][effect][m])
                tables['effects'].append(row)
        for k, scheme in enumerate(cf.SCHEMES):
            for effect, values in cf.permutation_contrasts(pts[j], dist[j, k]).items():
                for m, metric in enumerate(cf.METRICS):
                    actual = float(effects[effect][m])
                    tables['permutations'].append(dict(**cfg, scheme=scheme, contrast=effect,
                        metric=metric, observed=actual, **cf.compare(actual, values[:, m])))


def usage(wall, cpu):
    return dict(wall_seconds=time.perf_counter() - wall, cpu_seconds=time.process_time() - cpu,
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                gpu_count=0, gpu_hours=0, model_forwards=0)


def run(control, verify):
    wall, cpu = time.perf_counter(), time.process_time()
    folder, scope, config = open_run(control, verify)
    layout = group(control, folder, scope, config, verify)
    _, labels, inside, routes, _, marks, _ = layout
    native, endpoints, normal, delta, centers, checks = input_values(control, layout)
    orders = cf.permutations(M)
    evidence = dict(labels=labels, native=native, routes=routes, endpoints=endpoints,
                    normal_reference=normal, base_permutations=orders)
    arrays = {key: save_array(folder, key, value, verify) for key, value in evidence.items()}
    tables = defaultdict(list)
    tables['checks'].extend(checks)
    full = None
    for case in marks['roster']:
        if not verify:
            require(time.time() < END, 'authorization ended before case')
        keep_group = np.arange(M) != case['drop_group_index']
        keep_query = np.ones(N, dtype=bool)
        if case['drop_query_index'] >= 0:
            keep_query[case['drop_query_index']] = False
        y, group_mask, background = labels[keep_query], inside[keep_query], native[keep_query]
        require(np.array_equal(y[group_mask], labels[inside][keep_group]), 'leave-one membership changed')
        v, s = endpoints.T
        picks = cf.restrict_orders(orders, keep_group, labels[inside])
        chosen = cf.observed(v[keep_group], s[keep_group], delta)
        shuffled = cf.permuted(v, s, delta, keep_group, picks)
        pts, wins, dist, perm_wins = cf.evaluate(background, y, group_mask, chosen, shuffled)
        audited, error = sklearn_audit(background, y, group_mask, chosen, shuffled, pts, dist)
        for key, value in dict(permutations=picks, observed_scores=chosen, permuted_scores=shuffled,
                               point_metrics=pts, twice_wins=wins, permuted_metrics=dist,
                               permuted_twice_wins=perm_wins).items():
            name = case['case'] + '-' + key
            arrays[name] = save_array(folder, name, value, verify)
        meta = dict(dataset=DATASET, category=CATEGORY, **case)
        case_tables(tables, meta, y, group_mask, pts, wins, dist, perm_wins, full)
        tables['checks'].append(dict(check='sklearn', case=case['case'], raw_draws=audited, max_abs_error=error))
        if full is None:
            full = [cf.contrasts(est) for est in pts]
        print(case['case'], 'sklearn', audited, error, flush=True)

    require(set(tables) == set(TABLES) and len(tables['arms']) == 40 and len(tables['pairs']) == 200 and
            len(tables['effects']) == 660 and len(tables['permutations']) == 1100 and
            len(tables['checks']) == 17 and len(arrays) == 41 and check() == control,
            'P14f output coverage or source drift')
    outputs = {key: write_table(folder / (key + '.csv'), tables[key], verify) for key in TABLES}
    resource_file = folder / 'resources.json'
    data_bytes = sum(x['bytes'] for x in (*outputs.values(), *arrays.values()))
    if not verify and not resource_file.exists():
        put(resource_file, dict(**usage(wall, cpu), **versions(), host=platform.node(),
                                command=list(sys.orig_argv), data_bytes=data_bytes,
                                scope='CPU score replay', end=time.time()))
    record = load(resource_file)
    require(record['data_bytes'] == data_bytes and record['gpu_count'] == record['gpu_hours'] ==
            record['model_forwards'] == 0 and config['created'] <= record['end'] < END,
            'invalid resource ledger')
    if not verify:
        require(time.time() < END, 'authorization ended before acceptance')
    receipt = p.fixed(folder / 'accepted.json', dict(**scope, run=folder.name, order=marks['order'],
        group=hashfile(folder / 'group.json'), protocol=hashfile(LOCK), resources=hashfile(resource_file),
        **centers, delta=float(delta), arrays=arrays, files=outputs), verify)
    require(record['end'] <= receipt['sealed'] < END, 'P14f receipt chronology')
    print('verified' if verify else 'accepted', TAG, folder.name, usage(wall, cpu), flush=True)


def summarize(control, verify):
    folder, scope, config = open_run(control, True)
    receipt = load(folder / 'accepted.json')
    require(all(receipt[k] == value for k, value in scope.items()) and receipt['run'] == folder.name and
            receipt['group'] == hashfile(folder / 'group.json') and receipt['protocol'] == hashfile(LOCK) and
            receipt['resources'] == hashfile(folder / 'resources.json') and
            config['created'] <= receipt['sealed'] < END and set(receipt['files']) == set(TABLES) and
            len(receipt['arrays']) == 41, 'P14f receipt drift')
    for key, meta in receipt['arrays'].items():
        path = folder / (key + '.npy')
        require(path.stat().st_size == meta['bytes'] and hashfile(path) == meta['sha256'], 'raw array drift ' + key)
        array = np.load(path, mmap_mode='r', allow_pickle=False)
        require(list(array.shape) == meta['shape'] and array.dtype.str == meta['dtype'], 'array contract ' + key)
    tables = {key: signed_table(folder, key, receipt['files'][key]) for key in TABLES}
    resource_record = load(folder / 'resources.json')
    tables['resources'] = [{key: value for key, value in resource_record.items() if key != 'command'}]
    tables['receipts'] = [dict(tag=tag, run=run_dir(tag).name,
                              accepted=hashfile(run_dir(tag) / 'accepted.json')) for tag in (TAG, *PARENTS)]
    outputs = {key: checked_csv(OUT / (key + '.csv'), rows, verify) for key, rows in tables.items()}
    p.fixed(ROOT / 'summary.json', dict(stamp=control['stamp'], source=hashfile(folder / 'accepted.json'),
                                       outputs=outputs), verify)
    print('verified summary' if verify else 'published summary', {k: v['rows'] for k, v in outputs.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('seal', 'run', 'verify', 'summarize'))
    parser.add_argument('--verify', action='store_true', help='read-only summary replay')
    args = parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'source E006/runtime.sh for CPU execution')
    require(not args.verify or args.action == 'summarize', '--verify belongs to summarize')
    if args.action == 'seal':
        seal()
    elif args.action == 'summarize':
        summarize(check(), args.verify)
    else:
        run(check(), args.action == 'verify')


if __name__ == '__main__':
    main()
