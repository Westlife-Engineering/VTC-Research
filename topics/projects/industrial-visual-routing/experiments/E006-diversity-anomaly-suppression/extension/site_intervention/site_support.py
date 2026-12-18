"""Read-only P17 development and normal-reference analysis from signed evidence."""

import argparse
from itertools import product
import os
from pathlib import Path

import numpy as np

import site_accept as accepted
import site_plan as plan
import site_routes as routes
from analysis6 import checked_csv, tabulate
from common6 import ALL, R, hashfile, load, require, run_dir, sha, verify_entry
from contract6 import packet, read_row, unpack
from response_audit import responses as p1_scores, response_path as p1_score_path
from response_plan import ARMS as P1_ARMS
from site_mechanism import BASE, MASS_FIELDS, PAIR_FIELDS, geometry_summary, pinned_receipt, rank_metrics
from site_session import REPLY, identity, normal_membership, query_geometry
from stage6 import load_scores as original_scores, read_index as original_index


DS = 'KSDD2'
ARMS = routes.ARMS
DESIGN = tuple(routes.inventory()['arms'])
COLUMNS = (BASE, *ARMS)
AP_COLUMN = ALL.index(BASE)
OUT = plan.DIR / 'results/support'
GRID_SIDE = 24
IMAGE_TOKEN = 151655
TEXT_ROWS = 37


def source(name, path, root=R):
    return dict(source=name, path=path.relative_to(root).as_posix(),
                root='execution' if root == R else 'E006', sha256=hashfile(path))


def signed_site(phase, ds, stamp, images, new):
    folder = run_dir(plan.tag(phase, ds))
    marker = folder / 'accepted.json'
    record = load(marker)
    query, scores = accepted.load_scores(phase, ds, stamp)
    index = accepted.load_index(phase, ds, stamp)
    require(len(query) == len(index) == record['images'] == images
            and record['images_new'] == new and record['scored_new'] == new * len(ARMS)
            and record['parents'] == plan.gates(phase, ds, stamp),
            f'P17 {phase} signed scope changed')
    sources = [source(f'P17 {phase} {name}', folder / name)
               for name in ('accepted.json', 'jobs.json', 'index.json', 'scores.npy')]
    return folder, query, scores, index, sources


def position_grid(mapping):
    """Recover the archived single-image, 24 by 24 merged-grid M-RoPE positions."""
    tokens = np.asarray(mapping['input_ids'])
    vision = np.flatnonzero(tokens == IMAGE_TOKEN)
    require(mapping['grid'] == [[1, 48, 48]] and tokens.shape == (TEXT_ROWS + routes.CELLS,)
            and len(vision) == routes.CELLS and np.all(np.diff(vision) == 1),
            'unexpected P17 image-token layout')
    first = int(vision[0])
    stop = first + routes.CELLS
    rows = np.arange(routes.CELLS, dtype='<i8')
    visual = np.stack((np.zeros_like(rows), rows // GRID_SIDE, rows % GRID_SIDE)) + first
    prefix = np.broadcast_to(np.arange(first, dtype='<i8'), (3, first))
    suffix = np.broadcast_to(np.arange(first + GRID_SIDE, first + GRID_SIDE + len(tokens) - stop,
                                       dtype='<i8'), (3, len(tokens) - stop))
    positions = np.concatenate((prefix, visual, suffix), axis=1)
    require(sha(positions.astype('<i8', copy=False).tobytes()) == mapping['position_hash'],
            'full P17 M-RoPE digest changed')
    return positions, first, stop


def check_readout(out, expected, positions, first, stop):
    verify_entry(out, routes.BUDGET)
    np.testing.assert_array_equal(out['selection_order'], expected)
    keep = np.r_[np.arange(first), first + np.asarray(out['selected']),
                 np.arange(stop, positions.shape[1])]
    require(sha(positions[:, keep].astype('<i8', copy=False).tobytes()) == out['position_hash'],
            'selected P17 M-RoPE digest changed')


def check_trace(row, control, values):
    """Replay all selectors and validate the actual readout order and aliases."""
    baseline = row['baseline']
    ap = unpack(baseline['ap'])
    signal = unpack(baseline['signal'])
    ap_order = routes.ap192_order(ap)
    np.testing.assert_array_equal(baseline['order'], ap_order)
    orders, diagnostics = routes.choose(ap, signal)
    outputs = row['outputs']
    require(set(outputs) == set(ARMS) and tuple(row['forward_order']) == ARMS
            and row['diagnostics'] == diagnostics, 'P17 selected geometry changed')
    np.testing.assert_array_equal([control['s'], *(outputs[a]['s'] for a in ARMS)], values)
    positions = position_grid(row['mapping'])
    check_readout(control, ap_order, *positions)
    signal_top = np.argsort(-signal, kind='stable')[:routes.K[-1]]
    baseline_retained = np.cumsum(np.isin(signal_top, ap_order))[np.asarray(routes.K) - 1]
    require(baseline_retained[routes.K.index(6)] == baseline['top6'], 'P17 AP192 top-six mismatch')
    aliases = row['same_sets']['aliases']
    require(set(aliases) == set(ARMS), 'missing P17 same-set lists')
    original_selected = control['selected']
    mass, pairs, retained, same = [], [], [], []
    for arm in ARMS:
        out, diag = outputs[arm], diagnostics[arm]
        check_readout(out, orders[arm], *positions)
        same_base = out['selected'] == original_selected
        aliases_seen = set(aliases[arm])
        same_arms = tuple(diag['same_set_as'])
        require(len(aliases_seen) == len(aliases[arm])
                and (BASE in aliases_seen) == same_base
                and aliases_seen.intersection(ARMS) == set(same_arms), 'P17 same-set identity changed')
        variants = [outputs[other] for other in same_arms]
        if same_base:
            variants.append(control)
        require(all(all(out[k] == other[k] for k in REPLY) for other in variants),
                'P17 same input returned a different response')
        mass.append([diag[field] for field in MASS_FIELDS])
        match = diag['placebo_pairs']
        if match:
            errors = np.asarray([[pair[field] for field in PAIR_FIELDS] for pair in match])
            pairs.append(np.stack((errors.sum(axis=0), errors.max(axis=0))))
        else:
            pairs.append(np.zeros((2, len(PAIR_FIELDS))))
        retained.append([diag['retained_signal_top'][str(k)] for k in routes.K])
        other_add = arm.rsplit('_', 1)[0] + ('_ap' if arm.endswith('_signal') else '_signal')
        same.append((same_base, bool(same_arms), len(same_arms), other_add in same_arms))
    return mass, pairs, retained, baseline_retained, same


def unpack_traces(traces):
    names = ('mass', 'pairs', 'retained', 'baseline_retained', 'same')
    arrays = tuple(np.asarray(items) for items in zip(*traces, strict=True))
    return dict(zip(names, arrays, strict=True))


def development(stamp, parents):
    base = parents['base']
    by_tag = parents['receipts']['accepted']
    smoke, smoke_q, smoke_scores, smoke_index, sources = signed_site('smoke', DS, stamp, 16, 16)
    dev, query, score, index, files = signed_site('dev', DS, stamp, 631, 615)
    sources.extend(files)
    old_indexes = {}
    for phase, site_q, site_scores in (('smoke', smoke_q, smoke_scores), ('dev', query, score)):
        prior = pinned_receipt(plan.original(phase, DS), by_tag)
        old_q, old_scores = original_scores(phase, base)
        require(old_q == site_q, f'original/P17 {phase} query order differs')
        np.testing.assert_array_equal(site_scores[:, :len(ALL)], old_scores)
        old_indexes[phase] = original_index(phase, base)
        sources.extend(source(f'original {phase} {name}', prior.with_name(name))
                       for name in ('accepted.json', 'index.json', 'scores.npy'))

    ids = [s['id'] for s in query]
    smoke_ids = [s['id'] for s in smoke_q]
    require(len(set(ids)) == len(ids) and len(set(smoke_ids)) == len(smoke_ids)
            and set(ids) == set(index) == set(old_indexes['dev'])
            and set(smoke_ids) == set(old_indexes['smoke']) == set(smoke_index)
            and set(smoke_ids) < set(ids) and len(set(ids) - set(smoke_ids)) == 615
            and all(index[sid] == smoke_index[sid] and old_indexes['dev'][sid] == old_indexes['smoke'][sid]
                    for sid in smoke_ids)
            and all(s['source'] == DS and s['split'] == 'dev' and s['gold'] in (0, 1)
                    and (s['gold'] or not s.get('micro')) for s in query),
            'P17 development split, smoke join or label identity differs')
    location = {sid: i for i, sid in enumerate(ids)}
    require([query[location[sid]] for sid in smoke_ids] == smoke_q, 'smoke metadata differs from dev')
    np.testing.assert_array_equal(score[[location[sid] for sid in smoke_ids]], smoke_scores)
    locations, geometry_q, ap, signals, orders, u53, bindings = query_geometry(DS, 'dev')
    require(geometry_q == query and locations == location, 'development geometry row order differs')
    scores = score[:, [AP_COLUMN, *range(len(ALL), len(plan.SCORED))]]
    traces = []
    for j, s in enumerate(query):
        sid = s['id']
        phase = 'smoke' if sid in smoke_index else 'dev'
        folder = smoke if phase == 'smoke' else dev
        rec, old_rec = index[sid], old_indexes[phase][sid]
        row, prior = read_row(rec), read_row(old_rec)
        ancestor = dict(run=prior['run'], sha=old_rec['sha'])
        require(Path(rec['path']).is_relative_to(folder / 'jobs')
                and identity(s, row) and identity(s, prior) and row['held'] is None and row['normal'] is None
                and row['phase'] == prior['phase'] == phase and row['run'] == folder.name
                and row['experiment'] == stamp and prior['stamp'] == base
                and row['ancestry']['e006'] == ancestor
                and row['ancestry']['geometry'] == dict(bindings, partition='dev', row=j)
                and row['mapping'] == prior['mapping'] and row['bank'] == prior['bank']
                and row['library'] == prior['library']
                and row['baseline']['ap'] == prior['signals']['ap192'] == packet(ap[j])
                and row['baseline']['signal'] == packet(signals[j])
                and row['baseline']['top6'] / 6 == u53[j],
                'wrong P17 development identity, ancestry or score maps')
        control = prior['outputs'][BASE]
        np.testing.assert_array_equal(control['selection_order'], orders[j])
        traces.append(check_trace(row, control, scores[j]))
    return query, scores, unpack_traces(traces), sources


def normal(stamp, parents):
    ds = plan.OMNI
    folder, query, scores, index, sources = signed_site('normal', ds, stamp, 876, 876)
    by_tag = parents['receipts']['accepted']
    identities = plan.identities('normal', ds)
    require(query == [s for s, _ in identities], 'P17 normal query order differs')
    old_indexes = {}
    for tag in (plan.NORMAL, plan.P5, plan.P16):
        receipt = pinned_receipt(tag, by_tag)
        mark = load(receipt)
        index_file = receipt.with_name('index.json')
        require(mark['run'] == receipt.parent.name and hashfile(index_file) == mark['index_sha256'],
                f'normal parent index differs for {tag}')
        old_indexes[tag] = mark, load(index_file)
        require(old_indexes[tag][1].keys() == index.keys(), f'normal identities differ for {tag}')
        sources.extend([source(tag + ' acceptance', receipt), source(tag + ' raw index', index_file)])
    p1, p1_index = old_indexes[plan.NORMAL]
    p5, p5_index = old_indexes[plan.P5]
    p16, p16_index = old_indexes[plan.P16]
    require(p1['phase'] == 'normal_loo' and tuple(p1['arms']) == P1_ARMS
            and p5['phase'] == 'normal' and p16['phase'] == 'full', 'wrong normal parent phase')
    products = plan.products()
    anchors = {}
    for dataset, category in products:
        anchors[dataset, category] = p1_scores(dataset, category)[:, P1_ARMS.index(BASE)]
        sources.append(source(f'P1 slice {dataset}/{category}', p1_score_path(dataset, category)))

    traces, baseline = [], []
    for j, (s, held) in enumerate(identities):
        dataset, category = s['source'], s['category']
        key = plan.reference_key(s, held)
        product_key = f'{dataset}/{category}'
        rec, old = index[key], p1_index[key]
        row, p1_row = read_row(rec), read_row(old)
        expanded = p16_index[key]
        expected = normal_membership(s, products[dataset, category], held)
        # The signed P16 full index also binds raw rows reused from its pilot.
        expanded_raw = read_row(expanded['fresh'])
        require(Path(rec['path']).is_relative_to(folder / 'jobs')
                and all(identity(s, value) for value in (row, p1_row, expanded_raw)) and row['phase'] == 'normal'
                and row['run'] == folder.name and p1_row['run'] == p1['run']
                and row['experiment'] == stamp and p1_row['experiment'] == p1['stamp']
                and row['held'] == p1_row['excluded'] == expanded['held'] == expanded_raw['held'] == held
                and row['normal'] == expected and p1_row['membership'] == expected['membership']
                and p1_row['template'] == expanded_raw['template'] == expected['template']
                and expanded_raw['membership'] == expected['membership']
                and expanded_raw['excluded'] == expected['excluded']
                and expanded['image'] == s['sha256'] and expanded['p1'] == old and expanded['p5'] == p5_index[key]
                and row['ancestry'] == {
                    'p1': dict(run=p1['run'], sha=old['sha']),
                    'p5': dict(run=p5['run'], sha=p5_index[key]['sha']),
                    'p16': dict(run=expanded_raw['run'], sha=expanded['fresh']['sha']),
                    'geometry': dict(parents['receipts']['normal'][product_key], scale_row=held + 1),
                }
                and row['mapping'] == p1_row['mapping'] == expanded_raw['mapping']
                and row['bank'] == expanded_raw['bank']
                and row['library'] == p1_row['library'] == expanded_raw['library']
                == p1['products'][product_key]['library'],
                f'wrong P17 normal holdout identity, membership, template or ancestry for {key}')
        control = p1_row['outputs'][BASE]
        value = anchors[dataset, category][held]
        traces.append(check_trace(row, control, np.r_[value, scores[j]]))
        baseline.append(value)
    return query, np.column_stack((baseline, scores)), unpack_traces(traces), sources


def strata(query):
    gold = np.asarray([s['gold'] for s in query], dtype=bool)
    micro = np.asarray([s.get('micro', False) for s in query], dtype=bool)
    return gold, dict(all=np.ones(len(query), dtype=bool), normal=~gold, defect=gold,
                      micro=gold & micro, other=gold & ~micro)


def normal_groups(query):
    datasets = np.asarray([s['source'] for s in query])
    categories = np.asarray([s['category'] for s in query])
    yield 'all', 'ALL', 'ALL', np.ones(len(query), dtype=bool)
    for ds in dict.fromkeys(datasets):
        group = datasets == ds
        yield 'dataset', ds, 'ALL', group
        for cat in dict.fromkeys(categories[group]):
            yield 'product', ds, cat, group & (categories == cat)


def distribution(values, prefix):
    if not len(values):
        return {prefix + '_' + field: '' for field in ('mean', 'std', 'q05', 'median', 'q95', 'nearest_rank_q95')}
    quantiles = np.quantile(values, [.05, .5, .95], method='linear')
    nearest_rank = (95 * len(values) + 99) // 100 - 1
    return dict(zip((prefix + '_' + field for field in ('mean', 'std', 'q05', 'median', 'q95', 'nearest_rank_q95')),
                    map(float, (values.mean(), values.std(ddof=0), *quantiles, np.sort(values)[nearest_rank])),
                    strict=True))


def score_changes(values, prefix='paired_delta'):
    return dict(**distribution(values, prefix), positive=int((values > 0).sum()),
                negative=int((values < 0).sum()), unchanged=int((values == 0).sum()))


def geometry_rows(scope, selected, trace):
    traces = {f: values[selected] for f, values in trace.items()}
    for j, fields in enumerate(DESIGN):
        same_base, same_site, site_pairs, same_add = traces['same'][:, j].T
        yield dict(scope, **fields, images=int(selected.sum()),
                   **geometry_summary(fields, traces['mass'][:, j], traces['pairs'][:, j],
                                      traces['retained'][:, j], traces['baseline_retained']),
                   same_set_ap192_images=int(same_base.sum()), same_set_site_images=int(same_site.sum()),
                   same_set_site_pairs=int(site_pairs.sum()), same_set_other_add_images=int(same_add.sum()))


def normal_rows(scope, values):
    baseline = distribution(values[:, 0], 'ap192_score')
    for j, fields in enumerate(DESIGN, 1):
        arm = distribution(values[:, j], 'score')
        shift = {f'{stat}_difference': arm['score_' + stat] - baseline['ap192_score_' + stat]
                 for stat in ('mean', 'std', 'q95', 'nearest_rank_q95')}
        yield dict(scope, **fields, images=len(values), **baseline, **arm, **shift,
                   **score_changes(values[:, j] - values[:, 0]))


def development_rows(values, gold):
    ap, auroc = rank_metrics(values, gold)
    baseline = dict(arm=BASE, k=0, remove='', add='')
    for j, fields in enumerate((baseline, *DESIGN)):
        yield dict(dataset=DS, **fields, images=len(gold), positives=int(gold.sum()),
                   negatives=int((~gold).sum()), ap=float(ap[j]), auroc=float(auroc[j]),
                   ap192_ap=float(ap[0]), ap192_auroc=float(auroc[0]),
                   ap_difference=float(ap[j] - ap[0]), auroc_difference=float(auroc[j] - auroc[0]))


def contrast_design():
    def arm(k, remove, add):
        return f'SITE_{k}_{remove}_{add}'

    for k, remove in product(routes.K, routes.REMOVALS[1:]):
        for add in routes.ADDITIONS:
            yield ('remove', k, remove, add), (arm(k, 'critical', add), arm(k, remove, add)), (1, -1)
    for k, remove in product(routes.K, routes.REMOVALS):
        yield ('add', k, remove, ''), (arm(k, remove, 'signal'), arm(k, remove, 'ap')), (1, -1)
    for k, remove in product(routes.K, routes.REMOVALS[1:]):
        arms = (arm(k, 'critical', 'signal'), arm(k, remove, 'signal'),
                arm(k, 'critical', 'ap'), arm(k, remove, 'ap'))
        yield ('interaction', k, remove, ''), arms, (1, -1, -1, 1)


def contrast_rows(scope, values, ranking=None):
    for (kind, k, remove, add), arms, weights in contrast_design():
        columns = [COLUMNS.index(arm) for arm in arms]
        delta = values[:, columns] @ weights
        rank_diff = {key + '_difference': (
            sum(w * ranking[arm][key] for arm, w in zip(arms, weights, strict=True)) if ranking else '')
            for key in ('ap', 'auroc')}
        yield dict(scope, contrast=kind, k=k, remove=remove, add=add, images=len(values),
                   terms=' '.join(f'{weight:+d}*{arm}' for arm, weight in zip(arms, weights, strict=True)),
                   **rank_diff, **score_changes(delta))


def tables(stamp, parents):
    q, x, trace, sources = development(stamp, parents)
    n, y, normal_trace, normal_sources = normal(stamp, parents)
    gold, labels = strata(q)
    dev = list(development_rows(x, gold))
    ranking = {row['arm']: row for row in dev}
    dev_scope = dict(phase='dev', grouping='dataset', dataset=DS, category='ALL', truth='all')
    geometry, dev_response, normal_stats = [], [], []
    contrasts = list(contrast_rows(dev_scope, x, ranking))
    for label, mask in labels.items():
        scope = dict(dev_scope, truth=label)
        geometry.extend(geometry_rows(scope, mask, trace))
        for j, fields in enumerate(DESIGN, 1):
            baseline, arm = x[mask, 0], x[mask, j]
            dev_response.append(dict(scope, **fields, images=len(arm),
                                     **distribution(baseline, 'ap192_score'), **distribution(arm, 'score'),
                                     **score_changes(arm - baseline)))
    for grouping, ds, category, mask in normal_groups(n):
        scope = dict(phase='normal', grouping=grouping, dataset=ds, category=category, truth='normal')
        normal_stats.extend(normal_rows(scope, y[mask]))
        geometry.extend(geometry_rows(scope, mask, normal_trace))
        if grouping == 'all':
            contrasts.extend(contrast_rows(scope, y[mask]))
    return dict(development=dev, development_response=dev_response, normal=normal_stats,
                geometry=geometry, contrasts=contrasts,
                sources=[source('P17 protocol', plan.LOCK), source('support analysis', Path(__file__).resolve(),
                                                                   plan.DIR.parent.parent),
                         *sources, *normal_sources])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true', help='recompute and hash CSV bytes without writing')
    mode.add_argument('--verify', action='store_true', help='require exact byte equality with existing CSVs')
    args = parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'P17 support must run CPU-only')
    stamp = plan.check()
    parents = load(plan.LOCK)['spec']['parents']
    result = tables(stamp, parents)
    require(plan.check() == stamp, 'P17 scientific seal changed during support analysis')
    for name, rows in result.items():
        if args.dry_run:
            data = tabulate(rows)
            info = dict(rows=len(rows), bytes=len(data), sha256=sha(data))
        else:
            info = checked_csv(OUT / (name + '.csv'), rows, verify=args.verify)
        print(name, info, flush=True)


if __name__ == '__main__':
    main()
