"""Summarize signed P19 development and whole-image normal holdouts on CPU."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from math import fsum
import os
from pathlib import Path

import numpy as np

from extension.spatial_coverage import wc_accept, wc_mechanism as mechanism, wc_plan as plan
from extension.spatial_coverage.wc_effects import axes, contrasts
from extension.spatial_coverage.wc_routes import ARMS, DESIGN
from extension.spatial_coverage.wc_session import Parents
from analysis6 import checked_csv, tabulate
from challenger_plan import ARMS as P5_ARMS, tag as p5_tag
from common6 import ALL, DIRECT, EXTERNAL, HERE, R, require, run_dir, sha
from history6 import Archive
from response_audit import response_path, responses
from response_plan import ARMS as P1_ARMS
from site_mechanism import pinned_receipt, rank_metrics
from site_support import distribution, normal_groups, score_changes, strata
from stage6 import load_scores as original_scores


DS = 'KSDD2'
AP = mechanism.AP
OUT = plan.DIR / 'results/support'
COUNTS = {'smoke': (16, 16, 2), 'dev': (631, 615, 0), 'normal': (876, 876, 28)}
DEV_COLUMNS = (*ALL, *P5_ARMS, *plan.site_plan.ARMS, *ARMS)
NORMAL_COLUMNS = (*P1_ARMS, *P5_ARMS, *plan.site_plan.ARMS, *ARMS)
ARM_DESIGNS = {row['arm']: {k: v for k, v in row.items() if k != 'arm'} for row in DESIGN}


@dataclass(frozen=True)
class SignedPhase:
    folder: Path
    query: list
    scores: np.ndarray
    index: dict


def signed_phase(phase, dataset, stamp):
    folder = run_dir(plan.tag(phase, dataset))
    record = plan.read(folder / 'accepted.json')
    query, values = wc_accept.load_scores(phase, dataset, stamp)
    index = wc_accept.load_index(phase, dataset, stamp)
    images, new, reverse = COUNTS[phase]
    require(len(query) == len(index) == images
            and record['images_new'] == record['gram_exact_orders_new'] == new
            and record['scored_new'] == new * len(ARMS)
            and record['extra_forwards'] == reverse * len(ARMS)
            and record['parents'] == plan.gates(phase, dataset, stamp),
            f'P19 {phase} signed scope changed')
    return SignedPhase(folder, query, values, index)


def check_development_join(smoke, dev):
    """Bind the 16 inherited smoke rows to the same bytes and metadata in dev."""
    locations = {s['id']: i for i, s in enumerate(dev.query)}
    pilot = [s['id'] for s in smoke.query]
    require(len(locations) == len(dev.query) and len(set(pilot)) == len(pilot)
            and set(pilot) == set(smoke.index) < set(dev.index) == locations.keys()
            and len(locations) - len(pilot) == COUNTS['dev'][1]
            and all(smoke.index[key] == dev.index[key] for key in pilot),
            'P19 smoke/dev identity or reused receipt mismatch')
    positions = [locations[key] for key in pilot]
    require([dev.query[i] for i in positions] == smoke.query
            and dev.scores[positions].tobytes() == smoke.scores.tobytes()
            and all(s['source'] == DS and s['split'] == 'dev' and s['gold'] in (0, 1)
                    and s.get('micro', False) in (0, 1) and (s['gold'] or not s.get('micro'))
                    for s in dev.query), 'P19 smoke values or development cohort changed')


def check_inherited_scores(raw, *inherited):
    require(all(raw.shape == matrix.shape and raw.tobytes() == matrix.tobytes()
                for matrix in inherited), 'original P19 control score bytes differ')


def inspect_row(receipt, folder, sample, phase, held, stamp, expected, scores):
    row = mechanism._read_coverage_row(receipt, folder)
    mechanism._bound_row(row, sample, phase, held, folder, stamp)
    require(all(row[key] == expected[key] for key in ('mapping', 'bank', 'library', 'normal', 'bindings')),
            f'P19 source input or holdout changed for {sample["id"]}')
    controls = mechanism.ParentImage(expected['ap'], expected['signal'],
                                     expected['controls'][AP], expected['plain'])
    return mechanism._observe(row, sample, controls, scores, None)


def source(label, path):
    root = R if path.is_relative_to(R) else HERE
    return dict(source=label, root='execution' if root == R else 'E006',
                path=path.relative_to(root).as_posix(), sha256=plan.file_hash(path))


def development(stamp, parents, receipts, grouped):
    smoke = signed_phase('smoke', DS, stamp)
    dev = signed_phase('dev', DS, stamp)
    check_development_join(smoke, dev)
    sources = []
    original = {}
    for phase, run in (('smoke', smoke), ('dev', dev)):
        tag = plan.site_plan.original(phase, DS)
        marker = pinned_receipt(tag, receipts)
        original_query, original_values = original_scores(tag, parents.site.base)
        site_index, p5_index, _, site_scores, p5_scores = parents.phase_data(phase, DS)
        require(original_query == run.query and site_index.keys() == p5_index.keys() == run.index.keys(),
                f'P19 inherited {phase} identities differ')
        check_inherited_scores(original_values, run.scores[:, :len(ALL)],
                               site_scores[:, :len(ALL)], p5_scores[:, :len(ALL)])
        original[phase] = (site_index, p5_index, site_scores, p5_scores)
        for name in ('accepted.json', 'index.json', 'scores.npy'):
            sources.append(source(f'E006 {phase} {name}', marker.with_name(name)))
    site_index, p5_index, site_scores, p5_scores = original['dev']
    smoke_site, smoke_p5, smoke_site_scores, smoke_p5_scores = original['smoke']
    require(all(site_index[key] == smoke_site[key] and p5_index[key] == smoke_p5[key]
                for key in smoke.index), 'P19 originally inherited smoke row changed')
    dev_location = {s['id']: i for i, s in enumerate(dev.query)}
    smoke_positions = [dev_location[s['id']] for s in smoke.query]
    check_inherited_scores(site_scores[smoke_positions], smoke_site_scores)
    check_inherited_scores(p5_scores[smoke_positions], smoke_p5_scores)
    for i, sample in enumerate(dev.query):
        key = sample['id']
        phase, folder = ('smoke', smoke.folder) if key in smoke.index else ('dev', dev.folder)
        expected = parents.get(sample, phase, None)
        check_inherited_scores(dev.scores[i, :len(ALL)], np.asarray(expected['original_values']))
        observed = inspect_row(dev.index[key], folder, sample, phase, None, stamp,
                               expected, dev.scores[i, len(ALL):])
        add_observation(grouped, 'dev', sample, observed)
    matrix = np.column_stack((dev.scores[:, :len(ALL)], p5_scores[:, len(ALL):],
                              site_scores[:, len(ALL):], dev.scores[:, len(ALL):]))
    require(matrix.shape == (len(dev.query), len(DEV_COLUMNS)), 'P19 development columns changed')
    return dev.query, matrix, sources + phase_sources('smoke', DS, smoke) + phase_sources('dev', DS, dev)


def phase_sources(phase, dataset, signed):
    p17 = run_dir(plan.site_plan.tag(phase, dataset))
    p5 = run_dir(p5_tag(phase, dataset))
    return [source(f'{study} {phase} {name}', folder / name)
            for study, folder in (('P19', signed.folder), ('P17', p17), ('P5', p5))
            for name in ('accepted.json', 'jobs.json', 'index.json', 'scores.npy')]


def normal(stamp, parents, receipts, grouped):
    dataset = plan.OMNI
    signed = signed_phase('normal', dataset, stamp)
    identities = plan.identities('normal', dataset)
    site_idx, p5_idx, _, site_scores, p5_scores = parents.phase_data('normal', dataset)
    require(signed.query == [s for s, _ in identities]
            and signed.index.keys() == site_idx.keys() == p5_idx.keys()
            and all(s['gold'] == 0 and not s.get('micro') and s['official'] == 'train'
                    and s['split'] == 'dev' for s in signed.query),
            'P19 normal holdout identities differ')
    sources = phase_sources('normal', dataset, signed)
    for tag in (plan.site_plan.NORMAL, plan.site_plan.P5, plan.site_plan.P16):
        marker = pinned_receipt(tag, receipts)
        index = parents.site.index(tag)
        require(index.keys() == signed.index.keys(), f'P19 normal parent identities differ for {tag}')
        sources.extend(source(f'{tag} {name}', marker.with_name(name)) for name in ('accepted.json', 'index.json'))
    anchors = {}
    for ds, category in plan.site_plan.products():
        anchors[ds, category] = responses(ds, category)
        sources.append(source(f'P1 normal scores {ds}/{category}', response_path(ds, category)))
    values = []
    for i, (sample, held) in enumerate(identities):
        product = sample['source'], sample['category']
        key = plan.reference_key(sample, held)
        expected = parents.get(sample, 'normal', held)
        original = anchors[product][held]
        check_inherited_scores(original, np.asarray([expected['controls'][arm]['s'] for arm in P1_ARMS]))
        observed = inspect_row(signed.index[key], signed.folder, sample, 'normal', held, stamp,
                               expected, signed.scores[i])
        add_observation(grouped, 'normal', sample, observed)
        values.append(original)
    matrix = np.column_stack((values, p5_scores, site_scores, signed.scores))
    require(matrix.shape == (len(signed.query), len(NORMAL_COLUMNS)), 'P19 normal columns changed')
    return signed.query, matrix, sources


def add_observation(grouped, phase, sample, observed):
    dataset, category = sample['source'], sample['category']
    scopes = [(dataset, 'ALL'), (dataset, category)]
    if phase == 'normal':
        scopes.append(('ALL', 'ALL'))
    labels = ['all']
    if phase == 'dev':
        labels.extend(('defect', 'micro' if sample.get('micro') else 'other')
                      if sample['gold'] else ('normal',))
    for ds, cat in scopes:
        for label in labels:
            grouped[ds][phase, cat, label].add(observed, None)


def geometry_tables(grouped):
    tables = defaultdict(list)
    for ds, groups in sorted(grouped.items()):
        for key, rows in mechanism._publish(ds, groups, []).items():
            if key == 'wc_mechanism_sources':
                continue
            for row in rows:
                row.pop('normal_adjusted_delta_mean', None)
                row.pop('cutoff_adjusted_delta_mean', None)
                for field in mechanism.ALARMS:
                    row.pop(field, None)
                tables[key.removeprefix('wc_')].append(row)
    return tables


def score_kind(arm):
    if arm in DIRECT:
        return 'direct_visual', ''
    if arm in EXTERNAL:
        return 'external_map_qwen', 192
    return 'qwen_yes_minus_no', 576 if arm == 'D' else 192


def development_rows(values, gold):
    aps, aucs = rank_metrics(values, gold)
    j = DEV_COLUMNS.index(AP)
    for arm, ap, auroc in zip(DEV_COLUMNS, aps, aucs, strict=True):
        score, visual_rows = score_kind(arm)
        matched = score == 'qwen_yes_minus_no' and visual_rows == 192
        yield dict(dataset=DS, arm=arm, score=score, visual_rows=visual_rows, images=len(gold),
                   positives=int(gold.sum()), negatives=int((~gold).sum()), ap=float(ap), auroc=float(auroc),
                   ap192_ap=float(aps[j]), ap192_auroc=float(aucs[j]),
                   ap_difference=float(ap - aps[j]) if matched else '',
                   auroc_difference=float(auroc - aucs[j]) if matched else '', **ARM_DESIGNS.get(arm, {}))


def normal_rows(scope, values):
    original = values[:, NORMAL_COLUMNS.index(AP)]
    anchor = distribution(original, 'ap192_score')
    for j, arm in enumerate(NORMAL_COLUMNS):
        values_arm = values[:, j]
        dist = distribution(values_arm, 'score')
        shift = {f'{stat}_difference': dist['score_' + stat] - anchor['ap192_score_' + stat]
                 for stat in ('mean', 'std', 'q95', 'nearest_rank_q95')}
        yield dict(scope, arm=arm, images=len(original), **anchor, **dist, **shift,
                   **score_changes(values_arm - original), **ARM_DESIGNS.get(arm, {}))


def contrast_terms():
    for axis, pairs in axes().items():
        for arm, reference in pairs:
            yield axis, arm, reference, ((arm, 1.), (reference, -1.))
    demands = {(r['v'], r['k']): r['arm'] for r in DESIGN if r['group'] == 'demand'}
    for (variance, width), arm in demands.items():
        if variance == 3.:
            reference = demands['inf', width]
            yield 'space_at_fixed_demand', arm, reference, ((arm, 1.), (reference, -1.))
    for arm in ARMS:
        yield 'AP192', arm, AP, ((arm, 1.), (AP, -1.))
        yield 'FL_plain', arm, mechanism.PLAIN, ((arm, 1.), (mechanism.PLAIN, -1.))
    for label, terms in contrasts():
        yield 'grid_factorial', label, '', terms


def contrast_rows(scope, values, columns, ranking=None):
    for axis, arm, reference, terms in contrast_terms():
        indexes = [columns.index(a) for a, _ in terms]
        weights = [w for _, w in terms]
        if reference:
            delta = values[:, indexes[0]] - values[:, indexes[1]]
        else:
            delta = (values[:, indexes] - values[:, indexes[:1]]) @ weights
        differences = {metric + '_difference': (
            fsum(w * ranking[a][metric] for a, w in terms) if ranking else '')
            for metric in ('ap', 'auroc')}
        yield dict(scope, axis=axis, arm=arm, reference=reference, images=len(values),
                   terms=' '.join(f'{w:+.17g}*{a}' for a, w in terms),
                   **differences, **score_changes(delta))


def tables(stamp):
    require(len(DEV_COLUMNS) == len(set(DEV_COLUMNS)) and len(NORMAL_COLUMNS) == len(set(NORMAL_COLUMNS)),
            'P19 support arm names overlap')
    bound = plan.read(plan.LOCK)['spec']['parents']
    ancestors = plan.read(plan.site_plan.LOCK)['spec']['parents']
    receipts = ancestors['receipts']['accepted']
    history_receipt = pinned_receipt('history', receipts)
    history = Archive(validate=True)
    parents = Parents(bound['p17'], bound['p5'], ancestors['base'], history)
    grouped = defaultdict(lambda: defaultdict(mechanism.Totals))
    try:
        q, dev, dev_sources = development(stamp, parents, receipts, grouped)
        n, normal_values, normal_sources = normal(stamp, parents, receipts, grouped)
    finally:
        history.conn.close()
    gold, masks = strata(q)
    development_stats = list(development_rows(dev, gold))
    ranking = {r['arm']: r for r in development_stats}
    scope = dict(phase='dev', grouping='dataset', dataset=DS, category='ALL', stratum='all')
    paired = list(contrast_rows(scope, dev, DEV_COLUMNS, ranking))
    for stratum, mask in masks.items():
        if stratum != 'all' and mask.any():
            paired.extend(contrast_rows(dict(scope, stratum=stratum), dev[mask], DEV_COLUMNS))
    normal_stats = []
    for grouping, ds, category, mask in normal_groups(n):
        scope = dict(phase='normal', grouping=grouping, dataset=ds, category=category, stratum='all')
        normal_stats.extend(normal_rows(scope, normal_values[mask]))
        if grouping != 'product':
            paired.extend(contrast_rows(scope, normal_values[mask], NORMAL_COLUMNS))
    sources = [source('P19 protocol', plan.LOCK), source('support analysis', Path(__file__).resolve()),
               source('mechanism analysis', Path(mechanism.__file__).resolve()),
               source('P17 protocol', plan.site_plan.LOCK), source('E006 history', history_receipt),
               *dev_sources, *normal_sources]
    return dict(development=development_stats, normal=normal_stats, contrasts=paired,
                **geometry_tables(grouped), sources=sources)


def output(name, rows, *, verify=False, dry_run=False):
    raw = tabulate(rows)
    if not dry_run:
        path = OUT / (name + '.csv')
        checked_csv(path, rows, verify=verify)
        require(path.read_bytes() == raw, f'P19 support table byte mismatch: {path}')
    return dict(rows=len(rows), bytes=len(raw), sha256=sha(raw))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--verify', action='store_true', help='require exact bytes of the existing CSVs')
    mode.add_argument('--dry-run', action='store_true', help='hash the recomputed CSVs without writing')
    args = parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'P19 support must run CPU-only')
    stamp = plan.check()
    result = tables(stamp)
    require(plan.check() == stamp, 'P19 scientific seal changed during support analysis')
    for name, rows in result.items():
        print(name, output(name, rows, verify=args.verify, dry_run=args.dry_run), flush=True)


if __name__ == '__main__':
    main()
