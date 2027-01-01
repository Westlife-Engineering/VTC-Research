"""Combine verified quality receipts without pooling workpieces across splits or repeats."""
import argparse
import math
import os
from pathlib import Path
import re

import analysis_record as record
import confirmation
import engine as e
from quality import csv_table

HERE = Path(__file__).resolve().parent
SPLITS = ('dev1', 'dev2')
REPEATS = ('support', 'options', 's43', 's44', 'b1')
REQUIRED_REPEATS = ('support', 's43', 's44')
DELTAS = ('net', 'normal_fpr', 'invisible_fpr')
FPR_COUNTS = ('normal_fpr_base', 'normal_fpr_other', 'invisible_fpr_base', 'invisible_fpr_other')
MAIN_FIELDS = ('n', 'net', 'rescued', 'lost', 'retained', 'ci_lo', 'ci_hi',
               'normal_fpr', 'invisible_fpr', 'visible_recall', *FPR_COUNTS)


def quota():
    ops = os.environ.get('E003_OPS')
    record.require(not ops or not (Path(ops) / 'LOW').exists(), 'quota monitor reports LOW')


def verify_sources(doc, item, frozen, index, stamp, registered_root):
    """Bind workers to registered attempt seals and the exact frozen condition."""
    split = doc['split']
    if split == 'dev1':
        record.require(doc['sources'] == frozen['sources'], 'dev1 sources differ from freeze')
    parents = set()
    seen_workers, seen_arms, attempts = set(), set(), {}
    runs = (e.ROOT / 'runs').resolve()
    for src in doc['sources']:
        quota()
        worker = Path(src['path'])
        record.require(worker.is_absolute() and worker == worker.resolve()
                       and worker.is_relative_to(runs) and len(worker.relative_to(runs).parts) == 3
                       and re.fullmatch(r'worker-(?:0|[1-9][0-9]*)', worker.name)
                       and worker not in seen_workers, f'invalid or duplicate worker {worker}')
        seen_workers.add(worker)
        attempt = worker.parent
        run_id = attempt.parent.name
        parents.add(run_id)
        if attempt not in attempts:
            parent_path = attempt.parent / 'run-record.json'
            parent = e.read(registered_root / f'{run_id}.json')
            record.require(parent == e.read(parent_path), f'Run registration differs for {run_id}')
            attempts[attempt] = record.parent_attempt(attempt, parent, parent_path, split)
            if split == 'dev2':
                spec = attempts[attempt][0]['spec']
                record.require(spec['confirmation'] == dict(index=str(index), sha256=stamp, tag=item['tag']),
                               f'wrong confirmation source {attempt}')
                frozen_parents = {Path(s['path']).parents[1].name for s in frozen['sources']}
                record.require(frozen_parents <= set(parent['parent_run_ids']), 'missing dev1 source lineage')
        cfg, config_sha, inventory, _ = attempts[attempt]
        rank = int(worker.name.removeprefix('worker-'))
        jobs = cfg['spec']['jobs']
        record.require(rank < len(jobs) and src['config'] == config_sha
                       and set(src['files']) == record.RAW, f'invalid receipt source {worker}')
        record.require(all(inventory[f'{worker.name}/{name}']['sha256'] == sha
                           for name, sha in src['files'].items()), f'worker seal differs for {worker}')
        job = jobs[rank]
        resolved_path = worker / 'resolved.json'
        record.verified(resolved_path, src['files']['resolved.json'])
        resolved = e.read(resolved_path)
        record.require(resolved['parent_config'] == config_sha and resolved['job'] == job,
                       f'resolved job differs at {worker}')
        record.require((job['module'], job['action'], job['split'], job['support_seed'],
                        job['reorder'], job.get('batch', 3)) ==
                       ('study', 'evaluate', split, item['support_seed'], item['reorder'], item['batch']),
                       f'job condition differs at {worker}')
        if split == 'dev2':
            fixed_path = index.parent / (item['tag'] + '.json')
            record.require((job['freeze'], job['freeze_hash']) == (str(fixed_path), e.digest(fixed_path)),
                           f'job threshold lock differs at {worker}')
        arms = {arm['name']: arm for arm in job['arms']}
        chosen = set(src['arms'])
        record.require(len(chosen) == len(src['arms']) > 0 and not chosen & seen_arms
                       and chosen <= arms.keys() and all(doc['arms'].get(n) == arms[n] for n in chosen)
                       and (split != 'dev2' or chosen == arms.keys()), f'wrong source arms at {worker}')
        seen_arms.update(chosen)
    record.require(seen_arms == set(item['arms']), 'missing source arms')
    if split == 'dev1':
        record.require({p.relative_to(runs).as_posix() for p in attempts} == set(item['attempts']),
                       'dev1 receipt attempts differ from selection')
    return parents, {(cfg['model'], cfg['data'], cfg['e001']) for cfg, *_ in attempts.values()}


def compact_tables(path, doc, thresholds, design):
    _, arms = record.csv_rows(path.parent / 'arms.csv')
    by_arm = {row['arm']: row for row in arms}
    record.require(len(by_arm) == len(arms) and by_arm.keys() == doc['arms'].keys(), 'report arm rows differ')
    for name, row in by_arm.items():
        record.require(int(row['k']) == doc['arms'][name]['k']
                       and float(row['threshold']) == thresholds[name]['value'], f'wrong arm table row {name}')
    _, rows = record.csv_rows(path.parent / 'pairs.csv')
    keys = [(r['base'], r['other']) for r in rows]
    record.require(keys == list(map(tuple, design['pairs'])), 'report directed pairs differ from selection')
    pairs = {}
    for key, row in zip(keys, rows, strict=True):
        pair = {k: int(row[k]) for k in (*DELTAS, 'n', 'rescued', 'lost', 'retained', 'visible_recall')}
        before, after = (by_arm[n] for n in key)
        for metric, n in (('visible_joint', 96), ('normal_fpr', 48),
                          ('invisible_fpr', 48), ('visible_recall', 96)):
            column = 'net' if metric == 'visible_joint' else metric
            start, end = int(before[metric]), int(after[metric])
            record.require(0 <= start <= n and 0 <= end <= n and end - start == pair[column],
                           f'arm counts disagree with {key} {metric}')
            if metric in DELTAS[1:]:
                pair.update({f'{metric}_base': start, f'{metric}_other': end})
        record.require(pair['n'] == 96 and pair['net'] == pair['rescued'] - pair['lost']
                       and int(before['visible_joint']) == int(row['before']) == pair['retained'] + pair['lost']
                       and min(pair[k] for k in ('rescued', 'lost', 'retained')) >= 0, f'invalid transitions {key}')
        low, high = (float(row[k]) if row[k] != '' else None for k in ('ci_lo', 'ci_hi'))
        record.require((low is None and high is None) or
                       (low is not None and high is not None and -1 <= low <= high <= 1),
                       f'invalid paired interval {key}')
        pair.update(ci_lo=low, ci_hi=high, positive=pair['net'] > 0,
                    ci_excludes_zero=None if low is None else low > 0 or high < 0,
                    fpr_nonincrease=max(pair[k] for k in DELTAS[1:]) <= 0,
                    fpr_equal=all(pair[k] == 0 for k in DELTAS[1:]))
        pairs[key] = pair
    return by_arm, pairs


def read_report(path, split, item, frozen, index, stamp, registered_root):
    path = Path(path).resolve()
    record.require(path.name == 'receipt.json', 'expected a quality.report receipt.json')
    receipt_sha = e.digest(path)
    original, design = record.receipt_inputs(path, split)
    arms = {a['name']: a for a in frozen['arms']}
    record.require(original['n'] == 192 and design == confirmation.comparisons(item)
                   and (original['seed'], original['reorder'], original['batch']) ==
                   (item['support_seed'], item['reorder'], item['batch'])
                   and original['arms'] == arms
                   and all(a['model'].get('seed', 42) == item['model_seed'] for a in arms.values()),
                   f'condition, arms or design differs in {path}')
    for name, sha in original['outputs'].items():
        quota()
        record.verified(path.parent / name, sha)
    thresholds = e.read(path.parent / 'thresholds.json')
    record.require(thresholds == frozen['thresholds'], f'thresholds differ in {path}')
    for name, threshold in thresholds.items():
        record.require(threshold['operator'] == '>' and threshold['target_fpr'] == 0.1
                       and type(threshold['value']) in (int, float) and math.isfinite(threshold['value'])
                       and threshold['calibration_n'] == 48 and threshold['max_calibration_alarms'] == 4
                       and 0 <= threshold['calibration_alarms'] <= 4, f'invalid threshold {name}')
    parents, revisions = verify_sources(original, item, frozen, index, stamp, registered_root)
    arms_table, pairs_table = compact_tables(path, original, thresholds, design)
    record.verified(path, receipt_sha)
    evidence = dict(path=str(path), sha256=receipt_sha, outputs=original['outputs'], parent_runs=sorted(parents))
    return arms_table, pairs_table, evidence, revisions


def screen(main, repeats):
    """Apply the raw-metric protocol screen. The control and threshold audits remain separate."""
    if any(not pair['ci_excludes_zero'] or not pair['fpr_nonincrease'] for pair in main):
        return 'pending_review'
    if any(not pair['positive'] for pair in main):
        return 'no_gain'
    if any(pair is None or not pair['fpr_nonincrease'] for pair in repeats):
        return 'pending_review'
    if any(not pair['positive'] for pair in repeats):
        return 'no_gain'
    if any(pair['ci_lo'] is None or pair['ci_lo'] <= 0 for pair in main):
        return 'pending_review'
    return 'strict_screen'


def annotate(row, arms, scope):
    """Separate the raw statistical screen from the prespecified deployment review."""
    key = row['base'], row['other']
    row['review_family'] = scope.get(key)
    row['raw_screen'] = row['expansion_screen']
    if key not in scope:
        row['expansion_screen'] = 'diagnostic'
    else:
        record.require(row['base_k'] == row['other_k'], 'cross-budget deployment comparison')
    for split in SPLITS:
        for tag in ('options', 'b1'):
            net = row[f'{split}_{tag}_net']
            row[f'{split}_{tag}_reversed'] = (None if net is None else net * row[f'{split}_net'] < 0)
            if (row['expansion_screen'] == 'strict_screen' and
                    ((tag == 'options' and net is None) or (net is not None and net < 0))):
                row['expansion_screen'] = 'pending_review'
        left, right = [arms[split, name] for name in key]
        for metric in ('normal_fpr', 'invisible_fpr', 'visible_recall'):
            v0, v1 = [int(r['threshold_' + metric]) for r in (left, right)]
            row[f'{split}_gate_{metric}'] = v1 - v0
            if (row['expansion_screen'] == 'strict_screen' and
                    ((metric.endswith('_fpr') and v0 != v1) or
                     (metric == 'normal_fpr' and max(v0, v1) > 4))):
                row['expansion_screen'] = 'pending_review'


def report(lock_root, dev1, dev2, destination):
    """Write pairs.csv, arms.csv and manifest.json to a new output directory."""
    quota()
    lock_root, destination = Path(lock_root).resolve(), Path(destination)
    index = lock_root / 'index.json'
    stamp = e.digest(index)
    items = {i['tag']: i for i in confirmation.inspect(lock_root)}
    tags = ('main', *REPEATS)
    record.require(items.keys() == dev1.keys() == dev2.keys() == set(tags),
                   'one receipt per frozen condition and split is required')
    for axis, conditions in (('support', ('support',)), ('options', ('options',)),
                             ('seeds', ('s43', 's44')), ('batch', ('b1',))):
        confirmation.repeat_design([items[t] for t in ('main', *conditions)], axis)
    locks = e.read(index)
    all_pairs, all_arms, sources, revisions = {}, [], {}, set()
    receipt_paths = set()
    for split, receipts in zip(SPLITS, (dev1, dev2), strict=True):
        sources[split] = {}
        for tag in tags:
            quota()
            frozen = e.read(lock_root / f'{tag}.json')
            arms, pairs, source, config_revisions = read_report(
                receipts[tag], split, items[tag], frozen, index, stamp, HERE / 'results' / 'runs')
            record.require(source['path'] not in receipt_paths, 'receipt used for multiple conditions')
            receipt_paths.add(source['path'])
            sources[split][tag] = source
            revisions.update(config_revisions)
            all_pairs[split, tag] = pairs
            all_arms.extend(dict(split=split, condition=tag, **row) for row in arms.values())
    record.require(len(revisions) == 1, 'source model, data or evaluator revision drift')
    model, dataset, evaluator = next(iter(revisions))
    budget = {a['name']: a['k'] for a in e.read(lock_root / 'main.json')['arms']}
    review = e.read(lock_root / 'selection.json')['deployment_pairs']
    scope = {(p['base'],p['other']):p['family'] for p in review}
    record.require(len(scope) == len(review) > 0 and all(scope.values()) and all(
        scope.keys() <= all_pairs[s,t].keys() for s in SPLITS
        for t in ('main', 'options', *REQUIRED_REPEATS)), 'invalid deployment review set')
    anchors = {(r['split'],r['arm']):r for r in all_arms if r['condition'] == 'main'}
    rows = []
    for base, other in map(tuple, items['main']['design']['pairs']):
        key = (base, other)
        main = [all_pairs[split, 'main'][key] for split in SPLITS]
        repeats = [all_pairs[split, tag].get(key) for tag in REQUIRED_REPEATS for split in SPLITS]
        row = dict(base=base, other=other, base_k=budget[base], other_k=budget[other])
        for split, pair in zip(SPLITS, main, strict=True):
            for field in (*MAIN_FIELDS, 'positive', 'fpr_nonincrease', 'fpr_equal', 'ci_excludes_zero'):
                row[f'{split}_{field}'] = pair[field]
        for tag in REPEATS:
            for split in SPLITS:
                pair = all_pairs[split, tag].get(key, {})
                for field in DELTAS:
                    row[f'{split}_{tag}_{field}'] = pair.get(field)
        row.update(positive_both=all(pair['positive'] for pair in main),
                   expansion_screen=screen(main, repeats))
        annotate(row, anchors, scope)
        rows.append(row)
    quota()
    record.verified(index, stamp)
    record.verified(lock_root / 'selection.json', locks['selection'])
    for tag in tags:
        record.verified(lock_root / f'{tag}.json', locks['conditions'][tag]['sha256'])
    destination.mkdir(parents=True, exist_ok=False)
    csv_table(destination / 'pairs.csv', rows)
    csv_table(destination / 'arms.csv', all_arms)
    e.write(destination / 'manifest.json', dict(
        lock=dict(path=str(index), sha256=stamp, selection=locks['selection'], conditions=locks['conditions']),
        reports=sources, revisions=dict(model=model, dataset=dataset, evaluator=evaluator),
        panel=dict(per_split=192, visible=96, normal=48, invisible=48, unit='workpiece'),
        intervals=dict(unit='rate difference', cluster='product', draws=2000, seed=42, level=0.95),
        deltas=dict(unit='workpiece count', direction='other minus base'),
        screen=dict(required_repeats=REQUIRED_REPEATS, scope='original answers and raw false alarms',
                    interval_scope='main condition in each split',
                    deployment_pairs=review,
                    caution='Diagnostic pairs are excluded. Reversals on reordered options or available B1, '
                            'unequal realized gate alarms or more than 4 normal alarms require review.'),
        code={Path(__file__).name: e.digest(Path(__file__))},
        outputs={name: e.digest(destination / name) for name in ('pairs.csv', 'arms.csv')}))
    return rows


def receipt_paths(values):
    record.require(len(dict(values)) == len(values), 'duplicate receipt condition')
    return {tag: Path(path) for tag, path in values}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lock', type=Path)
    parser.add_argument('out', type=Path)
    for name in SPLITS:
        parser.add_argument('--' + name, action='append', nargs=2, required=True, metavar=('TAG', 'RECEIPT'))
    args = parser.parse_args()
    rows = report(args.lock, receipt_paths(args.dev1), receipt_paths(args.dev2), args.out)
    print(len(rows), 'directed pairs verified', args.out)
