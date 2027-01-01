"""Measure sensitivity to exact legal-candidate ties on a frozen quality panel."""
import argparse
from collections import Counter
import os
from pathlib import Path

import numpy as np

import analysis_record as record
import confirmation
import confirmed_pairs
import engine as e
import formal_stats as stats
import quality


HERE = Path(__file__).resolve().parent
FIELDS = ('vis', 'type', 'loc')
DRAWS = 2000
DEFINITIONS = {
    'first_joint': 'Correct full-vocabulary first answer on all three questions.',
    'first_loc': 'Correct full-vocabulary first answer on the location question.',
    'strict_joint': 'First joint, with each correct logit strictly above all other legal candidate logits.',
    'strict_loc': 'First loc, with the correct logit strictly above all other legal candidate logits.',
    'target_tie': 'Exact equality between the correct candidate and the highest other legal candidate, '
                  'with the no-defect option retained. Noncandidate logits are unavailable.',
    'raw_transition_ties': 'Count ties in the correct arm within the original first-answer rescues or losses.',
    'interval': '95% percentile interval for paired rate differences by product-cluster bootstrap.',
}


def answer_flags(question, prediction):
    """Read first-answer correctness, strict correctness and a target top tie from aligned evidence."""
    target = question['target']
    logits = prediction['logits']
    correct = prediction['first_id'] == prediction['option_token_ids'][target]
    other = max(logits[:target] + logits[target + 1:])
    return correct, correct and logits[target] > other, logits[target] == other


def verify_layouts(panel, budgets):
    groups = {r['group_id'] for r in panel.rows}
    e.check(panel.specs.keys() == panel.layout.keys() == panel.pred.keys()
            and budgets == {name: spec['k'] for name, spec in panel.specs.items()}, 'panel arms or budgets differ')
    for name, layouts in panel.layout.items():
        e.check(layouts.keys() == groups, f'incomplete layout for {name}')
        for row in panel.rows:
            group = row['group_id']
            layout = layouts[group]
            e.check(layout['group_id'] == group and layout['view_id'] == row['view_id']
                    and layout['arm'] == name, f'layout identity differs for {name}/{group}')
            for field in FIELDS:
                pred = panel.pred[name][row['questions'][field]['question_id']]
                e.check(pred['layout_id'] == layout['layout_id'], f'prediction layout differs for {name}/{group}/{field}')


def analyze(panel, pairs, *, draws=DRAWS):
    """Return aggregate rows and IDs for a supplied panel and directed contrast list."""
    e.check(type(draws) is int and draws >= 0, 'draws must be a nonnegative integer')
    questions = stats._questions(panel.rows)
    budgets = stats._validate_predictions(panel.pred, questions)
    verify_layouts(panel, budgets)
    pairs = list(map(tuple, pairs))
    e.check(pairs and len(pairs) == len(set(pairs)) and
            all(base != other and base in budgets and other in budgets for base, other in pairs),
            'expected a complete directed contrast list')
    visible = [r for r in panel.rows if r['visibility'] == 'visible']
    e.check(visible, 'no visible workpieces')
    ids = np.array([r['group_id'] for r in visible])
    products = np.array([r['category'] for r in visible])
    scored, tie_ids = {}, {}
    for name, preds in panel.pred.items():
        first, strict, ties = np.array([
            [answer_flags(q, preds[q['question_id']]) for q in (r['questions'][f] for f in FIELDS)]
            for r in visible
        ]).transpose(2, 0, 1)
        scored[name] = dict(first_joint=first.all(axis=1), strict_joint=strict.all(axis=1),
                            first_loc=first[:, 2], strict_loc=strict[:, 2])
        tie_ids[name] = {field: dict(correct=ids[ties[:, j] & first[:, j]].tolist(),
                                   incorrect=ids[ties[:, j] & ~first[:, j]].tolist())
                         for j, field in enumerate(FIELDS)}

    rows, transition_ids = [], []
    for base, other in pairs:
        left, right = scored[base], scored[other]
        row = dict(base=base, other=other, base_k=budgets[base], other_k=budgets[other], n=len(ids))
        changes = dict(base=base, other=other)
        for endpoint in ('joint', 'loc'):
            for mode in ('first', 'strict'):
                metric = f'{mode}_{endpoint}'
                delta = stats._paired_rates(left[metric], right[metric], ids, products,
                                            draws if mode == 'strict' else 0, True, False)
                row.update({f'{metric}_{k}': delta[k] for k in ('rescued', 'lost', 'retained')})
                row.update({f'{metric}_base': delta['base']['numerator'],
                            f'{metric}_other': delta['other']['numerator'],
                            f'{metric}_net': delta['rescued'] - delta['lost']})
                if mode == 'strict':
                    row.update({f'{metric}_ci_{k}': delta['ci95'][k] for k in ('lo', 'hi')})
            metric = f'first_{endpoint}'
            for event, mask, correct_arm in (('rescued', ~left[metric] & right[metric], right),
                                             ('lost', left[metric] & ~right[metric], left)):
                target = mask & ~correct_arm[f'strict_{endpoint}']
                loc = mask & ~correct_arm['strict_loc']
                row[f'{metric}_{event}_target_tie'] = int(target.sum())
                row[f'{metric}_{event}_loc_tie'] = int(loc.sum())
                changes[f'{metric}_{event}_target_tie'] = ids[target].tolist()
                changes[f'{metric}_{event}_loc_tie'] = ids[loc].tolist()
        rows.append(row)
        transition_ids.append(changes)
    return rows, dict(target_top_ties=tie_ids, paired_ties=transition_ids)


def report(lock, tag, split, receipt, out):
    """Verify a full frozen condition and retain raw tied IDs outside the project."""
    e.check(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'run CPU-only via with-e001.sh')
    confirmed_pairs.quota()
    lock, receipt, out = (Path(p).resolve() for p in (lock, receipt, out))
    e.check(split in confirmed_pairs.SPLITS and not out.is_relative_to(HERE.parents[4]),
            'expected dev1 or dev2 and an external output directory')
    index = lock / 'index.json'
    stamp = e.digest(index)
    items = {item['tag']: item for item in confirmation.inspect(lock)}
    e.check(tag in items, f'unknown frozen condition {tag}')
    item = items[tag]
    fixed_path = lock / f'{tag}.json'
    fixed_sha = e.read(index)['conditions'][tag]['sha256']
    frozen = e.read(fixed_path)
    arms, raw_pairs, source, revisions = confirmed_pairs.read_report(
        receipt, split, item, frozen, index, stamp, HERE / 'results' / 'runs')
    e.check(len(revisions) == 1, 'quality source revisions differ')
    original = e.read(receipt)
    record.verified(receipt, source['sha256'])
    attempts = list(dict.fromkeys(Path(src['path']).parent for src in original['sources']))
    confirmed_pairs.quota()
    panel = quality.collect(attempts, names=set(item['arms']))
    e.check(panel.sources == original['sources'] and panel.specs == original['arms']
            and (panel.split, panel.seed, panel.reorder, panel.batch) ==
            (split, item['support_seed'], item['reorder'], item['batch'])
            and Counter(r['visibility'] for r in panel.rows) == dict(visible=96, normal=48, invisible=48),
            'quality replay differs from the signed source condition')
    if split == 'dev2':
        e.check(panel.thresholds == frozen['thresholds'], 'replayed thresholds differ from signed lock')

    design = confirmation.comparisons(item)
    confirmed_pairs.quota()
    rows, detail = analyze(panel, design['pairs'])
    for row in rows:
        base, other = row['base'], row['other']
        reference = raw_pairs[base, other]
        e.check(all(row[f'first_joint_{k}'] == reference[k] for k in ('rescued', 'lost', 'retained', 'net'))
                and all(row[f'first_{metric}_{side}'] == int(arms[name][f'visible_{metric}'])
                        for metric in ('joint', 'loc') for side, name in (('base', base), ('other', other))),
                f'first-answer replay differs from quality summary: {base}, {other}')

    confirmed_pairs.quota()
    record.verified(index, stamp)
    record.verified(fixed_path, fixed_sha)
    record.verified(receipt, source['sha256'])
    model, dataset, evaluator = next(iter(revisions))
    out.mkdir(parents=True, exist_ok=False)
    quality.csv_table(out / 'candidate-ties.csv', rows)
    quality.gzwrite(out / 'tie-ids.json.gz', detail)
    e.write(out / 'receipt.json', dict(
        split=split, condition=tag, seed=42, draws=DRAWS, support_seed=panel.seed,
        reorder=panel.reorder, batch=panel.batch, model_seed=item['model_seed'],
        n_visible=96, pairs=design['pairs'], definitions=DEFINITIONS, sources=panel.sources,
        quality_report=source, confirmation=dict(index=str(index), sha256=stamp, condition_sha256=fixed_sha),
        revisions=dict(model=model, dataset=dataset, evaluator=evaluator),
        analysis={p.name: e.digest(p) for p in map(Path, (__file__, confirmed_pairs.__file__, stats.__file__))},
        outputs={p.name: e.digest(p) for p in sorted(out.iterdir())}))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lock', type=Path, required=True)
    parser.add_argument('--tag', required=True)
    parser.add_argument('--split', choices=confirmed_pairs.SPLITS, required=True)
    parser.add_argument('--receipt', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    rows = report(args.lock, args.tag, args.split, args.receipt, args.out)
    print(args.split, args.tag, len(rows), 'verified tie contrasts', args.out)
