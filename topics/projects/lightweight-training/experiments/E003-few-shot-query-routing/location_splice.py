"""Replay registered dev1 answers with the centered P5 write confined to location."""
import argparse
from collections import Counter
from math import isclose
import os
from pathlib import Path
import re

import numpy as np

import analysis_record as record
import candidate_ties as ties
import endpoint_fields as endpoints
import engine as e
import formal_stats as stats
from gpu_guard import gate
import quality

HERE = Path(__file__).resolve().parent
DRAWS = 2000
ROUTES = ('wide', 'r2')
STRATA = dict(visible=96, normal=48, invisible=48)
LAYOUT = ('idx', 'grid_coords', 'raw', 'score_sha', 'llm_support_ids',
          'router_support_ids', 'view_id', 'a_sha256', 'adapted', 'shot')
METRICS = dict(first_joint='visible', strict_joint='visible', first_loc='visible',
               strict_loc='visible', first_type='visible', strict_type='visible',
               visible_recall='visible', normal_fpr='normal', invisible_fpr='invisible')


def names(route):
    peak, centered, _, _, baseline = endpoints.peak_names(16, route)
    only = f'k16.loc_only_{route}'
    return baseline, peak, centered, peak + '_centered_opposite', only, only + '_opposite'


REQUIRED = {arm for route in ROUTES for arm in names(route)[:4]}


def design():
    origins, pairs = {}, []
    for route in ROUTES:
        base, raw, centered, opposite, only, only_opposite = names(route)
        for arm in (base, raw, centered, opposite):
            origins[arm] = dict.fromkeys(ties.FIELDS, arm)
        origins[only] = dict(vis=base, type=base, loc=centered)
        origins[only_opposite] = dict(vis=base, type=base, loc=opposite)
        pairs.extend((route, base, arm) for arm in (raw, centered, opposite, only, only_opposite))
        pairs.extend((route, a, b) for a, b in
                     ((opposite, centered), (only_opposite, only), (centered, only)))
    return origins, pairs


def verify_models(panel):
    models = []
    for route in ROUTES:
        base, raw, centered, opposite, _, _ = names(route)
        original, head = [panel.specs[arm]['model'] for arm in (base, raw)]
        for arm in (base, raw, centered, opposite):
            spec = panel.specs[arm]
            e.check((spec['name'], spec['k'], spec['mode'], spec['which']) == (arm, 16, route, 'AB')
                    and spec.get('position', 'p0') == 'p0' and spec.get('weight', .25) == .25
                    and not spec.get('router_head'), f'wrong K16 deployment: {arm}')
        e.check(set(original) == {'seed', 'weights'} and original['weights']['step'] == 384
                and not panel.specs[base].get('controls')
                and set(head) == {'seed', 'weights', 'head', 'input_mode'}
                and panel.specs[opposite] == dict(panel.specs[raw], name=opposite,
                                                   controls={'output_mode': 'centered_opposite'}),
                f'wrong T1/P5 deployment for {route}')
        endpoints.check_peak(panel, 16, route)

        for gid, reference in panel.layout[base].items():
            for arm in (raw, centered, opposite):
                layout = panel.layout[arm][gid]
                e.check(all(reference[key] == layout[key] for key in LAYOUT),
                        f'different matched routing/adapter layout: {arm}/{gid}')
            a, b, c = [panel.layout[arm][gid] for arm in (raw, centered, opposite)]
            e.check(a['hint_direction'] == b['hint_direction'] == c['hint_direction']
                    and isclose(b['hint_rel'], c['hint_rel'], abs_tol=1e-7),
                    f'peak or equal-norm diagonal control differs: {route}/{gid}')
        models.append((original, head))

    (baseline, head), transfer = models
    e.check(transfer == (baseline, head) and head['seed'] in (42, 43, 44),
            'Wide and R2 must share one registered T1 and P5 endpoint')
    parent = Path(baseline['weights']['path']).parent
    fit = Path(head['weights']['path']).parent
    parent_job, fit_job = [p.parent / 'resolved.json' for p in (parent, fit)]
    base_spec, head_spec = [
        next(run for run in e.read(job)['job']['runs'] if run['name'] == path.name)
        for path, job in ((parent, parent_job), (fit, fit_job))
    ]
    e.check(base_spec['type'] == 't1' and base_spec['seed'] == baseline['seed']
            and head_spec['parent'] == str(parent)
            and head_spec['head'] == 'p5' and head_spec['input_mode'] == 'peak'
            and head_spec.get('cue_supervision', 'all') == 'all',
            'expected the original all-question head fitted from this T1 endpoint')
    lineage = {}
    for label, model, path, job, run in (('t1', baseline, parent, parent_job, base_spec),
                                         ('t2_p5_peak', head, fit, fit_job, head_spec)):
        training = path / 'fit.json'
        summary = e.read(training)
        e.check(summary['checkpoints'][-1] == model['weights']
                and summary['steps'] == model['weights']['step'], f'{label} endpoint record differs')
        if label == 't2_p5_peak' and 'cue_supervision' in summary:
            e.check(summary['cue_supervision']['rule'] == 'all', 'partial P5 supervision')
        lineage[label] = dict(spec=run, checkpoint=model['weights'], resolved=str(job),
                              resolved_sha256=e.digest(job), fit=str(training), fit_sha256=e.digest(training))
    return head['seed'], lineage


def verify_predictions(panel):
    budgets = stats._validate_predictions(panel.pred, stats._questions(panel.rows))
    ties.verify_layouts(panel, budgets)
    for route in ROUTES:
        base, *controls = names(route)[:4]
        for qid, baseline in panel.pred[base].items():
            for arm in controls:
                ctrl = panel.pred[arm][qid]
                e.check(all(baseline[key] == ctrl[key] for key in ('positions', 'spans', 'length')),
                        f'different packed question coordinates: {arm}/{qid}')


def score_arm(panel, fields):
    """Reduce immutable source predictions to paired booleans keyed by original workpiece."""
    flags, alarms, answers = [], [], []
    for row in panel.rows:
        question = [row['questions'][field] for field in ties.FIELDS]
        pred = [panel.pred[fields[field]][q['question_id']]
                for field, q in zip(ties.FIELDS, question, strict=True)]
        flags.append([ties.answer_flags(q, p) for q, p in zip(question, pred, strict=True)])
        alarms.append(question[0]['option_ids'].get(pred[0]['pred']) == 'Yes')
        answers.append([(p['first_id'], p['pred']) for p in pred])
    first, strict, _ = np.asarray(flags, dtype=bool).transpose(2, 0, 1)
    alarm = np.asarray(alarms, dtype=bool)
    metrics = dict(first_joint=first.all(axis=1), strict_joint=strict.all(axis=1),
                   first_loc=first[:, 2], strict_loc=strict[:, 2],
                   first_type=first[:, 1], strict_type=strict[:, 1],
                   visible_recall=alarm, normal_fpr=alarm, invisible_fpr=alarm)
    return metrics, answers


def analyze(panel, *, draws=DRAWS):
    origins, pairs = design()
    scored = {arm: score_arm(panel, fields) for arm, fields in origins.items()}
    ids, products, visibility = [np.asarray([row[key] for row in panel.rows])
                                 for key in ('group_id', 'category', 'visibility')]
    for route in ROUTES:
        base, _, centered, opposite, only, only_opposite = names(route)
        for splice, ctrl in ((only, centered), (only_opposite, opposite)):
            metrics, answers = scored[splice]
            e.check(all(out[:2] == ref[:2] and out[2] == loc[2] for out, ref, loc in
                        zip(answers, scored[base][1], scored[ctrl][1], strict=True))
                    and all(np.array_equal(metrics[k], scored[base][0][k]) for k in
                            ('first_type', 'strict_type', 'visible_recall', 'normal_fpr', 'invisible_fpr')),
                    f'field assignment replay differs for {splice}')
    results = []
    for route, base, other in pairs:
        left, right = scored[base][0], scored[other][0]
        result = dict(route=route, base=base, other=other, n=int((visibility == 'visible').sum()))
        for metric, state in METRICS.items():
            eligible = visibility == state
            delta = stats._paired_rates(left[metric][eligible], right[metric][eligible],
                                        ids[eligible], products[eligible], draws, True, False)
            result.update({f'{metric}_{key}': delta[key] for key in ('n', 'rescued', 'lost', 'retained')})
            result.update({f'{metric}_base': delta['base']['numerator'],
                           f'{metric}_other': delta['other']['numerator'],
                           f'{metric}_net': delta['rescued'] - delta['lost'],
                           f'{metric}_ci_lo': delta['ci95']['lo'],
                           f'{metric}_ci_hi': delta['ci95']['hi']})
        visible = visibility == 'visible'
        for endpoint in ('joint', 'loc'):
            metric = f'first_{endpoint}'
            rescued = ~left[metric] & right[metric] & visible
            lost = left[metric] & ~right[metric] & visible
            strict = f'strict_{endpoint}'
            result[f'{metric}_rescued_target_tie'] = int((rescued & ~right[strict]).sum())
            result[f'{metric}_lost_target_tie'] = int((lost & ~left[strict]).sum())
        results.append(result)
    return results


def _preflight(attempts):
    conditions = set()
    for attempt in attempts:
        gate()
        config = e.read(attempt / 'config.json')
        e.check(all(re.fullmatch(r'dev1(?:-seed(?:42|2027))?(?:-(?:main|router|4shot-router))?\.jsonl',
                                 name) for name in config['manifests']), 'dev1 manifests only')
        for job in config['spec']['jobs']:
            e.check(job['split'] == 'dev1' and job['module'] == 'study'
                    and job['action'] == 'evaluate' and type(job['reorder']) is bool, 'dev1 evaluation only')
            conditions.add((job['support_seed'], job['reorder'], job.get('batch', 3)))
    e.check(len(conditions) == 1, 'one shared dev1 condition per invocation')
    return conditions.pop()


def run(out, attempts):
    e.check(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'run CPU-only via with-e001.sh')
    out = Path(out).resolve()
    attempts = [Path(path).resolve() for path in attempts]
    root = e.ROOT.resolve()
    e.check(not out.exists() and not out.is_relative_to(HERE.parents[4])
            and not out.is_relative_to(root / 'runs'), 'expected a new external output directory')
    e.check(attempts and len(attempts) == len(set(attempts))
            and all(path.is_relative_to(root / 'runs') and len(path.relative_to(root / 'runs').parts) == 2
                    for path in attempts), 'expected distinct original attempts')
    condition = _preflight(attempts)
    panel = quality.collect(attempts, REQUIRED)
    e.check(panel.split == 'dev1' and (panel.seed, panel.reorder, panel.batch) == condition
            and panel.seed in (42, 2027) and panel.batch in (1, 3)
            and Counter(row['visibility'] for row in panel.rows) == STRATA
            and panel.specs.keys() == REQUIRED, 'incomplete or inconsistent dev1 panel')
    gate()
    parents, _, _ = record.check_sources(root, panel.sources, 'dev1', require_registered=True)
    revisions = {tuple(parent['record'][name] for name in
                       ('model_revision', 'dataset_revision', 'evaluator_revision'))
                 for parent in parents.values()}
    e.check(len(revisions) == 1, 'source revisions differ')
    model_seed, lineage = verify_models(panel)
    verify_predictions(panel)
    rows = analyze(panel)
    origins, pairs = design()
    gate()
    out.mkdir(parents=True, exist_ok=False)
    quality.csv_table(out / 'pairs.csv', rows)
    e.write(out / 'receipt.json', dict(
        split='dev1', offline_only=True, support_seed=panel.seed, reorder=panel.reorder, batch=panel.batch,
        seed=model_seed, model_seed=model_seed, training=lineage, strata=STRATA,
        sources=panel.sources, original_arms=panel.specs, origins=origins,
        pairs=[dict(route=route, base=base, other=other) for route, base, other in pairs],
        registered_parents={run: {k: entry[k] for k in ('path', 'sha256')} for run, entry in parents.items()},
        revisions=dict(zip(('model', 'dataset', 'evaluator'), revisions.pop(), strict=True)),
        draws=DRAWS, bootstrap_seed=42, bootstrap_unit='product',
        definitions=dict(ties.DEFINITIONS, metrics_by_visibility=METRICS,
                         net='Number of paired increases minus paired decreases. CI is a rate difference.'),
        code={p.name: e.digest(p) for p in map(Path, (__file__, ties.__file__, endpoints.__file__,
                                                     e.__file__, stats.__file__, record.__file__, quality.__file__))},
        outputs={'pairs.csv': e.digest(out / 'pairs.csv')}))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('attempts', type=Path, nargs='+')
    args = parser.parse_args()
    rows = run(args.output, args.attempts)
    print('dev1', len(rows), 'verified offline location contrasts', args.output)
