"""Describe fixed-seed dev1 R2 responses to eight relationship permutations."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np

from analysis_record import quota
import diagnostics
import engine as e
import formal_stats as stats
from lt.score import interval
import matrix
import quality
from robustness import _outcomes

SEEDS = (4201, 4202, 4203, 4204, 4205, 4206, 4207)
PERMUTATIONS = (42, *SEEDS)
DRAWS = 2000
QA_METRICS = ('visible_joint', 'visible_recall', 'normal_fpr', 'invisible_fpr')
DENOMINATORS = dict(visible=96, normal=48, invisible=48)


def shuffle_tag(seed):
    return 'r2_shuffle' if seed == 42 else f'r2_shuffle_s{seed}'


def arms(fits):
    """Create only the seven additional permutation arms at each budget."""
    model = matrix.fitted(fits, 't1-s42')
    return [matrix.arm(k, shuffle_tag(seed), model, shuffle_tag(seed))
            for k in matrix.BUDGETS for seed in SEEDS]


def design():
    specs, pairs = {}, []
    for k in matrix.BUDGETS:
        wide, r2 = f'k{k}.wide_ab', f'k{k}.r2_ab'
        shuffled = [f'k{k}.{shuffle_tag(seed)}' for seed in PERMUTATIONS]
        specs.update({wide: (k, 'wide'), r2: (k, 'r2')})
        specs.update({name: (k, shuffle_tag(seed)) for name, seed in zip(shuffled, PERMUTATIONS)})
        pairs.extend([(wide, r2), *((r2, name) for name in shuffled),
                      *((wide, name) for name in shuffled)])
    return specs, pairs


def _collect(roots, specs):
    # Reject unrelated inputs before quality.collect can read the source manifests.
    allowed = set(e.file_names('dev1', 42)) | set(e.file_names('dev1', 42, True))
    revisions = set()
    for root in roots:
        config = e.read(root / 'config.json')
        jobs = config['spec']['jobs']
        e.check(jobs and set(config['manifests']) <= allowed and
                all((job['module'], job['split'], job['support_seed'], job['reorder'])
                    == ('study', 'dev1', 42, False) for job in jobs), 'expected original dev1 seed-42 inputs')
        revisions.add(tuple(config[key] for key in ('model', 'data', 'e001')))
    e.check(len(revisions) == 1, 'changed base model, data or evaluator revision')
    return quality.collect(roots, names=specs)


def _validate(panel, specs):
    e.check((panel.split, panel.seed, panel.reorder) == ('dev1', 42, False)
            and Counter(row['visibility'] for row in panel.rows) == DENOMINATORS,
            'expected original dev1 seed-42 denominators')
    e.check(panel.specs.keys() == panel.pred.keys() == panel.layout.keys() == specs.keys(),
            'incorrect analysis arms')
    model = panel.specs['k16.r2_ab']['model']
    e.check(model.keys() == {'weights', 'seed'} and model['seed'] == 42
            and model['weights'].get('sha256') and model['weights'].get('weights'),
            'expected T1 seed-42 checkpoint')
    for name, (k, mode) in specs.items():
        spec = panel.specs[name]
        e.check(spec['name'] == name and spec['k'] == k and spec['mode'] == mode
                and spec['which'] == 'AB' and spec['model'] == model
                and spec.get('weight', .25) == .25 and spec.get('position', 'p0') == 'p0'
                and not spec.get('controls') and 'router_head' not in spec,
                f'changed matched condition for {name}')
    # quality.collect checks A/B support identities and exact question order against locked rows.


def _tables(panel, thresholds, coverage, compact):
    selections = panel.selections()
    groups = [row['group_id'] for row in panel.rows]
    products = np.array([row['category'] for row in panel.rows])
    states = np.array([row['visibility'] for row in panel.rows])
    visible = states == 'visible'
    scopes = {metric: states == stats._METRICS[metric] for metric in QA_METRICS}
    scopes.update(changed_layouts=np.ones(len(groups), dtype=bool),
                  swapped_cells=np.ones(len(groups), dtype=bool),
                  mask_hit_workpieces=visible, selected_positive_cells=visible)
    occupied = {g: set(coverage['mask_grid'][g]['occupied']) for g in groups}
    positive_cells = sum(map(len, occupied.values()))
    detail, summary = [], []
    for k in matrix.BUDGETS:
        base = f'k{k}.r2_ab'
        others = [f'k{k}.{shuffle_tag(seed)}' for seed in PERMUTATIONS]
        base_idx = {g: set(selections[base][g]) for g in groups}
        values = {}
        for name in (base, *others):
            idx = {g: set(selections[name][g]) for g in groups}
            swapped = np.array([len(idx[g] - base_idx[g]) for g in groups])
            positive = np.array([len(idx[g] & occupied[g]) for g in groups])
            observations = _outcomes(panel, name, thresholds[name])
            measures = {key: observations.metrics[key][scopes[key]].astype(int) for key in QA_METRICS}
            e.check(all(int(measures[key].sum()) == compact[name][key] for key in QA_METRICS),
                    f'quality count mismatch for {name}')
            measures.update(changed_layouts=(swapped > 0).astype(int), swapped_cells=swapped,
                            mask_hit_workpieces=(positive[visible] > 0).astype(int),
                            selected_positive_cells=positive[visible])
            values[name] = measures
        differences = {metric: np.stack([values[name][metric] - values[base][metric] for name in others])
                       for metric in scopes}
        joint = differences['visible_joint']
        for i, (name, seed) in enumerate(zip((base, *others), (None, *PERMUTATIONS))):
            delta = np.zeros_like(joint[0]) if i == 0 else joint[i-1]
            detail.append(dict(k=k, base=base, other=name, permutation_seed=seed, n_workpieces=len(groups),
                               n_visible=int(visible.sum()), n_normal=int((states == 'normal').sum()),
                               n_invisible=int((states == 'invisible').sum()), mask_positive_cells=positive_cells,
                               **{metric: int(obs.sum()) for metric, obs in values[name].items()},
                               visible_joint_rescued=int((delta > 0).sum()),
                               visible_joint_lost=int((delta < 0).sum()), visible_joint_net=int(delta.sum())))
        for metric, delta in differences.items():
            mean = delta.mean(axis=0)
            subset = products[scopes[metric]]
            ci = interval(stats._resampled_delta(mean, subset, DRAWS))
            totals = delta.sum(axis=1)
            increases = (delta > 0).sum(axis=0)
            decreases = (delta < 0).sum(axis=0)
            summary.append(dict(k=k, base=base, metric=metric, n=len(mean), n_products=len(set(subset)),
                                permutations=len(PERMUTATIONS), draws=DRAWS, mean_delta=float(mean.mean()),
                                ci_lo=ci['lo'], ci_hi=ci['hi'], mean_count_delta=float(mean.sum()),
                                permutations_above=int((totals > 0).sum()), permutations_tied=int((totals == 0).sum()),
                                permutations_below=int((totals < 0).sum()),
                                workpieces_increased_any=int((increases > 0).sum()),
                                workpieces_increased_at_least_two=int((increases >= 2).sum()),
                                workpieces_increased_all=int((increases == len(PERMUTATIONS)).sum()),
                                workpieces_decreased_any=int((decreases > 0).sum()),
                                workpieces_decreased_at_least_two=int((decreases >= 2).sum()),
                                workpieces_decreased_all=int((decreases == len(PERMUTATIONS)).sum()),
                                workpieces_with_both_signs=int(((increases > 0) & (decreases > 0)).sum())))
    return detail, summary


def run(out, report, roots):
    quota(e.ROOT)
    e.check(out.resolve() != report.resolve() and not out.exists() and not report.exists(),
            'choose distinct new output and quality report directories')
    specs, pairs = design()
    panel = _collect(roots, specs)
    _validate(panel, specs)
    mask = e.MAN / 'dev1-masks.jsonl'
    mask_sha = e.read(e.ROOT / 'data-prep' / 'mask-lock.json')['files'][mask.name]['sha256']
    e.check(e.digest(mask) == mask_sha, 'changed dev1 mask manifest')
    quota(e.ROOT)
    compact = quality.report(panel, report, pairs=pairs, coverage=pairs)
    quota(e.ROOT)
    with gzip.open(report / 'coverage.json.gz', 'rt') as stream:
        coverage = json.load(stream)
    e.check(coverage['mask_manifest']['sha256'] == mask_sha, 'unexpected mask in coverage report')
    detail, summary = _tables(panel, e.read(report / 'thresholds.json'), coverage, compact)
    quota(e.ROOT)
    out.mkdir(parents=True, exist_ok=report.is_relative_to(out))
    files = {'relationship.csv': detail, 'relationship-summary.csv': summary}
    for filename, rows in files.items():
        quality.csv_table(out / filename, rows)
    methods = (__file__, quality.__file__, stats.__file__, diagnostics.__file__, _outcomes.__code__.co_filename)
    e.write(out / 'receipt.json', dict(split=panel.split, seed=panel.seed, reorder=panel.reorder,
            batch=panel.batch, n=len(panel.rows), draws=DRAWS, permutation_seeds=PERMUTATIONS,
            sources=panel.sources, pairs=pairs,
            report=dict(path=str(report), sha256=e.digest(report / 'receipt.json')),
            analysis={p.name: e.digest(p) for p in map(Path, methods)},
            outputs={filename: e.digest(out / filename) for filename in files},
            definitions=dict(comparison='each wrong pairing minus unchanged R2 at the same K',
                model='fixed T1 initialization 42, P0, original A+B support, relation weight .25',
                visible_joint='all three first-token answers correct on a visibly defective workpiece',
                visible_recall='first-token Yes on visibly defective workpieces',
                false_positive_rates='first-token Yes among normal or invisible workpieces respectively',
                changed_layouts='workpieces with a different original raster cell set relative to R2',
                swapped_cells='total entered cells relative to R2, equal to the total dropped',
                selected_positive_cells='selected cells overlapping a locked defect mask, summed over visible workpieces',
                mask_hit_workpieces='visible workpieces with at least one selected positive cell',
                mean_delta='mean of the per-workpiece differences averaged over the eight fixed permutations',
                ci95='2.5th and 97.5th percentiles of 2000 product cluster resamples, seed 42',
                permutation_counts='above/tied/below unchanged R2 numerically, including for false alarms',
                repeated_rescue='for visible_joint, workpieces increased in at least two permutations',
                scope='descriptive fixed panel, checkpoint and permutations')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('report', type=Path)
    parser.add_argument('roots', nargs='+', type=Path)
    args = parser.parse_args()
    run(args.out.resolve(), args.report.resolve(), [root.resolve() for root in args.roots])
