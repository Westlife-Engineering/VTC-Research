"""Compare the signed P16 leave-one-out scores to official E006 query scores."""
import argparse
from contextlib import closing
from dataclasses import asdict, dataclass
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.stats import rankdata

import en_plan as plan
import en_audit
from analysis6 import checked_csv, tabulate
from common6 import ALL, DS, HISTORY, R, hashfile, keyset, load, require, run_dir
from contract6 import QWEN_NEW, read_row
from design import ADDED, COMBINED
from en_routes import ORIGINAL, SHORT, SHORT_ARM, missing, response_arms
from en_session import SAME_INPUT, parent_indexes, parent_rows
from history6 import Archive
from response_audit import responses as p1_scores
import stage6
import stages

ARMS = plan.ARMS
REFERENCE = 'AP192'
LOO = 'loo'
NORMAL = ('cal_normal', 'test_normal')
GROUPS = (LOO, *NORMAL, 'test_anomaly')
OUT = plan.DIR / 'results' / 'transfer'
MAX_BYTES = 5_000_000


@dataclass(frozen=True)
class Moments:
    count: int
    mean: float | None = None
    std: float | None = None
    q05: float | None = None
    q50: float | None = None
    q95: float | None = None
    paired_mean: float | None = None
    paired_std: float | None = None


def receipt(tag):
    folder = run_dir(tag)
    mark = folder / 'accepted.json'
    value = load(mark)
    require(value.get('run', folder.name) == folder.name, f'run mismatch {tag}')
    return value, dict(tag=tag, run=folder.name, path=str(mark.relative_to(R)),
                       sha256=hashfile(mark), index_sha256=value.get('index_sha256', value.get('index_sha')),
                       scores_sha256=value.get('scores_sha256'), order_sha256=value.get('order'))


def check_raw_vector(parts, arms, signed):
    """Join named responses before testing the original FP64 matrix column order."""
    scores = {}
    for outputs in parts:
        require(set(scores).isdisjoint(outputs), 'duplicate raw answer arm')
        for arm, reply in outputs.items():
            value = reply['s']
            require(np.isfinite(value) and value == reply['yes'] - reply['no'],
                    f'invalid raw score {arm}')
            scores[arm] = value
    require(set(scores) == set(arms), 'wrong raw answer inventory')
    np.testing.assert_array_equal([scores[a] for a in arms], signed)


def official_raw(sample, partition, stages_, indices, archive):
    key = sample['id']
    old, extra, challenge = (read_row(index[key]) for index in indices)
    previous = archive.get(sample)
    for row, spec, stamp_field, inventory in zip(
            (old, extra, challenge), stages_, ('stamp', 'experiment', 'experiment'),
            (QWEN_NEW, ADDED, plan.p5.ARMS), strict=True):
        require(all(row[k] == sample[k] for k in SAME_INPUT)
                and row['image'] == sample['sha256'] and row['phase'] == partition
                and row['run'] == spec['run'] and row[stamp_field] == spec[stamp_field]
                and set(row['outputs']) == set(inventory), f'wrong official raw answer {key}')
    require(old['mapping'] == extra['mapping'] == challenge['mapping'] == previous['mapping']
            and old['bank'] == extra['bank'] == previous['bank']
            and old['library'] == extra['library'] == challenge['library']
            and old['previous'] == previous['run'] and old['shard'] == previous['shard']
            and old['first_line'] == previous['first_line']
            and extra['parent_row'] == challenge['parent_row'] == indices[0][key]['sha']
            and extra['parent_run'] == challenge['parent_run'] == old['run']
            and challenge['held'] is None and set(previous['arms']) == set(HISTORY),
            f'wrong parent raw answer {key}')
    old_answers = previous['arms'] | old['outputs']
    return ({arm: old_answers[arm] for arm in ORIGINAL}, extra['outputs'], challenge['outputs'])


def check_official_order(original, static, challenge):
    np.testing.assert_array_equal(static[:, :len(ALL)], original)
    np.testing.assert_array_equal(challenge[:, :len(ALL)], original)
    columns = [ALL.index(a) for a in ORIGINAL]
    scores = np.column_stack((original[:, columns], static[:, len(ALL):], challenge[:, len(ALL):]))
    require(scores.shape == (len(original), len(ARMS))
            and (*ORIGINAL, *COMBINED[len(ALL):], *plan.p5.SCORED[len(ALL):]) == ARMS,
            'formal column order changed')
    return scores


def load_official(ds, phase, stamps, archive, sample_raw=False):
    """Read one signed official partition and audit every raw row, or its end rows."""
    base, factor, challenger = stamps
    name = plan.freeze.original(phase, ds)
    tags = (name, plan.freeze.tag(phase, ds), plan.p5.tag(phase, ds))
    marks, sources = zip(*(receipt(tag) for tag in tags), strict=True)
    q, original = stage6.load_scores(name, base)
    q_extra, extra = stages.load_scores(phase, ds, factor)
    q_challenge, challenge = plan.p5_confirmation.scores(phase, ds, challenger)
    indices = (stage6.read_index(name, base), stages.read_index(phase, ds, factor),
               plan.p5_confirmation.index(phase, ds, challenger))
    ids = {s['id'] for s in q}
    require(q == q_extra == q_challenge and len(q) == len(ids)
            and all(set(index) == ids for index in indices)
            and marks[0]['run'] == marks[1]['parent']
            and marks[0]['phase'] == phase and marks[0]['datasets'] == [ds]
            and all(rec['dataset'] == ds and rec['phase'] == phase for rec in marks[1:])
            and all(rec['order'] == keyset(q) and rec['images'] == len(q) for rec in marks),
            f'query order or binding changed {ds}/{phase}')
    values = check_official_order(original, extra, challenge)
    ordinals = (0, len(q) - 1) if sample_raw else range(len(q))
    for i in ordinals:
        raw = official_raw(q[i], phase, marks, indices, archive)
        check_raw_vector(raw, ARMS, values[i])
    require(all(receipt(tag)[1] == source for tag, source in zip(tags, sources, strict=True)),
            f'official receipts changed {ds}/{phase}')
    print('verified official', ds, phase, len(q), 'rows', len(ordinals), 'raw', flush=True)
    return q, values, sources


def load_loo(phase, stamps):
    """Reconstruct each signed P16 vector from P1, P5 and P16 raw answers."""
    base, _, challenger = stamps
    tag = plan.tag(phase)
    mark, source = receipt(tag)
    accepted, index, scores = en_audit.read_join(phase)
    ordered = plan.identities(phase)
    one, one_source = receipt(plan.p1.TAG)
    _, five_source = receipt(plan.P5)
    parents = parent_indexes()
    p1 = {product: p1_scores(*product) for product in plan.groups()}
    _, p5 = plan.p5_confirmation.scores('normal', plan.p5.OMNI, challenger)
    p5_by_key = {plan.reference_key(s, i): v for (s, i), v
                 in zip(plan.identities('full'), p5, strict=True)}
    require(mark == accepted and mark['arm_count'] == len(ARMS) == 225
            and mark['jobs_sha256'] == hashfile(run_dir(tag) / 'jobs.json')
            and one['stamp'] == plan.p1.check(base), 'P16 acceptance changed')
    p1_columns = [ARMS.index(a) for a in plan.p1.ARMS]
    p5_columns = [ARMS.index(a) for a in plan.p5.ARMS]
    sources = (source, one_source, five_source)
    if phase == 'full':
        _, pilot_source = receipt(plan.tag('pilot'))
        _, pilot_index, pilot_scores = en_audit.read_join('pilot')
        require(mark['missing'] == 12 and len(ordered) == 876, 'unexpected P16 missing count')
        sources += (pilot_source,)
    for (sample, held), row in zip(ordered, scores, strict=True):
        product = sample['source'], sample['category']
        key = plan.reference_key(sample, held)
        item = index[key]
        absent = missing(*product)
        wanted = tuple(a for a in ARMS if a not in absent)
        library = one['products']['/'.join(product)]['library']
        r1, r5, raw1, raw5 = parent_rows(sample, plan.groups()[product], held, library, parents)
        fresh = read_row(item['fresh'])
        require(item['p1'] == r1 and item['p5'] == r5 and item['held'] == held
                and item['image'] == fresh['image'] == sample['sha256']
                and item['missing'] == fresh['missing'] == absent
                and fresh['held'] == held and fresh['experiment'] == mark['experiment']
                and fresh['mapping'] == raw1['mapping'] == raw5['mapping']
                and fresh['library'] == library and fresh['sources'] == dict(p1=r1['sha'], p5=r5['sha'])
                and all(fresh[k] == sample[k] for k in SAME_INPUT)
                and set(fresh['outputs']) == set(response_arms(*product)), f'P16 ancestry changed {key}')
        origin = 'pilot' if product == SHORT and held < plan.PILOT[3] else 'full'
        require(fresh['phase'] == origin and fresh['run'] == run_dir(plan.tag(origin)).name,
                f'wrong P16 raw run {key}')
        if phase == 'full' and origin == 'pilot':
            require(item == pilot_index[key], f'P16 pilot source changed {key}')
            np.testing.assert_array_equal(row, pilot_scores[held])
        check_raw_vector((raw1['outputs'], fresh['outputs'], raw5['outputs']), wanted,
                         row[np.isfinite(row)])
        np.testing.assert_array_equal(row[p1_columns], p1[product][held])
        np.testing.assert_array_equal(row[p5_columns], p5_by_key[key])
    require(sources_current(sources), 'P16 receipts changed')
    print('verified leave-one-out', phase, len(scores), 'rows', len(ARMS), 'arms', flush=True)
    return [s for s, _ in ordered], scores, sources


def sources_current(sources):
    return all(run_dir(src['tag']) / 'accepted.json' == R / src['path']
               and hashfile(R / src['path']) == src['sha256'] for src in sources)


def distribution(values, reference):
    require(values.shape == reference.shape, 'unpaired image vectors')
    require(np.isfinite(reference).all() and not np.isinf(values).any(), 'invalid score')
    keep = np.isfinite(values)
    values, reference = values[keep], reference[keep]
    if not len(values):
        return Moments(0)
    paired = values - reference
    quantiles = np.quantile(values, (.05, .50, .95), method='linear')
    return Moments(len(values), float(values.mean()), float(values.std(ddof=0)),
                   *map(float, quantiles), float(paired.mean()), float(paired.std(ddof=0)))


def summarize(q, scores):
    """Return product -> arm -> Moments for one of the four image groups."""
    require(scores.shape == (len(q), len(ARMS)), 'wrong group score shape')
    products = {}
    for i, sample in enumerate(q):
        products.setdefault((sample['source'], sample['category']), []).append(i)
    result = {}
    for product, rows in products.items():
        values = scores[rows]
        reference = values[:, ARMS.index(REFERENCE)]
        result[product] = {a: distribution(v, reference) for a, v in zip(ARMS, values.T, strict=True)}
    return result


def split_moments(references, official):
    """Return (dataset, category) -> group -> arm -> Moments, in signed order."""
    products = {p: {LOO: v} for p, v in summarize(*references).items()}
    for (ds, phase), (q, scores) in official.items():
        gold = np.array([s['gold'] for s in q])
        require(np.isin(gold, (0, 1)).all() and (phase != 'cal' or not gold.any()),
                f'incorrect split labels {ds}/{phase}')
        labels = ((phase + '_normal', 0),)
        if phase == 'test':
            labels += (('test_anomaly', 1),)
        for group, label in labels:
            mask = gold == label
            result = summarize([s for s, use in zip(q, mask, strict=True) if use], scores[mask])
            require(set(result) == {p for p in products if p[0] == ds},
                    f'missing product in {ds}/{group}')
            for product, values in result.items():
                products[product][group] = values
    for product, groups in products.items():
        require(set(groups) == set(GROUPS), f'missing group {product}')
        for group, values in groups.items():
            require(all((m.count == 0) == (product == SHORT and group == LOO and a == SHORT_ARM)
                        for a, m in values.items()), f'unexpected absent score {product}/{group}')
    return products


def predictive_metrics(expected, observed):
    expected, observed = np.asarray(expected), np.asarray(observed)
    require(expected.shape == observed.shape and len(expected), 'unpaired endpoint predictions')
    x, y = rankdata(expected), rankdata(observed)
    rho = None
    if np.ptp(x) and np.ptp(y):
        rho = float(np.clip(np.corrcoef(x, y)[0, 1], -1., 1.))
    return rho, float(np.abs(expected - observed).mean())


def offsets(group, arms):
    values = [group[a] for a in arms]
    return (np.array([m.mean for m in values]),
            np.array([m.paired_mean for m in values]),
            np.array([m.q95 - group[REFERENCE].q95 for m in values]))


def compare_product(loo, observed):
    arms = [a for a in ARMS if a != REFERENCE and loo[a].count and observed[a].count]
    means, paired, tails = offsets(loo, arms)
    observed_means, observed_paired, observed_tails = offsets(observed, arms)
    mean_rho, mean_mae = predictive_metrics(paired, observed_paired)
    tail_rho, tail_mae = predictive_metrics(tails, observed_tails)
    return dict(arms=len(arms),
                mean_shift=float(np.mean(observed_means - means)),
                paired_mean_shift=float(np.mean(observed_paired - paired)),
                q95_offset_shift=float(np.mean(observed_tails - tails)),
                paired_mean_spearman=mean_rho, paired_mean_mae=mean_mae,
                q95_offset_spearman=tail_rho, q95_offset_mae=tail_mae)


def equal_product_summary(ds, products):
    items = [groups for product, groups in products.items() if product[0] == ds]
    fields = ('mean', 'std', 'q05', 'q50', 'q95', 'paired_mean', 'paired_std')
    for group in GROUPS:
        for arm in ARMS:
            valid = [x[group][arm] for x in items if x[group][arm].count]
            yield dict(dataset=ds, group=group, arm=arm, products=len(valid),
                       total_images=sum(m.count for m in valid),
                       **{field: float(np.mean([getattr(m, field) for m in valid])) if valid else None
                          for field in fields})


def equal_product_transfer(ds, products):
    items = [groups for product, groups in products.items() if product[0] == ds]
    fields = ('mean_shift', 'paired_mean_shift', 'q95_offset_shift')
    for group in NORMAL:
        for arm in ARMS:
            shifts = []
            for item in items:
                loo, observed = item[LOO], item[group]
                before, after = loo[arm], observed[arm]
                if before.count and after.count:
                    shifts.append((after.mean - before.mean, after.paired_mean - before.paired_mean,
                                   (after.q95 - observed[REFERENCE].q95)
                                   - (before.q95 - loo[REFERENCE].q95)))
            means = np.mean(shifts, axis=0) if shifts else [None] * len(fields)
            yield dict(dataset=ds, target=group, arm=arm, products=len(shifts),
                       **dict(zip(fields, means, strict=True)))


def load_transfer(*, sample=False):
    """Reverify receipts and return product/group/arm Moments plus source records.

    The sample path verifies all official matrices and their first and last raw rows,
    together with both accepted P16 pilot rows. The default verifies every raw row.
    """
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU-only distribution check')
    base = plan.install()
    stamps = base, plan.freeze.check(), plan.p5.check()
    loo_q, loo_scores, loo_sources = load_loo('pilot' if sample else 'full', stamps)
    _, history = receipt('history')
    archive = Archive(validate=True)
    official, sources = {}, [history, *loo_sources]
    with closing(archive.conn):
        for phase in ('cal', 'test'):
            for ds in DS:
                q, scores, parents = load_official(ds, phase, stamps, archive, sample_raw=sample)
                official[ds, phase] = q, scores
                sources.extend(parents)
    require(sources_current(sources), 'transfer receipts changed')
    if sample:
        return None, sources
    products = split_moments((loo_q, loo_scores), official)
    require(set(products) == set(plan.groups()), 'missing formal products')
    return products, sources


def publish(products, sources, verify=False):
    tables = {
        'columns': [dict(column=i, arm=a,
                         loo_source='P1' if a in plan.p1.ARMS else 'P5' if a in plan.p5.ARMS else 'P16',
                         formal_source='E006' if a in ORIGINAL else 'P155' if a in ADDED else 'P5')
                    for i, a in enumerate(ARMS)],
        'product_transfer': [dict(dataset=ds, category=cat, target=group,
                                  **compare_product(groups[LOO], groups[group]))
                             for (ds, cat), groups in products.items() for group in NORMAL],
        'dataset_distributions': [row for ds in DS for row in equal_product_summary(ds, products)],
        'dataset_transfer': [row for ds in DS for row in equal_product_transfer(ds, products)],
    }
    for ds in DS:
        tables[f'product_distributions_{ds}'] = [
            dict(dataset=d, category=cat, group=group, arm=a, **asdict(m))
            for (d, cat), groups in products.items() if d == ds
            for group, arms in groups.items() for a, m in arms.items()]
    tables['sources'] = sources
    require(all(len(tabulate(rows)) < MAX_BYTES for rows in tables.values()), 'transfer table exceeds 5 MB')
    require(sources_current(sources), 'transfer receipts changed before publication')
    for name, rows in tables.items():
        path = OUT / f'{name}.csv'
        if not verify and not path.exists():
            OUT.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix='.transfer-', dir=OUT) as staging:
                staged = Path(staging) / path.name
                checked_csv(staged, rows)
                try:
                    os.link(staged, path)
                except FileExistsError:
                    pass
        info = checked_csv(path, rows, verify=True)
        print(name, info, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('check-signed', 'run', 'verify'))
    action = parser.parse_args().action
    products, sources = load_transfer(sample=action == 'check-signed')
    if action != 'check-signed':
        publish(products, sources, verify=action == 'verify')


if __name__ == '__main__':
    main()
