"""P29b product-local score exchanges, starting from the signed raw readouts."""

from argparse import ArgumentParser
import csv
import io
import os
import sys
from tempfile import NamedTemporaryFile

import numpy as np

import ll_run as ll
from common6 import cohort, sha

sys.path.insert(0, str(ll.HERE.parent / 'tail_reassignment'))
import ta_interval as interval

ARMS = ('W', 'GU', 'GB', 'Bm', 'W2', 'W2B', 'Rev')
OPPONENTS = ARMS[1:]
RULES = ('raw_strict', 'rounded_strict')
SCENARIOS = ('opponent', 'cal_only', 'test_only', 'cal_and_test')
LABELS = ('normal', 'micro', 'other')
BLOCK = 80
CSV_LIMIT = 5 * 2**20
DEST = ll.ROOT / 'mechanism'
TABLES = ll.OUT / 'mechanism'
KEY = ('dataset', 'case', 'cell', 'scope', 'state', 'opponent', 'rule')
ALARMS = tuple(f'{label}_{field}' for label in LABELS for field in (
    'n', 'opponent_alarms', *(f'{scenario}_{value}' for scenario in SCENARIOS[1:]
                             for value in ('alarms', 'entered', 'exited')), 'interaction'))
RANKS = tuple(f'{metric}_{variant}' for metric in ('auroc', 'ap') for variant in (
    'opponent', 'cal_only', 'test_only', 'cal_and_test', 'test_delta'))
FILES = ('ll_mechanism.py', 'test_ll_mechanism.py', 'll_run.py',
         '../tail_reassignment/ta_interval.py', '../gate_precision/precision.py',
         '../operations/control.py', '../../common6.py')


def sources():
    stamp = ll.check()
    signed = {}
    for d in ll.DS:
        run = ll.run_dir(ll.source(d))
        path = run / 'accepted.json'
        rec = ll.load(path)
        config = ll.load(run / 'config.json')
        ll.require(rec['run'] == config['run'] == run.name and rec['dataset'] == d
                   and rec['stamp'] == config['scope']['stamp'] == stamp
                   and config['scope']['dataset'] == d and config['tag'] == ll.source(d)
                   and rec['config'] == ll.hashfile(run / 'config.json')
                   and rec['archive'] == ll.hashfile(run / 'readout.npz'), f'{d} signed readout')
        signed[d] = dict(run=run.name, receipt=ll.hashfile(path), archive=rec['archive'],
                         config=rec['config'], thresholds=rec['thresholds'], cal=rec['cal'], test=rec['test'])
    return dict(parent=stamp, profile=ll.hashfile(ll.ROOT / 'accepted.json'), readouts=signed,
                sources={name: ll.hashfile(ll.HERE / name) for name in FILES})


def partition(rows, cats):
    ll.require(set(cats) == {r['category'] for r in rows}, 'signed product coverage')
    return [np.flatnonzero([r['category'] == cat for r in rows]) for cat in cats]


def product_cuts(cal, products):
    """Fit a strict, normal-only 95th percentile to each complete calibration product."""
    return np.stack([interval.cutpoints(cal[:, take])[0] for take in products], axis=-1)


def alarm_exchange(test, cut):
    """Return case × opponent × scenario × test image masks."""
    base_score, w_score = test[:, 1:], test[:, :1]
    base_cut, w_cut = cut[:, 1:], cut[:, :1]
    return np.stack((base_score > base_cut, base_score > w_cut,
                     w_score > base_cut, np.broadcast_to(w_score > w_cut, base_score.shape)), axis=2)


def count_labels(alarms, labels):
    return np.stack([alarms[..., labels == label].sum(-1) for label in range(len(LABELS))], axis=-1)


def movements(alarms, positions, labels):
    shape = alarms.shape
    flat = alarms.reshape(-1, *shape[-2:])
    result = interval.transitions(flat, positions, labels)[0]
    return result.reshape(*shape[:-2], *result.shape[1:])


def native_check(result, test, by_image, raw_counts, quality, labels, rule):
    # Opponent and W diagonals must reproduce the coherent score/line pairs.
    alarm = result[..., 0] + result[..., 2]
    base, w = alarm[:, :, 0], alarm[:, :, 3]
    native = np.concatenate((w[:, :1], base), axis=1)
    ll.require(np.array_equal(w, np.broadcast_to(w[:, :1], w.shape)), 'W endpoint varies by opponent')
    pooled = native.sum(axis=2)
    if rule == RULES[0]:
        np.testing.assert_array_equal(native[..., [1, 0]], raw_counts[..., :2])
        np.testing.assert_array_equal(native[..., 1:].sum(-1), raw_counts[..., 2])
        np.testing.assert_array_equal(pooled[..., [1, 0]], quality[..., :2])
        np.testing.assert_array_equal(pooled[..., 1:].sum(-1), quality[..., 2])
    else:
        np.testing.assert_array_equal(pooled[..., [1, 0]], quality[..., 5:7])
        np.testing.assert_array_equal(count_labels(test >= by_image, labels)[..., [1, 0]], quality[..., 3:5])


def score_exchanges(cal, test, ci, qi, product_index, labels, expected_cuts, raw_counts, quality):
    """Fit both candidate lines before any test label is consulted."""
    shape = test.shape[:2]
    raw_cut = product_cuts(cal.reshape(-1, cal.shape[-1]), ci).reshape(*shape, len(ci))
    np.testing.assert_array_equal(raw_cut, expected_cuts)
    rounded_cut = product_cuts(ll.p.merge(cal).reshape(-1, cal.shape[-1]), ci).reshape(raw_cut.shape)
    np.testing.assert_array_equal(rounded_cut, ll.p.merge(raw_cut))
    masks, counts = [], []
    for rule, test_values, cut in zip(RULES, (test, ll.p.merge(test)), (raw_cut, rounded_cut), strict=True):
        threshold = cut[..., product_index]
        alarm = alarm_exchange(test_values, threshold)
        result = movements(alarm, qi, labels)
        native_check(result, test_values, threshold, raw_counts, quality, labels, rule)
        masks.append(np.packbits(alarm, axis=-1, bitorder='little'))
        counts.append(result)
    return (np.stack(counts, axis=2), np.stack(masks, axis=2),
            np.stack((raw_cut, rounded_cut), axis=2))


def rank_exchanges(quality):
    """Single-product KSDD2 rankings depend on the source of test scores alone."""
    raw = quality[..., [7, 8]]
    rounded = quality[..., [10, 11]]
    values = np.stack((raw, rounded), axis=2)
    baseline = values[:, 1:]
    w = np.broadcast_to(values[:, :1], baseline.shape)
    return np.stack((baseline, baseline, w, w), axis=3)


def encode_alarms(result):
    alarms = result[..., 0] + result[..., 2]
    deltas = result[..., 2] - result[..., 3]
    ll.require(np.array_equal(alarms - alarms[:1], deltas), 'alarm transitions versus opponent')
    v = []
    for j in range(len(LABELS)):
        v.extend((result[0, j].sum(), alarms[0, j]))
        for k in range(1, len(SCENARIOS)):
            v.extend((alarms[k, j], *result[k, j, 2:]))
        v.append(deltas[3, j] - deltas[1, j] - deltas[2, j])
    return v


def csv_rows(d, rows, products, ci, counts, cuts, rank=None, per_product=False):
    pooled = counts.sum(axis=-3)
    for i, row in enumerate(rows):
        location = (d, *(row[key] for key in ('case', 'cell', 'scope', 'state')))
        for j, opponent in enumerate(OPPONENTS):
            for r, rule in enumerate(RULES):
                key = (*location, opponent, rule)
                if per_product:
                    for p, product in enumerate(products):
                        yield (*key, product, len(ci[p]), cuts[i, j + 1, r, p], cuts[i, 0, r, p],
                               *encode_alarms(counts[i, j, r, :, p]))
                else:
                    values = [*key, *encode_alarms(pooled[i, j, r])]
                    if rank is not None:
                        for val in rank[i, j, r].T:
                            values.extend((*val, val[2] - val[0]))
                    yield values


def csv_file(path, fields, rows, verify):
    output = io.StringIO(newline='')
    writer = csv.writer(output, lineterminator='\n')
    writer.writerow(fields)
    count = 0
    for row in rows:
        writer.writerow(row)
        count += 1
    raw = output.getvalue().encode('utf8')
    ll.require(len(raw) < CSV_LIMIT, f'oversized CSV {path}')
    proof = sha(raw)
    if not verify and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent) as fp:
            fp.write(raw)
            fp.flush()
            try:
                os.link(fp.name, path)
            except FileExistsError:
                pass
    ll.require(ll.hashfile(path) == proof, f'CSV differs {path}')
    return dict(rows=count, bytes=len(raw), sha256=proof)


def library(d, items, proof, tables, dest, verify):
    rows, _, names, index = items
    slots = np.column_stack([index[k] for k in ARMS])
    run = ll.run_dir(ll.source(d))
    rec = ll.load(run / 'accepted.json')
    cal, test = [cohort(d, phase)[1] for phase in ('cal', 'test')]
    products = rec['products']
    ll.require(run.name == proof['run'] and ll.hashfile(run / 'accepted.json') == proof['receipt']
               and rec['columns'] == list(names) and ll.keyset(cal) == proof['cal']
               and ll.keyset(test) == proof['test'] and slots.max() < len(names)
               and not any(row['gold'] for row in cal)
               and not ({r['group_id'] for r in cal} & {r['group_id'] for r in test})
               and not ({r['id'] for r in cal} & {r['id'] for r in test}), f'{d} cohort and aliases')
    ci, qi = partition(cal, products), partition(test, products)
    product_index = np.array([products.index(row['category']) for row in test])
    labels = np.array([0 if not r['gold'] else 1 if r['micro'] else 2 for r in test], dtype=np.int8)
    archive = {}
    table_info = {}
    point_rows = []
    with np.load(run / 'readout.npz', allow_pickle=False) as f:
        np.testing.assert_array_equal(labels, f['labels'])
        cal_score, test_score, cuts, product = (f[k] for k in ('cal', 'test', 'cuts', 'products'))
        observed = {k: f[k] for k in ('quality', 'omissions', 'raw', 'full')}
        expected = observed['quality'][slots[:945, 0]]
        with np.load(ll.ROOT / 'paths.npz', allow_pickle=False) as paths:
            interval.readings_equal(expected, paths[d], 'signed original 945 points ' + d)
        ll.require(cal_score.dtype == test_score.dtype == np.float64 and
                   cal_score.shape == (len(cal), len(names)) and test_score.shape == (len(test), len(names))
                   and np.isfinite(cal_score).all() and np.isfinite(test_score).all(), f'{d} raw score shape')
        cohorts = dict(products=np.asarray(products), labels=labels, product_index=product_index,
                       cal_id=np.array([row['id'] for row in cal]), test_id=np.array([row['id'] for row in test]))
        archive['cohort.npz'] = ll.p.compress(dest / d / 'cohort.npz', cohorts, verify)
        for start in range(0, len(rows), BLOCK):
            part = slice(start, start + BLOCK)
            cols = slots[part]
            quality = observed['quality'][cols]
            native = product[:, :3, cols].transpose(2, 3, 0, 1)
            counts, packed, lines = score_exchanges(cal_score.T[cols], test_score.T[cols], ci, qi, product_index,
                                                    labels, cuts.T[cols], native, quality)
            rank = rank_exchanges(quality) if d == ll.K else None
            shard = f'{start + 1:04d}'
            name = shard + '.npz'
            payload = dict(case=np.array([r['case'] for r in rows[part]]), columns=cols, cuts=lines,
                           movements=counts, alarms=packed)
            if rank is not None:
                payload['ranks'] = rank
            archive[name] = ll.p.compress(dest / d / name, payload, verify)
            name = f'products-{shard}.csv'
            table_info[name] = csv_file(tables / d / name, (*KEY, 'product', 'cal_n', 'opponent_cut', 'w_cut', *ALARMS),
                                        csv_rows(d, rows[part], products, ci, counts, lines, per_product=True), verify)
            point_rows.extend(csv_rows(d, rows[part], products, ci, counts, lines, rank=rank))
            print(d, 'case rows', min(start + BLOCK, len(rows)), '/', len(rows), flush=True)
    table_info['points.csv'] = csv_file(tables / d / 'points.csv',
                                       (*KEY, *ALARMS, *(RANKS if d == ll.K else ())), point_rows, verify)
    return observed, dict(archives=archive, tables=table_info, products=products)


def process(verify):
    before = sources()
    items = ll.inputs()
    rows = items[0]
    ids = [r['case'] for r in rows]
    aliases = ll.csv_rows(ll.OUT / 'aliases.csv')
    ll.require(len(ids) == len(set(ids)) == 965 and ids == [r['case'] for r in aliases]
               and sum(r['scope'] == 'inside' for r in rows) == 929
               and sum(r['scope'] == 'neighbour' for r in rows) == 16
               and sum(r['scope'] == 'midpoint' for r in rows) == 20, 'signed case mapping')
    native, outputs = {}, {}
    for d in ll.DS:
        native[d], outputs[d] = library(d, items, before['readouts'][d], TABLES, DEST, verify)
    ll.reconcile(items, native)
    ll.require(sources() == before, 'inputs stayed signed')
    design = dict(**before, cases=len(ids), block=BLOCK, outputs=outputs,
                  axes=dict(arms=list(ARMS), opponents=list(OPPONENTS), rules=list(RULES), scenarios=list(SCENARIOS),
                            labels=list(LABELS), transition=list(interval.COUNT_NAMES),
                            movements='case, opponent, rule, scenario, product, label, transition vs opponent',
                            alarms='case, opponent, rule, scenario, signed test image packed little-endian',
                            cuts='case, arm, rule, product, from normal calibration only',
                            ranks='KSDD2 only, case, opponent, rule, scenario, AUROC/AP from signed test scores',
                            interaction='both alarm delta minus cal-only delta minus test-only delta'),
                  calibration='product-local order statistic ceil(.95*n), test score strictly above cutoff',
                  quantization='round both phases to nearest 1/8, ties to even before fitting the line',
                  estimand='replace the specified opponent phase scores with W within each product')
    ll.s.rs.fixed(DEST / 'accepted.json', dict(design=design, stamp=ll.digest(design)), verify)
    print('P29b mechanism', 'verified' if verify else 'accepted', len(ids), ll.digest(design), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true', help='recompute and check the immutable receipt and all outputs')
    args = parser.parse_args()
    ll.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'source the E006 CPU runtime')
    ll.install()
    process(args.verify)
