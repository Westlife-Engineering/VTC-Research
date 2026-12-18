"""Rebuild the P26 forward scores in E006 sample order for matched resampling."""
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
EXT = HERE.parent
sys.path[:0] = [str(EXT / 'host_frontier'), str(EXT), str(EXT.parent)]

import hf_decompose as hd
from common6 import PLAN, cohort, csv_rows, keyset
from statistics6 import calibrate
from stats_bootstrap6 import ArmOrder

PHASES = ('cal', 'test')
BLOCK = 64
PRODUCT_COUNTS = (12, 15, 1)
W = hd.sm.METHODS.index('W')
BM = hd.sm.METHODS.index('Bm')
AP = hd.REF.index('AP192')
CASE_TEXT = {'case', 'signal', 'arm', 'p23', 'low', 'high'}
CASE_FLOAT = {
    d + '_' + field
    for d in hd.DS
    for field in ('auc', 'ap', 'iso', 'rounded_auc', 'rounded_ap', 'rounded_micro05',
                  'worst_micro', 'worst_fp', 'worst_auc')
} | {'t'}


@dataclass(frozen=True)
class Archive:
    root: Path
    receipt_hash: str
    receipt: dict


ARCHIVE = None


def rows():
    """Return the signed cases.csv rows in their original order, with numeric fields typed."""
    path = hd.OUT / 'cases.csv'
    spec = hd.load(hd.SIGN)['spec']
    hd.require(hd.hashfile(path) == spec['settings']['cases'], 'P26 case file SHA')
    data = [
        {k: v if k in CASE_TEXT else float(v) if k in CASE_FLOAT else int(v)
         for k, v in row.items()}
        for row in csv_rows(path)
    ]
    for i, row in enumerate(data):
        j = row['index']
        hd.require(row['case'] == f'HP{i + 1:05d}' and row['arm'] == f'HF{j + 1:05d}'
                   and 0 <= j < len(hd.PAIRS) and hd.PAIRS[j] == (row['low'], row['high'])
                   and row['signal'] in hd.SIGNALS and np.isfinite(row['t']),
                   f'P26 case order or endpoint identity at {i}')
    hd.require(len(data) == 1506, 'P26 case count')
    return data


def _endpoint_names(cases):
    return tuple(dict.fromkeys((*hd.REF, *(row[k] for row in cases for k in ('low', 'high')))))


def endpoints():
    """Return the signed P26 endpoint axis, beginning with its 24 references."""
    return _endpoint_names(rows())


def _columns(cases):
    names = _endpoint_names(cases)
    eligible = np.flatnonzero(['I_12' not in (row['low'], row['high']) for row in cases])
    hp = tuple(row['case'] for row in cases)
    bm = tuple('BM' + hp[i][2:] for i in eligible)
    hd.require(len(set((*names, *hp, *bm))) == len(names) + len(hp) + len(bm),
               'duplicate replay output names')
    return names, (*names, *hp, *bm), eligible


def _product_path(archive, i):
    path = hd.checked(archive.root, i, archive.receipt['pieces'][i])
    hd.require(hd.load(path / 'accepted.json')['index'] == i, f'P26 product receipt order {i}')
    return path


def setup():
    """Verify the P26 parent and recheck receipts and return the signed recheck stamp."""
    global ARCHIVE
    ARCHIVE = None
    hd.install()
    stamp = hd.check()
    spec = hd.load(hd.SIGN)['spec']
    panels = hd.load(hd.BUNDLE / 'accepted.json')
    hd.require(panels['stamp'] == spec['protocol'] and panels['parents'] == spec['parents']
               and panels['reference'] == list(hd.REF)
               and panels['source'] == hd.hashfile(hd.HERE / 'hf_report.py'),
               'P26 panel receipt')
    parent_ids = []
    for signal in hd.SIGNALS:
        parent = hd.run_dir(hd.hc.name(signal))
        accepted = parent / 'accepted.json'
        rec = hd.load(accepted)
        hd.require(hd.hashfile(accepted) == spec['parents'][signal] and rec['run'] == parent.name
                   and rec['gate'] == signal and rec['stamp'] == spec['protocol']
                   and rec['config'] == hd.hashfile(parent / 'config.json')
                   and rec['axes'] == hd.hashfile(parent / 'axes.npz')
                   and panels['tables'][signal] == hd.hashfile(hd.BUNDLE / (signal + '.npz')),
                   f'P26 parent receipt {signal}')
        parent_ids.append(parent.name)

    root = hd.run_dir(hd.TAG)
    path = root / 'accepted.json'
    receipt_hash = hd.hashfile(path)
    rec, cfg = hd.load(path), hd.load(root / 'config.json')
    scope = dict(stamp=stamp, cases=1506, centerable=1488)
    hd.require(rec['stamp'] == stamp and rec['run'] == cfg['run'] == root.name
               and rec['config'] == hd.hashfile(root / 'config.json')
               and cfg['tag'] == hd.TAG and cfg['plan'] == PLAN and cfg['scope'] == scope
               and cfg['parents'] == parent_ids and cfg['authorization'] == spec['authority']
               and (rec['points'], rec['diagnosed'], len(rec['pieces'])) == (1506, 1488, 28)
               and rec['totals'] == hd.hashfile(root / 'totals.npz'),
               'P26 recheck receipt')
    archive = Archive(root, receipt_hash, rec)
    for i in range(len(rec['pieces'])):
        _product_path(archive, i)
    hd.require(hd.hashfile(path) == receipt_hash, 'P26 recheck receipt changed during setup')
    ARCHIVE = archive
    return stamp


def _sample_positions(dataset, product, phase, all_rows, meta, indices):
    expected = np.flatnonzero([row['category'] == product for row in all_rows])
    hd.require(expected.size and np.array_equal(indices, expected),
               f'P26 original row positions for {dataset}/{product}/{phase}')
    sample = [all_rows[i] for i in expected]
    roles = [{key: row[key] for key in hd.sc.ROLES} for row in sample]
    hd.require(meta == dict(order=keyset(sample), rows=roles),
               f'P26 original row order for {dataset}/{product}/{phase}')
    return expected


def _isolated(dataset, samples):
    ids, groups, categories = [], [], []
    for phase, sample in zip(PHASES, samples, strict=True):
        hd.require(all(row['source'] == dataset and row['split'] == phase
                       and row['gold'] in (0, 1) and row.get('micro', 0) in (0, 1)
                       and (row['gold'] or not row.get('micro', False)) for row in sample)
                   and (phase == 'test' or not any(row['gold'] for row in sample)),
                   f'invalid {dataset}/{phase} samples')
        ids.append({r['id'] for r in sample})
        groups.append({r['group_id'] for r in sample})
        categories.append({r['category'] for r in sample})
        hd.require(len(ids[-1]) == len(sample) and all(ids[-1] | groups[-1]),
                   f'invalid {dataset}/{phase} identities')
        hd.require(len({(r['group_id'], r['category']) for r in sample}) == len(groups[-1]),
                   f'group spans products in {dataset}/{phase}')
    hd.require(not ids[0] & ids[1] and not groups[0] & groups[1]
               and categories[0] == categories[1], f'{dataset} calibration/test isolation')
    return sorted(categories[0])


def _same(actual, expected, where):
    hd.require(actual.shape == expected.shape and np.array_equal(actual, expected, equal_nan=True),
               f'P26 {where}')


def _readouts(actual, expected, where):
    hd.require(actual.shape == expected.shape and np.array_equal(actual[..., :3], expected[..., :3])
               and np.allclose(actual[..., 3:], expected[..., 3:], atol=hd.TOL, rtol=0),
               f'P26 strict counts or rankings at {where}')


def _points(cal, test, labels, cuts):
    """The observed row of the original E006 scorer uses one unit per sample."""
    cweight = np.ones((1, cal.shape[1]), dtype=np.int32)
    tweight = np.ones((1, test.shape[1]), dtype=np.int32)
    n_normal = np.array([np.count_nonzero(labels == 0)])
    n_positive = np.array([np.count_nonzero(labels > 0)])
    scores = np.empty((len(cuts), 6), dtype=np.float64)
    for i, (c, t, cut) in enumerate(zip(cal, test, cuts, strict=True)):
        order = ArmOrder.from_scores(c, t, labels)
        observed, counts, auc, ap = order.estimates(cweight, tweight, n_normal, n_positive)
        hd.require(observed[0] == cut, 'E006 observed strict cutoff')
        scores[i] = (*counts[0, :3], auc[0], ap[0], counts[0, 3])
    return scores


def _strata(gate, labels):
    return 3 * gate + labels


def _histogram(codes, width):
    offsets = np.arange(len(codes))[:, None] * width
    return np.bincount((codes + offsets).ravel(), minlength=len(codes) * width)


def _gate_counts(cal_gate, test_gate, labels):
    counts = _histogram(_strata(test_gate, labels), 6).reshape(-1, 2, 3)
    n_high = cal_gate.sum(axis=1)
    n_cal = np.column_stack((cal_gate.shape[1] - n_high, n_high))
    return np.concatenate((n_cal[..., None], counts), axis=2)


def _alarms(test, cut, gate, labels, low_alarm, ref_alarm):
    alarm = test > cut[:, None]
    strata = _strata(gate, labels) * 4
    return np.stack([
        _histogram(strata + alarm + 2 * before, 24).reshape(-1, 2, 3, 4)
        for before in (low_alarm, ref_alarm)
    ], axis=1)


def _routes(scores, risk, low, high, signal, threshold, available, shift):
    gate = risk[signal] >= threshold[:, None]
    l, u = scores[low], scores[high]
    bridge = l[available] + np.where(gate[available], shift[:, None], 0.)
    return gate, np.where(gate, u, l), bridge


def _product(fields, effects, labels, plan, destination, positions, signed_gate, where):
    endpoint_count, case_count, low, high, signal, threshold, eligible = plan
    scores = [fields[phase + '_scores'] for phase in PHASES]
    risk = [fields[phase + '_risk'] for phase in PHASES]
    for score, signal_values, pos in zip(scores, risk, positions, strict=True):
        hd.require(score.shape == (endpoint_count, len(pos)) and score.dtype == np.float64
                   and signal_values.shape == (len(hd.SIGNALS), len(pos))
                   and signal_values.dtype == np.float64 and np.isfinite(score).all()
                   and np.isfinite(signal_values).all(), f'P26 score/risk shape {where}')

    normal, center = fields['normal'], fields['center']
    used = np.unique(np.r_[low[eligible], high[eligible]])
    hd.require(normal.ndim == 2 and normal.shape[1] == endpoint_count
               and len(normal) and center.shape == (2, endpoint_count)
               and np.isfinite(normal[:, used]).all(), f'P26 normal support {where}')
    # Reduce in the source normal bank's C order and use its signed center for score arithmetic.
    mu = np.ascontiguousarray(normal).mean(axis=0)
    hd.require(np.allclose(mu, center[0], atol=hd.TOL, rtol=0, equal_nan=True),
               f'P26 normal means {where}')

    n_arms = endpoint_count + case_count + len(eligible)
    cut = np.empty(n_arms)
    result = np.empty((n_arms, 6))
    ref_cut = hd.sm.cut(scores[0])
    cut[:endpoint_count] = ref_cut
    for i in range(0, endpoint_count, BLOCK):
        cols = slice(i, min(i + BLOCK, endpoint_count))
        result[cols] = _points(scores[0][cols], scores[1][cols], labels, ref_cut[cols])
    for array, pos, score in zip(destination, positions, scores, strict=True):
        array[pos, :endpoint_count] = score.T
    _same(ref_cut[:len(hd.REF)], effects['control_cuts'], where + ' reference cuts')
    _readouts(result[:len(hd.REF)], effects['controls'][0], where + ' references')

    direct, direct_cuts, direct_alarms = (effects[k][:, 0, 0] for k in
                                          ('direct', 'direct_cuts', 'direct_alarms'))
    observed, observed_cuts, alarms = (effects[k][:, 0, 0] for k in ('observed', 'cut', 'alarms'))
    shift_prior, counts_prior = effects['shift'][:, 0], effects['counts'][:, 0]
    for start in range(0, case_count, BLOCK):
        batch = slice(start, min(start + BLOCK, case_count))
        b0, b1 = np.searchsorted(eligible, (batch.start, batch.stop))
        b = slice(b0, b1)
        indices = eligible[b]
        local = indices - batch.start
        cut_cols = slice(endpoint_count + batch.start, endpoint_count + batch.stop)
        bm_cols = slice(endpoint_count + case_count + b.start, endpoint_count + case_count + b.stop)
        shift = center[:, high[indices]] - center[:, low[indices]]
        _same(shift.T, shift_prior[b], where + ' high minus low normal center')
        rebuilt = [_routes(s, r, low[batch], high[batch], signal[batch], threshold[batch],
                           local, shift[0]) for s, r in zip(scores, risk, strict=True)]
        (cg, cw, cb), (tg, tw, tb) = rebuilt
        if signed_gate is not None:
            _same(tg, signed_gate[batch], where + ' high assignment')
        _same(_gate_counts(cg[local], tg[local], labels), counts_prior[b], where + ' gate counts')

        low_alarm = scores[1][low[batch]] > ref_cut[low[batch], None]
        ref_alarm = scores[1][AP] > ref_cut[AP]
        for arm, cal, test, cols, gate, before, prior, prior_cut, prior_alarm in (
            ('W', cw, tw, cut_cols, tg, low_alarm,
             direct[batch], direct_cuts[batch], direct_alarms[batch]),
            ('Bm', cb, tb, bm_cols, tg[local], low_alarm[local],
             observed[b, BM], observed_cuts[b, BM], alarms[b, BM]),
        ):
            cut[cols] = hd.sm.cut(cal)
            _same(cut[cols], prior_cut, f'{where} {arm} cuts')
            result[cols] = _points(cal, test, labels, cut[cols])
            _readouts(result[cols], prior, f'{where} {arm}')
            _same(_alarms(test, cut[cols], gate, labels, before, ref_alarm),
                  prior_alarm, f'{where} {arm} alarm transitions')
            for array, pos, score in zip(destination, positions, (cal, test), strict=True):
                array[pos, cols] = score.T

        for method, endpoint in ((0, low), (1, high)):
            _same(ref_cut[endpoint[indices]], observed_cuts[b, method], f'{where} L/U cuts')
            _readouts(result[endpoint[indices]], observed[b, method], f'{where} L/U')
        w_cols = endpoint_count + indices
        _same(cut[w_cols], observed_cuts[b, W], where + ' independent W cuts')
        _readouts(result[w_cols], observed[b, W], where + ' independent W')

    return cut, result


def _frontier_static(dataset, endpoint_names, samples):
    signal = hd.SIGNALS[0]
    parent = hd.run_dir(hd.hc.name(signal))
    receipt = parent / 'accepted.json'
    path = parent / 'axes.npz'
    rec = hd.load(receipt)
    hd.require(hd.hashfile(receipt) == hd.load(hd.SIGN)['spec']['parents'][signal]
               and hd.hashfile(path) == rec['axes'], f'P26 static endpoint SHA for {dataset}')
    meta = rec['meta'][dataset]
    hd.require(all(meta[phase] == keyset(sample)
                   for phase, sample in zip(PHASES, samples, strict=True)),
               f'P26 full sample order for {dataset}')
    indices = [meta['columns'].index(name) for name in endpoint_names]
    with np.load(path, allow_pickle=False) as axes:
        return axes[dataset + '_static'][np.ix_(indices, (0, 1, 2, 7, 8, 9))]


def build(dataset):
    """Return (names, (cal samples, scores), (test samples, scores), Calibration)."""
    archive = ARCHIVE
    hd.require(archive is not None and dataset in hd.DS, 'run setup() before building a P26 dataset')
    root = archive.root
    hd.require(hd.hashfile(root / 'accepted.json') == archive.receipt_hash
               and hd.hashfile(root / 'totals.npz') == archive.receipt['totals'],
               'P26 archive changed since setup')
    cases = rows()
    endpoint_names, names, eligible = _columns(cases)
    n_end, n_case = len(endpoint_names), len(cases)
    low, high, signal = (
        np.array([axis.index(row[key]) for row in cases])
        for axis, key in ((endpoint_names, 'low'), (endpoint_names, 'high'), (hd.SIGNALS, 'signal'))
    )
    threshold = np.array([row['t'] for row in cases])
    plan = (n_end, n_case, low, high, signal, threshold, eligible)
    samples = tuple(cohort(dataset, phase)[1] for phase in PHASES)
    cats = _isolated(dataset, samples)
    dest = tuple(np.empty((len(sample), len(names)), dtype=np.float64) for sample in samples)
    saved_cuts = {}
    pooled = np.zeros((len(names), 6))
    d = hd.DS.index(dataset)
    with np.load(root / 'totals.npz', allow_pickle=False) as totals:
        _same(totals['eligible'], eligible, 'centerable case order')
        product_datasets = np.repeat(np.arange(len(hd.DS)), PRODUCT_COUNTS)
        _same(totals['product_dataset'], product_datasets, 'product dataset order')
        product_indices = np.flatnonzero(product_datasets == d)
        hd.require(len(cats) == len(product_indices), f'P26 product inventory {dataset}')
        signed_micros = totals['product_micro']
        signed_gate = totals['ks_high'] if dataset == hd.K else None
        for i, product in zip(product_indices, cats, strict=True):
            where = f'{dataset}/{product}'
            path = _product_path(archive, i)
            meta = hd.load(path / 'order.json')
            hd.require(meta['dataset'] == dataset and meta['product'] == product
                       and tuple(meta['columns']) == endpoint_names, f'P26 archived axes {where}')
            with (np.load(path / 'inputs.npz', allow_pickle=False) as fields,
                  np.load(path / 'effects.npz', allow_pickle=False) as effects):
                positions = tuple(_sample_positions(dataset, product, phase, sample, meta[phase],
                                                    fields[phase + '_index'])
                                  for phase, sample in zip(PHASES, samples, strict=True))
                test = [samples[1][j] for j in positions[1]]
                labels = np.array([0 if not row['gold'] else 1 if row.get('micro', False) else 2
                                   for row in test], dtype=np.int32)
                _same(labels, fields['labels'], where + ' original truth labels')
                hd.require(np.count_nonzero(labels == 1) == signed_micros[i], where + ' micro count')
                saved_cuts[product], point = _product(fields, effects, labels, plan, dest,
                                                      positions, signed_gate, where)
                pooled += point

        hd.require(signed_micros[product_indices].sum() == hd.DEN[dataset],
                   f'P26 dataset micro denominator {dataset}')
        pooled = hd.sm.pool(pooled, len(cats), hd.DEN[dataset])
        _readouts(pooled[:n_end], _frontier_static(dataset, endpoint_names, samples),
                  dataset + ' pooled fixed L/U and references')
        _readouts(pooled[:len(hd.REF)], totals['pooled_controls'][d, 0], dataset + ' pooled references')
        _readouts(pooled[n_end:n_end + n_case], totals['direct'][d, :, 0, 0], dataset + ' pooled W')
        _readouts(pooled[n_end + n_case:], totals['pooled_observed'][d, :, 0, 0, BM],
                  dataset + ' pooled Bm')

    q, u = samples
    a, x = dest
    calibration = calibrate(dataset, q, a, arm_ids=names)
    for product in cats:
        _same(np.array([calibration.cuts[product][arm] for arm in names]), saved_cuts[product],
              f'{dataset}/{product} E006 calibrated cuts')
    return names, (q, a), (u, x), calibration
