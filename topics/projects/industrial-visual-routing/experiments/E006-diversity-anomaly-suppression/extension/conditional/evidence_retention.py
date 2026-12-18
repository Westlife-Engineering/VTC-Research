"""Coverage from accepted 192-cell orders and alarms from the frozen P4 cuts."""

import numpy as np

from common6 import EXTERNAL, digest, hashfile, load, require, run_dir
from mechanism6 import CELLS, RANKS, fraction_tables
import grid as g


TRACE_ARMS = (*g.HOST, *EXTERNAL)
EXCLUDED = ('D', 'PatchCore224', 'AnomalyDINO672')
AREA_TOLERANCE = 1.e-10
BATCH_WIDTH = 256

INDEX = {arm: i for i, arm in enumerate(g.ARMS)}
PHYSICAL = {arm: i for i, arm in enumerate(TRACE_ARMS)}
COVERED = tuple(arm for arm in g.ARMS if arm not in EXCLUDED)
require(set(COVERED) == set(TRACE_ARMS) | set(g.SUPPORT) | {g.LOW, g.HIGH} | set(g.PATHS),
        'P4 trace inventory')


def _coverage(query, micro, orders):
    """Reduce each physical trajectory once, before applying any policy."""
    shape = (len(micro), len(TRACE_ARMS), len(RANKS))
    area = np.empty(shape, dtype=np.float64)
    hit = np.empty(shape, dtype=bool)
    full = np.empty(shape, dtype=bool)
    route = np.arange(len(TRACE_ARMS))[:, None]
    steps = np.arange(1, RANKS[-1] + 1, dtype=np.int16)
    rank = np.empty((len(TRACE_ARMS), CELLS), dtype=np.int16)
    for i, (pos, order) in enumerate(zip(micro, orders, strict=True)):
        sample = query[pos]
        order = np.asarray(order)
        require(order.shape == (len(TRACE_ARMS), len(steps)) and order.dtype.kind in 'iu'
                and order.min() >= 0 and order.max() < CELLS, 'invalid order: ' + sample['id'])
        rank.fill(RANKS[-1] + 1)
        rank[route, order] = steps
        require(np.all((rank <= RANKS[-1]).sum(axis=1) == len(steps)),
                'repeated cell: ' + sample['id'])
        ids, mass = sample['target']
        require(np.isfinite(mass).all(), 'invalid area: ' + sample['id'])
        area[i], hit[i], full[i] = fraction_tables(rank, ids, mass)
    return area, hit, full


def _alarms(scores, cuts, by_product, micro, columns):
    """Strict alarm applied to each column with its own per-product calibration."""
    raw = scores[micro[:, None], columns]
    alarms = np.empty(raw.shape, dtype=bool)
    arms = tuple(g.ARMS[j] for j in columns)
    require(np.isfinite(raw).all(), 'nonfinite test score')
    for category, rows in by_product.items():
        limits = np.asarray([cuts[category][arm] for arm in arms], dtype=np.float64)
        require(np.isfinite(limits).all(), 'nonfinite cutoff: ' + str(category))
        alarms[rows] = raw[rows] > limits
    return raw, alarms


def _transfers(ds, names, references, role, alarm, other_alarm, area, other_area, full, other_full):
    gain = alarm & ~other_alarm
    loss = ~alarm & other_alarm
    diff = area - other_area
    more = diff > AREA_TOLERANCE
    less = diff < -AREA_TOLERANCE
    same = ~(more | less)
    counts = dict(gain=gain.sum(axis=0), loss=loss.sum(axis=0),
                  gain_more=(gain & more).sum(axis=0), gain_same=(gain & same).sum(axis=0),
                  gain_less=(gain & less).sum(axis=0), loss_more=(loss & more).sum(axis=0),
                  loss_same=(loss & same).sum(axis=0), loss_less=(loss & less).sum(axis=0),
                  gain_reference_full_missed=(gain & other_full).sum(axis=0),
                  loss_retained_but_missed=(loss & full).sum(axis=0))
    return [dict(dataset=ds, arm=arm, comparator=role, reference=ref, micro=len(alarm),
                 **{k: int(v[i]) for k, v in counts.items()})
            for i, (arm, ref) in enumerate(zip(names, references, strict=True))]


def analyze(ds, query, scores, cuts, gate, orders):
    """Return prefix and alarm-transfer rows for all traced P4 columns.

    query, scores and gate share the accepted test sample order. Scores have
    columns g.ARMS. Cuts are the accepted product -> arm -> threshold mapping.
    Gate is the five-column integer array from prepare.state. Orders is an
    iterable over *micro images only*, in query order, of (len(TRACE_ARMS), 192)
    integer arrays of zero-based physical cell ids in greedy selection order.

    retention_prefix has one row per arm. hit_K and all_cells_K are counts,
    mean_area_K averages the pixel-mass fraction across all micro images,
    and micro_tp and retained_but_missed use the single final-budget readout.
    retention_transfers has one row per arm and comparator (AP192 for all,
    plus low and high fixed strategies for switches). Gain and loss compare
    their own calibrated alarms on the same images. The more/same/less counts
    use candidate minus reference retained area at 192, within 1e-10 treated
    as equal. gain_reference_full_missed counts rescues where the reference
    already had every target cell. loss_retained_but_missed counts losses
    where the candidate still has every target cell. The denominator micro
    can be zero, in which case means are None and counts are zero.
    """
    require(scores.shape == (len(query), len(g.ARMS)) and scores.dtype.kind == 'f',
            'P4 score matrix')
    require(gate.shape == (len(query), 5) and gate.dtype.kind in 'iu'
            and np.isin(gate[:, 0], [0, 1]).all() and np.isin(gate[:, 1:], g.risk.COLUMNS).all(),
            'P4 gate state')
    micro = np.asarray([i for i, s in enumerate(query) if s.get('micro')], dtype=np.intp)
    require(all(query[i]['gold'] for i in micro), 'micro image without positive label')
    products = np.asarray([query[i]['category'] for i in micro])
    by_product = {c: np.flatnonzero(products == c) for c in np.unique(products)}
    area, hit, full = _coverage(query, micro, orders)

    controls = np.arange(len(g.CONTROLS))
    chosen = np.broadcast_to(controls, (len(micro), len(controls))).copy()
    chosen[:, [INDEX[g.LOW], INDEX[g.HIGH]]] = gate[micro, 1:3]
    chosen[:, [INDEX[arm] for arm in g.SUPPORT]] = gate[micro, 3:5]
    to_trace = np.asarray([PHYSICAL.get(arm, -1) for arm in g.CONTROLS])
    local = np.arange(len(micro))[:, None]
    high = gate[micro, 0, None] == 1
    control_scores, control_alarm = _alarms(scores, cuts, by_product, micro, controls)
    ap = INDEX[g.AP]
    prefix, transfers = [], []
    for start in range(0, len(COVERED), BATCH_WIDTH):
        arms = COVERED[start:start + BATCH_WIDTH]
        columns = np.asarray([INDEX[arm] for arm in arms])
        endpoints = [(g.PROBES[a]['low'], g.PROBES[a]['high']) if a in g.PROBES else (a, a)
                     for a in arms]
        left, right = np.asarray([[INDEX[a], INDEX[b]] for a, b in endpoints]).T
        physical = chosen[local, np.where(high, right, left)]
        trace = to_trace[physical]
        require((trace >= 0).all(), 'non-192-cell P4 branch')
        raw, alarm = _alarms(scores, cuts, by_product, micro, columns)
        require(np.array_equal(raw, control_scores[local, physical]), 'P4 score projection')

        selected_area = area[local, trace]
        selected_hit = hit[local, trace].sum(axis=0)
        selected_full = full[local, trace]
        all_cells = selected_full.sum(axis=0)
        mean = selected_area.mean(axis=0) if len(micro) else None
        micro_tp = alarm.sum(axis=0)
        missed = (selected_full[:, :, -1] & ~alarm).sum(axis=0)
        for j, arm in enumerate(arms):
            row = dict(dataset=ds, arm=arm, micro=len(micro), micro_tp=int(micro_tp[j]),
                       retained_but_missed=int(missed[j]))
            for k, budget in enumerate(RANKS):
                row[f'hit_{budget}'] = int(selected_hit[j, k])
                row[f'all_cells_{budget}'] = int(all_cells[j, k])
                row[f'mean_area_{budget}'] = None if mean is None else float(mean[j, k])
            prefix.append(row)

        final_area = selected_area[:, :, -1]
        final_full = selected_full[:, :, -1]
        ap_trace = PHYSICAL[g.AP]
        transfers.extend(_transfers(ds, arms, (g.AP,) * len(arms), 'AP192',
                                    alarm, control_alarm[:, [ap]], final_area, area[:, [ap_trace], -1],
                                    final_full, full[:, [ap_trace], -1]))
        switching = columns >= len(g.CONTROLS)
        switching_arms = tuple(a for a in arms if a in g.PROBES)
        if switching_arms:
            for role, refs in (('low', left[switching]), ('high', right[switching])):
                counterfactual = to_trace[chosen[:, refs]]
                require((counterfactual >= 0).all(), 'non-192-cell fixed branch')
                transfers.extend(_transfers(
                    ds, switching_arms, (g.ARMS[k] for k in refs), role, alarm[:, switching],
                    control_alarm[:, refs], final_area[:, switching], area[local, counterfactual, -1],
                    final_full[:, switching], full[local, counterfactual, -1]))
    return dict(retention_prefix=prefix, retention_transfers=transfers)


def analyze_accepted(ds, stamp):
    """Read accepted evidence through P4, the historical order cache, and extension receipts.

    Pass the P4 protocol stamp from the caller. No calibration, inference,
    or artifact writes occur here. Prefix statistics use all micro test rows.
    """
    import prepare
    import stages
    from cache_maps import ORDERS, open_column
    from contract6 import read_row
    from statistics6 import read_calibration

    query, scores = prepare.get('test', ds, stamp)
    gate = prepare.state('test', ds, stamp)
    cal_dir = run_dir(prepare.tag('cal', ds))
    test_dir = run_dir(prepare.tag('test', ds))
    cut_path = cal_dir / 'cuts.json'
    cal_receipt = load(cal_dir / 'accepted.json')
    require(cal_receipt['stamp'] == stamp and
            cal_receipt['cuts'] == load(test_dir / 'accepted.json')['cuts'] == hashfile(cut_path),
            'P4 calibration receipt')
    cal = read_calibration(cut_path)
    require(cal.arm_ids == g.ARMS and cal.dataset == ds
            and cal.digest == cal_receipt['calibration_sha256'], 'P4 calibration inventory')
    prior = open_column(ds, 'test', 'order')
    require(prior.shape == (len(query), len(ORDERS), 192) and prior.dtype == np.int16
            and set(TRACE_ARMS) == set(ORDERS) | set(g.ADDED), 'historical order inventory')
    new_cols = [INDEX[a] for a in g.ADDED]
    lock = load(prepare.LOCK)
    require(lock['stamp'] == stamp == digest(lock['spec']), 'P4 protocol stamp')
    index = stages.read_index('test', ds, lock['spec']['parent'])

    def orders():
        physical_old = [PHYSICAL[a] for a in ORDERS]
        physical_new = [PHYSICAL[a] for a in g.ADDED]
        for i, s in enumerate(query):
            if not s.get('micro'):
                continue
            raw = read_row(index[s['id']])
            require(raw['image'] == s['sha256'] and raw['phase'] == 'test' and
                    all(raw[k] == s[k] for k in ('source', 'category', 'id', 'group_id', 'split')),
                    'wrong extension row: ' + s['id'])
            output = raw['outputs']
            require(set(output) == set(g.ADDED) and
                    np.array_equal(scores[i, new_cols], [output[a]['s'] for a in g.ADDED]),
                    'extension score or arm binding: ' + s['id'])
            new = np.asarray([output[a]['selection_order'] for a in g.ADDED])
            require(new.shape == (len(g.ADDED), 192) and new.dtype.kind in 'iu'
                    and new.min() >= 0 and new.max() < CELLS, 'invalid extension order: ' + s['id'])
            row = np.empty((len(TRACE_ARMS), 192), dtype=np.int16)
            row[physical_old] = prior[i]
            row[physical_new] = new
            yield row

    return analyze(ds, query, scores, cal.cuts, gate, orders())
