"""P29. Recompute every signed full_all state and compare W with the L/B ablation."""
from argparse import ArgumentParser
from collections import defaultdict
from contextlib import ExitStack
from csv import DictWriter
from pathlib import Path
import os
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np

import tri_replay as replay
import tri_select as select
from tri_data import DS, K, REF, TOL, cd, cm, hashfile, install, keyset, load, p, require, run_dir

sys.path.insert(0, str(select.HERE.parent / 'tail_reassignment'))
import ta_breakdown as breakdown
import ta_interval as interval

ARMS = ('W', 'GU', 'GB', 'W2', 'W2B', 'Rev')
NATIVE = ('W', 'GU', 'GB', 'Rev')
OPPONENTS = ('GU', 'GB', 'W2', 'W2B')
ATTRIBUTION = ('GB', 'W2B')
READINGS = interval.TRAITS
RULES = ('raw_strict', 'rounded_strict')
LABELS = ('normal', 'micro', 'other')
SCENARIOS = ('opponent', 'W_cut', 'W_test', 'W')
MARGINS = ('micro_gain', 'fp_reduction', 'auc_gain', 'ap_gain')
CENSUS = ('joint_id', 'segment', 'cell', 'trial', 'row', 'side', 'low', 'upper', 'other',
          'state', 'left', 'right', 'H', 'U', 'B', 'interior')
PRIMARY = ('micro_tp', 'fp', 'tp', 'auc', 'ap')
CSV_VALUES = tuple(f'{arm}_{metric}' for arm in ARMS for metric in PRIMARY)
CSV_GATES = tuple(f'over_{arm}' for arm in OPPONENTS)
CSV_PARTS = tuple(f'{opp}_{label}_{field}' for opp in ATTRIBUTION for label in LABELS for field in
                  ('W_cut_only', 'W_test_only', 'W_cut_and_test', 'new_alarms', 'removed_alarms'))
CSV_OMIT = tuple(f'{opp}_worst_omit_{field}' for opp in ATTRIBUTION for metric in MARGINS
                 for field in (metric, metric + '_product'))
CSV_SINGLE = tuple(f'{opp}_{phase}_{field}' for opp in ATTRIBUTION for phase in ('cal', 'micro')
                   for field in ('changed_micro', 'min_micro_gain', 'erased_micro_gain',
                                 'reversed_micro_gain'))
DEFAULT_BATCH = 48


def signed_segments(stage):
    stamp = replay.check(stage)
    rows = replay.data(stage)[0]
    scan_stamp = load(replay.record(stage))['design']['protocol']
    base, meta, scan = select.read_parent(scan_stamp, stage)
    scope = 'inside_all' if stage == 'first' else 'full_all'
    segments = [r for r in rows if r['scope'] == scope]
    count = sum(int(r['size']) for r in segments)
    require(all(int(r['full_all']) == 1 for r in segments), 'signed W successes')
    require(count == (41 if scan is None else scan['stats']['full_all']), 'scope census')
    return stamp, scan_stamp, base, meta, scan, segments, count


def blocks(signed, size):
    """Expand signed spans against their native, independently ordered library axes."""
    _, stamp, base, _, final, segments, count = signed
    cells = defaultdict(lambda: defaultdict(list))
    for row in segments:
        chunk = select.index(int(row['row']))
        cells[row['cell']][chunk].append(row)
    cursor = 0
    for key, chunks in cells.items():
        folder, axis_hash, axis, cell_receipt = select.axes(base, stamp, key, final)
        joint = axis['joint']
        for chunk, rows in chunks.items():
            a, b = select.CHUNKS[chunk]
            receipt, receipt_hash = select.receipt_for(folder, stamp, a, b, axis_hash, cell_receipt)
            with select.open_piece(folder, a, receipt) as data:
                spans = data['spans']
                # Decompress each native array at most once per shard.
                books = {d: (data[d + '_counts'], data[d + '_rank']) for d in DS}
            for row in rows:
                first, last, trial = (int(row[k]) for k in ('first', 'last', 'row'))
                side = select.td.LABEL.index(row['side'])
                require(first <= last and 0 <= first <= int(row['state']) <= last < len(joint)
                        and last - first + 1 == int(row['size']), 'signed segment size')
                local = trial - a
                line = local + side * (b - a)
                reverse = local + (1 - side) * (b - a)
                span = [line, select.PAN.index(row['scope']), first, last]
                require(np.count_nonzero(np.all(spans == span, axis=1)) == 1, 'native signed segment')
                require(np.array_equal(joint[[last]], [float(row['right'])]) and
                        (joint[first - 1] if first else -np.inf) == float(row['left']), 'bounds')
                require(int(row['H']) == axis['used'].sum(0)[0] and
                        int(row['U']) == axis['used'][side, int(row['state'])], 'representative routing')
                for start in range(first, last + 1, size):
                    states = np.arange(start, min(start + size, last + 1))
                    thresholds = joint[states]
                    usage = axis['used'][side, states]
                    expected = {}
                    for d, (counts, ranks) in books.items():
                        observed = np.column_stack((counts[local, [0, -1]], ranks[local, [0, -1]]))
                        at = np.searchsorted(axis[d], thresholds)
                        expected[d] = np.stack((
                            np.column_stack((counts[line, at], ranks[line, at])),
                            np.broadcast_to(observed[0], (len(at), len(READINGS))),
                            np.broadcast_to(observed[1], (len(at), len(READINGS))),
                            np.column_stack((counts[reverse, at], ranks[reverse, at]))), axis=1)
                    left = np.where(states == 0, -np.inf, joint[np.maximum(states - 1, 0)])
                    ids = np.arange(cursor, cursor + len(states))
                    cursor += len(states)
                    yield ids, row, states, left, thresholds, usage, expected, receipt_hash
    require(cursor == count, 'native state coverage')


def load_library(d, meta, indicator):
    q, score, indices, products = {}, {}, {}, {}
    for ph in select.PHASES:
        q[ph], _, raw = replay.prior.read(d, ph)
        require(keyset(q[ph]) == meta['order'][f'{ph}-{d}'] and set(select.UNION) <= set(raw),
                'signed answer order ' + d)
        indices[ph] = np.asarray([x['id'] for x in q[ph]])
        products[ph] = np.asarray([x['category'] for x in q[ph]])
        score[ph] = np.stack([raw[k] for k in select.UNION])
        p.resolution(score[ph], f'{ph}-{d}-endpoint')
        require(len(set(indices[ph])) == len(indices[ph]), 'unique images')
    require(not (set(indices['cal']) & set(indices['test']))
            and not ({r['group_id'] for r in q['cal']} & {r['group_id'] for r in q['test']})
            and not any(r['gold'] for r in q['cal']), 'isolated normal calibration')
    cats = np.unique(products['cal'])
    require(np.array_equal(cats, np.unique(products['test'])), 'matched products')
    prod = {ph: np.searchsorted(cats, products[ph]) for ph in select.PHASES}
    positions = {ph: [np.flatnonzero(prod[ph] == j) for j in range(len(cats))] for ph in select.PHASES}
    labels = np.array([0 if not x['gold'] else 1 if x.get('micro') else 2 for x in q['test']], np.int8)
    ctl = [select.IDS[k] for k in REF]
    control = readings(score['cal'][ctl], score['test'][ctl], positions, labels)
    for ph in select.PHASES:
        require(indicator[f'{ph}-{d}-trigger'].shape == (len(select.NAMES), len(q[ph]))
                and indicator[f'{ph}-{d}-values'].shape == (len(q[ph]), len(cm.NAMES)),
                'indicator shape')
    return dict(cats=cats, indices=indices, prod=prod, positions=positions, labels=labels,
                scores=score, control=control, reference_test=score['test'][ctl])


def readings(cal, test, positions, labels):
    """Use the checked P28c scorer for the same 13 P29 measurements."""
    cuts, values = [], []
    for c, q in zip(positions['cal'], positions['test'], strict=True):
        cut, _ = interval.cutpoints(cal[:, c])
        product = interval.reading(test[:, q], cut, labels[q])[0]
        cuts.append(cut)
        values.append(product)
    product = np.stack(values, axis=1)
    quality = interval.combine(product, int((labels == 1).sum()))
    return quality, product, np.column_stack(cuts)


def make_scores(row, thresholds, lib, indicators):
    gate, field = row['cell'].split('-')
    lookup = np.asarray([select.roles(row)[name] for name in ARMS], np.uint8)
    scores, route, branches = {}, {}, {}
    for ph in select.PHASES:
        h, z = indicators[ph]
        active, cp = h[select.NAMES.index(gate)], z[:, cm.NAMES.index(field)]
        mask = select.route(thresholds[:, None], active, cp, row['side'])
        other = select.td.LABEL[1 - select.td.LABEL.index(row['side'])]
        reverse = select.route(thresholds[:, None], active, cp, other)
        require(np.array_equal(reverse, np.where(mask, 3 - mask, 0)), 'opposite allocation')
        endpoint = lookup[:, mask].transpose(1, 0, 2)
        # Construct the fourth arm explicitly as a cross-check of its aliases.
        low, _, high = lookup[0]
        require(np.array_equal(endpoint[:, ARMS.index('W2B')], np.where(mask == 2, high, low))
                and np.array_equal(endpoint[:, ARMS.index('Rev')], lookup[0, reverse]),
                'ablation and opposite arm assignment')
        scores[ph] = lib['scores'][ph][endpoint, np.arange(len(cp))]
        route[ph] = endpoint
        branches[ph] = mask
    return scores, route, branches


def strict_controls(d, quality, product, test, lib):
    control, control_product, _ = lib['control']
    labels = lib['labels']
    verdict = interval.compare_controls(d, quality, product, test, labels,
                                        control, control_product, lib['reference_test'])
    complete = (verdict['levels'] == cd.ev.FULL).all(1)
    return complete & verdict['spare'] & verdict['iso'] & verdict['omit'].all(1)


def score_block(d, scores, lib, expected):
    cal, test = [scores[ph] for ph in select.PHASES]
    n, arms = test.shape[:2]
    args = [a.reshape(n * arms, -1) for a in (cal, test)]
    quality, product, cuts = readings(*args, lib['positions'], lib['labels'])
    quality, product, cuts = [v.reshape(n, arms, *v.shape[1:]) for v in (quality, product, cuts)]
    interval.readings_equal(quality[:, [ARMS.index(a) for a in NATIVE]], expected,
                            'native readings for both directions and GU/GB ' + d)
    require(strict_controls(d, quality[:, 0], product[:, 0], test[:, 0], lib).all(),
            'W exact P29 full intersection ' + d)
    wins = np.column_stack([replay.wins(d, quality[:, 0], quality[:, ARMS.index(arm)])
                            for arm in OPPONENTS])
    require(wins[:, :3].all(), 'signed simplified-arm wins on original scores ' + d)
    return quality, product, cuts, wins


def deletion_margins(product):
    """Symmetric deletion with the retained-products macro AUROC and AP."""
    count = product.shape[2]
    if count == 1:
        return np.empty((len(product), len(ATTRIBUTION), 0, len(MARGINS)))
    values = product[..., [0, 1, 7, 8]]
    held = values.sum(2, keepdims=True) - values
    held[..., 2:] /= count - 1
    x = held[:, :1] - held[:, [ARMS.index(a) for a in ATTRIBUTION]]
    x[..., 1] *= -1
    return x


def alarm_factor(test_g, test_w, cuts, qprod, product_positions, labels):
    """Four interventions, with both native product lines held fixed."""
    g_cut, w_cut = cuts[:, 0, qprod], cuts[:, 1, qprod]
    alarms = np.stack((test_g > g_cut, test_g > w_cut, test_w > g_cut, test_w > w_cut), axis=1)
    movements = interval.transitions(alarms, product_positions, labels)[0]
    return alarms, movements


def single_effects(cal_g, cal_w, test_g, test_w, cuts, ci, qi, labels):
    """Revert a single W calibration image or micro test image to the opponent."""
    result = []
    for label in range(len(LABELS)):
        use = labels == label
        cal, test = breakdown.one_image_effects(cal_g, cal_w, test_g[:, use], test_w[:, use],
                                                cuts, ci, qi[use])
        result.append(cal)
        if label == 1:
            micro = test
    return np.stack(result, axis=2), micro


def strict_units(x, rule):
    return p.merge(x) if rule == 'rounded_strict' else x


def product_single(cal_single, test_single, switch, movement, lib):
    """Summarize substitutions on the actual W vs opponent micro alarm margin."""
    ci, qi = lib['prod']['cal'], lib['prod']['test'][lib['labels'] == 1]
    baseline = movement[:, -1, :, 1, 2] - movement[:, -1, :, 1, 3]
    result = []
    for select_product in [None, *range(len(lib['cats']))]:
        if select_product is None:
            c, q = np.ones(len(ci), bool), np.ones(len(qi), bool)
            margin = baseline.sum(1)
        else:
            c, q = ci == select_product, qi == select_product
            margin = baseline[:, select_product]
        result.append(np.stack((
            breakdown.single_stats(cal_single[:, 1, 1, c], switch['cal'][:, c], margin, True),
            breakdown.single_stats(test_single[:, 1, q], switch['test'][:, q], margin, True)), axis=1))
    return np.stack(result, axis=1)


def attribution(scores, route, cuts, product, lib):
    result = defaultdict(list)
    labels, ci, qi = lib['labels'], lib['prod']['cal'], lib['prod']['test']
    micro = np.flatnonzero(labels == 1)
    for arm in ATTRIBUTION:
        j = ARMS.index(arm)
        switch = {ph: route[ph][:, 0] != route[ph][:, j] for ph in select.PHASES}
        change = {ph: scores[ph][:, 0] != scores[ph][:, j] for ph in select.PHASES}
        require(all(not (change[ph] & ~switch[ph]).any() for ph in select.PHASES),
                'a score change requires an endpoint change')
        values = defaultdict(list)
        for rule in RULES:
            cal_g, cal_w = strict_units(scores['cal'][:, [j, 0]], rule).transpose(1, 0, 2)
            test_g, test_w = strict_units(scores['test'][:, [j, 0]], rule).transpose(1, 0, 2)
            lines = strict_units(cuts[:, [j, 0]], rule)
            alarms, movement = alarm_factor(test_g, test_w, lines, qi, lib['positions']['test'], labels)
            # Native product readings use the two coherent score/cut pairs.
            own = movement[:, [0, 3]]
            own_alarms = own[..., 0] + own[..., 2]
            metric = [1, 0] if rule == 'raw_strict' else [6, 5]
            own_product = product[:, [j, 0]]
            np.testing.assert_array_equal(own_alarms[..., :2], own_product[..., metric])
            if rule == 'raw_strict':
                np.testing.assert_array_equal(own_alarms[..., 1:].sum(-1), own_product[..., 2])
            cal_single, test_single = single_effects(cal_g, cal_w, test_g, test_w, lines, ci, qi, labels)
            require(not (cal_single.astype(bool) & ~(cal_g != cal_w)[:, None, None]).any()
                    and not (test_single.astype(bool) & ~(test_g != test_w)[:, None, micro]).any(),
                    'one-image effects require an altered score under this readout')
            local_switch = {'cal': switch['cal'], 'test': switch['test'][:, micro]}
            values['single_summary'].append(product_single(cal_single, test_single, local_switch,
                                                          movement, lib))
            values['movements'].append(movement)
            values['strict_alarms'].append(np.packbits(alarms, axis=-1, bitorder='little'))
            values['cal_single'].append(cal_single)
            values['test_single'].append(test_single)
        for name, rows in values.items():
            result[name].append(np.stack(rows, axis=1))
        for ph in select.PHASES:
            result[ph + '_route_changed'].append(np.packbits(switch[ph], axis=-1, bitorder='little'))
            result[ph + '_score_changed'].append(np.packbits(change[ph], axis=-1, bitorder='little'))
    return {k: np.stack(v, axis=1) for k, v in result.items()}


def sparse_detail(values, ncal, micro):
    for ph, indices in (('cal', np.arange(ncal)), ('test', micro)):
        name = ph + '_single'
        x = values.pop(name)
        for k, v in zip(('offsets', 'indices', 'effects'),
                        breakdown.csr_effects(x, indices), strict=True):
            values[f'{name}_{k}'] = v
        values[name + '_shape'] = np.asarray(x.shape)


def csv_libraries(ids, d, quality, wins, info, lib, all_wins):
    movements, omit, single = (info[k] for k in ('movements', 'omission_margins', 'single_summary'))
    # Product sum, original strict alarm rule.
    movement = movements[:, :, 0].sum(3)
    change = movement[..., 2] - movement[..., 3]
    for i, key in enumerate(ids):
        row = dict(joint_id=key, dataset=d, over_W2B_all=int(all_wins[i]))
        row.update(zip(CSV_VALUES, quality[i][:, [READINGS.index(k) for k in PRIMARY]].ravel(), strict=True))
        row.update(zip(CSV_GATES, wins[i].astype(int), strict=True))
        for j, opp in enumerate(ATTRIBUTION):
            for k, label in enumerate(LABELS):
                prefix = f'{opp}_{label}_'
                for s, field in enumerate(('W_cut_only', 'W_test_only', 'W_cut_and_test'), start=1):
                    row[prefix + field] = change[i, j, s, k]
                row[prefix + 'new_alarms'], row[prefix + 'removed_alarms'] = movement[i, j, 3, k, 2:]
            for k, metric in enumerate(MARGINS):
                name = f'{opp}_worst_omit_{metric}'
                if omit.shape[2] == 0:
                    row[name] = row[name + '_product'] = ''
                else:
                    worst = np.argmin(omit[i, j, :, k])
                    row[name], row[name + '_product'] = omit[i, j, worst, k], lib['cats'][worst]
            for phase, stats in zip(('cal', 'micro'), single[i, j, 0, 0], strict=True):
                row.update({f'{opp}_{phase}_{key}': stats[k] for key, k in
                            (('changed_micro', 1), ('min_micro_gain', 2),
                             ('erased_micro_gain', 7), ('reversed_micro_gain', 8))})
        yield row


def group_rows(ids, row, states, left, right, usage, all_wins):
    total = int(row['H'])
    for i, key in enumerate(ids):
        yield dict(joint_id=key, segment=row['case'], **{k: row[k] for k in CENSUS[2:9]},
                   state=states[i], left=left[i], right=right[i], H=total, U=usage[i],
                   B=total - usage[i], interior=int(min(usage[i], total - usage[i]) * 20 >= total),
                   over_W2B_all=int(all_wins[i]))


def write_csv(tmp, path, verify, count):
    tmp.flush()
    proof = hashfile(tmp.name)
    if not verify and not path.exists():
        os.link(tmp.name, path)
    require(hashfile(path) == proof, 'CSV mismatch ' + str(path))
    return dict(rows=count, bytes=path.stat().st_size, sha256=proof)


def source_files():
    return {k: hashfile(select.HERE / k) for k in (
            'tri_fourth.py', 'test_tri_fourth.py', '../tail_reassignment/ta_breakdown.py',
            '../tail_reassignment/ta_interval.py', '../transmission/thresholds.py')}


def process(stage, dest, tables, size, verify):
    signed = signed_segments(stage)
    stamp, _, _, meta, _, segments, count = signed
    dependencies = source_files()
    indicator_path = run_dir(cd.TAG) / 'inputs.npz'
    require(hashfile(indicator_path) == meta['axis_input'], 'signed indicators')
    files, parts = {}, {}
    libraries = {}
    indicators = {}
    wins_total = 0
    wins_by_library = dict.fromkeys(DS, 0)
    if not verify:
        tables.mkdir(parents=True, exist_ok=True)
    with np.load(indicator_path, allow_pickle=False) as f:
        if count:
            for d in DS:
                libraries[d] = lib = load_library(d, meta, f)
                indicators[d] = {ph: tuple(f[f'{ph}-{d}-{key}'] for key in ('trigger', 'values'))
                                 for ph in select.PHASES}
                cohort = dict(products=lib['cats'], labels=lib['labels'], control_names=np.array(REF),
                              control_quality=lib['control'][0], control_product=lib['control'][1],
                              control_cuts=lib['control'][2])
                for ph in select.PHASES:
                    cohort[ph + '_id'] = lib['indices'][ph]
                    cohort[ph + '_product'] = lib['prod'][ph]
                name = f'{d}/cohort.npz'
                files[name] = interval.write_array(dest / name, cohort, verify, stage == 'first')

    with ExitStack() as stack:
        tmp = {name: stack.enter_context(NamedTemporaryFile(mode='w+', encoding='utf8', newline='',
                                                           dir=tables, prefix='.' + name + '-'))
               for name in ('states', 'library')}
        writer = {name: DictWriter(tmp[name], axis, lineterminator='\n') for name, axis in (
            ('states', (*CENSUS, 'over_W2B_all')),
            ('library', ('joint_id', 'dataset', 'over_W2B_all', *CSV_VALUES, *CSV_GATES,
                         *CSV_PARTS, *CSV_OMIT, *CSV_SINGLE)))}
        for stream in writer.values():
            stream.writeheader()
        for ids, row, states, left, right, usage, native, part in blocks(signed, size):
            parts[row['cell'] + '/' + str(select.CHUNKS[select.index(int(row['row']))][0])] = part
            data = {}
            union_usage = np.zeros((len(states), 2), int)
            for d in DS:
                lib = libraries[d]
                scores, route, branches = make_scores(row, right, lib, indicators[d])
                union_usage += np.column_stack([sum((mask == k).sum(1) for mask in branches.values())
                                                for k in (1, 2)])
                quality, product, cuts, wins = score_block(d, scores, lib, native[d])
                info = attribution(scores, route, cuts, product, lib)
                info['omission_margins'] = deletion_margins(product)
                sparse_detail(info, len(lib['indices']['cal']), np.flatnonzero(lib['labels'] == 1))
                name = f'{d}/{ids[0]:07d}.npz'
                files[name] = interval.write_array(dest / name, dict(joint_id=ids, state=states, threshold=right,
                    quality=quality, native=native[d], product=product, cuts=cuts, wins=wins, **info),
                    verify, stage == 'first')
                data[d] = quality, wins, info
                wins_by_library[d] += int(wins[:, -1].sum())
            require(np.array_equal(union_usage, np.column_stack((usage, int(row['H']) - usage))),
                    'native per-state combined route occupancy')
            all_wins = np.logical_and.reduce([data[d][1][:, -1] for d in DS])
            wins_total += int(all_wins.sum())
            writer['states'].writerows(group_rows(ids, row, states, left, right, usage, all_wins))
            for d in DS:
                writer['library'].writerows(csv_libraries(ids, d, *data[d], libraries[d], all_wins))
            print('states', ids[-1] + 1, '/', count, row['case'], row['side'],
                  'W2B joint wins', wins_total, flush=True)
        outputs = {name: write_csv(stream, tables / (name + '.csv'), verify,
                                   count * (len(DS) if name == 'library' else 1))
                   for name, stream in tmp.items()}
    require(replay.check(stage) == stamp and source_files() == dependencies, 'inputs stayed signed')
    archive_bytes = sum((dest / name).stat().st_size for name in files)
    manifest = dict(stage=stage, source_stamp=stamp, sources=dependencies, batch_size=size,
                    states=count, segments=len(segments), over_W2B_all=wins_total,
                    over_W2B_by_library=wins_by_library, archive_bytes=archive_bytes,
                    libraries=list(DS), indicator=meta['axis_input'], native_parts=parts,
                    archives=files, tables=outputs, axes=dict(
                        arms=list(ARMS), opponent_tests=list(OPPONENTS), native_arms=list(NATIVE),
                        readings=list(READINGS), attributions=list(ATTRIBUTION), labels=list(LABELS),
                        alarm_rules=list(RULES), scenario=list(SCENARIOS), movement=list(interval.COUNT_NAMES),
                        omission_metrics=list(MARGINS), omission='state, opponent, removed product, metric; KSDD2 has zero product deletions',
                        movements='state, opponent, rule, scenario, product, label, transition vs scenario 0',
                        strict_alarms='state, opponent, rule, scenario, test image packed little-endian',
                        single_summary='state, opponent, rule, pooled then each product, cal or micro test, statistic',
                        single_summary_stats=list(breakdown.SINGLE_FIELDS),
                        single_summary_reference='W minus opponent in strict micro hits; other W scores and W line fixed except the indicated replacement',
                        cal_single='CSR over state, opponent, rule, opponent/W test score source, test label; indices are calibration images',
                        test_single='CSR over state, opponent, rule, opponent/W fixed line; indices are micro images in the full test cohort',
                        effects='signed change in strict alarm count after reverting one W image to opponent',
                        route_changed='state, opponent, phase image packed little-endian, differing assigned endpoint',
                        score_changed='same axes, differing original answer score',
                        wins='P29 raw simplified-arm rule, K AP > opponent + 1e-14; VisA/MVTec more micro, no more FP, AUROC >= opponent - 1e-14',
                        threshold='native right endpoint with CP >= threshold assigned to the concentrated side'))
    interval.write_json(dest / 'accepted.json', dict(design=manifest, stamp=select.digest(manifest)),
                        verify, stage == 'first')
    print('P29 fourth comparator', stage, 'verified' if verify else 'computed',
          count, 'states', wins_total, 'W2B joint wins', wins_by_library,
          archive_bytes, 'archive bytes', flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--smoke', action='store_true', help='compute and verify the signed 41 states in /tmp')
    mode.add_argument('--verify', action='store_true', help='recompute the complete archive and check all hashes')
    parser.add_argument('--batch-size', type=int, help=f'number of states in each archive, default {DEFAULT_BATCH}')
    args = parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'source the CPU runtime before entering three_actions')
    install()
    dest, tables = select.ROOT / 'fourth', select.OUT / 'fourth'
    if args.smoke:
        size = args.batch_size if args.batch_size is not None else 16
        require(1 <= size <= 128, 'batch size range is 1–128 states')
        with TemporaryDirectory(dir='/tmp', prefix='e006-tri-fourth-') as tmp:
            root = Path(tmp)
            for verify in (False, True):
                process('first', root / 'evidence', root / 'tables', size, verify)
    else:
        size = args.batch_size
        if args.verify and size is None:
            size = load(dest / 'accepted.json')['design']['batch_size']
        size = size if size is not None else DEFAULT_BATCH
        require(1 <= size <= 128, 'batch size range is 1–128 states')
        process('complete', dest, tables, size, args.verify)


if __name__ == '__main__':
    main()
