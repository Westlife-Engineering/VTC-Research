"""P29d signed point readouts, paired-draw comparisons and fixed-background contrasts."""

from argparse import ArgumentParser
from collections import defaultdict
from itertools import combinations, count, islice, product
import os

import numpy as np

import lb_run as lb
import lb_effects as effects
import cp_stats as cp
from tf_stats import rivals

DS, V, M, K = lb.DS, lb.V, lb.M, lb.K
REF, REPS, TOL = tuple(lb.REF), lb.REPS, lb.TOL
NREF = len(REF)
ALL = (1 << NREF) - 1
QUALITY = lb.tri.freq.QUALITY
FLAGS = lb.tri.freq.FLAGS
POINTS = ('micro_tp', 'fp', 'tp', 'auc', 'ap', 'micro05')
ALARM_KEYS = ((0, 1), (5, 6), (3, 4))
OMISSIONS = ('micro_margin', 'fp_margin', 'auc_margin')
SIMPLE = ('all_B', 'all_U', 'replace_U', 'replace_B', 'only_L', 'only_U', 'only_B')
STRUCTURE = (*SIMPLE, 'flip')
FILES = ('lb_stats.py', 'test_lb_stats.py', 'lb_run.py', 'lb_effects.py',
         '../concentration/cp_stats.py', '../concentration/cp_frequency.py',
         '../gate_precision/precision.py', '../lambda_levels/ll_stats.py',
         '../lambda_levels/ll_mechanism.py', '../tail_reassignment/ta_interval.py',
         '../transmission/thresholds.py', '../tri_frontier/tf_stats.py')
BLOCK = 128


class Tables:
    def __init__(self, path, verify):
        self.path = path
        self.verify = verify
        self.proofs = {}

    def add(self, label, records, chunk=2500):
        rows = iter(records)
        for i in count(1):
            batch = list(islice(rows, chunk))
            if not batch:
                break
            fields = tuple(batch[0])
            lb.require(all(tuple(row) == fields for row in batch), f'table fields {label}')
            name = f'{label}.csv' if i == 1 else f'{label}-{i:03}.csv'
            self.proofs[name] = effects.lm.csv_file(
                self.path / name, fields, (tuple(row.values()) for row in batch), self.verify)


def table_source(path, evidence):
    lb.require(path.stat().st_size == evidence['bytes'] and
               lb.hashfile(path) == evidence['sha256'], f'signed table {path}')
    rows = lb.csv_rows(path)
    lb.require(len(rows) == evidence['rows'], f'signed rows {path}')
    return rows


def snapshot():
    """Take one proof chain before work starts and recheck it before sealing."""
    effects_path = effects.DEST / 'accepted.json'
    prior_path = lb.ll.ROOT / 'paired/accepted.json'
    runs = [tag(d) for d in DS for tag in (lb.source, lb.tag, lb.ll.source, lb.ll.tag)]
    return dict(profile=lb.hashfile(lb.ROOT / 'accepted.json'),
                effects=lb.hashfile(effects_path), historical=lb.hashfile(prior_path),
                runs={tag: lb.hashfile(lb.run_dir(tag) / 'accepted.json') for tag in runs})


def inventories(stamp):
    receipt = lb.load(lb.ROOT / 'accepted.json')['design']
    gates = table_source(lb.OUT / 'gates.csv', receipt['tables']['gates'])
    rows = table_source(lb.OUT / 'cases.csv', receipt['tables']['cases'])
    old_receipt = lb.load(lb.ll.ROOT / 'paired/accepted.json')
    lb.require(old_receipt['stamp'] == receipt['previous'] and
               old_receipt['replicates'] == REPS and old_receipt['metrics'] == list(lb.METRICS),
               'historical protocol')
    for d in DS:
        for source, label in ((lb.ll.source, 'readout'), (lb.ll.tag, 'draws')):
            lb.require(lb.hashfile(lb.run_dir(source(d)) / 'accepted.json') ==
                       old_receipt['inputs'][d][label], f'{d} historical table parent')
    historical = table_source(lb.ll.OUT / 'paired/policies.csv',
                              old_receipt['tables']['policies.csv'])
    lb.require(len(historical) == 108, 'historical extent')
    earlier = {(r['cell'], r['pattern']): r for r in historical}
    generated = lb.grid_rows(gates, historical)
    lb.require(all(r == {k: str(v) for k, v in g.items()}
                   for r, g in zip(rows, generated, strict=True)), 'grid regeneration')
    matched = np.array([i for i, r in enumerate(rows) if int(r['previous']) >= 0])
    lb.require(len(matched) == len(earlier) == 108, 'historical identity')
    old = [earlier[rows[i]['cell'], rows[i]['pattern']] for i in matched]
    for i, before in zip(matched, old, strict=True):
        row = rows[i]
        lb.require(row['previous'] == before['column'] and row['background'] == 'FO-FO-FO'
                   and [row[k] for k in ('low', 'upper', 'other')] ==
                       [before[k] for k in ('outside', 'concentrated', 'diffuse')],
                   'historical arms')
    with np.load(lb.ROOT / 'paths.npz', allow_pickle=False) as archive:
        gates_bank = {k: archive[k] for k in ('branches', 'stops')}
    sweep = lb.load(lb.run_dir(lb.tri.TAG) / 'inputs.json')
    named_gates = [{**r, 'U': int(r['U']), 'B': int(r['B'])} for r in gates]
    branch, stop = lb.ts.routes(named_gates, sweep)
    lb.require(np.array_equal(branch, gates_bank['branches']) and
               np.array_equal(stop, gates_bank['stops']), 'structural gate replay')
    main_pairs = effects.list_pairs(rows)
    lb.require(main_pairs.shape == (500, 4) and
               sum(rows[i]['common'] == '1' for i in main_pairs[:, 0]) == 20, 'main comparison')
    effects_signed = lb.load(effects.DEST / 'accepted.json')
    lb.require(effects_signed['stamp'] == stamp and
               effects_signed['order'] == ['248', *effects.ALTS] and
               effects_signed['scenarios'] == list(effects.SCENARIOS) and
               effects_signed['rules'] == list(effects.RULES) and
               effects_signed['labels'] == list(effects.lm.LABELS) and
               all(lb.hashfile(lb.HERE / k) == v for k, v in effects_signed['files'].items()),
               'effects-01 protocol')
    return rows, gates_bank, matched, old, main_pairs, effects_signed


def route_owners(rows, branches):
    """Same arm on every calibration and test row is the same routing assignment."""
    seen = {}
    owners = []
    for g, gate in enumerate(branches):
        for action in lb.ACTIONS:
            i = len(owners)
            routed = action[gate]
            signature = lb.sha(routed.tobytes())
            owner = seen.setdefault(signature, i)
            if owner != i:
                old_gate, old_case = divmod(owner, len(lb.ACTIONS))
                lb.require(np.array_equal(routed, lb.ACTIONS[old_case][branches[old_gate]]),
                           'routing signature collision')
            owners.append(owner)
    lb.require(len(owners) == len(rows), 'route coverage')
    return np.asarray(owners)


def structure(rows):
    compare = {key: np.array([int(r[key]) for r in rows]) for key in STRUCTURE if key in rows[0]}
    gates = np.arange(len(rows)) // len(lb.ACTIONS)
    l, u, b = np.tile(lb.ACTIONS, (len(lb.CODES), 1)).T
    for key, index in (('only_L', l), ('only_U', u), ('only_B', b)):
        compare[key] = lb.pos(gates, index, index, index)
    plans = dict(all_B=(l, b, b), all_U=(l, u, u), replace_U=(l, l, b),
                 replace_B=(l, u, l), only_L=(l, l, l), only_U=(u, u, u),
                 only_B=(b, b, b), flip=(l, b, u))
    for key, action in plans.items():
        lb.require(np.array_equal(compare[key], lb.pos(gates, *action)), f'{key} mapping')
    return compare


def validate_scores(d, stamp, rows, bank, matched, rec, x):
    """Rebuild raw scores from earlier signed actions and the frozen branch vectors."""
    cfg = lb.load(lb.run_dir(lb.source(d)) / 'config.json')
    names = tuple(rec['columns'])
    slots = x['slots']
    n = len(names)
    own, first = np.unique(slots, return_index=True)
    lb.require(rec['dataset'] == d and cfg['tag'] == lb.source(d) and
               rec['run'] == cfg['run'] and cfg['scope'] == dict(stamp=stamp, dataset=d)
               and names[:NREF] == REF and len(set(names)) == n and
               slots.shape == (len(rows),) and np.array_equal(own, np.arange(NREF, n)) and
               names[NREF:] == tuple(rows[i]['case'] for i in first),
               f'{d} score registry and owners')
    cohort = {}
    span = np.r_[0, bank['stops']]
    for phase in ('cal', 'test'):
        q, _, source = lb.prior.read(d, phase)
        cohort[phase] = q
        scores = x[phase]
        j = lb.ORDER.index((phase, d))
        a, b = span[j:j + 2]
        branches = bank['branches'][:, a:b]
        actions = np.stack([source[arm] for arm in lb.NAMES])
        lb.require(lb.keyset(q) == rec[phase] and scores.shape == (len(q), n) and
                   actions.shape == (lb.N, len(q)) and len(q) == b - a and
                   np.array_equal(scores[:, :NREF], np.stack([source[k] for k in REF], axis=1)),
                   f'{d} {phase} score provenance')
        for g, branch in enumerate(branches):
            for start in range(0, len(lb.ACTIONS), BLOCK):
                end = min(start + BLOCK, len(lb.ACTIONS))
                selected = lb.ACTIONS[start:end, branch]
                want = actions[selected, np.arange(len(q))]
                cols = slots[g * len(lb.ACTIONS) + start:g * len(lb.ACTIONS) + end]
                lb.require(np.array_equal(want, scores[:, cols].T), f'{d} {phase} grid scores')
    cal, test = cohort['cal'], cohort['test']
    cats = rec['products']
    labels = np.array([0 if not r['gold'] else 1 if r['micro'] else 2 for r in test])
    lb.require(not any(r['gold'] for r in cal) and
               not ({r['group_id'] for r in cal} & {r['group_id'] for r in test}) and
               not ({r['id'] for r in cal} & {r['id'] for r in test}) and
               np.array_equal(labels, x['labels']) and
               cats == sorted({r['category'] for r in test}), f'{d} cohort separation')
    past = lb.run_dir(lb.ll.source(d))
    before_rec = lb.load(past / 'accepted.json')
    before = np.r_[np.arange(NREF), [int(rows[i]['previous']) for i in matched]]
    now = np.r_[np.arange(NREF), slots[matched]]
    lb.require(np.array_equal(before, x['old']) and np.array_equal(now, x['now']) and
               lb.hashfile(past / 'readout.npz') == before_rec['archive'] and
               before_rec['cal'] == rec['cal'] and before_rec['test'] == rec['test'],
               f'{d} historical provenance')
    with np.load(past / 'readout.npz', allow_pickle=False) as archive:
        for key in ('cal', 'test', 'cuts', 'products'):
            lb.require(np.array_equal(x[key][..., now], archive[key][..., before]),
                       f'{d} historical {key}')
        for key in ('quality', 'omissions', *FLAGS):
            lb.require(np.allclose(x[key][now], archive[key][before], rtol=0, atol=TOL),
                       f'{d} historical {key}')
    return names, cal, test


def observed_counts(d, x, cal, test, cats):
    """Independently recompute product cuts, alarm counts, and tie-block rankings."""
    cal_index = effects.lm.partition(cal, cats)
    test_index = effects.lm.partition(test, cats)
    quality = x['quality']
    totals = np.zeros((len(quality), 7), dtype=np.int64)
    ranking = np.zeros((len(quality), 6), dtype=np.float64)
    score_metrics = effects.lm.interval.metrics
    for j, (ci, ti) in enumerate(zip(cal_index, test_index, strict=True)):
        target = x['cuts'][j]
        labels = x['labels'][ti]
        for a in range(0, len(quality), BLOCK):
            cols = slice(a, a + BLOCK)
            expected = effects.lm.product_cuts(x['cal'][ci, cols].T, [np.arange(len(ci))])[:, 0]
            lb.require(np.array_equal(expected, target[cols]), f'{d} product cutoff {cats[j]}')
            score = x['test'][ti, cols]
            raw = score > expected
            rounded = lb.p.merge(score)
            rounded_cut = lb.p.merge(expected)
            strict = rounded > rounded_cut
            inclusive = rounded >= rounded_cut
            raw_counts = (raw[labels == 1].sum(0), raw[labels == 0].sum(0), raw[labels > 0].sum(0))
            lb.require(np.array_equal(np.stack(raw_counts), x['products'][j, :3, cols]),
                       f'{d} product alarms {cats[j]}')
            totals[cols] += np.stack((*raw_counts, inclusive[labels == 1].sum(0),
                                      inclusive[labels == 0].sum(0), strict[labels == 1].sum(0),
                                      strict[labels == 0].sum(0)), axis=1)
            raw_rank = score_metrics(score.T, expected, labels)[:, 3:]
            rounded_rank = score_metrics(rounded.T, rounded_cut, labels)[:, 3:]
            lb.require(np.allclose(raw_rank[:, [2, 0, 1]].T, x['products'][j, [3, 5, 6], cols],
                                   rtol=0, atol=TOL), f'{d} product ranks {cats[j]}')
            ranking[cols] += np.column_stack((raw_rank, rounded_rank))
    ranking[:, [0, 1, 3, 4]] /= len(cats)
    num_micro = (x['labels'] == 1).sum()
    if num_micro:
        ranking[:, [2, 5]] /= num_micro
    lb.require(np.array_equal(totals, quality[:, :7]), f'{d} score and alarm counts')
    lb.require(np.allclose(ranking, quality[:, 7:], atol=TOL, rtol=0), f'{d} score and rankings')


def masks(d, x):
    quality = x['quality']
    if d == K:
        exact = lb.tri.freq.strict_ap_bits
        raw, _ = exact(x['test'], x['labels'], quality[:, 8])
        merged, _ = exact(lb.p.merge(x['test']), x['labels'], quality[:, 11])
        out = np.column_stack((raw, merged))
    else:
        refs = dict(alarm=quality[:NREF, ALARM_KEYS].transpose(1, 2, 0),
                    auc=quality[:NREF, (7, 10)].T)
        q = quality[NREF:, None]
        out = lb.p.levels(refs, q[..., :7], q[..., 7:10], q[..., 10:])[:, 0]
    raw = out[:, 0] if d == K else out[:, 0] & out[:, 3]
    stable = np.bitwise_and.reduce(out, axis=1)
    lb.require(np.array_equal(x['bits'], np.column_stack((raw, stable))) and
               np.array_equal(x['raw'][NREF:], raw == ALL) and
               np.array_equal(x['stable'][NREF:], stable == ALL),
               f'{d} point-reading verification')
    return out


def point_diagnostics(d, x):
    """Store positive margins in the desired direction against the 24-arm envelope."""
    q = x['quality']
    extras = {}
    for label, (micro, fp) in zip(lb.p.ALERT, ALARM_KEYS, strict=True):
        extras[label + '_micro_margin'] = q[:, micro] - q[:NREF, micro].max()
        extras[label + '_fp_margin'] = q[:NREF, fp].min() - q[:, fp]
    for name, j in (('auc', 7), ('ap', 8), ('micro05', 9),
                    ('rounded_auc', 10), ('rounded_ap', 11), ('rounded_micro05', 12)):
        extras[name + '_margin'] = q[:, j] - q[:NREF, j].max()
    if d != K:
        totals = x['products'][:, [0, 1, 5]].sum(0)
        keep = totals[None] - x['products'][:, [0, 1, 5]]
        micro, fp, auc = keep.transpose(1, 0, 2)
        auc = auc / (len(keep) - 1)
        want = np.stack((micro - micro[:, :NREF].max(1, keepdims=True),
                         fp[:, :NREF].min(1, keepdims=True) - fp,
                         auc - auc[:, :NREF].max(1, keepdims=True)), axis=-1).transpose(1, 0, 2)
        lb.require(np.allclose(want, x['omissions'], rtol=0, atol=TOL), f'{d} omit products')
        omit = (x['omissions'][..., 0] > 0) & (x['omissions'][..., 1] >= 0) & (
            x['omissions'][..., 2] >= -TOL)
        extras['omitted_products_pass'] = omit.sum(1)
        extras.update({f'worst_omit_{name}': x['omissions'][..., i].min(1)
                       for i, name in enumerate(OMISSIONS)})
        spare = x['stable'] & np.logical_and.reduce([
            (extras[k + '_micro_margin'] > 1) & (extras[k + '_fp_margin'] > 0) for k in lb.p.ALERT])
        iso = extras['micro05_margin'] > 0
        lb.require(np.array_equal(x['spare'], spare) and np.array_equal(x['iso'], iso) and
                   np.array_equal(x['omit'], omit.all(1)) and
                   np.array_equal(x['full'], spare & iso & omit.all(1)), f'{d} complete protocol')
    else:
        lb.require(x['omissions'].shape == (len(q), 0, 3) and
                   np.array_equal(x['full'], x['stable']) and
                   np.array_equal(x['spare'], x['stable']) and
                   np.array_equal(x['omit'], x['raw']) and np.array_equal(x['iso'], x['raw']),
                   'KSDD2 single product')
    return extras


def paired_controls(d, draws):
    """Intersect per-control outcomes within each draw before counting."""
    n = draws['ap'].shape[1]
    stats = cp.basic(d, range(n), draws)
    individual, intersection = rivals(d, draws)
    lb.require(np.array_equal(intersection, stats['best24']) and
               np.array_equal(individual[:, REF.index('AP192')], stats['AP192']),
               f'{d} paired controls and envelope')
    return stats, individual


def wins(d, delta, tolerance):
    if d == K:
        return delta['ap'] > tolerance
    return (delta['micro_tp'] > 0) & (delta['fp'] <= 0) & (delta['auroc'] >= -TOL)


def paired(d, draws, a, b):
    """Candidate minus comparator on the same test and normal-calibration draws."""
    delta = {k: draws[k][1:, a] - draws[k][1:, b] for k in lb.METRICS}
    gain = wins(d, delta, 0)
    loss = wins(d, {k: -v for k, v in delta.items()}, 0)
    if d == K:
        tie = delta['ap'] == 0
    else:
        tie = (delta['micro_tp'] == 0) & (delta['fp'] == 0) & (np.abs(delta['auroc']) <= TOL)
    count = gain.sum(0), loss.sum(0), tie.sum(0)
    return delta, gain, (*count, REPS - sum(count))


def point_contrast(d, quality, a, b):
    q = quality[a] - quality[b]
    return wins(d, dict(micro_tp=q[:, 0], fp=q[:, 1], auroc=q[:, 7], ap=q[:, 8]), TOL)


def point_rows(names, x, scores, aux, individual):
    for i, name in enumerate(names):
        yield dict(score_slot=i, score_owner=name, **dict(zip(QUALITY, x['quality'][i], strict=True)),
                   **{k: int(x[k][i]) for k in FLAGS}, **{k: v[i] for k, v in scores.items()},
                   **{k: int(v[i]) for k, v in aux.items() if k != 'point'},
                   **{f'wins_{k}': int(n) for k, n in zip(REF, individual[i], strict=True)})


def omission_rows(names, cats, x):
    for j, name in enumerate(names):
        for i, cat in enumerate(cats):
            values = x['omissions'][j, i]
            yield dict(score_slot=j, score_owner=name, omitted_product=cat,
                       **dict(zip(OMISSIONS, values, strict=True)),
                       passed=int(values[0] > 0 and values[1] >= 0 and values[2] >= -TOL))


def reading_rows(d, rows, slots, bits):
    names = ('original_ap', 'merged_ap') if d == K else (
        'original_alarm', 'strict_alarm', 'inclusive_alarm', 'original_auc', 'merged_auc')
    for row, idx in zip(rows, slots, strict=True):
        yield dict(case=row['case'], score_slot=idx,
                   **{name + '_bits': f'{int(mask):06x}'
                      for name, mask in zip(names, bits[idx - NREF], strict=True)})


def structure_rows(d, rows, slots, compare, quality, draws, aux, routes, summary):
    n = len(rows)
    every = np.zeros(n, dtype=np.int32)
    for start in range(0, n, BLOCK):
        stop = min(start + BLOCK, n)
        chosen = slots[start:stop]
        all_draws = np.ones((REPS, stop - start), dtype=bool)
        for key in STRUCTURE:
            target = compare[key][start:stop]
            rival = slots[target]
            point = point_contrast(d, quality, chosen, rival)
            _, gain, counts = paired(d, draws, chosen, rival)
            summary[key]['point'][start:stop] = point
            summary[key]['wins'][start:stop] = counts[0]
            if key in SIMPLE:
                all_draws &= gain
            for j, i in enumerate(range(start, stop)):
                yield dict(case=rows[i]['case'], comparison=key, alternative=rows[target[j]]['case'],
                           same_route=int(routes[i] == routes[target[j]]),
                           same_scores=int(chosen[j] == rival[j]), point_win=int(point[j]),
                           candidate_wins24=int(aux['best24'][chosen[j]]),
                           alternative_wins24=int(aux['best24'][rival[j]]),
                           **dict(zip(('draw_wins', 'draw_losses', 'draw_ties', 'draw_mixed'),
                                      (int(a[j]) for a in counts), strict=True)))
        every[start:stop] = all_draws.sum(0)
    summary['all_simpler'] = every


def factor_layout():
    """All single-coordinate U changes at each identical L, B and gate."""
    contexts = np.array(tuple(product(range(len(lb.CODES)), range(lb.N), range(lb.N))))
    gate, low, other = contexts.T
    changes = []
    for lam in lb.LAM:
        for left, right in (('ZO', 'FO'), ('ZO', 'LO'), ('FO', 'LO'), ('FR', 'LR')):
            changes.append(('beta', (lam, left), (lam, right)))
        for left, right in (('FO', 'FR'), ('LO', 'LR')):
            changes.append(('C', (lam, left), (lam, right)))
        # At beta=0 C is unidentified. Show these activations explicitly.
        for background in ('FR', 'LR'):
            changes.append(('beta_activation_rank_C', (lam, 'ZO'), (lam, background)))
    for background in lb.BETA:
        for left, right in combinations(lb.LAM, 2):
            changes.append(('lambda', (left, background), (right, background)))
    for axis, left, right in changes:
        a = lb.pos(gate, low, lb.INDEX[right], other)
        b = lb.pos(gate, low, lb.INDEX[left], other)
        label = f'{left[0]}-{left[1]}_to_{right[0]}-{right[1]}'
        yield axis, label, a, b


def factor_rows(d, rows, x, draws, aux, summary, collect):
    q = x['quality']
    for axis, label, a, b in factor_layout():
        lb.require(all((rows[i]['cell'], rows[i]['low'], rows[i]['other']) ==
                       (rows[j]['cell'], rows[j]['low'], rows[j]['other'])
                       for i, j in zip(a, b, strict=True)), 'held L, B and gate')
        a_slot, b_slot = x['slots'][a], x['slots'][b]
        diff = q[a_slot][:, [0, 1, 2, 7, 8, 9]] - q[b_slot][:, [0, 1, 2, 7, 8, 9]]
        point = point_contrast(d, q, a_slot, b_slot)
        reverse = point_contrast(d, q, b_slot, a_slot)
        aggregate = np.zeros((len(lb.METRICS), REPS))
        counts = np.empty((4, len(a)), dtype=np.int32)
        for start in range(0, len(a), BLOCK):
            block = slice(start, start + BLOCK)
            delta, _, parts = paired(d, draws, a_slot[block], b_slot[block])
            counts[:, block] = parts
            for k, key in enumerate(lb.METRICS):
                aggregate[k] += delta[key].sum(1)
            means = np.stack([delta[k].mean(0) for k in lb.METRICS], axis=1)
            for j, i in enumerate(range(start, min(start + BLOCK, len(a)))):
                yield dict(axis=axis, substitution=label, case=rows[a[i]]['case'],
                           alternative=rows[b[i]]['case'], cell=rows[a[i]]['cell'],
                           low=rows[a[i]]['low'], other=rows[a[i]]['other'],
                           candidate_U=rows[a[i]]['upper'], alternative_U=rows[b[i]]['upper'],
                           same_scores=int(a_slot[i] == b_slot[i]), point_win=int(point[i]),
                           point_loss=int(reverse[i]), candidate_wins24=int(aux['best24'][a_slot[i]]),
                           alternative_wins24=int(aux['best24'][b_slot[i]]),
                           **dict(zip(('draw_wins', 'draw_losses', 'draw_ties', 'draw_mixed'),
                                      counts[:, i], strict=True)),
                           **{name + '_delta': diff[i, m] for m, name in enumerate(lb.METRICS)},
                           **{name + '_draw_mean': means[j, m] for m, name in enumerate(lb.METRICS)})
        summary.append(dict(dataset=d, axis=axis, substitution=label, pairs=len(a),
                            score_ties=int((a_slot == b_slot).sum()), point_wins=int(point.sum()),
                            point_losses=int(reverse.sum()), draw_opportunities=len(a) * REPS,
                            **dict(zip(('draw_wins', 'draw_losses', 'draw_ties', 'draw_mixed'),
                                       counts.sum(1), strict=True))))
        for j, metric in enumerate(lb.METRICS):
            fixed = aggregate[j] / len(a)
            lo, hi = np.quantile(fixed, [0.025, 0.975])
            summary[-1].update({
                metric + '_point_mean': diff[:, j].mean(),
                metric + '_point_median': np.median(diff[:, j]),
                metric + '_point_positive': int((diff[:, j] > 0).sum()),
                metric + '_point_negative': int((diff[:, j] < 0).sum()),
                metric + '_draw_low': lo,
                metric + '_draw_high': hi,
                metric + '_draw_mean': fixed.mean(),
            })
        collect[axis, label] = (point, reverse, counts[0], aux['best24'][a_slot], aux['best24'][b_slot])


def factor_joint(rows, panels, summary):
    for axis, label, a, b in factor_layout():
        values = [panels[d]['factor'][axis, label] for d in DS]
        point_win, point_loss, draw_wins, win24, lose24 = map(np.stack, zip(*values, strict=True))
        min24 = win24.min(0)
        min_alt = lose24.min(0)
        all_win, all_loss = point_win.all(0), point_loss.all(0)
        nondecrease = (win24 >= lose24).all(0)
        summary.append(dict(axis=axis, substitution=label, pairs=len(a),
                            all_point_wins=all_win.sum(), all_point_losses=all_loss.sum(),
                            all_retention_nondecrease=nondecrease.sum(),
                            all_retention_increase=(win24 > lose24).all(0).sum(),
                            minimum_retention_increase=(min24 > min_alt).sum(),
                            minimum_retention_decrease=(min24 < min_alt).sum(),
                            minimum_retention_tie=(min24 == min_alt).sum()))
        for i, (c, r) in enumerate(zip(a, b, strict=True)):
            yield dict(axis=axis, substitution=label, case=rows[c]['case'], alternative=rows[r]['case'],
                       all_point_win=int(all_win[i]), all_point_loss=int(all_loss[i]),
                       all_retention_nondecrease=int(nondecrease[i]), min_wins24=min24[i],
                       alternative_min_wins24=min_alt[i], min_paired_wins=draw_wins[:, i].min(),
                       **{d + '_wins24_delta': win24[j, i] - lose24[j, i] for j, d in enumerate(DS)})


def read_effects(d, signed, pairs, rows, metadata, x):
    evidence = signed['proofs'][d]
    raw = lb.run_dir(lb.source(d)) / 'accepted.json'
    path = effects.DEST / (d + '.npz')
    lb.require(lb.hashfile(raw) == evidence['source'] and lb.hashfile(path) == evidence['archive'],
               f'{d} effects-01 parent and archive')
    with np.load(path, allow_pickle=False) as result:
        values = {key: result[key] for key in result.files}
    slots = x['slots'][pairs]
    cats = metadata['products']
    lb.require(np.array_equal(values['indices'], pairs) and np.array_equal(values['slots'], slots)
               and np.array_equal(values['quality'], x['quality'][slots]) and
               values['products'].tolist() == cats and
               np.array_equal(values['cuts'][:, :, 0], x['cuts'].T[slots]) and
               np.array_equal(values['cuts'][:, :, 1], lb.p.merge(x['cuts'].T[slots])),
               f'{d} effects-01 candidates')
    points = table_source(effects.TABLES / (d + '.csv'), signed['tables'][d])
    rebuilt = effects.build(d, rows, pairs, values)
    lb.require(all(a == {k: str(v) for k, v in b.items()}
                   for a, b in zip(points, rebuilt, strict=True)), f'{d} effects-01 table replay')
    return rebuilt, values


def effect_products(rows, pairs, values):
    cats = values['products']
    for i, indices in enumerate(pairs):
        for j, ref in enumerate(effects.ALTS):
            counts = values['counts'][i, j]
            for k, cat in enumerate(cats):
                rec = dict(case=rows[indices[0]]['case'], alternative=rows[indices[j + 1]]['case'],
                           reference=ref, product=cat)
                for h, rule in enumerate(effects.RULES):
                    rec[rule + '_candidate_cut'] = values['cuts'][i, 0, h, k]
                    rec[rule + '_alternative_cut'] = values['cuts'][i, j + 1, h, k]
                    for label, value in zip(effects.lm.ALARMS, effects.lm.encode_alarms(counts[h, :, k]),
                                            strict=True):
                        rec[rule + '_' + label] = value
                yield rec


def main_dataset_rows(d, rows, pairs, x, draws, aux, points):
    for j, reference in enumerate(effects.ALTS):
        a, b = x['slots'][pairs[:, [0, j + 1]]].T
        point = point_contrast(d, x['quality'], a, b)
        delta, _, counts = paired(d, draws, a, b)
        quantiles = {name: np.quantile(v, [0.025, 0.975], axis=0) for name, v in delta.items()}
        for i, (c, r) in enumerate(pairs[:, [0, j + 1]]):
            row = dict(points[i * len(effects.ALTS) + j])
            lb.require((row['case'], row['reference'], row['alternative']) ==
                       (rows[c]['case'], reference, rows[r]['case']), 'effects-01 table order')
            row.update(candidate_score_slot=a[i], alternative_score_slot=b[i],
                       candidate_wins24=aux['best24'][a[i]], alternative_wins24=aux['best24'][b[i]],
                       direct_point_win=int(point[i]), **dict(zip(
                           ('direct_draw_wins', 'direct_draw_losses', 'direct_draw_ties', 'direct_draw_mixed'),
                           (v[i] for v in counts), strict=True)))
            for level in ('raw', 'rounded'):
                for count in ('fp', 'micro', 'other'):
                    field = level + '_' + count
                    row[field + '_test_at_candidate_cut'] = row[field + '_both'] - row[field + '_cal']
            for metric, values in quantiles.items():
                row[metric + '_draw_low'], row[metric + '_draw_high'] = values[:, i]
                row[metric + '_draw_mean'] = float(delta[metric][:, i].mean())
            yield row


def panel(d, stamp, rows, bank, matched, pairs, signed, compare, tables, factor_summary):
    print('Verifying signed readout', d, flush=True)
    rec, x = effects.load_lib(d, stamp)
    names, cal, test = validate_scores(d, stamp, rows, bank, matched, rec, x)
    cats = rec['products']
    observed_counts(d, x, cal, test, cats)
    pair_meta = lb.load(lb.run_dir(lb.tag(d)) / 'accepted.json')
    lb.require(pair_meta['thresholds'] == rec['thresholds'], f'{d} paired calibration')
    print('Reading signed paired draws', d, flush=True)
    draws, paired_products = lb.validate(d, stamp, names, x)
    lb.require(paired_products == cats and all(np.isfinite(a).all() for a in draws.values()),
               f'{d} paired products and draw values')
    bits = masks(d, x)
    scores = point_diagnostics(d, x)
    aux, individual = paired_controls(d, draws)
    if d != K:
        lb.require(np.array_equal(aux['point'], x['raw']), f'{d} paired point decisions')
    slots = x['slots']
    bounds = np.r_[0, bank['stops']]
    columns = [slice(*bounds[i:i + 2]) for i, (_, dataset) in enumerate(lb.ORDER) if dataset == d]
    routes = route_owners(rows, np.concatenate([bank['branches'][:, col] for col in columns], axis=1))
    tables.add(d + '/scores', point_rows(names, x, scores, aux, individual))
    tables.add(d + '/control_readings', reading_rows(d, rows, slots, bits))
    if d != K:
        tables.add(d + '/omit_product', omission_rows(names, cats, x), chunk=6000)
    forms = {key: dict(point=np.empty(len(rows), bool), wins=np.empty(len(rows), np.int32))
             for key in STRUCTURE}
    tables.add(d + '/structure', structure_rows(d, rows, slots, compare, x['quality'],
                                               draws, aux, routes, forms), chunk=5000)
    factor_parts = {}
    tables.add(d + '/substitutions', factor_rows(d, rows, x, draws, aux, factor_summary,
                                                factor_parts), chunk=5000)
    effects_points, signed_effects = read_effects(d, signed, pairs, rows, rec, x)
    tables.add(d + '/main', main_dataset_rows(d, rows, pairs, x, draws, aux, effects_points), chunk=1500)
    tables.add(d + '/main_products', effect_products(rows, pairs, signed_effects), chunk=1000)
    print('Verified', d, len(names), 'score columns for', len(rows), 'configurations', flush=True)
    return dict(bits=bits[slots - NREF], points=x['quality'][slots],
                flags={k: x[k][slots] for k in FLAGS}, aux={k: v[slots] for k, v in aux.items()},
                names=np.asarray(names)[slots], slots=slots, routes=routes, structure=forms, factor=factor_parts,
                effects={(v['case'], v['reference']): v for v in effects_points})


def joint_readings(panels):
    """Return a 24-bit intersection per case and canonical P23b reading."""
    return np.column_stack([
        panels[V]['bits'][:, alarm] & panels[M]['bits'][:, alarm] &
        panels[V]['bits'][:, auc + 3] & panels[M]['bits'][:, auc + 3] & panels[K]['bits'][:, ap]
        for alarm, auc, ap in product(range(3), range(2), range(2))
    ])


def overview_rows(rows, panels, routes, compare):
    modes = joint_readings(panels)
    rates = np.column_stack([panels[d]['aux']['best24'] for d in DS])
    minimum = rates.min(1)
    lb.require((modes.shape == (len(rows), len(lb.p.RULES))) and
               np.array_equal((modes == ALL).all(1),
                              np.logical_and.reduce([panels[d]['flags']['stable'] for d in DS])) and
               np.array_equal(modes[:, 0] == ALL,
                              np.logical_and.reduce([panels[d]['flags']['raw'] for d in DS])),
               '12 readings and signed decisions')
    structure_win = {k: np.logical_and.reduce([panels[d]['structure'][k]['point'] for d in DS])
                     for k in STRUCTURE}
    simple_best = np.column_stack([
        np.max(np.column_stack([rates[compare[key], j] for key in SIMPLE]), axis=1)
        for j in range(len(DS))
    ])
    for i, row in enumerate(rows):
        info = dict(row, route_owner=rows[routes[i]]['case'], replicates=REPS,
                    min_wins24=minimum[i], min_rate24=minimum[i] / REPS,
                    all_strict_majority=int(minimum[i] > REPS / 2),
                    weakest='|'.join(d for j, d in enumerate(DS) if rates[i, j] == minimum[i]),
                    readings_pass=int((modes[i] == ALL).sum()),
                    all_readings=int((modes[i] == ALL).all()),
                    **{key: int(all(panels[d]['flags'][key][i] for d in DS)) for key in FLAGS},
                    **{f'{rule}_bits': f'{mask:06x}' for rule, mask in zip(lb.p.RULES, modes[i], strict=True)})
        for j, d in enumerate(DS):
            data = panels[d]
            info.update({
                d + '_score_slot': data['slots'][i], d + '_score_owner': data['names'][i],
                d + '_route_owner': rows[data['routes'][i]]['case'],
                d + '_wins24': rates[i, j], d + '_rate24': rates[i, j] / REPS,
                d + '_best_simpler_wins24': simple_best[i, j],
                d + '_all_simpler_direct_wins': data['structure']['all_simpler'][i],
                **{d + '_' + name: data['points'][i, m] for m, name in enumerate(QUALITY)},
            })
        info.update(all_simpler_point_win=int(all(structure_win[k][i] for k in SIMPLE)),
                    retention_above_all_simpler=int((rates[i] > simple_best[i]).all()),
                    **{f'{k}_point_win_all': int(structure_win[k][i]) for k in STRUCTURE},
                    **{f'{k}_min_direct_wins': min(panels[d]['structure'][k]['wins'][i] for d in DS)
                       for k in STRUCTURE})
        yield info


def historical_rows(overview, matched, earlier, panels):
    for i, old in zip(matched, earlier, strict=True):
        new = overview[i]
        fields = dict(raw=new['raw'], stable=new['stable'], spare=new['spare'], iso=new['iso'],
                      omit=new['omit'], full=new['full'], smallest24=new['min_wins24'],
                      every_majority=new['all_strict_majority'])
        for d in DS:
            p = panels[d]
            fields.update({d + '_' + name: new[d + '_' + name] for name in POINTS})
            fields.update({d + '_' + name: p['flags'][name][i] for name in FLAGS})
            fields.update({d + '_' + name: p['aux'][name][i] for name in ('AP192', 'best21', 'best24')})
        for k, new_v in fields.items():
            lb.require(np.isclose(new_v, float(old[k]), atol=TOL, rtol=0), f'P29b summary {new["case"]} {k}')
        yield dict(case=new['case'], cell=new['cell'], pattern=new['pattern'],
                   historical_score_slot=int(old['column']),
                   **{d + '_score_slot': new[d + '_score_slot'] for d in DS}, **fields)


def main_group_rows(rows, pairs, panels):
    for indices in pairs:
        candidate = rows[indices[0]]
        for j, key in enumerate(effects.ALTS):
            alternative = rows[indices[j + 1]]
            m = panels[M]['effects'][candidate['case'], key]
            k = panels[K]['effects'][candidate['case'], key]
            v = panels[V]['aux']['best24']
            out = dict(case=candidate['case'], alternative=alternative['case'],
                       cell=candidate['cell'], background=candidate['background'], common=candidate['common'],
                       reference=key, candidate_U=candidate['upper'], alternative_U=alternative['upper'],
                       candidate_actions=candidate['actions'], alternative_actions=alternative['actions'],
                       alternative_U_equals_B=int(alternative['upper'] == alternative['other']),
                       MVTec_raw_micro_delta=m['raw_micro_both'], MVTec_raw_fp_delta=m['raw_fp_both'],
                       MVTec_rounded_micro_delta=m['rounded_micro_both'], MVTec_rounded_fp_delta=m['rounded_fp_both'],
                       MVTec_raw_no_screw_micro_delta=m['raw_no_screw'],
                       MVTec_rounded_no_screw_micro_delta=m['rounded_no_screw'],
                       VisA_candidate_wins24=v[indices[0]], VisA_alternative_wins24=v[indices[j + 1]],
                       VisA_wins24_delta=v[indices[0]] - v[indices[j + 1]],
                       KSDD2_raw_ap_delta=k['ap_delta'])
            checks = dict(MVTec_raw_micro_more=m['raw_micro_both'] > 0,
                          MVTec_raw_fp_nonincrease=m['raw_fp_both'] <= 0,
                          MVTec_rounded_micro_more=m['rounded_micro_both'] > 0,
                          MVTec_rounded_fp_nonincrease=m['rounded_fp_both'] <= 0,
                          MVTec_raw_no_screw_more=m['raw_no_screw'] > 0,
                          MVTec_rounded_no_screw_more=m['rounded_no_screw'] > 0,
                          VisA_retention_nondecrease=out['VisA_wins24_delta'] >= 0,
                          KSDD2_raw_ap_nondecrease=k['ap_delta'] >= -TOL)
            out.update({name: int(value) for name, value in checks.items()})
            out.update(MVTec_both_improve=m['raw_improve'] * m['rounded_improve'],
                       MVTec_both_no_screw_more=int(m['raw_no_screw'] > 0 and m['rounded_no_screw'] > 0),
                       joint_pass=int(all(checks.values())))
            yield out


def summaries(main):
    slices = defaultdict(list)
    for row in main:
        ref, cell, bg = (row[k] for k in ('reference', 'cell', 'background'))
        group = 'common' if row['common'] == '1' else 'mixed'
        keys = [('all', 'all'), (group, 'all'), (group, cell)]
        if group == 'common':
            keys.extend((('common_' + bg, 'all'), ('common_' + bg, cell)))
        for setup, gate in keys:
            slices[ref, setup, gate].append(row)
    for (ref, setup, cell), records in slices.items():
        flags = [k for k in records[0] if k.endswith(('_more', '_improve', '_nonincrease',
                                                     '_nondecrease', '_pass', '_equals_B'))]
        yield dict(reference=ref, background=setup, cell=cell, pairs=len(records),
                   **{name: sum(row[name] for row in records) for name in flags})


def overview_summary(overview):
    groups = defaultdict(list)
    for row in overview:
        groups['all', 'all'].append(row)
        groups['cell', row['cell']].append(row)
        groups['distinct_actions', row['actions']].append(row)
        groups['lambda_pattern', row['pattern']].append(row)
        groups['background', 'common' if row['common'] == '1' else 'mixed'].append(row)
    for (group, key), records in groups.items():
        best = max(r['min_wins24'] for r in records)
        leaders = [r['case'] for r in records if r['min_wins24'] == best]
        yield dict(group=group, key=key, cases=len(records),
                   route_assignments=len({r['route_owner'] for r in records}),
                   raw=sum(r['raw'] for r in records), all_readings=sum(r['all_readings'] for r in records),
                   full=sum(r['full'] for r in records),
                   max_min_wins24=best, median_min_wins24=np.median([r['min_wins24'] for r in records]),
                   majority=sum(r['all_strict_majority'] for r in records),
                   first_max_min=leaders[0], max_min_ties=len(leaders),
                   all_simpler_point_win=sum(r['all_simpler_point_win'] for r in records),
                   retention_above_all_simpler=sum(r['retention_above_all_simpler'] for r in records))


def run(verify):
    lb.require(os.environ['CUDA_VISIBLE_DEVICES'] == '', 'CPU statistics only')
    stamp = lb.check()
    inputs = snapshot()
    code = {name: lb.hashfile(lb.HERE / name) for name in FILES}
    rows, bank, matched, earlier, pairs, signed = inventories(stamp)
    routes = route_owners(rows, bank['branches'])
    compare = structure(rows)
    tables = Tables(lb.OUT / 'statistics', verify)
    factor_summary = []
    panels = {}
    for d in DS:
        panels[d] = panel(d, stamp, rows, bank, matched, pairs, signed, compare, tables, factor_summary)
    overview = list(overview_rows(rows, panels, routes, compare))
    main = list(main_group_rows(rows, pairs, panels))
    factor_merged = []
    tables.add('overview', overview, chunk=1600)
    tables.add('overview_summary', overview_summary(overview))
    tables.add('historical', historical_rows(overview, matched, earlier, panels))
    tables.add('main', main)
    tables.add('main_summary', summaries(main))
    tables.add('substitutions', factor_joint(rows, panels, factor_merged), chunk=5000)
    tables.add('substitution_summary', factor_summary)
    tables.add('substitution_joint_summary', factor_merged)
    lb.require(lb.check() == stamp and snapshot() == inputs and
               code == {name: lb.hashfile(lb.HERE / name) for name in FILES},
               'inputs changed during statistics')
    receipt = dict(stamp=stamp, inputs=inputs, code=code, tables=tables.proofs, reps=REPS,
                   reading_order=list(lb.p.RULES), reference_bit_order=list(REF),
                   datasets=list(DS), metrics=list(lb.METRICS), structural_comparisons=list(STRUCTURE),
                   delta='candidate minus alternative',
                   factor_intervals='percentiles of the mean across fixed contexts on each paired draw',
                   point_structure_tolerance=TOL, main_ap_nondecrease_tolerance=TOL,
                   paired_auroc_tolerance=TOL)
    path = lb.ROOT / 'statistics' / 'accepted.json'
    if not verify:
        path.parent.mkdir(parents=True, exist_ok=True)
    lb.s.rs.fixed(path, receipt, verify)
    print('Accepted', verify, stamp, len(overview), len(main), len(tables.proofs), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    lb.install()
    run(args.verify)
