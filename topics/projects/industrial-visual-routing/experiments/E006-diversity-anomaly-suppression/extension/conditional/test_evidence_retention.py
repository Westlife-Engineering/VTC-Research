"""Synthetic coverage and alarm-transition checks across the complete P4 inventory."""

import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import evidence_retention as retention
import grid as g


ARM = {a: i for i, a in enumerate(g.ARMS)}


def synthetic():
    categories = ['one'] * 4 + ['two'] * 5
    query = [dict(id=str(i), category=c, gold=(i != 6), micro=(i != 6),
                  target=([0, 1, 2], [1., 2., 7.]))
             for i, c in enumerate(categories)]
    gate = np.array([[int(i < 6), *np.roll(g.risk.COLUMNS[:4], i % 4)]
                     for i in range(len(query))], dtype=np.int16)
    physical = np.zeros((len(query), len(g.COMBINED)), dtype=np.float64)
    physical[:, g.COMBINED.index('ST')] = [1, 1, 1, 0, 0, 0, 0, .5, .5]
    physical[:, g.COMBINED.index(g.AP)] = [0, 0, 0, 1, 1, 1, 0, .5, .5]
    for i, row in enumerate(physical):
        for j in g.risk.COLUMNS:
            if g.COMBINED[j] not in ('ST', g.AP):
                row[j] = ((i + j) % 4) / 4
    scores = g.gather(physical, gate)
    cuts = {c: dict.fromkeys(g.ARMS, .5) for c in set(categories)}
    cuts['two'][g.HIGH] = .1
    cuts['two'][g.LOW] = .2
    switch = g.NAMES[g.AP, 'ST']
    cuts['two'][switch] = .4
    orders = np.empty((len(query), len(retention.TRACE_ARMS), 192), dtype=np.int16)
    for i in range(len(query)):
        for j, arm in enumerate(retention.TRACE_ARMS):
            if arm == g.AP:
                cells = [2] if i in (0, 1, 3, 4, 7) else [2, 1, 0]
            elif arm == 'ST':
                cells = [[0, 1, 2], [2], [2], [0, 1, 2], [2], [2], [], [], []][i]
            else:
                cells = list(range((i + j) % 4))
            order = np.arange(200, 392)
            order[[11, 55, 120][:len(cells)]] = cells
            orders[i, j] = order
    return query, scores, cuts, gate, orders


def explicit_arm(i, arm, gate):
    if arm in g.PROBES:
        arm = g.PROBES[arm]['high' if gate[i, 0] else 'low']
    which = {g.LOW: 1, g.HIGH: 2, g.P2: 3, g.P3: 4}
    return g.COMBINED[gate[i, which[arm]]] if arm in which else arm


def explicit(ds, arm, query, scores, cuts, gate, orders, reference=None):
    """Simple per-image Python reference, independent of rank and column gathers."""
    results = dict(dataset=ds, arm=arm, micro=0, micro_tp=0, retained_but_missed=0)
    changes = dict(gain=0, loss=0, gain_more=0, gain_same=0, gain_less=0,
                   loss_more=0, loss_same=0, loss_less=0,
                   gain_reference_full_missed=0, loss_retained_but_missed=0)
    for n in (32, 64, 192):
        results.update({f'hit_{n}': 0, f'all_cells_{n}': 0, f'mean_area_{n}': 0.})
    for i, row in enumerate(query):
        if not row['micro']:
            continue
        results['micro'] += 1
        alarm = scores[i, ARM[arm]] > cuts[row['category']][arm]
        results['micro_tp'] += int(alarm)
        ids, mass = row['target']
        weights = dict(zip(ids, mass))
        order = orders[i, retention.TRACE_ARMS.index(explicit_arm(i, arm, gate))]
        for n in (32, 64, 192):
            selected = set(order[:n]) & weights.keys()
            retained = sum(weights[t] for t in selected)
            results[f'hit_{n}'] += int(bool(selected))
            results[f'all_cells_{n}'] += int(len(selected) == len(ids))
            results[f'mean_area_{n}'] += retained / sum(mass)
        results['retained_but_missed'] += int(len(selected) == len(ids) and not alarm)
        if reference is not None:
            baseline = scores[i, ARM[reference]] > cuts[row['category']][reference]
            original = orders[i, retention.TRACE_ARMS.index(explicit_arm(i, reference, gate))]
            original_ids = set(original) & weights.keys()
            previous = sum(weights[t] for t in original_ids)
            if alarm != baseline:
                event = 'gain' if alarm else 'loss'
                delta = 'more' if retained > previous else 'less' if retained < previous else 'same'
                changes[event] += 1
                changes[f'{event}_{delta}'] += 1
                changes['gain_reference_full_missed'] += int(alarm and len(original_ids) == len(ids))
                changes['loss_retained_but_missed'] += int(not alarm and len(selected) == len(ids))
    for n in (32, 64, 192):
        results[f'mean_area_{n}'] /= results['micro']
    return results, changes


class EvidenceRetentionTest(unittest.TestCase):
    def test_prefix_transfer_and_all_comparators(self):
        query, scores, cuts, gate, orders = data = synthetic()
        tables = retention.analyze('toy', query, scores, cuts, gate,
                                   (order for s, order in zip(query, orders) if s['micro']))
        json.dumps(tables, allow_nan=False)
        prefix = {r['arm']: r for r in tables['retention_prefix']}
        self.assertEqual(tuple(prefix), tuple(a for a in g.ARMS if a not in retention.EXCLUDED))
        self.assertEqual(len(prefix), 9084)
        transfers = {(r['arm'], r['comparator']): r for r in tables['retention_transfers']}
        self.assertEqual(len(transfers), 9084 + 2 * 8864)
        switch = g.NAMES[g.AP, 'ST']
        names = [g.AP, 'ST', g.P2, g.P3, g.LOW, g.HIGH, 'DINO192', switch,
                 g.NAMES[g.LOW, g.HIGH], g.NAMES[g.GRID[-1], g.GRID[0]]]
        for name in names:
            expected, _ = explicit('toy', name, *data)
            actual = prefix[name]
            for key, value in expected.items():
                if key.startswith('mean_area'):
                    self.assertAlmostEqual(actual[key], value)
                else:
                    self.assertEqual(actual[key], value, (name, key))
            refs = {'AP192': g.AP}
            if name in g.PROBES:
                refs.update({k: g.PROBES[name][k] for k in ('low', 'high')})
            for role, ref in refs.items():
                actual = transfers[name, role]
                self.assertEqual(actual['reference'], ref)
                _, expected = explicit('toy', name, *data, reference=ref)
                for key, value in expected.items():
                    self.assertEqual(actual[key], value, (name, role, key))
        got = transfers[switch, 'AP192']
        self.assertEqual([got[k] for k in ('gain_more', 'gain_same', 'gain_less')], [1, 3, 1])
        self.assertEqual([got[k] for k in ('loss_more', 'loss_same', 'loss_less')], [1, 1, 1])
        self.assertEqual(got['loss_retained_but_missed'], 1)
        self.assertEqual(got['gain_reference_full_missed'], 2)

    def test_read_only_receipt_adapter(self):
        import cache_maps
        import contract6
        import prepare
        import stages
        import statistics6

        query, scores, cuts, gate, orders = synthetic()
        for row in query:
            row.update(source='toy', split='test', sha256='image-' + row['id'], group_id=row['id'])
        physical = {a: i for i, a in enumerate(retention.TRACE_ARMS)}
        old = orders[:, [physical[a] for a in cache_maps.ORDERS]]
        rows = {}
        for i, row in enumerate(query):
            if row['micro']:
                output = {a: dict(s=float(scores[i, ARM[a]]),
                                  selection_order=orders[i, physical[a]].tolist()) for a in g.ADDED}
                rows[row['id']] = dict(row, image=row['sha256'], phase='test', outputs=output)
        protocol = dict(parent='extension-stamp')
        stamp = retention.digest(protocol)
        cal_receipt = dict(stamp=stamp, cuts='cut-sha', calibration_sha256='cal-digest')
        cal = SimpleNamespace(arm_ids=g.ARMS, dataset='toy', digest='cal-digest', cuts=cuts)
        cal_dir = Path(prepare.tag('cal', 'toy'))
        test_dir = Path(prepare.tag('test', 'toy'))
        receipts = {cal_dir / 'accepted.json': cal_receipt, test_dir / 'accepted.json': cal_receipt,
                    prepare.LOCK: dict(stamp=stamp, spec=protocol)}
        expected = retention.analyze('toy', query, scores, cuts, gate,
                                     (order for s, order in zip(query, orders) if s['micro']))
        with (patch.object(retention, 'run_dir', Path),
              patch.object(retention, 'load', side_effect=receipts.__getitem__),
              patch.object(retention, 'hashfile', return_value='cut-sha'),
              patch.object(prepare, 'get', return_value=(query, scores)) as accepted,
              patch.object(prepare, 'state', return_value=gate),
              patch.object(cache_maps, 'open_column', return_value=old),
              patch.object(statistics6, 'read_calibration', return_value=cal),
              patch.object(stages, 'read_index', return_value={k: k for k in rows}) as ext,
              patch.object(contract6, 'read_row', side_effect=rows.__getitem__) as read):
            actual = retention.analyze_accepted('toy', stamp)
        self.assertEqual(expected, actual)
        accepted.assert_called_once_with('test', 'toy', stamp)
        ext.assert_called_once_with('test', 'toy', protocol['parent'])
        self.assertEqual([call.args[0] for call in read.call_args_list], list(rows))

    def test_empty_micro_and_bad_inputs(self):
        query, scores, cuts, gate, orders = synthetic()
        no_micro = [dict(s, micro=False) for s in query]
        tables = retention.analyze('toy', no_micro, scores, cuts, gate, [])
        self.assertIsNone(tables['retention_prefix'][0]['mean_area_192'])
        self.assertEqual(tables['retention_prefix'][0]['retained_but_missed'], 0)
        self.assertEqual(tables['retention_transfers'][-1]['loss_more'], 0)
        filtered = orders[[i for i, s in enumerate(query) if s['micro']]]
        bad = filtered.copy()
        bad[-1, 0, -1] = bad[-1, 0, 0]
        with self.assertRaisesRegex(ValueError, 'repeated cell'):
            retention.analyze('toy', query, scores, cuts, gate, bad)
        with self.assertRaises(ValueError):
            retention.analyze('toy', query, scores, cuts, gate, filtered[1:])
        corrupt = scores.copy()
        corrupt[0, ARM[g.NAMES[g.AP, 'ST']]] += .25
        with self.assertRaisesRegex(ValueError, 'score projection'):
            retention.analyze('toy', query, corrupt, cuts, gate, filtered)


if __name__ == '__main__':
    unittest.main()
