"""Exercise the full P8 inventories with synthetic draws and no file writes."""

from contextlib import redirect_stdout
import io
from itertools import product
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

import publish_scales as p


REPS = 7


def synthetic(ds, categories):
    rng = np.random.default_rng(60)
    a = p.a
    cases = {}
    for phase, n in (('cal', 24), ('test', 32)):
        samples = []
        for category, i in product(categories, range(n)):
            key = f'{phase}-{category}-{i:03}'
            gold = phase == 'test' and i % 4 in (2, 3)
            samples.append(dict(id=key, category=category, group_id=key, gold=gold,
                                micro=gold and i % 4 == 2))
        raw = rng.normal(size=(len(samples), len(a.ext.COMBINED)))
        gates = rng.integers(0, 2, size=(len(samples), 2))
        scores = a.gather(raw, a.decisions(gates))
        cases[phase] = p.rs._prepare(ds, phase, samples, scores, a.ARMS, None)
    cal, test = cases['cal'], cases['test']
    cuts = p.rs.calibrate(ds, cal.samples, cal.scores, arm_ids=a.ARMS)
    draws, points = p.rs.evaluate(cal, test, cuts.cuts, 0, len(a.ARMS), REPS)
    est = dict(zip(p.rs.METRICS, draws, strict=True))
    by_product = dict(zip(p.rs.RAW, points.swapaxes(0, 1), strict=True))
    raw = p.rs.tables(ds, a.ARMS, test.samples, test.scores, cuts, est, by_product, categories)
    raw.update(p.assess.sensitivity(ds, est, by_product, categories))
    raw.update(p.assess.switches(ds, test.samples, test.scores, est, by_product, categories, cuts, raw['quality']))
    raw['intervals'] = list(p.rs.comparisons(ds, a.ARMS, est, p.assess.families()))
    expected = p.expected_keys(categories)
    accepted = {}
    for name, keys in p.SPECS.items():
        payload = p.tabulate(raw.pop(name))
        sig = dict(rows=len(expected[name]), bytes=len(payload), sha256=p.sha(payload))
        path = Mock()
        path.read_bytes.return_value = payload
        accepted[name] = p.signed_csv(path, sig, keys, expected[name], ds)
    conditions = [dict(dataset=ds, phase=phase, category=cat, images=str(n), risk_high='2',
                       spread_high='3', both='1') for phase, n in (('cal', 24), ('test', 32)) for cat in categories]
    return SimpleNamespace(ds=ds, tables=accepted, conditions=conditions, cuts=cuts,
                           sources=[dict(dataset=ds)], receipts=[dict(dataset=ds)])


class PublishScaleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.one = synthetic('KSDD2', ['surface'])
        cls.two = synthetic('VisA', ['example_a', 'example_b'])
        with patch.object(p.rs, 'REPS', REPS):
            cls.views = {s.ds: p.dataset_tables(s) for s in (cls.one, cls.two)}

    def test_complete_axis_and_switch_inventories(self):
        tables = self.views['KSDD2']
        self.assertEqual(len(tables['quality']), 2575)
        self.assertEqual(len(tables['axis_ranges']), 195 * 6)
        self.assertEqual(sum(r['primary'] for r in tables['axis_ranges']), 18 * 6)
        self.assertEqual(len(tables['axis_levels']), 578 * 6)
        self.assertEqual(sum(r['primary'] for r in tables['axis_levels']), 128 * 6)
        self.assertEqual(len(tables['switches']), 2356)
        self.assertEqual(len(tables['endpoint_comparisons']), 4712)
        self.assertEqual(len(tables['reference_comparisons']), 2356 * 4)
        self.assertEqual(len(tables['switch_families']), 6 * 6)
        self.assertEqual(sum(bool(r['p4_arm']) for r in tables['switches']), 34)
        self.assertTrue(all(not r['p4_arm'] or r['gate'] == 'risk' for r in tables['switches']))
        self.assertTrue(all(len(p.tabulate(rows)) < p.MAX_BYTES for rows in tables.values()))
        for family in tables['switch_families']:
            self.assertEqual(int(family['family_size']), 2356)
            self.assertEqual(int(family['joint_valid']), REPS)
            for columns in (('point_positive', 'point_negative', 'point_zero'),
                            ('joint_positive', 'joint_negative', 'joint_includes_zero')):
                self.assertEqual(sum(family[k] for k in columns), 2356)
        conditions = p.keyed(tables['conditions'], 'phase', 'category')
        for switch in tables['switches']:
            gate = switch['gate']
            test = conditions['test', 'surface']
            self.assertEqual(switch['n_high'], int(test[f'{gate}_high']))
            self.assertEqual(switch['n_high'] + switch['n_low'], int(test['images']))

    def test_near_peaks_and_heldout_product_scores(self):
        single = self.views['KSDD2']
        multiple = self.views['VisA']
        self.assertTrue(all(not r['selected_without_product'] for r in single['axis_products']))
        self.assertEqual(len(multiple['axis_products']), 195 * 2 * 2)
        self.assertTrue(all(r['selected_without_product'] != '' for r in multiple['axis_products']))
        ranges = p.keyed(multiple['axis_ranges'], 'axis', 'metric')
        levels = p.keyed(multiple['axis_levels'], 'axis', 'metric', 'value')
        for row in multiple['axis_products']:
            axes = ranges[row['axis'], row['metric']]
            self.assertEqual(row['global_level'], axes['best_level'])
            for field, width in p.NEAR_FIELDS.items():
                values = axes[field + '_levels'].split('|')
                self.assertEqual(len(values), int(axes[field]))
                self.assertTrue(all(float(levels[row['axis'], row['metric'], v]['regret']) <= width + 1.e-14
                                    for v in values))

    def test_endpoint_transfer_and_nonendpoint_controls(self):
        tables = self.views['KSDD2']
        quality = p.keyed(tables['quality'], 'arm')
        for row in tables['endpoint_comparisons']:
            rule = p.a.SWITCHES[row['arm']]
            ref = rule[row['side'] + '_arm']
            self.assertEqual(row['reference'], ref)
            for subset, metric in p.SUBSETS.items():
                self.assertEqual(row[subset + '_net'], row[subset + '_plus'] - row[subset + '_minus'])
                self.assertEqual(row[subset + '_net'], float(quality[row['arm']][metric]) - float(quality[ref][metric]))
        for row in tables['reference_comparisons']:
            self.assertIn(row['reference'], p.CONTROLS)
            self.assertEqual(row['reference'], row['group'])

    def test_csv_authenticates_bytes_rows_and_identifiers(self):
        payload = b'dataset,arm,x\nKSDD2,a,2\nKSDD2,b,3\n'
        sig = dict(rows=2, bytes=len(payload), sha256=p.sha(payload))
        path = Mock()
        path.read_bytes.return_value = payload
        self.assertEqual(set(p.signed_csv(path, sig, ('arm',), {'a', 'b'}, 'KSDD2')), {'a', 'b'})
        for old, new, message in ((b',3', b',4', 'SHA-256'), (b',b,', b',a,', 'duplicate')):
            with self.subTest(message=message):
                payload_bad = payload.replace(old, new)
                path.read_bytes.return_value = payload_bad
                changed = dict(sig, sha256=p.sha(payload_bad)) if message == 'duplicate' else sig
                with self.assertRaisesRegex(ValueError, message):
                    p.signed_csv(path, changed, ('arm',), {'a', 'b'}, 'KSDD2')
        path.read_bytes.return_value = payload
        with self.assertRaisesRegex(ValueError, 'inventory'):
            p.signed_csv(path, sig, ('arm',), {'a', 'c'}, 'KSDD2')

    def test_bad_pair_reference_or_bounds_are_rejected(self):
        raw = self.one.tables
        arm = p.a.PATHS[0]
        metric = 'auroc'
        row = raw['intervals']['low', arm, metric]
        ref = p.a.SWITCHES[arm]['low_arm']
        quality = raw['quality']
        with patch.object(p.rs, 'REPS', REPS):
            p.interval_values(row, ref, quality[arm], quality[ref])
            for change in (dict(reference='AN16'), dict(joint_low='999'), dict(joint_valid='1')):
                with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'invalid family interval'):
                    p.interval_values(dict(row, **change), ref, quality[arm], quality[ref])

    def test_draw_receipt_binds_registration_and_batch_bytes(self):
        fixture = self.one
        folder = p.ROOT / '.tmp/e006/runs/synthetic-draw'
        cal = folder.parent / 'synthetic-cal/accepted.json'
        test = folder.parent / 'synthetic-test/accepted.json'
        config = folder / 'config.json'
        accept = folder / 'accepted.json'
        batch = folder / 'batches/00000/accepted.json'
        version = dict(stamp='synthetic', dataset=fixture.ds)
        begin, end = 0, len(p.a.ARMS)
        arrays = {'draws': 'draw-arr', 'summary': 'product-arr'}
        cfg = dict(run=folder.name, plan=p.PLAN, tag=p.assess.NAME + fixture.ds,
                   parents=[cal.parent.name, test.parent.name],
                   scope=dict(design=version, coordinator='coordinator-hash'))
        rec = dict(run=folder.name, registered='config-hash', config=version, categories=['surface'],
                   inputs=fixture.cuts.input_sha256, thresholds=fixture.cuts.digest, batches={'0': 'batch-hash'})
        child = dict(key=p.digest([p.digest(version), begin, end, *p.a.ARMS]),
                     shape=[len(p.METRICS), p.rs.REPS + 1, end], arrays=arrays)
        json_files = {config: cfg, accept: rec, batch: child}
        hashes = {config: 'config-hash', batch: 'batch-hash', p.COORDINATOR: 'coordinator-hash',
                  **{batch.with_name(k + '.npy'): v for k, v in arrays.items()}}
        protocol = SimpleNamespace(stamp='synthetic')
        with patch.object(p, 'run_dir', return_value=folder), patch.object(p, 'load', side_effect=json_files.__getitem__), \
             patch.object(p, 'cohort', return_value=({'surface': []}, [])), \
             patch.object(p, 'hashfile', side_effect=hashes.__getitem__), \
             patch.object(p.rs, 'versioned', return_value=version), \
             patch.object(p.rs, 'pieces', return_value=((begin, end),)):
            self.assertEqual(p.draw_receipt(fixture.ds, protocol, cal, test, fixture.cuts), (accept, rec))
            hashes[batch.with_name('summary.npy')] = 'tampered'
            with self.assertRaisesRegex(ValueError, 'changed draw batch'):
                p.draw_receipt(fixture.ds, protocol, cal, test, fixture.cuts)

    def test_report_binds_to_draws_and_accepted_thresholds(self):
        fixture = self.one
        work = p.ROOT / '.tmp/e006/runs'
        cal = work / 'synthetic-cal/accepted.json'
        test = work / 'synthetic-test/accepted.json'
        draw = work / 'synthetic-draw/accepted.json'
        report = draw.parent / 'report/accepted.json'
        gate = work / 'synthetic-gate/accepted.json'
        cal_rec = dict(cuts='cut-hash', thresholds=len(fixture.cuts.rows), rows=24, sealed=10)
        test_rec = dict(cuts='cut-hash', rows=32, sealed=12)
        gate_rec = dict(table=dict(rows=2, bytes=10, sha256='gate-table-hash'))
        signatures, payloads = {}, {}
        for name, keyed in fixture.tables.items():
            path = report.with_name(name + '.csv')
            payload = p.tabulate(list(keyed.values()))
            payloads[path] = payload
            signatures[name] = dict(rows=len(keyed), bytes=len(payload), sha256=p.sha(payload))
        report_rec = dict(stamp='synthetic', source='draw-hash', sealed=14, files=signatures)
        protocol = SimpleNamespace(stamp='synthetic', dev=(work / 'synthetic-dev/accepted.json', {'sealed': 8}),
                                   gate=gate_rec, gate_path=gate, gate_hash='gate-hash',
                                   conditions={(r['dataset'], r['phase'], r['category']): r
                                               for r in fixture.conditions},
                                   stage=Mock(side_effect=[(cal, cal_rec, {'created': 9}),
                                                           (test, test_rec, {'created': 11})] * 2))
        hashes = {draw: 'draw-hash', cal.with_name('cuts.json'): 'cut-hash', gate: 'gate-hash'}
        with patch.object(p, 'draw_receipt', return_value=(draw, {'sealed': 13})), \
             patch.object(p, 'load', return_value=report_rec), \
             patch.object(p, 'hashfile', side_effect=lambda path: hashes.get(path, 'synthetic-hash')), \
             patch.object(p, 'read_calibration', return_value=fixture.cuts), \
             patch.object(p, 'cohort', return_value=({'surface': []}, [])), \
             patch.object(Path, 'read_bytes', autospec=True, side_effect=payloads.__getitem__):
            source = p.Evidence(fixture.ds, protocol)
            self.assertEqual(source.tables, fixture.tables)
            self.assertEqual(len(source.sources), len(signatures) + 1)
            self.assertTrue(all(row['path'].startswith('.tmp/e006') for row in source.receipts))
            report_rec['source'] = 'different-draw'
            with self.assertRaisesRegex(ValueError, 'unbound report receipt'):
                p.Evidence(fixture.ds, protocol)

    def test_cross_dataset_summary_and_destination(self):
        relabeled = {k: [dict(row, dataset='MVTec') for row in rows] for k, rows in self.views['VisA'].items()}
        data = dict(self.views, MVTec=relabeled)
        combined = p.cross_tables(data)
        self.assertEqual(len(combined['cross_axes']), 195 * 6)
        self.assertEqual(len(combined['cross_switches']), 2356)
        self.assertEqual(len(combined['cross_families']), 3 * 6 * 6)
        self.assertEqual({r['dataset'] for r in combined['cross_families']}, set(p.DS))
        all_switches = next(r for r in combined['cross_summary'] if r['axis'] == r['gate'] == 'all')
        for k in ('strict_both', 'strict_AP192'):
            self.assertEqual(sum(all_switches[f'{k}_{n}_datasets_n'] for n in range(4)), 2356)
        with patch.dict(p.os.environ, {'CUDA_VISIBLE_DEVICES': ''}), patch.object(p, 'Protocol'), \
             patch.object(p, 'Evidence', side_effect=lambda ds, _: ds), \
             patch.object(p, 'dataset_tables', side_effect=data.__getitem__), \
             patch.object(p, 'write_tables') as write:
            p.publish(('VisA',), True)
            files, verify = write.call_args.args
            self.assertTrue(verify)
            self.assertIn(p.OUT / 'VisA' / 'axis_ranges.csv', files)
            self.assertNotIn(p.OUT / 'KSDD2' / 'axis_ranges.csv', files)
            self.assertNotIn(p.OUT / 'cross_summary.csv', files)
            p.publish(p.DS, True)
            files, verify = write.call_args.args
            self.assertIn(p.OUT / 'cross_summary.csv', files)

    def test_verify_rejects_mismatch_without_creating_files(self):
        table = [{'field': 'value'}]
        path = p.OUT / 'synthetic.csv'
        expected = p.sha(p.tabulate(table))
        with patch.object(Path, 'is_file', return_value=True), patch.object(p, 'hashfile', return_value=expected), \
             patch.object(Path, 'mkdir') as mkdir, patch.object(p, 'NamedTemporaryFile') as temp, \
             redirect_stdout(io.StringIO()) as stream:
            p.write_tables({path: table}, True)
            self.assertIn(expected, stream.getvalue())
            mkdir.assert_not_called()
            temp.assert_not_called()
        with patch.object(Path, 'is_file', return_value=False), patch.object(p, 'NamedTemporaryFile') as temp:
            with self.assertRaisesRegex(ValueError, 'missing or changed'):
                p.write_tables({path: table}, True)
            temp.assert_not_called()


if __name__ == '__main__':
    unittest.main()
