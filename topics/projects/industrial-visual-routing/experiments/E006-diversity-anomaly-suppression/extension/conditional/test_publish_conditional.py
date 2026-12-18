"""Exercise P4 publication at full column width with synthetic receipt chains."""
from contextlib import ExitStack, redirect_stdout
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from analysis6 import checked_csv, keyed, tabulate
from common6 import DS, digest, hashfile, keyset, sha
import publish_conditional as pub
import effects
import evidence_retention as retention
import grid as g
import prepare
import resample
import retention_run
from statistics6 import _prepare, calibrate, write_calibration
from test_conditional import example


DATASET = 'KSDD2'
REPS = 9


def store(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(data, sort_keys=True), encoding='utf-8')
    return hashfile(path)


def samples(phase, size):
    return [dict(id=f'{phase}-{i:02d}', group_id=f'{phase}-group-{i}', source=DATASET, split=phase,
                 category='one' if i < size // 2 else 'two',
                 gold=phase == 'test' and i % 2 == 1,
                 micro=phase == 'test' and i % 4 == 1, texture='high' if i % 5 == 0 else 'low',
                 revision='fixture', sha256=f'row-{i}', pixel_sha=f'pixel-{i}',
                 target=([0, 11, 97], [1., 2., 7.]))
            for i in range(size)]


def fixtures(root, stack):
    data, state = example(64)
    c, q = samples('cal', 28), samples('test', 36)
    gate = state[len(c):].copy()
    gate[:18, 1:3] = g.risk.COLUMNS[:2]
    gate[18:, 1:3] = g.risk.COLUMNS[2:4]
    state[len(c):] = gate
    scores = g.gather(data, state)
    cal, test = (_prepare(DATASET, phase, rows, vals, g.ARMS, None) for phase, rows, vals in
                 (('cal', c, scores[:len(c)]), ('test', q, scores[len(c):])))
    cuts = calibrate(DATASET, c, cal.scores, arm_ids=g.ARMS)
    stats, products = resample.evaluate(cal, test, cuts.cuts, 0, len(g.ARMS), REPS)
    est = dict(zip(resample.METRICS, stats, strict=True))
    counts = dict(zip(resample.RAW, products.swapaxes(0, 1), strict=True))
    categories = sorted(test.products)
    quality, by_product = effects.observed(DATASET, q, test.scores, cuts, est, counts, categories)
    threshold_rows = cuts.rows
    partition = effects.partition(DATASET, q, test.scores, gate, est['auroc'][0])
    nonadditivity, nonadditive_families = effects.nonadditive(DATASET, est)
    analysis_tables = dict(quality=quality, by_product=by_product, thresholds=threshold_rows,
                           partition=partition, nonadditivity=nonadditivity,
                           nonadditive_families=nonadditive_families, contexts=effects.contexts(DATASET, est))
    analysis_tables.update(effects.differences(DATASET, est))
    # Two complete 192-cell traces with a deterministic assignment across arms and images.
    base = np.arange(192, dtype=np.int16)
    orders = np.stack([base if i % 2 else base + 57 for i in range(len(retention.TRACE_ARMS))])
    coverage_tables = retention.analyze(
        DATASET, q, test.scores, cuts.cuts, gate,
        (np.roll(orders, i % 3, axis=1) for i, row in enumerate(q) if row['micro']))

    lock = root / 'extension/conditional/protocol.json'
    retention_lock = lock.with_name('retention.json')
    for module in (pub, resample, retention_run):
        stack.enter_context(patch.object(module, 'run_dir', lambda tag: root / 'runs' / tag))
    for module in (prepare, resample):
        stack.enter_context(patch.object(module, 'LOCK', lock))
    stack.enter_context(patch.object(retention_run, 'LOCK', retention_lock))
    stack.enter_context(patch.object(g, 'RUN', lock.parent))
    stack.enter_context(patch.object(g, 'OUT', root / 'conditional/results'))
    stack.enter_context(patch.object(pub, 'R', root))
    stack.enter_context(patch.object(resample, 'REPS', REPS))
    for module in (prepare, pub):
        stack.enter_context(patch.object(module, 'cohort', lambda ds, phase: ({}, q if phase == 'test' else c)))

    frozen = dict(sources=prepare.inputs(), inventory=g.inventory(), seed=42, reps=2000)
    stamp = digest(frozen)
    store(lock, dict(spec=frozen, stamp=stamp))
    retention_spec = retention_run.guard()
    retention_stamp = digest(retention_spec)
    store(retention_lock, dict(spec=retention_spec, stamp=retention_stamp))

    test_run = pub.run_dir(prepare.tag('test', DATASET))
    cal_run = pub.run_dir(prepare.tag('cal', DATASET))
    cut_path = cal_run / 'cuts.json'
    cal_run.mkdir(parents=True)
    write_calibration(cut_path, cuts)
    cut_hash = hashfile(cut_path)
    gate_dir = lock.parent / 'risk' / test_run.name
    gate_dir.mkdir(parents=True)
    np.save(gate_dir / 'gate.npy', gate)
    gate_hash = hashfile(gate_dir / 'gate.npy')
    gate_receipt = store(gate_dir / 'gate.json', dict(stamp=stamp, order=keyset(q), hashes={'gate': gate_hash}))
    gate_bank = store(gate_dir.parent / 'complete.json', dict(stamp=stamp, files={test_run.name: gate_receipt}))
    cal_meta = dict(dataset=DATASET, stamp=stamp, phase='cal', arms=list(g.ARMS),
                    cuts=cut_hash, images=len(c), thresholds=len(threshold_rows))
    store(cal_run / 'accepted.json', cal_meta)
    test_meta = dict(dataset=DATASET, stamp=stamp, phase='test', arms=list(g.ARMS),
                     cuts=cut_hash, images=len(q), decisions=gate_bank, order=keyset(q))
    test_hash = store(test_run / 'accepted.json', test_meta)

    stat_run = pub.run_dir(resample.name(DATASET))
    tile_receipts = {}
    for start, end in resample.BATCHES:
        tile_receipts[str(start)] = store(
            stat_run / 'tiles' / str(start) / 'accepted.json',
            dict(stamp=stamp, start_column=start, end_column=end, labels=digest(list(g.ARMS[start:end])),
                 files=dict(draws='1' * 64, products='2' * 64)))
    stats_hash = store(
        stat_run / 'accepted.json',
        dict(spec=resample.sources(DATASET, stamp), run=stat_run.name, receipts=tile_receipts,
             categories=categories, columns=len(g.ARMS), slices=len(resample.BATCHES),
             order=digest(list(g.ARMS))))
    analysis_hash = store(
        stat_run / 'analysis/accepted.json',
        dict(stamp=stamp, statistics=stats_hash, files={
            k: checked_csv(stat_run / 'analysis' / (k + '.csv'), v) for k, v in analysis_tables.items()}))
    cover_dir = pub.run_dir(retention_run.tag(DATASET))
    store(cover_dir / 'accepted.json',
          dict(spec=dict(retention=retention_stamp, parent=stamp, analysis=analysis_hash, test=test_hash),
               tables={k: checked_csv(cover_dir / (k + '.csv'), v) for k, v in coverage_tables.items()}))
    return pub.Accepted(DATASET, pub.seal_stamp()), cal_meta, test_meta


class PublicationTest(unittest.TestCase):
    def test_signed_csv_rejects_size_schema_duplicates_and_wrong_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'record.csv'
            keys = ('arm',)
            fields = ('dataset', 'arm', 'v')
            expected = {'a', 'b'}
            good = b'dataset,arm,v\nKSDD2,a,1\nKSDD2,b,2\n'
            p.write_bytes(good)
            sig = dict(sha256=sha(good), bytes=len(good), rows=2)
            self.assertEqual(set(pub.signed_rows(p, sig, DATASET, fields, keys, expected)), expected)
            for raw, message in (
                (good.replace(b',v\n', b',w\n'), 'columns'),
                (good.replace(b',v\n', b',arm\n'), 'columns'),
                (good.replace(b',b,2', b',a,2'), 'duplicate'),
                (good.replace(b',b,2', b',x,2'), 'unexpected keys'),
                (good.replace(b',b,2', b',b,2,3'), 'malformed'),
                (good.replace(b'KSDD2,b,2', b'VisA,b,2'), 'foreign'),
            ):
                p.write_bytes(raw)
                with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                    pub.signed_rows(p, dict(sha256=sha(raw), bytes=len(raw), rows=2),
                                    DATASET, fields, keys, expected)
            p.write_bytes(good.replace(b',b,2', b',b,3'))
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                pub.signed_rows(p, sig, DATASET, fields, keys, expected)
            p.write_bytes(good + b'\n')
            with self.assertRaisesRegex(ValueError, 'signed bytes'):
                pub.signed_rows(p, dict(sig, sha256=hashfile(p)), DATASET, fields, keys, expected)

    def test_static_reference_rules_and_boundary_activation(self):
        scores = {a: dict(micro_tp=1, fp=2, tp=4, auroc=.6, ap=.5, micro_at_05=.2)
                  for a in g.HOST}
        old, new = 'ST', g.ADDED[0]
        scores[old].update(micro_tp=4, auroc=.8, ap=.7)
        scores[new].update(micro_tp=5, fp=3, auroc=.9, ap=.8)
        self.assertEqual(pub.static_refs('VisA', scores)[0], old)
        self.assertEqual(pub.static_refs('MVTec', scores)[0], old)
        self.assertEqual(pub.static_refs('KSDD2', scores)[0], new)
        self.assertEqual(dict((r['selection'], r['arm']) for r in pub.static_refs('VisA', scores)[1])['max_micro_tp'], new)
        p = next(v for v in g.PROBES.values() if v['changes'] == 'activation' and
                 g.COORD[v['low']][3] == 'off')
        low, high = p['low'], p['high']
        self.assertEqual(pub.factor_levels(low, high, 'activation')[0], 'off')
        self.assertIn('/', pub.factor_levels(low, high, 'activation')[1])
        margins = [r for r in pub.inventory() if r['family'] == 'external']
        self.assertEqual(len(margins), 854)
        self.assertTrue(all(r['n_changed'] is None for r in margins))

    def test_full_synthetic_publish_and_verify(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            source, _, test_meta = fixtures(root, stack)
            tables = pub.dataset_tables(source)
            expected = dict(comparison=9087, robustness=9087, endpoint_comparison=8864,
                            single_switches=738, nonadditivity=7272, external_switches=854,
                            partition=9087, contexts=3255, retention_prefix=9084, retention_transfers=26812,
                            product_comparison=446, risk_by_product=2, family_bands=35, source_tables=15)
            self.assertEqual({k: len(tables[k]) for k in expected}, expected)
            comparison = keyed(tables['comparison'], 'arm')
            endpoint = keyed(tables['endpoint_comparison'], 'arm')
            reference = comparison[g.AP]
            self.assertEqual(reference['AP192_micro_tp_delta'], 0)
            self.assertIsNone(reference['both_endpoints_strict'])
            self.assertTrue(all(row['family'] == 'witness' for a, row in comparison.items()
                                if a in (*g.SUPPORT, g.LOW, g.HIGH)))
            self.assertTrue(all(row['both_endpoints_strict'] == comparison[a]['both_endpoints_strict']
                                for a, row in endpoint.items()))
            self.assertTrue(all(row['low'] == g.PROBES[a]['low'] and row['high'] == g.PROBES[a]['high']
                                for a, row in endpoint.items()))
            self.assertTrue(all(sum(row['normal_' + side] + row['positive_' + side]
                                    for side in ('low', 'high')) == 18 for row in tables['risk_by_product']))
            _cross = pub.cross_tables({ds: comparison for ds in DS})
            self.assertEqual(len(_cross['cross_dataset']), 9087)
            by_arm = keyed(_cross['cross_dataset'], 'arm')
            self.assertIsNone(by_arm[g.AP]['both_endpoints_strict_datasets'])
            self.assertEqual(by_arm[g.AP]['AP192_ap_delta_positive_datasets'], 0)
            self.assertEqual(sum(by_arm[a]['AP192_ap_delta_positive_datasets'] == 3 for a in g.ARMS),
                             sum(float(r['AP192_ap_delta']) > 0 for r in comparison.values()))
            largest = max(len(tabulate(v)) for v in (*tables.values(), *_cross.values()))
            self.assertLess(largest, pub.MAX_CSV_BYTES)

            public = g.OUT / DATASET
            with self.assertRaises(FileNotFoundError), redirect_stdout(io.StringIO()):
                pub.write_tables(public, tables, verify=True)
            self.assertFalse(public.exists())
            with redirect_stdout(io.StringIO()):
                pub.write_tables(public, tables, verify=False)
                pub.write_tables(public, tables, verify=True)
            observed = list(csv.DictReader((public / 'comparison.csv').read_text().splitlines()))
            self.assertEqual([r['arm'] for r in observed], list(g.ARMS))
            changed = public / 'robustness.csv'
            changed.write_bytes(changed.read_bytes() + b'\n')
            with self.assertRaisesRegex(ValueError, 'table changed'):
                pub.write_tables(public, tables, verify=False)
            self.assertTrue(changed.read_bytes().endswith(b'\n\n'))

            test_run = pub.run_dir(prepare.tag('test', DATASET))
            store(test_run / 'accepted.json', dict(test_meta, images=0))
            with self.assertRaisesRegex(ValueError, 'unbound bootstrap receipt'):
                pub.Accepted(DATASET, pub.seal_stamp())


if __name__ == '__main__':
    unittest.main()
