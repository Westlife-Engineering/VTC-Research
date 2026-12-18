"""Small CPU fixtures for the P5 publication and its failure paths."""
from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import publish_static as p
from statistics6 import _prepare, calibrate


def encoded(path, rows):
    raw = p.tabulate(rows)
    path.write_bytes(raw)
    return dict(rows=len(rows), bytes=len(raw), sha256=p.sha(raw))


class ReceiptChecks(unittest.TestCase):
    def test_signed_csv_rejects_tampering_wrong_library_and_duplicate_keys(self):
        with TemporaryDirectory() as scratch:
            path = Path(scratch) / 'quality.csv'
            good = [dict(dataset='VisA', arm='AP192'), dict(dataset='VisA', arm='ST')]
            expected = {('AP192',), ('ST',)}
            signature = encoded(path, good)
            self.assertEqual(p.signed_csv(path, signature, 'VisA', ('arm',), expected), good)
            encoded(path, good[::-1])
            with self.assertRaisesRegex(ValueError, 'signed table bytes'):
                p.signed_csv(path, signature, 'VisA', ('arm',), expected)
            duplicate = encoded(path, [good[0], good[0]])
            with self.assertRaisesRegex(ValueError, 'key inventory'):
                p.signed_csv(path, duplicate, 'VisA', ('arm',), expected)
            other = encoded(path, [good[0], dict(dataset='MVTec', arm='ST')])
            with self.assertRaisesRegex(ValueError, 'foreign row'):
                p.signed_csv(path, other, 'VisA', ('arm',), expected)

    def test_chronology(self):
        config = dict(created=11.)
        cal = dict(first_job_created=12., start=13., end=14., sealed=15., calibration_sha256='x')
        test = dict(first_job_created=16., start=17., end=18., sealed=19.,
                    after_cal_s=1., calibration_sha256='x')
        p.time_order(config, cal, frozen=12.)
        p.time_order(config, test, calibration=cal)
        with self.assertRaisesRegex(ValueError, 'after calibration'):
            p.time_order(config, cal, frozen=12.01)
        with self.assertRaisesRegex(ValueError, 'does not follow'):
            p.time_order(config, test, calibration=dict(cal, sealed=17.))
        with self.assertRaisesRegex(ValueError, 'does not follow'):
            p.time_order(config, dict(test, calibration_sha256='y'), calibration=cal)

    def test_verify_only_and_publish_preflight(self):
        with TemporaryDirectory() as scratch, redirect_stdout(io.StringIO()):
            root = Path(scratch)
            tables = {'VisA/comparison': [dict(arm='AP192')], 'inventory': [dict(arm='ST')]}
            with self.assertRaisesRegex(ValueError, 'missing publication'):
                p.write_tables(root, tables, verify=True)
            self.assertEqual(list(root.iterdir()), [])
            p.write_tables(root, tables, verify=False)
            p.write_tables(root, tables, verify=True)
            (root / 'inventory.csv').write_text('tampered')
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                p.write_tables(root, {'MVTec/comparison': tables['VisA/comparison'], **tables}, verify=False)
            self.assertFalse((root / 'MVTec').exists())


class TableChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds = 'VisA'
        cls.arms = p.st.ARMS
        cal, test = [], []
        for cat in ('left', 'right'):
            for i in range(4):
                cal.append(dict(id=f'cal-{cat}-{i}', category=cat, group_id=f'cal-{cat}-{i}', gold=0))
                for j in range(3):
                    test.append(dict(id=f'test-{cat}-{i}-{j}', category=cat, group_id=f'test-{cat}-{i}',
                                     gold=int(j != 0), micro=int(j == 1), texture='high' if i % 2 else 'low'))
        gen = np.random.default_rng(53)
        s0 = gen.normal(size=(len(cal), len(cls.arms)))
        s = gen.normal(size=(len(test), len(cls.arms)))
        s[:, cls.arms.index('AP192')] = -2
        s[1::3, cls.arms.index('PA_mean5')] += 2
        cls.cuts = calibrate(cls.ds, cal, s0, arm_ids=cls.arms)
        c = _prepare(cls.ds, 'cal', cal, s0, cls.arms, None)
        t = _prepare(cls.ds, 'test', test, s, cls.arms, None)
        draws, raw = p.st.rs.evaluate(c, t, cls.cuts.cuts, 0, len(cls.arms), reps=12)
        cls.categories = list(t.products)
        cls.draws = dict(zip(p.st.rs.METRICS, draws, strict=True))
        cls.raw = dict(zip(p.st.rs.RAW, raw.swapaxes(0, 1), strict=True))
        cls.query, cls.scores = test, s
        cls.tables = p.st.rs.tables(cls.ds, cls.arms, test, s, cls.cuts, cls.draws, cls.raw,
                                    cls.categories, p.SCREENS)
        cls.tables.update(
            intervals=list(p.st.rs.comparisons(cls.ds, cls.arms, cls.draws, p.FAMILIES)),
            interactions=list(p.st.rs.higher_order(cls.ds, cls.arms, cls.draws,
                                                  p.TERMS.items(), 'interaction')),
            transfers=list(p.st.transitions(cls.ds, test, s, cls.cuts.cuts, p.FAMILIES)),
        )

    def test_full_inventory_pair_families_and_classification(self):
        output = p.paired_tables(self.tables)
        self.assertEqual(len(output['pairs']), 156)
        self.assertEqual(len(output['interactions']), 12)
        self.assertEqual(len(output['families']), 72)
        self.assertEqual(sum(r['reference_scope'] == 'external_map' for r in output['pairs']), 36)
        self.assertEqual(sum(r['reference_scope'] == 'direct' for r in output['pairs']), 24)
        interaction = next(r for r in output['interactions']
                           if r['contrast'] == 'nearest_by_pool' and r['metric'] == 'ap')
        self.assertEqual(tuple(interaction[f'arm_{i}'] for i in range(1, 5)),
                         ('PA_local', 'PA_patch', 'PA_image', 'AP192'))
        specs = p.keyed(p.inventory(), 'arm')
        self.assertEqual(len(specs), 231)
        self.assertEqual(specs['DP_plain']['scope'], 'single_host_192')
        self.assertEqual(specs['PC_MAP_1']['scope'], 'external_map')
        self.assertEqual(specs['AnomalyDINO672']['scope'], 'direct')
        self.assertEqual(specs['D']['tokens'], 576)

    def test_reconcile_rejects_newly_signed_incorrect_table(self):
        signatures = {name: dict(sha256=p.sha(p.tabulate(rows)))
                      for name, rows in self.tables.items()}
        with patch.object(p.st.rs, 'parent_check'):
            p.reconcile(self.ds, self.query, self.scores, self.cuts, self.draws,
                        self.raw, self.categories, signatures)
            signatures['intervals']['sha256'] = 'bad'
            with self.assertRaisesRegex(ValueError, 'signed intervals differs'):
                p.reconcile(self.ds, self.query, self.scores, self.cuts, self.draws,
                            self.raw, self.categories, signatures)

    def test_product_decisions_and_cross_join(self):
        rows = list(p.comparisons(self.tables))
        self.assertEqual(len(rows), 231)
        quality = p.keyed(rows, 'arm')
        by_product, omitted = p.product_tables(self.tables, self.categories, quality)
        self.assertEqual(len(by_product), 462)
        self.assertEqual(len(omitted), 462)
        self.assertEqual(sum(r['AP192_strict'] for r in omitted if r['arm'] == 'PA_mean5'),
                         quality['PA_mean5']['omitted_strict'])
        staged = {ds: dict(comparison=rows[::-1] if ds == 'MVTec' else rows) for ds in p.DS}
        cross = list(p.cross_tables(staged))
        self.assertEqual([r['arm'] for r in cross], list(self.arms))
        cell = next(r for r in cross if r['arm'] == 'PA_mean5')
        self.assertEqual(cell['MVTec_ap'], quality['PA_mean5']['ap'])

    def test_structure_report_has_all_receipt_keys(self):
        spec = p.report_keys(self.categories)
        self.assertEqual(len(spec['quality'][1]), 231)
        self.assertEqual(len(spec['thresholds'][1]), 462)
        self.assertEqual(len(spec['intervals'][1]), 936)
        self.assertEqual(len(spec['coverage'][1]), 138)


if __name__ == '__main__':
    unittest.main()
