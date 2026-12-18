"""Check P21g report denominators, flags, attribution, and reproduction."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import ep_report as report
import test_ep


class TestReport(unittest.TestCase):
    def test_each_object_has_equal_mass_on_its_own_side(self):
        actors = np.array([[2, 1], [2, 3], [4, 1], [6, 1]])
        cell = report.Cell('exact', 'other', 'all', 5, np.arange(1, 5), actors)
        weights = cell.weights()
        np.testing.assert_allclose(weights, [[1/4, 1/4, 1/4, 1/4],
                                             [1/6, 1/2, 1/6, 1/6],
                                             [1/6, 1/6, 1/3, 1/3]])
        values = np.array([99, 1, 0, 1, 1])
        np.testing.assert_allclose(report.means(values, cell.idx, weights), [3/4, 1/2, 5/6])
        self.assertEqual(cell.fields()['candidate_pairs'], 5)
        self.assertEqual(cell.fields()['pairs'], 4)
        self.assertEqual(cell.fields()['high_objects'], 3)
        self.assertEqual(cell.fields()['low_objects'], 2)

    def test_nested_match_and_exclusions_leave_original_out(self):
        assignment = np.array([[-1, -1], [0, 557], [0, 958], [1, 3]])
        truth = np.zeros(959, dtype=int)
        truth[[0, 1, 3, 557, 958]] = 2
        gate = np.zeros_like(truth, dtype=bool)
        gate[[0, 1]] = True
        matching = np.array([[1, 1, 1, 1, 1], [1, 1, 1, 1, 1],
                             [1, 1, 1, 1, 1], [1, 1, 1, 1, 0]], dtype=bool)
        data = dict(assignment=assignment, truth=truth, gate=gate, matching=matching,
                    source_route=np.array([0, 13, 14, 18]))
        cells = {(row.level, row.truth, row.cohort): row for row in report.cells(data)}
        same = cells['exact', 'other', 'all']
        np.testing.assert_array_equal(same.idx, [1, 2])
        self.assertEqual(same.fields()['support'], 'undetermined_sparse')
        reduced = cells['8', 'other', 'without_557_958']
        np.testing.assert_array_equal(reduced.idx, [3])
        self.assertEqual(reduced.candidate_pairs, 1)
        empty = cells['exact', 'other', 'without_557_958']
        self.assertEqual(empty.fields()['support'], 'undetermined_zero')
        self.assertTrue(np.isnan(report.means(np.arange(4), empty.idx, empty.weights())).all())

    def test_exit_reasons_overlap_without_double_counting_joint(self):
        margin = np.ones((4, 2, 6))
        margin[1, 0, 2] = 0.
        margin[2, 1, 0] = 0.
        margin[2, 1, 4] = 0.
        precision = report.ee.se.flags(margin[..., None, :])
        joint = report.ee.se.flags(margin)
        part = dict(precision_flags=precision, flags=joint,
                    precision_lost=precision[0] & ~precision, lost=joint[0] & ~joint)
        flags = report.exits(part)
        expected = [[0, 0, 0], [2, 0, 2], [0, 5, 5], [0, 0, 0]]
        np.testing.assert_array_equal(flags[..., -8:].argmax(axis=-1), expected)
        np.testing.assert_array_equal(flags[..., report.JOINT], np.array(expected) != 0)
        self.assertTrue(flags[1, 0, report.LOW_AP])
        self.assertFalse(flags[1, 1, report.LOW_AP])

    def test_order_steps_and_signed_low_margin_from_real_ap(self):
        example = test_ep.ExchangePrecisionTest()
        example.setUp()
        part, _ = report.ep.calculate(example.y, example.gate, example.scores, example.assignment)
        part.update(report.ep.comparisons(part['metrics']))
        result = report.attribution(part)
        by = {key: result[..., k] for k, key in enumerate(report.ATTR_FIELDS)}
        for a, b in (('high_first', 'low_second'), ('low_first', 'high_second'),
                     ('high_order_average', 'low_order_average'), ('direct', 'retained')):
            np.testing.assert_allclose(by[a] + by[b], by['ap_delta'], atol=report.ep.TOL, rtol=0)
        low_ap = part['margins'][..., 1, 0]
        np.testing.assert_allclose(by['ap_delta'][..., report.K_LOW], low_ap - low_ap[0],
                                   atol=report.ep.TOL, rtol=0)
        original = part['metrics'][0, :, 2, 2, 0]
        high_first = part['intermediate_ap'][..., 4, 0] - original
        np.testing.assert_allclose(by['high_first'][..., 4], high_first, atol=report.ep.TOL)
        label = example.y[example.assignment[1:, 0]]
        self.assertFalse(by['direct'][1:][~label].any())

    def test_jackknife_reweights_remaining_low_objects(self):
        cell = report.Cell('8', 'other', 'all', 4, np.arange(1, 5),
                           np.array([[2, 1], [2, 3], [4, 1], [6, 1]]))
        family = report.Family(5)
        family.directions = 2
        family.exit[1:, 0, report.JOINT] = [2, 0, 1, 0]
        rows = {row['deleted_low_image']: row for row in report.jackknife(cell, family, cell.fields())}
        self.assertEqual(rows[1]['original_joint_lost_rate'], 0)
        self.assertEqual(rows[1]['remaining_high_objects'], 1)
        self.assertEqual(rows[1]['remaining_comparisons'], 2)
        self.assertAlmostEqual(rows[3]['original_joint_lost_rate'], .5)
        self.assertEqual(rows[3]['remaining_high_objects'], 3)
        self.assertEqual(rows[3]['remaining_comparisons'], 6)
        self.assertEqual(rows[3]['remaining_support'], 'undetermined_sparse')
        support = report.conditional_support(cell.actors, family.exit[1:, 0, report.JOINT])
        self.assertEqual(support, dict(condition_comparisons=3, condition_pairs=2,
                                      condition_high_objects=2, condition_low_objects=1))

    def test_manifest_replays_exact_bytes_and_rejects_changed_csv(self):
        with TemporaryDirectory(prefix='p21g-report-unit-', dir='/tmp') as path:
            root = Path(path)
            source = {'signed_run': 'test'}
            for verify in (False, True):
                tables = report.Tables(root, verify)
                tables.write('table', [{'direction': 0, 'pairs': 2}])
                tables.close(source)
            with (root / 'table.csv').open() as file:
                self.assertEqual(list(csv.DictReader(file)), [{'direction': '0', 'pairs': '2'}])
            with self.assertRaisesRegex(ValueError, 'report differs'):
                report.Tables(root, True).write('table', [{'direction': 0, 'pairs': 3}])


if __name__ == '__main__':
    unittest.main()
