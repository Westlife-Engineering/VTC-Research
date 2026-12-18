"""Synthetic regressions for the P16 normal score transfer audit."""
from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import en_transfer as transfer
from common6 import ALL, DS
from design import ADDED
from en_routes import SHORT, SHORT_ARM


def score(value):
    return dict(s=value, yes=value - 10., no=-10.)


class TransferTests(unittest.TestCase):
    def test_distribution_preserves_image_pairing_and_population_std(self):
        actual = transfer.distribution(np.array([2., 4., 6., 8.]), np.array([2., 3., 8., 4.]))
        self.assertEqual(actual.count, 4)
        self.assertEqual(actual.mean, 5.)
        self.assertAlmostEqual(actual.std, np.sqrt(5.))
        np.testing.assert_allclose((actual.q05, actual.q50, actual.q95), (2.3, 5., 7.7))
        self.assertAlmostEqual(actual.paired_mean, .75)
        self.assertAlmostEqual(actual.paired_std, np.std([0., 1., -2., 4.], ddof=0))

    def test_missing_scores_omit_exact_pairs_and_empty_numeric_fields(self):
        actual = transfer.distribution(np.array([1., np.nan, 2.]), np.array([0., 50., 4.]))
        self.assertEqual((actual.count, actual.paired_mean, actual.paired_std), (2, -.5, 1.5))
        missing = transfer.distribution(np.full(12, np.nan), np.arange(12))
        self.assertEqual(missing, transfer.Moments(0))
        with self.assertRaisesRegex(ValueError, 'invalid score'):
            transfer.distribution(np.array([np.inf]), np.array([0.]))

    def test_raw_answer_names_recover_order_and_detect_corruption(self):
        parts = ({'second': score(2.)}, {'first': score(1.)})
        transfer.check_raw_vector(parts, ('first', 'second'), np.array([1., 2.]))
        with self.assertRaises(AssertionError):
            transfer.check_raw_vector(parts, ('first', 'second'), np.array([2., 1.]))
        with self.assertRaisesRegex(ValueError, 'duplicate raw'):
            transfer.check_raw_vector((*parts, parts[0]), ('first', 'second'), np.array([1., 2.]))
        with self.assertRaisesRegex(ValueError, 'invalid raw score'):
            transfer.check_raw_vector(({'first': dict(score(1.), s=1.1)},), ('first',), np.array([1.]))

    def test_signed_matrix_blocks_match_and_drop_other_arms(self):
        arms = ALL + ADDED + transfer.plan.p5.ARMS
        raw = np.arange(len(arms) * 2, dtype=np.float64).reshape(2, -1)
        original = raw[:, :len(ALL)]
        static = raw[:, :len(ALL) + len(ADDED)]
        challenge = raw[:, [*range(len(ALL)), *range(len(ALL) + len(ADDED), len(arms))]]
        joined = transfer.check_official_order(original, static, challenge)
        self.assertEqual(joined.shape, (2, 225))
        np.testing.assert_array_equal(joined, raw[:, [arms.index(a) for a in transfer.ARMS]])
        challenge[0, 0] = -1
        with self.assertRaises(AssertionError):
            transfer.check_official_order(original, static, challenge)

    def test_rank_statistics_handle_ties_reversals_and_constants(self):
        rho, mae = transfer.predictive_metrics([1., 1., 3.], [3., 3., 1.])
        self.assertAlmostEqual(rho, -1.)
        self.assertEqual(mae, 2.)
        self.assertEqual(transfer.predictive_metrics([1., 1.], [0., 2.]), (None, 1.))

    def test_four_groups_product_and_dataset_transfer(self):
        a = next(a for a in transfer.ARMS if a not in (transfer.REFERENCE, SHORT_ARM))
        short_col = transfer.ARMS.index(SHORT_ARM)
        arm = transfer.ARMS.index(a)
        other = ('MVTec', 'other')
        short_q = [dict(source=SHORT[0], category=SHORT[1], gold=0)] * 12
        other_q = [dict(source=other[0], category=other[1], gold=0)] * 2
        loo = np.zeros((14, len(transfer.ARMS)))
        loo[:12, short_col] = np.nan
        loo[:, arm] = 2.
        loo[12:, short_col] = 1.
        cal = np.zeros_like(loo)
        cal[:12, arm], cal[12:, arm] = 8., 4.
        cal[:12, short_col], cal[12:, short_col] = 40., 7.
        anomalous = [dict(short_q[0], gold=1), dict(other_q[0], gold=1)]
        test = np.vstack([cal + 2., np.full((2, len(transfer.ARMS)), 50.)])
        official = {(SHORT[0], 'cal'): (short_q + other_q, cal),
                    (SHORT[0], 'test'): (short_q + other_q + anomalous, test)}
        result = transfer.split_moments((short_q + other_q, loo), official)
        short = result[SHORT]
        self.assertEqual(short['loo'][SHORT_ARM].count, 0)
        self.assertEqual(short['cal_normal'][SHORT_ARM].count, 12)
        self.assertEqual(short['test_normal'][SHORT_ARM].mean, 42.)
        self.assertEqual(short['test_anomaly'][SHORT_ARM].mean, 50.)
        self.assertEqual(transfer.compare_product(short['loo'], short['cal_normal'])['arms'], 223)
        self.assertEqual(transfer.compare_product(short['loo'], short['cal_normal'])['paired_mean_mae'],
                         6. / 223.)
        datasets = {(r['group'], r['arm']): r for r in transfer.equal_product_summary(SHORT[0], result)}
        self.assertEqual(datasets['cal_normal', a]['mean'], 6.)
        self.assertEqual(datasets['cal_normal', a]['total_images'], 14)
        shifts = {(r['target'], r['arm']): r for r in transfer.equal_product_transfer(SHORT[0], result)}
        self.assertEqual(shifts['cal_normal', a]['mean_shift'], 4.)
        self.assertEqual(shifts['cal_normal', SHORT_ARM]['mean_shift'], 6.)
        self.assertEqual(shifts['cal_normal', SHORT_ARM]['products'], 1)
        self.assertEqual(shifts['test_normal', a]['mean_shift'], 6.)
        self.assertEqual(shifts['test_normal', a]['q95_offset_shift'], 4.)

    def test_publish_and_reverify_compact_tables(self):
        moments = transfer.Moments(3, 1., 2., .5, 1., 1.5, 0., 0.)
        products = {(ds, 'synthetic'): {group: dict.fromkeys(transfer.ARMS, moments)
                                       for group in transfer.GROUPS} for ds in DS}
        sources = [{'tag': 'synthetic', 'sha256': '0' * 64}]
        with TemporaryDirectory(prefix='transfer-unit-') as directory:
            path = Path(directory)
            with patch.object(transfer, 'OUT', path), patch.object(transfer, 'sources_current', return_value=True):
                with redirect_stdout(io.StringIO()):
                    transfer.publish(products, sources)
                    transfer.publish(products, sources, verify=True)
                    files = sorted(path.iterdir())
                    self.assertEqual(len(files), 8)
                    self.assertTrue(all(f.is_file() and 0 < f.stat().st_size < 5_000_000 for f in files))
                    files[0].write_text('corrupted\n')
                    with self.assertRaisesRegex(ValueError, 'table changed'):
                        transfer.publish(products, sources, verify=True)


if __name__ == '__main__':
    unittest.main()
