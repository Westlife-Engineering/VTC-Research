import unittest

import numpy as np

import tf_extract as extract


class ExtractTest(unittest.TestCase):
    def test_action_count_collapses_empty_or_equal_endpoints(self):
        arms = np.array([[1, 2, 3], [1, 2, 1], [1, 2, 2], [1, 2, 3],
                         [1, 2, 1], [1, 2, 3], [1, 2, 3], [1, 2, 3]])
        upper = np.array([4, 4, 4, 0, 0, 6, 5, 0])
        total = np.array([6] * 6 + [extract.identify.N] * 2)
        self.assertEqual(extract.action_count(arms, upper, total).tolist(), [3, 2, 2, 2, 1, 2, 2, 1])

    def test_whole_layer_and_single_deletion_use_different_margins(self):
        upper = np.array([4, 5, 4, 95, 10])
        total = np.full(5, 100)
        vm = np.array([[2, 1, 0], [2, 1, 0], [1, 1, 0], [2, 0, 0], [2, 1, 0]])
        mv = np.array([[2, 1, 0], [2, 1, 0], [2, 1, 0], [2, 1, 0], [1, 0, 0]])
        comparators = np.array([[1, 1, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1], [1, 1, 0]], bool)
        got = extract.decisions(upper, total, {extract.V: vm, extract.M: mv}, comparators)
        self.assertEqual(got['drop_both'].tolist(), [True, True, False, False, False])
        self.assertEqual(got['drop_fp'].tolist(), [True, True, True, False, False])
        self.assertEqual(got['inside'].tolist(), [False, True, False, True, True])
        self.assertEqual(got['full_all'].tolist(), [True, False, False, True, False])
        self.assertEqual(got['drop_all'].tolist(), [True, False, False, False, False])
        self.assertEqual(got['inside_drop_U_W2'].tolist(), [False, True, False, False, False])

    def test_original_raw_comparison(self):
        count = np.array([[[2, 4], [3, 4], [4, 5], [4, 4]]])
        rank = np.array([[[.5, .5], [.5, .5], [.5, .5], [.4, .6]]])
        observed = (np.zeros(4, int), np.arange(4))
        opponent = (0, 0)
        vm = extract.direct_wins(extract.V, count, rank, observed, opponent)
        k = extract.direct_wins(extract.K, count, rank, observed, opponent)
        self.assertEqual(vm.tolist(), [False, True, False, False])
        self.assertEqual(k.tolist(), [False, False, False, True])

    def test_fourth_preserves_unmeasured_and_checked_losses(self):
        samples = np.array([0, 1, 3, 9, 15])
        fourth = [(5, 0, 0), (0, 1, 1)]
        full_all = np.array([False, True, False, False, True])
        self.assertEqual(extract.take_fourth(fourth, samples, 3, full_all).tolist(), [-1, 1, -1, -1, 0])
        with self.assertRaisesRegex(ValueError, 'fourth comparison coverage'):
            extract.take_fourth(fourth + [(0, 1, 1)], samples, 3, full_all)
        with self.assertRaisesRegex(ValueError, 'fourth comparison coverage'):
            extract.take_fourth(fourth[:1], samples, 3, full_all)
        with self.assertRaisesRegex(ValueError, 'fourth comparison coverage'):
            extract.take_fourth([(0, 1, -1), fourth[0]], samples, 3, full_all)

    def test_duplicates_are_grouped_in_original_order_within_route(self):
        indices, started, unique = extract.duplicate_order(np.array([5, 4, 6, 4, 7, 5, 4]))
        self.assertEqual(indices.tolist(), [1, 3, 6, 0, 5])
        self.assertEqual(started.tolist(), [0, 3])
        self.assertEqual(unique, 4)

    def test_duplicate_rank_checks_whole_group_range_and_keeps_counts_exact(self):
        first = np.array([0, 3])
        count = np.array([[7], [7], [7], [8], [8]])
        good = np.array([[.5], [.5 + 2e-15], [.5 + 4e-15], [.4], [.4]])
        extract.audit_equal_counts(count, first, 'test')
        self.assertLess(extract.audit_equal_rank(good, first, 'test'), 1e-14)
        count[1] += 1
        with self.assertRaisesRegex(ValueError, 'duplicate test'):
            extract.audit_equal_counts(count, first, 'test')
        bad = np.array([[.5], [.5 + .8e-12], [.5 + 1.6e-12], [.4], [.4]])
        with self.assertRaisesRegex(ValueError, 'duplicate test'):
            extract.audit_equal_rank(bad, first, 'test')


if __name__ == '__main__':
    unittest.main()
