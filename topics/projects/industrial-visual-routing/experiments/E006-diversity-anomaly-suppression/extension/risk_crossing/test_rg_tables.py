"""P31 exact pattern and matched fixed-readout closure."""
import unittest

import numpy as np

import rg_data as g
import rg_tables as table


class TestCrossings(unittest.TestCase):
    def test_every_pattern_with_overlapping_transitions_and_missing_quartets(self):
        # Gray-code-like reordering includes shared endpoints and cross-line cancellation.
        observed = np.array([0, 3, 7, 8, 12, 15, 2, 1, 5, 13, 14, 9, 10, 4, 6, 11, 0])
        size = len(observed)
        dense = ((observed[:, None] & (1 << np.arange(4))) != 0).T
        cuts = []
        for line, active in enumerate(dense):
            edges = np.flatnonzero(np.diff(np.r_[False, active, False]))
            cuts.extend((line, 0, left, stop - 1) for left, stop in edges.reshape(-1, 2))
        segments = np.asarray(cuts, dtype=np.uint16)
        quartet = np.arange(8).reshape(2, 4)
        fixed = np.array([0, 3, 3, size - 1])
        states, runs, three, bitmap, _ = table.crossing(segments, size, fixed, size - 2, quartet, panels=2)
        np.testing.assert_array_equal(states[0, 0], [2, *([1] * 15)])
        np.testing.assert_array_equal(runs[0, 0], states[0, 0])
        np.testing.assert_array_equal(three[0, 0], [0, *([1] * 15)])
        np.testing.assert_array_equal(states[0, 0] @ table.MEMBERS, dense.sum(1))
        np.testing.assert_array_equal(bitmap[0, 0], observed[fixed])
        for a, b in ((0, 1), (1, 0), (1, 1)):
            self.assertEqual(states[a, b, 0], size)
            self.assertEqual(runs[a, b, 0], 1)
            self.assertEqual(three[a, b, 0], size - 2)
            self.assertTrue((bitmap[a, b] == 0).all())
        row = table.pattern_row({}, states[0, 0])
        self.assertEqual(row['opportunities'], size)
        self.assertEqual(row['all_four'], 1)
        self.assertEqual(row['A5_3_with_original'], 4)
        self.assertEqual(row['A5_3_gained'], 4)
        self.assertEqual(row['A5_3_lost'], 4)

    def test_fixed_modes_align_state_and_bit_indexes(self):
        panels, n, z = table.P, table.N, table.Z
        bitmap = np.zeros((n, z), dtype=np.uint32)
        i, j, k, m = table.QUARTET[77]
        bitmap[i, 6], bitmap[j, 6], bitmap[k, 6], bitmap[m, 6] = 1, 2, 1, 2
        modes = table.fixed_modes(bitmap)
        self.assertEqual(modes.shape, (panels, 100, z))
        self.assertEqual(modes[0, 77, 6], 5)
        self.assertEqual(modes[1, 77, 6], 10)
        self.assertEqual(modes[0, 77, 5], 0)
        self.assertEqual(modes[1, 76, 6], 0)

    def test_strict_requires_both_libraries_and_positive_ksdd2(self):
        origin = np.zeros(7)
        readings = np.array([
            [1, 0, 1, 1, 0, 1, 1],
            [1, 0, 0, 1, 0, 1, 1],
            [1, 0, 1, 1, 1, 1, 1],
            [1, 0, 1, 1, 0, 1, g.TOL / 2],
        ])
        delta, markers = table.against(readings, origin)
        np.testing.assert_array_equal(delta, readings)
        counts = dict(zip(table.WIN_NAMES, markers.T, strict=True))
        np.testing.assert_array_equal(counts['dual_K_win'], [1, 1, 0, 0])
        np.testing.assert_array_equal(counts['strict_dual_K_win'], [1, 0, 0, 0])

    def test_quartets_exclude_shared_background_endpoints(self):
        self.assertEqual(set(table.QUARTET.ravel()), set(range(400)))
        for candidates in table.QUARTET:
            self.assertEqual(tuple(table.LABELS[i]['other'] for i in candidates), g.BKG)
            self.assertEqual(len({table.LABELS[i]['low'] for i in candidates}), 1)
            self.assertEqual(len({table.LABELS[i]['upper'] for i in candidates}), 1)
            self.assertEqual(len({table.LABELS[i]['side'] for i in candidates}), 1)

    def test_separate_optima_preserve_threshold_union_without_false_intersection(self):
        exact = np.array([1, 2, 4, 8, 0])
        summary = table.count_modes(exact)
        self.assertEqual(summary[15], 0)
        self.assertEqual(int(np.bitwise_or.reduce(exact)), 15)


if __name__ == '__main__':
    unittest.main(argv=[__file__])
