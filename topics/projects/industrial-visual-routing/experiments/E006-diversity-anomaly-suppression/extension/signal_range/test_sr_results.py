"""Small regressions for native counts, physical bounds, and exact-score replay summaries."""
import unittest

import numpy as np

import sr_results as m


class NativeSurvey(unittest.TestCase):
    def example(self):
        controls = list(m.h.ev.GROUPS.values())
        decisions = np.asarray([
            [[0, controls[0], controls[2], controls[2]], [controls[2], 0, 0, 0]],
            [[0, 0, 0, 0], [0, controls[2], controls[2], controls[2]]],
        ], dtype=np.uint64)
        conditions = np.asarray([
            [[0, 0, 128, 128], [128 + 256, 0, 0, 0]],
            [[0, 0, 0, 0], [0, 128 + 256 + 512, 128 + 256 + 512, 128]],
        ], dtype=np.uint16)
        indicators = [(decisions & bits) == bits for bits in (*controls, m.h.HOST)]
        indicators += [(conditions & (1 << k)) != 0 for k in range(10)]
        expected = np.stack([p.sum(axis=2) for p in indicators], axis=2)
        u, line, state = np.where(indicators[-3])
        start = np.zeros(conditions.shape, dtype=bool)
        start[:, :, 0] = True
        start[:, :, 1:] = (decisions[:, :, 1:] != decisions[:, :, :-1]) | (
            conditions[:, :, 1:] != conditions[:, :, :-1])
        return dict(u=u.astype(np.uint16), line=line.astype(np.uint8), state=state.astype(np.uint16),
                    drop_fp=indicators[-2][u, line, state], drop_both=indicators[-1][u, line, state],
                    counts=expected, change=np.flatnonzero(start).astype(np.uint32),
                    decisions=decisions[start], conditions=conditions[start])

    def test_recount_includes_empty_bands_and_terminal_runs(self):
        row = self.example()
        np.testing.assert_array_equal(m.recount(row, 4, levels=2, lines=2), row['counts'])
        loc = m.locate(row, 4, risk=3, levels=2, lines=2)
        self.assertEqual(loc[:, 0].tolist(), [6, 6, 6, 7, 7, 7])
        self.assertEqual(loc[:, 2].tolist(), [2, 3, 0, 1, 2, 3])
        row['counts'][0, 0, 0] += 1
        with self.assertRaises(ValueError):
            m.recount(row, 4, levels=2, lines=2)
        row['drop_fp'][0] = True
        with self.assertRaises(ValueError):
            m.locate(row, 4, risk=3, levels=2, lines=2)

    def test_closed_right_bins_and_gaps(self):
        axis = np.asarray([-3., -.5, .25, 9., np.inf])
        self.assertEqual(m.interval(axis, 0, 0), ('-inf', -3., '+inf'))
        self.assertEqual(m.interval(axis, 1, 2), (-3., .25, 3.25))
        self.assertEqual(m.interval(axis, 4, 4), (9., '+inf', '+inf'))
        loc = np.asarray([[0, 0, 0], [0, 0, 1], [0, 0, 3], [1, 0, 3], [1, 1, 3]])
        left, right = m.pp.ranges(*loc.T, np.arange(len(loc)))
        np.testing.assert_array_equal(left, [0, 2, 3, 4])
        np.testing.assert_array_equal(right, [1, 2, 3, 4])
        cp = np.asarray([.25, .4, .95, np.inf])
        native = np.searchsorted(cp, m.LEVELS)
        rows = list(m.cp_rows(cp, native))
        self.assertLess(len(set(native)), len(m.LEVELS))
        row = next(x for x in rows if x['cp'] == .5)
        self.assertEqual((row['cp_open'], row['cp_closed']), (.4, .95))

    def test_prior_offsets_retain_duplicate_threshold_labels(self):
        prior = m.Prior.__new__(m.Prior)
        prior.job_id = {('one', 0, 2): 0, ('two', 0, 2): 1}
        prior.mapping = [(0, 2, 1, 1, 3), (2, 4, 1, 1, 3), (4, 4, 0, 0, 0)]
        new, old = prior.indices(np.asarray([0, 4, 8]), 8)
        np.testing.assert_array_equal(new, [0, 1, 2, 3])
        np.testing.assert_array_equal(old, [5, 6, 5, 6])
        with self.assertRaises(ValueError):
            prior.indices(np.asarray([0, 6, 8]), 8)


class PairedPanels(unittest.TestCase):
    def test_histogram_weights_score_groups_once(self):
        slots = np.array([[2, 0, 0], [1, 1, 0], [2, 0, 0], [0, 2, 1]], np.uint32)
        raw = np.array([[999, 1200, 1000], [1100, 1010, 1000], [999, 1200, 1000], [1300, 1400, 1100]])
        counts = np.repeat(raw[:, :, None], len(m.pp.FIELDS), axis=2).astype(np.int16)
        loc = np.array([[0, 0, 0, 0, 0], [0, 0, 1, 1, 0], [0, 0, 2, 0, 0], [1, 0, 0, 1, 1]])
        pop = m.pp.Population(loc, slots, counts)
        reports = {d: np.tile(np.arange(3, dtype=np.int16)[:, None] + 1100 + j, (1, len(m.REF)))
                   for j, d in enumerate(m.DS)}
        owner, joined, against = m.score_groups(pop, reports)
        np.testing.assert_array_equal(owner, [3, 1, 0])
        np.testing.assert_array_equal(joined[pop.shared], counts)
        for j, library in enumerate(m.DS):
            np.testing.assert_array_equal(against[pop.shared, j], reports[library][slots[:, j]])
        hist, rows = m.distributions(pop, owner, joined, against)
        self.assertEqual(hist[0, 3, 0, 999], 2)
        self.assertEqual(hist[1, 3, 0, 999], 1)
        self.assertEqual(hist[0, 3, 0, 1000], 1)
        self.assertEqual(hist[0, 3, 0, 1100], 1)
        self.assertEqual(hist[0, 3, 4, 1100], 1)
        self.assertEqual(hist[0, 3, 4, 1101], 3)
        self.assertEqual(len(rows), 4 * (4 + len(m.REF)))
        self.assertEqual(rows[3]['strict'], 1)
        self.assertEqual(rows[3]['distinct_ties'], 1)


if __name__ == '__main__':
    unittest.main()
