"""Synthetic checks for the P30 census, exact route equivalence and byte verification."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import rb_tables as rb


def cut(scores):
    return rb.CutAxis.from_scores(scores, np.r_[np.unique(scores), np.inf])


def brute(scores, reference, reverse):
    result = []
    other = np.r_[np.unique(reference), np.inf]
    for value in np.r_[np.unique(scores), np.inf]:
        mask = scores >= value
        found = [i for i, b in enumerate(other) if np.array_equal(mask, (reference >= b) ^ reverse)]
        result.append(found[0] if found else -1)
    return result


def fixture(scores):
    arrays = {key: np.asarray([v], np.float64) for key, v in zip(rb.SPLITS, scores, strict=True)}
    joint = np.r_[np.unique(scores), np.inf]
    alpha = rb.t.SIGNALS[30][-1]
    thresholds = np.asarray(rb.t.LEVELS) * np.sqrt(1 + alpha * alpha)
    fixed = np.searchsorted(joint, thresholds)
    segments = np.array([[0, rb.ex.RAW, 2, 4], [0, rb.FULL, 2, 3], [0, rb.DROP_FP, 3, 3],
                         [1, rb.ex.RAW, 1, 2], [1, rb.FULL, 2, 2]], np.uint16)
    counts, runs = (np.zeros((2, len(rb.PANEL)), np.uint16) for _ in range(2))
    for line, rule, first, last in segments:
        counts[line, rule] += last - first + 1
        runs[line, rule] += 1
    arrays.update(joint=joint, thresholds=thresholds, fixed_state=fixed, counts=counts, runs=runs,
                  segments=segments, fixed=rb.ex.fixed_bitmap(segments, fixed, 2),
                  line=np.array([0, 0, 1], np.uint16), state=np.array([2, 3, 2], np.uint16),
                  drop_fp=np.array([False, True, False]), drop_both=np.zeros(3, bool))
    for d in rb.t.DS:
        arrays.update({d + '_counts': np.zeros((3, len(rb.ex.COUNTS)), np.int16),
                       d + '_rank': np.zeros((3, len(rb.ex.RANKS))),
                       d + '_fixed': np.zeros((2, len(fixed), len(rb.ex.COUNTS) + len(rb.ex.RANKS)))})
        if d != rb.t.K:
            arrays[d + '_min'] = np.array([[1., 0., 0.], [1., 1., 0.], [1., 0., 0.]])
    return arrays


def scan_stats(axis):
    states = len(axis['joint']) * len(axis['counts'])
    return dict(**rb.names(rb.PANEL, axis['counts'].sum(0)), states=states, duplicates=0, matches=0)


ROSTER = (
    dict(row=0, arm='forward', opposite=1, low='L', high='U', single=0, P26=1, P26_reverse=0,
         changes='D+A'),
    dict(row=1, arm='reverse', opposite=0, low='U', high='L', single=0, P26=0, P26_reverse=1,
         changes='D+A'),
)
LIMITS = {d: dict(micro=np.zeros(3), fp=np.zeros(3), auc=np.zeros(2), ap=np.zeros(2), iso=0.)
          for d in rb.t.DS}


class TestExactAllocations(unittest.TestCase):
    def test_cardinality_is_insufficient_and_ties_are_atomic(self):
        z = np.array([4., 1., 1., 0.])
        blend = np.array([9., 5., 8., 7.])
        np.testing.assert_array_equal(rb.matching_states(cut(blend), cut(z)), [0, -1, -1, 2, 3])
        np.testing.assert_array_equal(rb.matching_states(cut(blend), cut(z), swapped=True),
                                      [3, -1, -1, -1, 0])
        np.testing.assert_array_equal(rb.matching_states(cut(blend), cut(blend)), np.arange(5))

    def test_against_explicit_membership_with_ties_and_reversed_endpoints(self):
        rng = np.random.default_rng(29)
        for _ in range(200):
            a, b = rng.integers(-3, 7, (2, 25)).astype(np.float64)
            for reverse in (False, True):
                np.testing.assert_array_equal(rb.matching_states(cut(a), cut(b), reverse),
                                              brute(a, b, reverse))

    def test_cannot_combine_separate_library_thresholds(self):
        # The target is locally reproducible at each library's own z threshold.
        z = np.array([0., 1., 10., 11., 20., 21.])
        a = np.array([0., 3., 1., 4., 2., 5.])
        for i in range(0, 6, 2):
            self.assertEqual(rb.matching_states(cut(a[i:i + 2]), cut(z[i:i + 2]))[1], 1)
        self.assertEqual(rb.matching_states(cut(a), cut(z))[3], -1)
        self.assertEqual(rb.matching_states(cut(a), cut(z), swapped=True)[3], -1)

    def test_polarity_canonicalization_keeps_the_actual_endpoints(self):
        axis = dict(line=np.array([0]), state=np.array([2]))
        a = list(rb.policy_keys(axis, cut(np.array([0., 1., 2., 3.])), ROSTER))
        b = list(rb.policy_keys(dict(axis, line=np.array([1])),
                                cut(np.array([3., 2., 1., 0.])), ROSTER))
        c = list(rb.policy_keys(dict(axis, line=np.array([1])),
                                cut(np.array([0., 1., 2., 3.])), ROSTER))
        self.assertEqual(a, b)
        self.assertNotEqual(a[0][0], c[0][0])
        self.assertEqual(a[0][1], c[0][1])


class TestTables(unittest.TestCase):
    def test_segment_counts_and_neighbors_respect_direction_boundaries(self):
        seg = np.array([[0, rb.FULL, 2, 4], [1, rb.FULL, 1, 2]], dtype=np.uint16)
        keep = np.array([[0], [0], [1], [0], [1], [1]], bool)
        np.testing.assert_array_equal(rb.cover_segments(seg, keep), [[2], [1]])
        have = rb.panel_lookup(seg, 6, np.array([0, 0, 0, 1, 1, 1, 1]),
                               np.array([1, 2, 5, -1, 1, 2, 6]))
        np.testing.assert_array_equal(have, rb.BIT[rb.FULL] * np.array([0, 1, 0, 0, 1, 1, 0]))

    def test_full_points_fixed_slots_exact_witnesses_and_populations(self):
        arrays = fixture([0., 1., 2., 3., 4., 5.])
        pure = rb.anchor(arrays, rb.point_data(arrays))
        name = rb.t.NAMES[30]
        source = dict(states=3, segments=5, source={'receipt': 'fixture'})
        v = rb.per_axis(name, arrays, source, {0: pure}, ROSTER, LIMITS, scan_stats(arrays))
        self.assertEqual(v['verified_witnesses'], 6)  # same z and any z both identify the same pure axis
        by_class = v['overlap'][rb.FULL, -len(rb.PARTITION):]
        np.testing.assert_array_equal(by_class, [3, 0, 0, 0, 0])
        self.assertEqual([p['route_class'] for p in v['points']], ['direct_z'] * 3)
        self.assertEqual(v['points'][0]['same_z_direct_state'], 2)
        self.assertEqual(v['intervals'][0]['first'], 2)
        self.assertEqual(v['intervals'][0]['last'], 3)
        self.assertEqual(v['intervals'][0]['left'], 1.)
        self.assertEqual(v['intervals'][0]['right'], 3.)
        census = rb.Census(ROSTER, np.array([2, 2, 2]))
        census.add(v)
        result = rb.headline(census)
        self.assertEqual(result['states'], 14)
        self.assertEqual(result['complete_points'], 3)
        self.assertEqual(result['complete_intervals'], 2)
        self.assertEqual(result['passed']['drop_fp'], 1)
        group = census.groups[('method', 'blend'), ('all', 'all')]
        np.testing.assert_array_equal(group.paired['risk'][1:], 0)
        self.assertEqual(group.route_denom[-len(rb.PARTITION):].sum(), 14)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            tables = rb.write_tables(path, census.tables([]), False)
            self.assertEqual(tables, rb.write_tables(path, census.tables([]), True))
            receipt = path / 'accepted.json'
            rb.save_receipt(receipt, tables, False)
            rb.save_receipt(receipt, tables, True)
            with self.assertRaisesRegex(ValueError, 'receipt changed'):
                rb.save_receipt(receipt, {}, True)
            file = path / 'complete_points.csv'
            file.write_bytes(file.read_bytes() + b'corrupt\n')
            with self.assertRaisesRegex(ValueError, 'table changed'):
                rb.write_tables(path, census.tables([]), True)

    def test_fixed_pair_denominator_excludes_nonblend_and_empty_intervals(self):
        arrays = fixture([0., 1., 2., 3., 4., 5.])
        pure = rb.anchor(arrays, rb.point_data(arrays))
        origin = {'receipt': 'fixture'}
        some = dict(states=3, segments=5, source=origin)
        blend = rb.per_axis(rb.t.NAMES[30], arrays, some, {0: pure}, ROSTER, LIMITS, scan_stats(arrays))
        pure_result = rb.per_axis(rb.t.NAMES[0], arrays, some, {0: pure}, ROSTER, LIMITS, scan_stats(arrays))
        census = rb.Census(ROSTER, np.array([2, 2, 2]))
        census.add(pure_result)
        census.add(blend)
        group = census.groups[('all', 'all'), ('all', 'all')]
        self.assertEqual(group.fixed_axes, 2)
        self.assertTrue((group.fixed_intervals[1] <= group.fixed_intervals[0]).all())
        first = next(group.paired_rows({}))
        self.assertEqual(first['possible_pairs'], 2)
        self.assertEqual(group.support.sum(), 28)
        np.testing.assert_array_equal(group.support_pass.sum(1), group.stats[0])

        empty = fixture([0., 1., 2., 3., 4., 5.])
        empty['counts'][:, rb.FULL:] = 0
        empty['runs'][:, rb.FULL:] = 0
        empty['segments'] = empty['segments'][empty['segments'][:, 1] == rb.ex.RAW]
        empty['fixed'] = rb.ex.fixed_bitmap(empty['segments'], empty['fixed_state'], 2)
        for key in ('line', 'state', 'drop_fp', 'drop_both', *(
                d + '_' + k for d in rb.t.DS for k in ('counts', 'rank')), 'VisA_min', 'MVTec_min'):
            empty[key] = empty[key][:0]
        value = rb.per_axis(rb.t.NAMES[30], empty, dict(states=0, segments=2, source=origin),
                            {0: pure}, ROSTER, LIMITS, scan_stats(empty))
        self.assertEqual(value['points'], [])
        self.assertEqual(value['intervals'], [])
        self.assertEqual(value['overlap'][rb.FULL].sum(), 0)

    def test_swapped_match_replays_reverse_direction(self):
        raw = fixture([0., 1., 2., 3., 4., 5.])
        reference = fixture([5., 4., 3., 2., 1., 0.])
        states = reference['state'].copy()
        reference['line'] = 1 - reference['line'][::-1]
        reference['state'] = 6 - states[::-1]  # one joint state per cardinality
        reference['VisA_min'] = reference['VisA_min'][::-1]
        reference['MVTec_min'] = reference['MVTec_min'][::-1]
        a = rb.anchor(reference, rb.point_data(reference))
        model = rb.anchor(raw).axis
        source, match, category = rb.comparison(model, rb.t.Z[0], {0: a})
        self.assertEqual(category[2], rb.PARTITION.index('swapped_z_only'))
        self.assertEqual(rb.endpoints({0: a}, source, match, raw, np.array([1, 0])), 6)
        a.points['readout'][0, 0] = 9
        with self.assertRaisesRegex(ValueError, 'policy readouts'):
            rb.endpoints({0: a}, source, match, raw, np.array([1, 0]))


if __name__ == '__main__':
    unittest.main()
