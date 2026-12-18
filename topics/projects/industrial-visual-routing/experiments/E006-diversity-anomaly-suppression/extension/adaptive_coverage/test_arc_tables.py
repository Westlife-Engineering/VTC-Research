"""Synthetic closure of P32 ranges, exact patterns, matched controls and table bytes."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import arc_tables as table


def segments(dense):
    cuts = []
    for line, panel in np.ndindex(dense.shape[:2]):
        edges = np.flatnonzero(np.diff(np.r_[False, dense[line, panel], False]))
        cuts.extend((line, panel, left, stop - 1) for left, stop in edges.reshape(-1, 2))
    return np.asarray(cuts, dtype=np.uint16).reshape(-1, 4)


class TestPatterns(unittest.TestCase):
    def test_exact_eight_way_patterns_and_fixed_aliases(self):
        codes = np.r_[0, np.arange(255, 0, -1), 0, 0]
        n = len(codes)
        dense = np.zeros((16, 2, n), dtype=bool)
        dense[:8, 0] = ((codes[:, None] & table.B_BITS) != 0).T
        dense[8:, 1] = (codes[::-1, None] & table.B_BITS).T != 0
        fixed = np.array([0, 2, 2, 5, n - 1])
        events, projection = table.pattern_events(segments(dense), n, fixed, n - 2,
                                                  octets=np.arange(16).reshape(2, 8), panels=2)
        keys, counts, aggregate = table.summarize_patterns(events, groups=2, panels=2)
        rebuilt = np.zeros((3, 2, 2, 256), dtype=np.int64)
        for row, values in zip(rebuilt, counts, strict=True):
            row.ravel()[keys] = values
        np.testing.assert_array_equal(rebuilt.sum(2), aggregate)
        np.testing.assert_array_equal(rebuilt[0, 0, 0], np.bincount(codes, minlength=256))
        self.assertEqual(int(rebuilt[1, 0, 0, 0]), 2)
        self.assertEqual(int(rebuilt[1, 0, 0, 255]), 1)
        self.assertEqual(int(rebuilt[1, 0, 1, 0]), 1)
        np.testing.assert_array_equal(rebuilt[2, 0, 0], np.bincount(codes[1:-1], minlength=256))
        np.testing.assert_array_equal(projection[0, 0], codes[fixed])
        np.testing.assert_array_equal(projection[1, 1], codes[::-1][fixed])
        self.assertTrue((projection[0, 1] == 0).all())

    def test_exact_interval_intersections_with_missing_and_boundary_segments(self):
        rng = np.random.default_rng(67)
        dense = rng.binomial(1, .4, (21, 3, 35)).astype(bool)
        dense[3] = False
        dense[7] = True
        candidates = np.array([(i, i // 3) for i in range(21)])
        replacement = np.array([(0, 7), (7, 3), (3, 7), (13, 2)])
        got = dict(table.pass_intersections(segments(dense), dense.shape[-1],
                                            {'all': candidates, 'other': replacement}, 21, 3))
        for key, indices in [('all', candidates), ('other', replacement)]:
            np.testing.assert_array_equal(got[key], (dense[indices[:, 0]] & dense[indices[:, 1]]).sum(-1))
        empty = dict(table.pass_intersections(np.empty((0, 4), np.uint16), 10, {'all': candidates}, 21, 3))
        self.assertFalse(empty['all'].any())

    def test_failure_complement_keeps_both_endpoints_and_internal_gaps(self):
        joint = np.array([-1., 0., .25, .5, 3., np.inf])
        size = len(joint)
        cuts = np.array([[0, 0, 0, 0], [0, 0, 2, 3], [0, 0, 5, 5], [1, 0, 0, 5]])
        axis = dict(joint=joint, segments=cuts)
        self.assertEqual(list(table.gate_intervals(axis, 0, 0)),
                         [(0, 0, -np.inf, -1.), (2, 3, 0., .5), (5, 5, 3., np.inf)])
        self.assertEqual(list(table.gate_intervals(axis, 0, 0, False)), [(1, 1, -1., 0.), (4, 4, .5, 3.)])
        self.assertEqual(list(table.gate_intervals(axis, 1, 0, False)), [])
        self.assertEqual(list(table.gate_intervals(axis, 2, 0, False)), [(0, size - 1, -np.inf, np.inf)])
        first, last, longest = table.bounds(cuts, size, 3, 1)
        np.testing.assert_array_equal(first.ravel(), [0, 0, size])
        np.testing.assert_array_equal(last.ravel(), [5, 5, -1])
        np.testing.assert_array_equal(longest.ravel(), [2, 6, 0])


    def test_endpoint_activity_and_failure_counts(self):
        joint = np.array([-.5, 0., 2., np.inf])
        risk = np.array([-.5, 0., 2.])
        axis = dict(joint=joint, **dict.fromkeys(table.ex.SPLIT_FIELDS, risk))
        for is_concentrated in (True, False):
            axis.update(dict.fromkeys(table.ex.MASK_FIELDS, np.full(3, is_concentrated)))
            three, b_last = table.activity(axis)
            self.assertEqual(three, 0)
            want = (np.array([a[-1] for a in table.PALETTE]) == 'diffuse') == is_concentrated
            np.testing.assert_array_equal(b_last, np.where(want, 2, -1))
        cuts = np.array([[0, 0, 0, 3], [1, 0, 1, 1], [1, 0, 3, 3]], dtype=np.uint16)
        shape = (3, table.P)
        axis = dict(joint=joint, counts=np.zeros(shape, np.uint16), runs=np.zeros(shape, np.uint16),
                    fixed=np.zeros((3, table.Z), np.uint32))
        axis['counts'][:2, 0] = [4, 2]
        axis['runs'][:2, 0] = [1, 2]
        rules = table.rule_stats(axis, *table.bounds(cuts, len(joint), n=3))
        np.testing.assert_array_equal(rules[:, :4, 0], [[4, 1, 0, 0], [2, 2, 2, 2], [0, 0, 4, 1]])
        np.testing.assert_array_equal(rules[:, 8:10, 0], [[1, 1], [0, 1], [0, 0]])


class TestDesign(unittest.TestCase):
    def test_every_control_preserves_L_U_side_and_ablation_changes_one_arm(self):
        self.assertEqual(table.OCTETS.shape, (100, 8))
        np.testing.assert_array_equal(np.sort(table.OCTETS.ravel()), np.arange(800))
        for i, (low, upper, side) in enumerate(table.PALETTE):
            self.assertEqual([table.g.ACTIONS[j] for j in table.OCTETS[i]],
                             [(low, upper, other, side) for other in table.g.BKG])
        for name, pairs in table.ABLATIONS.items():
            self.assertEqual(len(set(pairs[:, 0])), len(pairs))
            for left, right in pairs:
                a, b = table.g.ACTIONS[left], table.g.ACTIONS[right]
                differing = [j for j, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
                expected = {'L': 0, 'U': 1, 'B': 2}.get(name[0])
                if name.startswith('U_side'):
                    expected = 3
                self.assertEqual(differing, [] if left == right else [expected])
                if name == 'B=L':
                    self.assertEqual(b[2], a[0])
                if name.startswith('U_D'):
                    self.assertEqual((a[1][2], b[1][2], a[1][3:]), ('R', 'O', b[1][3:]))
        self.assertEqual(len(table.g.REF), len(set(table.g.REF)))
        self.assertEqual(len(table.g.REF), 24)

    def test_raw_quality_and_equal_FPR_keep_their_own_gates(self):
        x = np.array([[1., 0., 0., .1, 0., .1, 1., 0., 0., .1, 0., .1, .1, 0.],
                      [1., 1., 0., .1, 0., 0., 1., 0., 0., .1, 0., .1, .1, .1]])
        delta, win = table.quality_against(x, np.zeros_like(x))
        np.testing.assert_array_equal(delta, x)
        np.testing.assert_array_equal(win, [[True, True, True, True, False, True, True],
                                           [False, True, True, False, False, True, False]])

    def test_byte_split_headers_and_readback(self):
        with TemporaryDirectory(dir='/tmp') as work:
            root = Path(work)
            scratch, dest = root / 'scratch', root / 'published'
            scratch.mkdir()
            signatures = {}
            table_writer = table.CsvShards(scratch, 'foo', signatures, limit=48)
            expected = [dict(axis='AC0001', state=str(k), text='a,bé') for k in range(10)]
            table_writer.add(expected)
            table_writer.close()
            self.assertGreater(len(signatures), 1)
            self.assertTrue(all(x['bytes'] <= 48 for x in signatures.values()))
            table.publish(scratch, dest, {'tables': signatures}, False)
            table.publish(scratch, dest, {'tables': signatures}, True)
            observed = []
            for name in signatures:
                with (dest / name).open() as fp:
                    observed.extend(csv.DictReader(fp))
            self.assertEqual(observed, expected)
            modified = dest / next(iter(signatures))
            modified.write_bytes(modified.read_bytes().replace(b'AC0001', b'AC0002'))
            with self.assertRaisesRegex(ValueError, 'archive hash'):
                table.publish(scratch, dest, {'tables': signatures}, True)


if __name__ == '__main__':
    unittest.main()
