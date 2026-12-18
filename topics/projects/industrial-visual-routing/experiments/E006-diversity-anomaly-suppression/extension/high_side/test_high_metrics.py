"""Independent synthetic checks for P21c, including a two-direction parent receipt."""
from itertools import combinations
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

import high_metrics as m


class TieGroups(unittest.TestCase):
    def test_exhaustive_hypergeometric(self):
        for n in range(1, 8):
            for positives in range(n+1):
                for size in range(n+1):
                    for ahead, ahead_pos in ((0, 0), (5, 2), (11, 7)):
                        p_at_end = (ahead_pos + positives) / (ahead + n)
                        total_pos = 13
                        draws = []
                        for first in combinations(range(n), size):
                            selected_pos = sum(i < positives for i in first)
                            contribution = 0 if not size else (
                                selected_pos * (ahead_pos + selected_pos) / (ahead + size))
                            draws.append((contribution - selected_pos*p_at_end) / total_pos)
                        estimate = m.expected_split(n, positives, size, ahead, ahead_pos, total_pos)
                        self.assertAlmostEqual(estimate, np.mean(draws), places=15)

    def test_priority_and_mass_closure(self):
        rng = np.random.default_rng(27)
        for _ in range(30):
            y = np.array([0, 1, *rng.integers(0, 2, 20)])
            flag = rng.integers(0, 2, len(y))
            scores = (rng.integers(-4, 5, len(y))/8 + rng.integers(0, 2, len(y))*1.e-8)
            for score in (scores, m.rounded(scores)):
                head, groups = m.tie_groups(y, flag, score)
                reverse, flipped = m.tie_groups(y, 1-flag, score)
                _, unique_rank = np.unique(score, return_inverse=True)
                expected = [average_precision_score(y, a) for a in (
                    unique_rank, unique_rank*2+flag, unique_rank*2-flag)]
                np.testing.assert_allclose(head[:3], expected, rtol=0, atol=1.e-15)
                np.testing.assert_array_equal(head, reverse[[0, 2, 1, 4, 3]])
                np.testing.assert_array_equal(groups, flipped[:, [0, 3, 4, 1, 2, 5, 7, 6, 9, 8]])
                np.testing.assert_array_equal(head, groups[:, 5:].sum(0))
                for x, ln, lp, hn, hp in groups[:, :5]:
                    same = score == x
                    counts = [(same & (flag == h) & (y == p)).sum()
                              for h, p in ((0, 0), (0, 1), (1, 0), (1, 1))]
                    np.testing.assert_array_equal((ln, lp, hn, hp), counts)

    def test_rounding_merge_and_unsplit(self):
        y = np.array([0, 1, 0, 1])
        flag = np.array([0, 1, 0, 0])
        scores = np.array([.125, .125-1.e-8, .125+1.e-8, -.125])
        original, groups = m.tie_groups(y, flag, scores)
        merged, new = m.tie_groups(y, flag, m.rounded(scores))
        self.assertEqual(groups.shape[0], 4)
        self.assertEqual(new.shape[0], 2)
        np.testing.assert_array_equal(original, [original[0]]*3 + [0., 0.])
        self.assertGreater(merged[1], merged[0])
        np.testing.assert_array_equal(new[0, :5], [.125, 2, 0, 0, 1])
        np.testing.assert_array_equal(m.rounded([.0625, -.0625, .1875, -.1875]), [0, 0, .25, -.25])


class FixedEndpoints(unittest.TestCase):
    def test_every_deletion_against_sklearn(self):
        rng = np.random.default_rng(29)
        for i in range(25):
            y = np.array([0, 0, 1, 1, *rng.integers(0, 2, i)])
            score = rng.integers(-4, 5, len(y)) / 8
            for x in (score, score + rng.integers(0, 2, len(y))*1.e-8,
                      np.zeros(len(y)), np.arange(len(y), dtype=float)):
                values, deleted, _ = m.endpoint(y, x)
                np.testing.assert_allclose(values, [average_precision_score(y, x), roc_auc_score(y, x)],
                                           rtol=0, atol=1.e-15)
                for j in range(len(y)):
                    keep = np.arange(len(y)) != j
                    np.testing.assert_allclose(deleted[j], [average_precision_score(y[keep], x[keep]),
                                                           roc_auc_score(y[keep], x[keep])],
                                               rtol=0, atol=1.e-15)

    def test_transition_and_reverse(self):
        y = np.array([0, 0, 0, 1, 1, 1, 0])
        a = np.array([2., 1., 0., 1., 0., 3., -1.])
        b = np.array([1., 0., 0., -1., 1., 1., 1.])
        va, _, sa = m.endpoint(y, a)
        vb, _, sb = m.endpoint(y, b)
        pair = m.transition(sa, sb)
        reference = np.zeros((3, 3), dtype=int)
        for p in np.flatnonzero(y):
            for n in np.flatnonzero(1-y):
                left = int(a[p] > a[n]) - int(a[p] < a[n]) + 1
                right = int(b[p] > b[n]) - int(b[p] < b[n]) + 1
                reference[left, right] += 1
        np.testing.assert_array_equal(pair, reference)
        np.testing.assert_array_equal(m.margin_auc(pair), [va[1], vb[1]])
        np.testing.assert_array_equal(pair.T, m.transition(sb, sa))

    def test_invalid_class_support(self):
        with self.assertRaisesRegex(ValueError, 'must preserve both classes'):
            m.endpoint(np.array([1, 0, 0]), np.array([0., 0., .125]))


class SignedPieces(unittest.TestCase):
    def test_unrelated_static_score_never_enters_high_side_diagnostic(self):
        import high_compute as h

        y = np.array([0, 1]*4)
        gate = np.array([[True, True, True, True, True, True, False, False],
                         [False, False, True, True, True, True, True, True]])
        score = np.column_stack((np.arange(8)/8, np.full(8, .013264), np.zeros(8)))
        with (patch.object(h, 'HIGH_COLUMNS', (0, 2)),
              patch.object(h, 'STATIC', ('L', 'expert', 'W')),
              patch.object(h, 'sampled_endpoint_checks', return_value={})):
            values, deletions, _, _ = h.high_endpoints(dict(y=y, gate=gate, scores=score))
        self.assertTrue(np.isnan(values[:, 1]).all())
        self.assertTrue(np.isfinite(values[:, [0, 2]]).all())
        self.assertTrue(all(np.isnan(by_gate[1]).all() for by_gate in deletions))

    def test_same_gate_reverse_omissions(self):
        import high_compute as h

        y = np.array([0, 1]*5)
        gate = np.array([[True]*8 + [False]*2, [False]*2 + [True]*8])
        scores = np.array([[2, 3, 1, 1, 2, 0, 2, 3, 1, 1],
                           [1, 0, 3, 3, 1, 2, 1, 3, 3, 3]]) / 8
        values = np.empty((2, 2, 2, 2))
        deletions = np.empty((2, 2, 2, 8, 2))
        for g, mask in enumerate(gate):
            for col, scores0 in enumerate(scores):
                for mode, x in enumerate((scores0[mask], m.rounded(scores0[mask]))):
                    values[g, col, mode], deletions[g, col, mode], _ = m.endpoint(y[mask], x)
        data = dict(y=y, gate=gate, delta=np.array([.125, -.125]))
        columns = {'low': np.array([0, 1]), 'high': np.array([1, 0])}
        reverse = (np.array([0]), np.array([1]))
        with (patch.object(h, 'F', ('AB', 'BA')), patch.object(h.ov, 'pairs', return_value=reverse),
              patch.object(h.s, 'GATE', np.array([0, 0])), patch.object(h.s, 'NAMES', columns)):
            result = h.static_directions(data, values, deletions)
        difference = deletions[0, 1] - deletions[0, 0]
        np.testing.assert_array_equal(result['extrema'][0, ..., 0], difference.min(axis=1))
        np.testing.assert_array_equal(result['extrema'][0, ..., 1], difference.max(axis=1))
        np.testing.assert_array_equal(result['extrema_query'][0, ..., 0], difference.argmin(axis=1))
        np.testing.assert_array_equal(result['extrema_query'][0, ..., 1], difference.argmax(axis=1))
        np.testing.assert_array_equal(result['omission_counts'].sum(axis=-1), np.full((2, 2, 2, 2), 4))

    def test_rebuild_all_columns_and_catch_changes(self):
        import high_compute as h

        y = np.array([0, 1]*6)
        flags = np.array([[1, 0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0],
                          [1, 1, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1]])
        score = np.array([[ 2,  2,  1, 1, 0, 0, 0,  3, 1, 2, 1, -1],
                          [-1, -1, -2, 3, 1, 1, 0, -1, 0, 1, 2,  1]]) / 8
        score[0, 1] += 1.e-8
        score[1, 1] -= 1.e-8
        delta = np.array([1.e-7, -1.e-7])
        static_ids = {'low': np.array([0, 1]), 'high': np.array([1, 0])}
        w = np.where(flags, score[::-1], score)
        a = m.rounded(score[0] - score[1])
        old_head, old_blocks = [], []
        for i in range(2):
            entries = [h.t.e.evaluate(y, flags[i], x, shift) for x, shift in (
                (score[i], delta[i]), (w[i], -delta[i]), (a, delta[i]))]
            old_head.append(np.stack([row[0] for row in entries]))
            old_blocks.extend(row[1] for row in entries)
        heads = np.stack(old_head)
        lookup = np.r_[0, np.cumsum([len(rows) for rows in old_blocks])]
        z = dict(y=y, t=flags, delta=delta, x=score, w=w, a=a, expected=heads[:, :, [0, 3]])
        values = np.empty((2, 2, 2, 2))
        signs = []
        for g, choose in enumerate(flags.astype(bool)):
            by_end = []
            for col, x in enumerate(score[:, choose]):
                summary = [m.endpoint(y[choose], ss) for ss in (x, m.rounded(x))]
                values[g, col] = [row[0] for row in summary]
                by_end.append(np.stack([row[2] for row in summary]))
            signs.append(np.stack(by_end))
        flat = np.concatenate(old_blocks)
        with patch.object(h.s, 'GATE', np.array([0, 1])), patch.object(h.s, 'NAMES', static_ids):
            got, error = h.piece_arrays((0, 2), heads, flat, lookup, z, signs, values)
            self.assertLess(error, 1.e-14)
            self.assertEqual(got['heads'].shape, (2, 3, 2, 5))
            self.assertEqual(got['transitions'].shape, (2, 2, 3, 3))
            self.assertEqual(len(got['offsets']), 13)
            self.assertEqual(got['offsets'][-1], len(got['groups']))
            bad_group = flat.copy()
            bad_group[-1, 1] += 1
            with self.assertRaisesRegex(ValueError, 'original group counts'):
                h.piece_arrays((0, 2), heads, bad_group, lookup, z, signs, values)
            bad_head = heads.copy()
            bad_head[1, 2, 2] += .01
            with self.assertRaisesRegex(ValueError, 'group contributions'):
                h.piece_arrays((0, 2), bad_head, flat, lookup, z, signs, values)


if __name__ == '__main__':
    unittest.main()
