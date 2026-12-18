"""Synthetic rational, sklearn and replay witnesses for P14f."""
from collections import defaultdict
from fractions import Fraction
from itertools import product
import unittest
from unittest.mock import patch

import numpy as np

import counterfactual as cf


def rational_oracle(scores, labels, inside):
    pos = [i for i, flag in enumerate(labels) if flag]
    neg = [i for i, flag in enumerate(labels) if not flag]
    wins, counts = [], []
    for pi, ni in ((True, True), (False, False), (True, False), (False, True)):
        comparisons = [(i, j) for i in pos for j in neg if inside[i] == pi and inside[j] == ni]
        counts.append(len(comparisons))
        wins.append(sum(2 if scores[i] > scores[j] else 1 if scores[i] == scores[j] else 0
                        for i, j in comparisons))
    rates = [Fraction(w, 2 * n) for w, n in zip(wins, counts, strict=True)]
    contributions = [Fraction(w, 2 * sum(counts)) for w in wins]

    def ap(available, marked):
        source = [i for i in pos if marked[i]]
        denominator = sum(available[i] for i in pos)
        precisions = []
        for i in source:
            block = [j for j, value in enumerate(scores) if available[j] and value >= scores[i]]
            precisions.append(Fraction(sum(labels[j] for j in block), len(block)))
        return sum(precisions) / denominator

    all_rows = [True] * len(scores)
    public_ap = ap(all_rows, all_rows)
    ap_inside = ap(all_rows, inside)
    ap_outside = ap(all_rows, [not item for item in inside])
    group_ap = ap(inside, inside)
    values = [sum(contributions), rates[0], rates[1], *contributions,
              public_ap, ap_inside, ap_outside, group_ap]
    return np.asarray(values, dtype=np.float64), np.array([*wins, sum(wins)])


class CounterfactualTest(unittest.TestCase):
    def setUp(self):
        self.labels = np.array([True, False, True, False, True, False, True, False])
        self.inside = np.array([True, True, True, True, False, False, False, False])
        self.native = np.array([2., 3., 5., 1., 2., 4., 3., 2.])
        self.v = self.native[self.inside]
        self.s = np.array([3., 2., 4., 1.])
        self.delta = np.float64(1.5)

    def test_fraction_with_ties(self):
        values = [Fraction(n, 4) for n in (8, 12, 8, 4, 8, 16, 12, 8)]
        rows = np.array([values, values[::-1], [Fraction(1, 4)] * len(values)], dtype=np.float64)
        metrics, wins = cf.rank_metrics(rows, self.labels, self.inside)
        for j, seq in enumerate((values, values[::-1], [Fraction(1, 4)] * len(values))):
            expect, expect_wins = rational_oracle(seq, self.labels, self.inside)
            np.testing.assert_allclose(metrics[j], expect, rtol=0, atol=1e-15)
            np.testing.assert_array_equal(wins[j], expect_wins)
        self.assertEqual(metrics[2, 0], .5)
        self.assertEqual(metrics[2, 7], .5)

    def test_half_even_and_neighbors(self):
        vals = np.array([1 / 128, 3 / 128, -1 / 128, -3 / 128, 1.2345675, -1.2345675])
        around = np.stack([np.nextafter(vals, -np.inf), vals, np.nextafter(vals, np.inf)])
        expected = [float(Fraction(round(Fraction.from_float(float(v)) * 10**6), 10**6))
                    for v in around.ravel()]
        np.testing.assert_array_equal(cf.rounded(around).ravel(), expected)
        np.testing.assert_array_equal(cf.rounded(vals[:4]), [.007812, .023438, -.007812, -.023438])

    def test_sklearn_with_tied_scores(self):
        rng = np.random.default_rng(131)
        labels = np.arange(104) % 3 == 0
        inside = np.arange(104) < 29
        scores = rng.integers(-20, 20, (32, 104)).astype(np.float64) / 4
        values, wins = cf.rank_metrics(scores, labels, inside)
        numeric = [cf.METRICS.index(metric) for metric in ('auroc', 'auroc_inside', 'auroc_outside', 'ap', 'ap_inside')]
        direct = np.stack([cf.independent_metrics(row, labels, inside) for row in scores])
        np.testing.assert_allclose(values[:, numeric], direct, rtol=0, atol=1e-15)
        np.testing.assert_array_equal(wins[:, :4].sum(axis=1), wins[:, 4])
        np.testing.assert_allclose(values[:, 3:7].sum(axis=1), values[:, 0], rtol=0, atol=1e-15)
        np.testing.assert_allclose(values[:, 8:10].sum(axis=1), values[:, 7], rtol=0, atol=1e-15)

    def test_observed_and_background(self):
        a = cf.observed(self.v, self.s, self.delta)
        full = cf.with_group(self.native, self.inside, a)
        np.testing.assert_array_equal(full[0], self.native)
        np.testing.assert_array_equal(full[:, ~self.inside], np.tile(self.native[~self.inside], (4, 1)))
        np.testing.assert_array_equal(full[1, self.inside], self.s)
        np.testing.assert_array_equal(full[2, self.inside], self.v + self.delta)
        np.testing.assert_array_equal(full[3, self.inside], self.s + self.delta)
        metric, wins = cf.rank_metrics(full, self.labels, self.inside)
        np.testing.assert_array_equal(wins[:, 1], np.repeat(wins[0, 1], 4))
        np.testing.assert_array_equal(metric[:2, 1], metric[2:, 1])

    def test_paired_orders_and_leave_one(self):
        labels = self.labels[self.inside]
        full = cf.permutations(len(labels), 128)
        np.testing.assert_array_equal(full, cf.permutations(len(labels), 128))
        orders = cf.restrict_orders(full, np.ones(len(labels), dtype=bool), labels)
        np.testing.assert_array_equal(orders[0], full)
        self.assertGreater(len(np.unique(full, axis=0)), 8)
        for drop in (1, 3):
            keep = np.arange(len(labels)) != drop
            filtered = cf.restrict_orders(full, keep, labels)
            for rep, order in enumerate(full):
                base = [i for i in order if keep[i]]
                np.testing.assert_array_equal(filtered[0, rep], base)
                for kind in (False, True):
                    np.testing.assert_array_equal(filtered[1, rep, labels[keep] == kind],
                                                  [i for i in base if labels[i] == kind])
            by_label = [np.unique(filtered[1, :, labels[keep] == y]) for y in (False, True)]
            self.assertNotIn(drop, np.concatenate(by_label))

    def test_only_differences_moved(self):
        labels = self.labels[self.inside]
        keep = np.array([True, True, True, False])
        orders = cf.restrict_orders(cf.permutations(4, 19), keep, labels)
        permuted = cf.permuted(self.v, self.s, self.delta, keep, orders)
        for k, i in product(range(2), range(19)):
            direct = np.array([vv + (self.s[index] - self.v[index])
                               for vv, index in zip(self.v[keep], orders[k, i], strict=True)])
            np.testing.assert_array_equal(permuted[k, 0, i], direct)
            np.testing.assert_array_equal(permuted[k, 1, i], direct + self.delta)

    def test_round_after_shift(self):
        v = np.array([0.00000049])
        s = np.array([0.00000051])
        d = np.float64(0.00000049)
        actual = cf.rounded(cf.observed(v, s, d))[:, 0]
        np.testing.assert_array_equal(actual, [0., .000001, .000001, .000001])

    def test_contrast_and_tail_definitions(self):
        arms = np.array([[1., 2.], [3., 6.], [4., 1.], [9., 7.]])
        effects = cf.contrasts(arms)
        np.testing.assert_array_equal(effects['response_shift_interaction'], [3., 2.])
        np.testing.assert_array_equal(effects['restore_total'], [8., 5.])
        synthetic = np.stack([np.stack([arms[1]] * 3), np.stack([arms[3]] * 3)])
        for key, value in cf.permutation_contrasts(arms, synthetic).items():
            np.testing.assert_array_equal(value, np.tile(effects[key], (3, 1)))
        summary = cf.compare(1., np.array([0., 1., 1., 2., 4.]))
        self.assertEqual(tuple(summary[k] for k in ('below', 'equal', 'above')), (1, 2, 2))
        self.assertEqual(tuple(summary[k] for k in ('lower_tail', 'upper_tail', 'midrank')), (3, 4, .4))

    def test_identity_rounding_of_effects(self):
        # With four group positions, identity can be supplied explicitly as a draw.
        v = self.v
        s = v + .5
        orders = np.broadcast_to(np.arange(len(v)), (2, 3, len(v)))
        raw = cf.permuted(v, s, self.delta, np.ones(len(v), dtype=bool), orders)
        obs = cf.observed(v, s, self.delta)
        metric, wins, dist, dist_wins = cf.evaluate(self.native, self.labels, self.inside, obs, raw)
        for j, k, d, i in product(range(2), range(2), range(2), range(3)):
            arm = 1 + 2 * d
            np.testing.assert_array_equal(dist[j, k, d, i], metric[j, arm])
            np.testing.assert_array_equal(dist_wins[j, k, d, i], wins[j, arm])

    def test_invalid_populations(self):
        with self.assertRaises(ValueError):
            cf.rank_metrics(self.native[None], self.labels, self.labels)
        with self.assertRaises(ValueError):
            cf.rank_metrics(self.native.astype(np.float32)[None], self.labels, self.inside)
        with self.assertRaises(ValueError):
            cf.rank_metrics(np.full_like(self.native[None], np.nan), self.labels, self.inside)

    def test_synthetic_case_summary_and_audit(self):
        import analyze
        from analysis6 import tabulate

        tables = defaultdict(list)
        base = cf.permutations(len(self.v), 7)
        full = None
        for case, drop in (('full', -1), ('drop_1', 1)):
            keep = np.arange(len(self.v)) != drop
            kept_rows = np.arange(len(self.native)) != drop
            y, inside, native = self.labels[kept_rows], self.inside[kept_rows], self.native[kept_rows]
            picks = cf.restrict_orders(base, keep, self.labels[self.inside])
            chosen = cf.observed(self.v[keep], self.s[keep], self.delta)
            shuffled = cf.permuted(self.v, self.s, self.delta, keep, picks)
            pts, wins, dist, perm_wins = cf.evaluate(native, y, inside, chosen, shuffled)
            with patch.object(analyze, 'AUDIT_DRAWS', (0, 3, 6)):
                audited, error = analyze.sklearn_audit(native, y, inside, chosen, shuffled, pts, dist)
            self.assertEqual(audited, 32)
            self.assertLessEqual(error, 1e-15)
            analyze.case_tables(tables, dict(case=case), y, inside, pts, wins, dist, perm_wins, full)
            if full is None:
                full = [cf.contrasts(est) for est in pts]
        self.assertEqual({k: len(rows) for k, rows in tables.items()},
                         dict(arms=16, pairs=80, effects=264, permutations=440))
        self.assertEqual(sum('change_vs_full' in row for row in tables['effects']), 132)
        for row in tables['permutations']:
            self.assertEqual(row['below'] + row['equal'] + row['above'], 7)
        for table in tables.values():
            self.assertEqual(tabulate(table).count(b'\n'), len(table) + 1)


if __name__ == '__main__':
    unittest.main()
