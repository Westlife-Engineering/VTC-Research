"""Small independent enumeration checks. All images and scores are synthetic."""
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from restore_sides.restore import BINS, EFFECTS, PAIRS, STATES, STRATA, assignments, decompose, evaluate, strata


Y = np.asarray([0, 0, 0, 1, 1, 1, 2, 2])
GATE = np.asarray([False, True, True, False, True, False, True, False])
RISK = np.asarray([0., 2., 2., 0., 0., 1., 2., 5.])
SCORES = np.asarray([[0., 2.], [1., 1.], [1., 4.], [2., -1.], [3., 1.], [0., 1.], [0., 5.], [-1., 2.]])


def independent_groups(labels, risks, bins):
    return [(y, sum(r < x for r in risks) * bins // len(risks))
            for y, x in zip(labels, risks, strict=True)]


def random_line(blocks, gate, state):
    choices = []
    for block in sorted(set(blocks)):
        ids = [i for i, key in enumerate(blocks) if key == block]
        actual = tuple(i for i in ids if gate[i])
        side = 1 if block[0] == 0 else 0
        choices.append((actual,) if state[side] == 'O' else tuple(combinations(ids, len(actual))))
    for partition in product(*choices):
        yield frozenset(j for group in partition for j in group)


def enumerate_case(labels, risks, gate, scores, bins, state):
    blocks = independent_groups(labels, risks, bins)
    count = observed = 0
    change = [0, 0]
    mass = [0] * 4
    win = [0] * 4
    pos = [i for i, y in enumerate(labels) if y > 0]
    neg = [i for i, y in enumerate(labels) if y == 0]
    for line in random_line(blocks, gate, state):
        observed += 1
        change[0] += sum((i in line) != gate[i] for i in pos)
        change[1] += sum((j in line) != gate[j] for j in neg)
        for p, n in product(pos, neg):
            i, j = int(p in line), int(n in line)
            a, b = scores[p, i], scores[n, j]
            cell = 2 * i + j
            count += 1
            mass[cell] += 1
            win[cell] += 2 * int(a > b) + int(a == b)
    return ([Fraction(k, count) for k in mass], [Fraction(k, 2 * count) for k in win],
            [Fraction(k, observed * len(side)) for k, side in zip(change, (pos, neg), strict=True)])


class RestoreTests(unittest.TestCase):
    def test_all_states_and_rank_plans_against_exhaustive_pairs(self):
        randomization = assignments(Y, GATE, strata(Y, RISK))
        mass, wins = evaluate(SCORES, Y, randomization)
        for i, bins in enumerate((1, *BINS)):
            for j, state in enumerate(STATES):
                with self.subTest(bins=bins, state=state):
                    count, result, _ = enumerate_case(Y, RISK, GATE, SCORES, bins, state)
                    np.testing.assert_allclose(mass, np.asarray(count, float), atol=1.e-14, rtol=0.)
                    np.testing.assert_allclose(wins[i, j], np.asarray(result, float), atol=1.e-14, rtol=0.)

    def test_exchangeability_and_switches_against_exhaustive_line(self):
        observed = assignments(Y, GATE, strata(Y, RISK))
        for j, bins in enumerate((1, *BINS)):
            blocks = independent_groups(Y, RISK, bins)
            self.assertEqual(len(blocks), len(Y))
            lines = tuple(random_line(blocks, GATE, 'RR'))
            can_change = [(any((i in line) != GATE[i] for line in lines)) for i in range(len(Y))]
            expected_reachable = [np.mean(np.asarray(can_change)[mask]) for mask in (Y > 0, Y == 0)]
            _, _, changes = enumerate_case(Y, RISK, GATE, SCORES, bins, 'RR')
            np.testing.assert_allclose(observed.exchangeable[j], expected_reachable, rtol=0., atol=1.e-14)
            np.testing.assert_allclose(observed.expected_switch[j], np.asarray(changes, float),
                                       rtol=0., atol=1.e-14)

    def test_rank_boundaries_use_left_tie_position(self):
        design = strata(Y, RISK)
        for labels, bins in zip(design, (1, *BINS), strict=True):
            target = [int(y) * bins + rank for y, rank in independent_groups(Y, RISK, bins)]
            np.testing.assert_array_equal(labels, target)
        for b in strata(Y, np.ones(len(Y))):
            self.assertEqual(len(set(b)), 3)

    def test_anomaly_only_and_normal_only_interaction(self):
        assignment = assignments(Y, GATE, strata(Y, RISK))
        _, wins = evaluate(SCORES, Y, assignment)
        auc = wins.sum(-1)
        rr, or_, ro, oo = auc[0]
        split = dict(zip(EFFECTS, decompose(auc)[0], strict=True))
        self.assertNotAlmostEqual(or_ - rr, ro - rr)
        self.assertNotAlmostEqual(split['interaction'], 0.)
        self.assertAlmostEqual(split['anomaly_only'], or_ - rr)
        self.assertAlmostEqual(split['normal_only'], ro - rr)
        self.assertAlmostEqual(split['interaction'], oo - or_ - ro + rr)
        self.assertAlmostEqual(split['anomaly_mean'], ((or_ - rr) + (oo - ro)) / 2.)
        self.assertAlmostEqual(split['normal_mean'], ((ro - rr) + (oo - or_)) / 2.)
        self.assertAlmostEqual(split['total'], oo - rr)

    def test_all_scores_tied(self):
        observed = assignments(Y, GATE, strata(Y, RISK))
        mass, wins = evaluate(np.zeros_like(SCORES), Y, observed)
        np.testing.assert_allclose(wins, np.broadcast_to(.5 * mass, wins.shape), atol=1.e-14, rtol=0.)
        np.testing.assert_allclose(wins.sum(-1), .5, atol=1.e-14, rtol=0.)

    def test_all_high_or_all_low(self):
        for use_high in (False, True):
            observed = assignments(Y, np.full(len(Y), use_high), strata(Y, RISK))
            mass, wins = evaluate(SCORES, Y, observed)
            expected = np.zeros(len(PAIRS))
            expected[-1 if use_high else 0] = 1.
            np.testing.assert_array_equal(mass, expected)
            np.testing.assert_array_equal(observed.exchangeable, np.zeros((len(STRATA), 2)))
            np.testing.assert_array_equal(observed.expected_switch, np.zeros((len(STRATA), 2)))
            np.testing.assert_array_equal(wins, np.broadcast_to(wins[0, 0], wins.shape))

    def test_one_side_fixed_by_subtype(self):
        for side, g, same in ((0, GATE & (Y == 0), ((0, 1), (2, 3))),
                               (1, GATE | (Y == 0), ((0, 2), (1, 3)))):
            observed = assignments(Y, g, strata(Y, RISK))
            _, wins = evaluate(SCORES, Y, observed)
            self.assertTrue((observed.exchangeable[:, side] == 0.).all())
            self.assertTrue((observed.expected_switch[:, side] == 0.).all())
            for a, b in same:
                np.testing.assert_allclose(wins[:, a], wins[:, b], atol=1.e-14, rtol=0.)

    def test_only_p3_conditioning_removes_normal_exchange(self):
        risk = np.asarray([0., 2., 2., 0., 0., 1., 2., 5.])
        observed = assignments(Y, GATE, strata(Y, risk))
        _, wins = evaluate(SCORES, Y, observed)
        self.assertGreater(observed.exchangeable[0, 1], 0.)
        self.assertEqual(observed.exchangeable[-1, 1], 0.)
        np.testing.assert_array_equal(wins[-1, 0], wins[-1, 2])
        np.testing.assert_array_equal(wins[-1, 1], wins[-1, 3])
        self.assertTrue((np.diff(observed.exchangeable, axis=0) <= 0.).all())
        self.assertTrue((np.diff(observed.expected_switch, axis=0) <= 0.).all())

    def test_p14c_checked_state_fields(self):
        from restore_sides.analyze import score_rows
        randomization = assignments(Y, GATE, strata(Y, RISK))
        meta = dict(dataset='synthetic', category='sample', signal='probe', t=1.5,
                    kind='actual', mode='U', arm='U', center=1)
        row = {k: str(v) for k, v in meta.items()}
        for condition, state in (('subtype', 'RR'), ('observed', 'OO')):
            count, result, _ = enumerate_case(Y, RISK, GATE, SCORES, 1, state)
            row['auroc_native_' + condition] = float(sum(result))
            for c, item in enumerate(PAIRS):
                row['mass_' + condition + '_' + item] = float(count[c])
                row['win_' + condition + '_' + item] = float(result[c])
        row['auroc_mean_within'] = row['auroc_native_observed'] - row['auroc_native_subtype']
        result, error = score_rows(meta, SCORES, Y, randomization, row, .8)
        self.assertLess(error, 1.e-14)
        self.assertEqual([r['stratum'] for r in result], list(STRATA))
        self.assertTrue(all(r['native_cut'] == .8 for r in result))
        self.assertAlmostEqual(result[0]['auroc_RR'], row['auroc_native_subtype'])
        self.assertAlmostEqual(result[0]['auroc_OO'], row['auroc_native_observed'])

    def test_summary_matrix_preserves_paired_cell_contributions(self):
        from restore_sides import publish
        scores = (SCORES, SCORES[:, ::-1])
        randomization = assignments(Y, GATE, strata(Y, RISK))
        grid = (('probe', 2.),)
        by_mode = {}
        for mode, panel in zip(('U', 'G'), scores, strict=True):
            mass, wins = evaluate(panel, Y, randomization)
            auc = wins[0].sum(-1)
            effect = decompose(auc)
            by_mode['probe', '2.0', mode, 'actual', 'subtype'] = dict(zip(
                publish.NUMERIC, np.r_[auc, effect, mass, wins[0].ravel()], strict=True))
        with patch.object(publish, 'GRID', grid):
            observed = publish.matrix(by_mode, 'subtype', 'actual')
        self.assertEqual(observed.shape, (2, 1, len(publish.NUMERIC)))
        actual = [float(sum(enumerate_case(Y, RISK, GATE, panel, 1, 'OO')[1])) for panel in scores]
        self.assertAlmostEqual(observed[1, 0, 3] - observed[0, 0, 3], actual[1] - actual[0])

    def test_pooled_weights_all_products_and_no_independent_threshold_count(self):
        from restore_sides.publish import OUTCOMES, PRODUCTS, WINDOWS, collect_pooled, summary_row
        from restore_sides.analyze import KINDS
        rows = []
        for ds, n in PRODUCTS.items():
            for i, stratum, window, kind in product(range(n), STRATA, WINDOWS, KINDS):
                changed = int(i == 0 and ds == 'MVTec')
                npoints = 120 if window == 'center' else 264
                entry = np.zeros(len(OUTCOMES))
                entry[:4] = np.asarray([0., .1, .2, .4]) * changed
                entry[4:] = decompose(entry[:4])
                rows.append(summary_row(dict(dataset=ds, window=window, kind=kind, stratum=stratum,
                                             points=npoints, changed=changed),
                                        np.broadcast_to(entry, (npoints, len(entry)))))
        pool = collect_pooled(rows)
        overall = next(row for row in pool if (row['dataset'], row['window']) == ('ALL', 'center'))
        mvt = next(row for row in pool if (row['dataset'], row['window']) == ('MVTec', 'full'))
        self.assertEqual(overall['products'], 28)
        self.assertEqual(overall['changed'], 1)
        self.assertAlmostEqual(overall['auroc_OO'], .4 / 28)
        self.assertEqual(overall['positive_auroc_OO'], 120)
        self.assertAlmostEqual(mvt['auroc_OO'], .4 / 15)
        self.assertEqual(mvt['positive_auroc_OO'], 264)


if __name__ == '__main__':
    unittest.main()

