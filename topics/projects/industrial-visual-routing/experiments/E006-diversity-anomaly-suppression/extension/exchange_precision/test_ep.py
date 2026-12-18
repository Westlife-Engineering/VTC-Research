"""Check AP accounting and actual intermediate scenes by direct enumeration."""

import unittest

import numpy as np

import ep_compute as ep


def precision(y, score, present):
    result = {}
    for i in np.flatnonzero(y & present):
        top = (score >= score[i]) & present
        result[i] = float(y[top].sum() / top.sum())
    return result


def literal(y, gate, low, high, exchange, moved, endpoint, region):
    member = gate.copy()
    for k in moved:
        member[exchange[k]] ^= True
    score = (low, high, np.where(member, high, low))[endpoint]
    present = (member, ~member, np.ones_like(member))[region]
    by_image = precision(y, score, present)
    pair = score[y & present, None] - score[None, ~y & present]
    auc = ((pair > 0) + .5 * (pair == 0)).mean()
    return np.mean(list(by_image.values())), auc, by_image


class ExchangePrecisionTest(unittest.TestCase):
    def setUp(self):
        self.y = np.tile([False, False, True, True], 4)
        self.gate = np.tile([True, False, True, False], 4)
        truth = self.y.astype(int)
        truth[10:12] = 2
        truth[14:16] = 2
        self.truth = truth
        self.assignment, self.match = ep.ee.assignments(
            truth, self.gate, np.ones_like(self.y), np.zeros((5, len(truth))), np.zeros(len(truth))
        )
        left = np.array([.1, .17, .51, .52, .3, .27, .8, .73, .6, .5, .3, .27, .7, .5, .3, .51])
        right = np.array([.55, .67, .11, .32, .3, .77, .1, .23, .6, .5, .3, .67, .7, .5, .8, .51])
        raw = np.column_stack((left, right))
        self.scores = np.stack((raw, (8 * raw).round() / 8))

    def check_scores(self, scores):
        y, gate, assignments = self.y, self.gate, self.assignment
        result, audit = ep.calculate(y, gate, scores, assignments)
        for a, actors in enumerate(assignments):
            for m, (low, high) in enumerate(scores.swapaxes(-2, -1)):
                for endpoint in range(3):
                    for region in range(3):
                        expected = literal(y, gate, low, high, actors, (0, 1) if a else (),
                                           endpoint, region)
                        np.testing.assert_allclose(result['metrics'][a, m, endpoint, region],
                                                   expected[:2], atol=1e-15, rtol=0)
                for c, (endpoint, region) in enumerate(ep.CHANNEL_COORDS):
                    def evaluated(moves):
                        return literal(y, gate, low, high, actors, moves if a else (),
                                       endpoint, region)

                    p0, _, old = evaluated(())
                    p2, _, new = evaluated((0, 1))
                    first_h = evaluated((0,))[0]
                    first_l = evaluated((1,))[0]
                    moved = set(actors) if a else set()
                    kept = (old.keys() & new.keys()) - moved
                    entering = sum(new[i] for i in new.keys() & moved) / len(old)
                    leaving = sum(old[i] for i in old.keys() & moved) / len(old)
                    retained = sum(new[i] - old[i] for i in kept) / len(old)
                    np.testing.assert_allclose(result['ap_terms'][a, m, c],
                                               [entering, leaving, entering - leaving, retained],
                                               atol=1e-15, rtol=0)
                    np.testing.assert_allclose(result['intermediate_ap'][a, m, c],
                                               [first_h, first_l], atol=1e-15, rtol=0)
                    np.testing.assert_allclose(result['order_average'][a, m, c],
                                               [(first_h-p0 + p2-first_l) / 2,
                                                (first_l-p0 + p2-first_h) / 2],
                                               atol=1e-15, rtol=0)
        self.assertLessEqual(max(audit.values()), ep.TOL)
        return result

    def test_exact_and_quantized_ties_with_moving_positives_and_negatives(self):
        result = self.check_scores(self.scores)
        self.assertTrue(np.any(result['ap_terms'][..., 2]))
        self.assertTrue(np.any(result['ap_terms'][..., 3]))
        self.assertTrue(np.any(result['order_average'][:, :, 4]))

    def test_one_tie_still_recomputes_changed_intermediate_prevalence(self):
        result = self.check_scores(np.full_like(self.scores, .125))
        self.assertTrue(np.any(result['intermediate_ap'][1:, :, :4] !=
                               result['intermediate_ap'][0, :, :4]))
        self.assertFalse(np.any(result['ap_terms'][..., 2:]))
        np.testing.assert_array_equal(result['ap_terms'][..., 0], result['ap_terms'][..., 1])
        np.testing.assert_allclose(result['order_average'].sum(axis=-1), 0, atol=1e-15, rtol=0)

    def test_native_contrasts_and_flags(self):
        metrics, pairs = ep.ee.evaluate(self.y, self.scores[..., 0], self.scores[..., 1],
                                         self.gate, self.assignment)
        result, _ = ep.calculate(self.y.astype(np.int8), self.gate, self.scores, self.assignment)
        native = ep.ee.contrasts(metrics, pairs)
        np.testing.assert_allclose(result['metrics'], metrics, atol=1e-15, rtol=0)
        flags = ep.comparisons(result['metrics'])
        expected = ep.ee.se.flags(native)
        np.testing.assert_array_equal(flags['flags'], expected)
        np.testing.assert_array_equal(flags['lost'], expected[0] & ~expected)
        np.testing.assert_array_equal(flags['precision_flags'], ep.ee.se.flags(native[..., None, :]))
        delta = ep.signed_ap(result['ap_terms'])[..., 2:].sum(axis=-1)
        np.testing.assert_allclose(delta, flags['margins'][..., :3, 0] -
                                   flags['margins'][0, ..., :3, 0], atol=1e-15, rtol=0)

    def test_baseline_only(self):
        assignment = self.assignment[:1]
        result, _ = ep.calculate(self.y, self.gate, self.scores, assignment)
        self.assertFalse(np.any(result['ap_terms']))
        self.assertFalse(np.any(result['order_average']))
        self.assertFalse(np.any(ep.comparisons(result['metrics'])['lost']))


if __name__ == '__main__':
    unittest.main()
