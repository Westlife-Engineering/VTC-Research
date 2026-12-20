"""The weighted planning simulator must agree with literal resampling of full objects."""
import unittest
import numpy as np

from real_eval.latency_power import evaluate, profile, ratios, trials


def paired():
    pairs = []
    for cat in range(2):
        for group in range(2):
            for direction in ("forward", "reverse"):
                for qid in range(1 + group):
                    k = 1 + len(pairs)
                    full = dict(category=cat, group=2 * cat + group, id=(cat, group, qid),
                                direction=direction, e2e=10 + k * 1.125)
                    pairs.append((full, dict(full, e2e=5 * (k % 3 + 1))))
    return pairs


class TestTimingPlanning(unittest.TestCase):
    def test_weighted_linear_quantiles(self):
        rows = paired()
        observations = profile(rows, expected_classes=2)
        weights = np.array([[1,1,1,1], [2,0,2,0], [1,4,0,5], [0,128,35,93]])
        answers = []
        for multiplicity in weights:
            full, cand = np.array([[l["e2e"], r["e2e"]] for l, r in rows
                                  for _ in range(multiplicity[l["group"]])]).T
            answers.append(np.quantile(cand, [.5,.95]) / np.quantile(full, [.5,.95]))
        np.testing.assert_allclose(ratios(observations, weights), answers, rtol=1e-13, atol=0)

    def test_reject_missing_duplicate_or_different_pair(self):
        rows = paired()
        for damaged in (rows[:-1], rows[1:] + [rows[-1]], [(rows[0][0], rows[1][1]), *rows[1:]]):
            with self.assertRaises(ValueError):
                profile(damaged, expected_classes=2)

    def test_boundary_exact_ties_remain_inclusive(self):
        pilot = np.array([.762, .81])
        scale = .90 / pilot[0]
        self.assertGreater(pilot[0] * scale, .90)
        points = np.array([[[.762, .81], [.73, .8], [.78, .83]]] * 3)
        points[1, 0, 0] = np.nextafter(.762, np.inf)
        points[2, 0, 0] = np.nextafter(.762, 0.)
        speed = np.array([1.21, 1.21, 1.21])
        row = evaluate((points, speed), pilot, scale, target=.90)
        self.assertEqual(row['population_p50_ratio'], .90)
        self.assertEqual(row['timing_pass'], 2/3)
        speed[0] = scale
        self.assertEqual(evaluate((points, speed), pilot, scale, target=.90)['timing_pass'], 1/3)
        with self.assertRaises(ValueError):
            evaluate((points, speed), pilot, scale, target=.85)

    def test_draws_and_decisions(self):
        profiles = profile(paired(), expected_classes=2)
        run = lambda: trials(profiles, 4, categories=2, outer=3, inner=20)
        for left, right in zip(run(), run(), strict=True):
            np.testing.assert_equal(left, right)
        points = np.array([[[.9, 1], [.8, .95], [.95,1.05]]] * 3)
        points[1, 2, 1] = 1.051
        speed = np.array([1.01, 1.01, 1.0])
        row = evaluate((points, speed), np.array([.89, 1.01]), 1.)
        self.assertEqual(row["timing_pass"], 1/3)
        self.assertEqual(row["p50_pass"], 2/3)
        self.assertEqual(row["p95_pass"], 2/3)
        points[:, 2] = points[:, 1]
        self.assertEqual(evaluate((points, speed), np.array([.89, 1.01]), .9)["timing_pass"], 0.)


if __name__ == "__main__":
    unittest.main()
