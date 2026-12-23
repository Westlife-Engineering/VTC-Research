import unittest
from types import SimpleNamespace as Item

import numpy as np

from diagnostics.epoch_rank import analyze, paired, ranking


def reference(x):
    p, q = x.T
    auc = ((p[:, None] > q).sum() + .5*(p[:, None] == q).sum()) / len(x)**2
    ap = sum((p >= z).sum() / (x >= z).sum() for z in p) / len(x)
    pair = ((p > q).sum() + .5*(p == q).sum()) / len(x)
    return auc, ap, pair


FULL, HEAD = ("full", 0, 1), ("local", 20, 8)
ARMS = FULL, HEAD


def fixtures():
    records, ids = [], {}
    for i in range(4):
        for positive in (True, False):
            target = "Yes" if positive else "No"
            name = str(i) + target
            ids[name] = i
            values = {}
            for arm in ARMS:
                v = 0 if arm == FULL else (1 if positive else -1)
                guess = "Yes" if v > 0 else "No"
                reading = Item(scores=(0, v), answers=(None, guess, guess, guess))
                values[arm] = Item(reading=reading, unstable=(arm == FULL and i == 1 and positive))
            records.append(Item(view=name, status="visible" if positive else "normal", category=str(i//2),
                                group=name, disjoint=i != 0, tiny=positive and i>1, questions={"binary": (target, values)}))
    return records, ids


class RankTest(unittest.TestCase):
    def test_exact_weighted_ties_and_missing_mass(self):
        rng = np.random.default_rng(117)
        x = rng.integers(-3, 4, size=(24, 2))
        c = np.vstack((np.ones(24, dtype=int), np.eye(24, dtype=int),
                       rng.multinomial(24, np.full(24, 1/24), 120)))
        actual = ranking(x, c)
        direct = np.asarray([reference(np.repeat(x, row, axis=0)) for row in c])
        np.testing.assert_allclose(np.stack(list(actual.values()), axis=1), direct, atol=1e-14)

    def test_invalid_inputs(self):
        for x, c in [([[0, np.nan]], [[1]]), ([[0, 1]], [[0]]), ([[0]], [[1]]), ([[0, 1]], [[-1]])]:
            with self.assertRaises(ValueError):
                ranking(x, c)

    def test_matched_and_stable_denominators(self):
        r, ids = fixtures()
        result = analyze(r, ids, 0., ARMS, [("full", FULL, HEAD)], repeats=100, seed=42)
        data = result["binary_metrics"]
        self.assertEqual(len(data), 10)
        self.assertEqual([(x["scope"], x["phase"], x["pairs"]) for x in data[::2]],
                         [("all", "first", 4), ("all", "stable", 3),
                          ("disjoint", "first", 3), ("disjoint", "stable", 2), ("tiny-matched", "first", 2)])
        self.assertEqual((data[0]["tp"], data[0]["fp"], data[0]["threshold_ties"]), (0, 0, 8))
        self.assertEqual((data[0]["auroc"], data[0]["ap"], data[0]["pair_order"]), (.5, .5, .5))
        self.assertEqual((data[1]["accuracy_tau"], data[1]["accuracy_strict"]), (1., 0.))
        for d in result["binary_changes"]:
            self.assertAlmostEqual(d["delta_auroc"], .5)
            self.assertAlmostEqual(d["delta_auroc_lo"], .5)
            self.assertAlmostEqual(d["delta_accuracy_tau_hi"], .5)

    def test_pair_and_threshold_integrity(self):
        r, ids = fixtures()
        for items, mapping, threshold in ((r, ids, -1.), (r[:-1], ids, 0.),
                                          (r, ids | {"0Yes": 1}, 0.), (r[:-1]+[r[0]], ids, 0.)):
            with self.assertRaises(ValueError):
                paired(items, mapping, ARMS, threshold)
        r[-1].disjoint = False
        with self.assertRaises(ValueError):
            paired(r, ids, ARMS, 0.)
