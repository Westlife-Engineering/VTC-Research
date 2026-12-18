"""CPU checks against the original E006 evaluator and literal replay counts."""

import unittest

import numpy as np

from cs_resample import BOTH, CALIBRATION_ONLY, FIXED, METRICS, TEST_ONLY, evaluate
from resample import METRICS as ORIGINAL_METRICS, evaluate as evaluate_original
from statistics6 import _prepare, calibrate
from stats_bootstrap6 import BATCH, SEED, groups_for, row_weights


def inputs():
    rng = np.random.default_rng(20261218)
    dataset = "MVTec"
    arms = ("left", "tied", "route", "shift", "right")
    results = []
    for phase in ("cal", "test"):
        samples = []
        for category in ("zeta", "alpha", "middle"):
            if phase == "cal":
                groups = tuple((0,) * size for size in (1, 2, 4, 3, 5, 8, 1, 2))
            else:
                groups = ((0,), (0, 0, 0), (1,), (1, 1), (0, 1), (0, 0, 1, 1),
                          (2,), (2, 2), (0, 2), (0, 0, 2))
                if category == "alpha":
                    groups = ((0,), (0, 0, 0), (1,), (1, 1), (1, 2), (1, 2, 2), (2,))
                if category == "middle":
                    groups = ((0,), (0, 0), (0, 2), (0, 0, 2), (2,))
            for group, labels in enumerate(groups):
                for j, label in enumerate(labels):
                    samples.append(dict(id=f"{phase}-{99 - group}-{category}-{j}",
                                        group_id=f"{phase}-{category}-{group}",
                                        category=category, gold=int(label > 0), micro=int(label == 1)))
        rng.shuffle(samples)
        scores = rng.integers(-4, 5, size=(len(samples), len(arms))).astype(np.float64)
        if phase == "test":
            scores[:, 2] += 2 * np.asarray([s["gold"] for s in samples])
            scores[:, 4] = rng.normal(size=len(samples))
        scores[:, 1] = 0.
        results.append(_prepare(dataset, phase, samples, scores, arms, None))
        if phase == "cal":
            cuts = calibrate(dataset, samples, scores, arm_ids=arms).cuts
    return (*results, cuts)


def literal_counts(cal, test, cuts, reps):
    """Expand calibration groups and compare each test score to each cutoff."""
    rc, rt = map(np.random.default_rng, np.random.SeedSequence(SEED).spawn(2))
    products = []
    for category, ti in test.products.items():
        ci = cal.products[category]
        scores, labels = test.scores[ti], test.labels[ti]
        original = np.asarray([cuts[category][arm] for arm in cal.arm_ids])
        cgroups = groups_for([cal.samples[i]["group_id"] for i in ci], np.zeros(len(ci)))
        tgroups = groups_for([test.samples[i]["group_id"] for i in ti], labels)
        masks = (labels == 1, labels == 0, labels > 0)
        out = np.empty((4, 3, reps + 1, scores.shape[1]), dtype=np.int32)
        for begin in range(0, reps + 1, BATCH):
            end = min(begin + BATCH, reps + 1)
            cw = row_weights(cgroups, rc, begin, end)
            tw = row_weights(tgroups, rt, begin, end)
            for row, (c, t) in enumerate(zip(cw, tw, strict=True), start=begin):
                replay = np.repeat(cal.scores[ci], c, axis=0)
                q = (95 * len(replay) + 99) // 100
                recalibrated = np.partition(replay, q - 1, axis=0)[q - 1]
                for mode, (threshold, weights) in enumerate(
                    ((original, np.ones(len(t), dtype=np.int32)),
                     (recalibrated, np.ones(len(t), dtype=np.int32)),
                     (original, t), (recalibrated, t))
                ):
                    alarm = scores > threshold
                    for metric, mask in enumerate(masks):
                        out[mode, metric, row] = weights[mask] @ alarm[mask]
        products.append(out)
    return np.stack(products)


class CalibrationSplitTest(unittest.TestCase):
    def setUp(self):
        self.cal, self.test, self.cuts = inputs()

    def test_joint_draws_match_original_across_batches_and_columns(self):
        self.assertEqual(METRICS, ORIGINAL_METRICS)
        self.assertEqual(tuple(self.test.products), ("alpha", "middle", "zeta"))
        reps = 2 * BATCH + 7
        args = (self.cal, self.test, self.cuts)
        aggregate, products = evaluate(*args, 1, 5, reps)
        original, raw = evaluate_original(*args, 1, 5, reps)
        self.assertEqual(aggregate.shape, (4, 6, reps + 1, 4))
        self.assertEqual(products.shape, (3, 4, 3, reps + 1, 4))
        self.assertEqual(products.dtype, np.int32)
        np.testing.assert_array_equal(aggregate[BOTH], original)
        np.testing.assert_array_equal(products[:, BOTH, :, 0], raw[:, :3])
        partial_aggregate, partial_products = evaluate(*args, 3, 5, reps)
        np.testing.assert_array_equal(partial_aggregate, aggregate[..., 2:])
        np.testing.assert_array_equal(partial_products, products[..., 2:])

    def test_four_modes_match_literal_group_replay(self):
        reps = 141
        args = (self.cal, self.test, self.cuts)
        aggregate, products = evaluate(*args, 0, 5, reps)
        np.testing.assert_array_equal(products, literal_counts(*args, reps))
        np.testing.assert_array_equal(aggregate[:, :3], products.sum(axis=0))
        observed = np.broadcast_to(aggregate[BOTH, :, :1], aggregate[FIXED].shape)
        np.testing.assert_array_equal(aggregate[FIXED], observed)
        np.testing.assert_array_equal(aggregate[CALIBRATION_ONLY, 3:], observed[3:])
        np.testing.assert_array_equal(aggregate[TEST_ONLY, 3:], aggregate[BOTH, 3:])
        for mode in (CALIBRATION_ONLY, TEST_ONLY, BOTH):
            self.assertTrue(np.any(products[:, mode] != products[:, FIXED]))
        np.testing.assert_array_equal(products[:, :, :, :, 1], 0)

    def test_observed_only_and_frozen_cut_check(self):
        args = (self.cal, self.test, self.cuts)
        aggregate, products = evaluate(*args, 2, 3, 0)
        original, _ = evaluate_original(*args, 2, 3, 0)
        np.testing.assert_array_equal(aggregate, np.broadcast_to(original, aggregate.shape))
        np.testing.assert_array_equal(products, np.broadcast_to(products[:, :1], products.shape))
        self.cuts["alpha"]["route"] += 1.
        with self.assertRaisesRegex(ValueError, "observed calibration cutoff"):
            evaluate(*args, 2, 3, 0)


if __name__ == "__main__":
    unittest.main()
