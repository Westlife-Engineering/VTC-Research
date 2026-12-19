"""The paired bootstrap on synthetic answers: the observed row equals the point reading, both
resolutions see the same draw, each draw keeps the label counts of every product and takes its
threshold from the redrawn calibration groups."""
from __future__ import annotations

import copy
import unittest
from unittest import mock

import numpy as np

from e007 import bootstrap, replay
from e007.bootstrap import METRICS
from e007.common import ARMS
from e007.replay import SIGNALS, Split


def cohort(rng, products, n, tag, labels):
    ids = np.array([f"{p}/{tag}/{i:03d}" for p in products for i in range(n)])
    return Split(ids, np.array([p for p in products for _ in range(n)]), np.array([v > 0 for v in labels]),
                 np.array([v == 1 for v in labels]), rng.normal(size=(len(ids), len(ARMS))), rng.normal(size=(len(ids), len(SIGNALS))),
                 [np.minimum(np.arange(192), 3) for _ in ids], np.full(len(ids), 576), np.full(len(ids), 192),
                 group=[f"{p}/{tag}/{i // 2:03d}" for p in products for i in range(n)])  # two images per group


def entry(seed, products=("a", "b"), n_cal=60, n_test=40, change=False):
    rng = np.random.default_rng(seed)
    labels = [0] * n_test
    labels[: n_test // 4], labels[n_test // 4 : n_test // 2] = [1] * (n_test // 4), [2] * (n_test // 4)
    cal, test = cohort(rng, products, n_cal, "cal", [0] * n_cal), cohort(rng, products, n_test, "test", labels * len(products))
    other = np.random.default_rng(seed + 100)
    rcal, rtest = cohort(other, products, n_cal, "cal", [0] * n_cal), cohort(other, products, n_test, "test", labels * len(products))
    if not change:
        rcal, rtest = cal, test
    names, columns, result, _, _, cal_columns = replay.evaluate(cal, test, ())
    _, ref_columns, ref, _, _, ref_cal_columns = replay.evaluate(rcal, rtest, ())
    assert names == list(ARMS)
    return dict(
        names=names, native={"cal": cal, "test": test}, reference={"cal": rcal, "test": rtest},
        sources=[(cal, test, cal_columns, columns), (rcal, rtest, ref_cal_columns, ref_columns)],
        cuts=[dict(result["cuts"]), dict(ref["cuts"])],
        point=[np.stack([result[k] for k in METRICS], axis=-1), np.stack([ref[k] for k in METRICS], axis=-1)])


class PairedBootstrap(unittest.TestCase):
    def test_identical_sources_give_identical_draws_and_the_observed_row_is_the_point_reading(self):
        e = entry(0)
        array = bootstrap.dataset_series(e, draws=300, seed=42)
        self.assertEqual(array.shape, (301, len(ARMS), len(METRICS), 2))
        self.assertTrue(np.array_equal(array[..., 0], array[..., 1]))
        for s, point in enumerate(e["point"]):
            self.assertLess(np.abs(array[0, :, :, s] - point).max(), 1e-12)
        self.assertTrue(np.isfinite(array).all())
        # Resampling moves the readings: the draws are not the observed row repeated.
        self.assertGreater(np.abs(array[1:, 0, 0, 0] - array[0, 0, 0, 0]).max(), 1)

    def test_a_changed_reference_is_read_on_the_same_draws(self):
        e = entry(0, change=True)
        array = bootstrap.dataset_series(e, draws=300, seed=42)
        for s, point in enumerate(e["point"]):
            self.assertLess(np.abs(array[0, :, :, s] - point).max(), 1e-12)
        self.assertFalse(np.array_equal(array[..., 0], array[..., 1]))
        again = bootstrap.dataset_series(e, draws=300, seed=42)
        self.assertTrue(np.array_equal(array, again))
        other = bootstrap.dataset_series(e, draws=300, seed=43)
        self.assertFalse(np.array_equal(array, other))

    def test_every_draw_keeps_the_label_counts_and_redraws_the_calibration(self):
        e = entry(1)
        real = bootstrap.sb.product_estimates
        made = []

        def record(*args, **kwargs):
            out = real(*args, **kwargs)
            made.append(out)
            return out

        with mock.patch.object(bootstrap.sb, "product_estimates", side_effect=record):
            bootstrap.dataset_series(e, draws=200, seed=42)
        self.assertEqual(len(made), 2 * len(e["native"]["test"].products))  # products x sources
        test = e["native"]["test"]
        for i, out in enumerate(made):
            ti = test.index[test.products[i % len(test.products)]]
            self.assertEqual(out.totals[0].tolist(), [int((test.label[ti] == 1).sum()), int((test.label[ti] == 0).sum()),
                                                     int((test.label[ti] > 0).sum())])
            self.assertTrue(np.array_equal(out.totals, np.repeat(out.totals[:1], len(out.totals), axis=0)))
            self.assertGreater(len(set(out.counts[1:, 0, 1].tolist())), 1)  # false alarms move between draws

    def test_group_lists_reach_the_resampler_and_pairing_needs_the_same_groups(self):
        e = entry(2)
        real = bootstrap.sb.product_estimates
        seen = []

        def spy(*args, **kwargs):
            seen.append((list(args[3]), list(args[4])))
            return real(*args, **kwargs)

        with mock.patch.object(bootstrap.sb, "product_estimates", side_effect=spy):
            bootstrap.dataset_series(e, draws=20, seed=42)
        cal, test = e["native"]["cal"], e["native"]["test"]
        for product in test.products:
            ci, ti = cal.index[product], test.index[product]
            want = (cal.group[ci].tolist(), test.group[ti].tolist())
            self.assertEqual(seen.count(want), 2)  # once per source
        self.assertEqual(len(set(test.group.tolist())), len(test.ids) // 2)
        regrouped = copy.copy(cal)
        regrouped.group = np.array([f"x{i}" for i in range(len(cal.ids))])
        with self.assertRaises(AssertionError):
            bootstrap.dataset_series(dict(e, reference={"cal": regrouped, "test": test}), draws=5, seed=42)


if __name__ == "__main__":
    unittest.main()
