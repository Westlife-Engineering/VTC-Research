"""CPU-only synthetic checks for P26 product omissions."""

import unittest
from unittest.mock import patch

import numpy as np

import hf_omit


def _sample():
    rng = np.random.default_rng(121)
    products = {}
    for product, n_cal, n_normal, n_micro, offset in (
        ("a", 19, 20, 5, 0.0),
        ("b", 20, 21, 2, 0.25),
        ("c", 21, 24, 0, 0.75),
    ):
        y = np.repeat(np.arange(3, dtype=np.int8), [n_normal, n_micro, 3])
        rng.shuffle(y)
        a = rng.integers(-3, 4, (n_cal, 5)).astype(np.float64) + offset
        b = rng.integers(-3, 4, (len(y), 5)).astype(np.float64) + offset
        a[0, 3] = b[0, 3] = offset
        cal = rng.integers(-2, 4, (n_cal, 225)).astype(np.float64)
        test = rng.integers(-2, 6, (len(y), 225)).astype(np.float64)
        products[product] = a, b, y, cal, test, None, None, None
    lo = np.array([224, 0, 222, 7, 8, 223], dtype=np.int32)
    hi = np.array([2, 224, 7, 223, 17, 221], dtype=np.int32)
    shared = np.unique(np.concatenate(
        [np.array([0.125, 8., np.inf])]
        + [z[:, 3] for value in products.values() for z in value[:2]]
    ))
    line = np.array([5, 0, 2, 5, 0, 5, 2, 0, 2], dtype=np.int32)
    states = np.array([
        len(shared) - 1, 2, 0, 2, np.searchsorted(shared, .125),
        len(shared) - 1, 1, 2, np.searchsorted(shared, 0.)
    ], dtype=np.int64)
    controls = rng.integers(0, 5, (3, 24, 3)).astype(np.float64)
    controls[:, :, 2] = rng.random((3, 24))
    return products, lo, hi, 3, shared, line, states, controls


def _score(product, lo, hi, sig, threshold):
    a, b, y, cal, test, _, _, _ = product
    routed_cal = np.where(a[:, sig] >= threshold, cal[:, hi], cal[:, lo])
    routed_test = np.where(b[:, sig] >= threshold, test[:, hi], test[:, lo])
    cutoff = np.sort(routed_cal)[(95 * len(a) + 99) // 100 - 1]
    alarm = routed_test > cutoff
    micro, normal, positive = y == 1, y == 0, y > 0
    pos_score, neg_score = routed_test[positive], routed_test[normal]
    pairs = pos_score[:, None] - neg_score
    auc = np.mean((pairs > 0) + .5 * (pairs == 0))
    above = routed_test >= pos_score[:, None]
    ap = np.mean(np.sum(above[:, positive], axis=1) / np.sum(above, axis=1))

    target = .05 * normal.sum()
    fp, micro_tp = 0, 0
    for score in np.unique(routed_test)[::-1]:
        tie = routed_test == score
        tie_fp, tie_micro = np.count_nonzero(tie & normal), np.count_nonzero(tie & micro)
        if fp + tie_fp > target:
            micro_tp += (target - fp) / tie_fp * tie_micro
            break
        fp += tie_fp
        micro_tp += tie_micro
    return np.array([alarm[micro].sum(), alarm[normal].sum(), alarm[positive].sum(),
                     auc, ap, micro_tp])


def _reference(products, lo, hi, sig, shared, line, states, controls):
    totals = []
    margins = []
    n_micro = sum(np.count_nonzero(product[2] == 1) for product in products.values())
    for direction, state in zip(line, states, strict=True):
        values = np.stack([
            _score(product, lo[direction], hi[direction], sig, shared[state])
            for product in products.values()
        ])
        totals.append(np.r_[values[:, :3].sum(axis=0), values[:, 3:5].mean(axis=0),
                            values[:, 5].sum() / n_micro])
        omissions = []
        for product in range(len(products)):
            kept = np.arange(len(products)) != product
            candidate, opponent = values[kept], controls[kept]
            omissions.append([
                candidate[:, 0].sum() - opponent[:, :, 0].sum(axis=0).max(),
                opponent[:, :, 1].sum(axis=0).min() - candidate[:, 1].sum(),
                candidate[:, 3].mean() - opponent[:, :, 2].mean(axis=0).max(),
            ])
        margins.append(omissions)
    return np.asarray(totals), np.asarray(margins)


class EvaluateTests(unittest.TestCase):
    def test_matches_direct_threshold_and_omission_replay(self):
        args = _sample()
        totals, margins = hf_omit.evaluate(*args)
        reference_totals, reference_margins = _reference(*args)
        self.assertEqual(totals.dtype, np.float64)
        self.assertEqual(margins.dtype, np.float64)
        np.testing.assert_array_equal(totals[:, :3], reference_totals[:, :3])
        np.testing.assert_array_equal(margins[:, :, :2], reference_margins[:, :, :2])
        np.testing.assert_allclose(totals[:, 3:], reference_totals[:, 3:], rtol=0, atol=2.e-15)
        np.testing.assert_allclose(margins[:, :, 2], reference_margins[:, :, 2], rtol=0, atol=2.e-15)
        np.testing.assert_array_equal(totals[[0, 1]], totals[[5, 7]])
        np.testing.assert_array_equal(margins[[0, 1]], margins[[5, 7]])

    def test_batches_only_requested_directions(self):
        products, lo, hi, *rest = _sample()
        max_states = max(len(p[0]) + len(p[1]) + 1 for p in products.values())
        batch_bytes = 2 * max_states * len(hf_omit.sk.COLUMNS) * np.dtype(np.float64).itemsize
        args = (products, lo, hi, *rest)
        expected = hf_omit.evaluate(*args)
        with (patch.object(hf_omit, "_NATIVE_BYTES", batch_bytes),
              patch.object(hf_omit, "_GATHER_ROWS", 2),
              patch.object(hf_omit.sk, "sweep", wraps=hf_omit.sk.sweep) as sweep):
            result = hf_omit.evaluate(*args)
        self.assertEqual(sweep.call_count, 2 * len(products))
        for call, directions in zip(sweep.call_args_list, ([0, 2], [5]) * len(products), strict=True):
            np.testing.assert_array_equal(call.args[-2], lo[directions])
            np.testing.assert_array_equal(call.args[-1], hi[directions])
        for observed, reference in zip(result, expected, strict=True):
            np.testing.assert_array_equal(observed, reference)

    def test_empty_request_runs_no_sweep(self):
        products, lo, hi, sig, shared, _, _, controls = _sample()
        with patch.object(hf_omit.sk, "sweep", side_effect=AssertionError("unexpected sweep")):
            totals, margins = hf_omit.evaluate(products, lo, hi, sig, shared, [], [], controls)
        self.assertEqual(totals.shape, (0, 6))
        self.assertEqual(margins.shape, (0, 3, 3))
        self.assertEqual(totals.dtype, np.float64)
        self.assertEqual(margins.dtype, np.float64)

    def test_undefined_recalls_and_sole_product_omission(self):
        products, lo, hi, sig, shared, line, states, controls = _sample()
        totals, margins = hf_omit.evaluate({"c": products["c"]}, lo, hi, sig, shared,
                                           line[:1], states[:1], controls[-1:])
        np.testing.assert_array_equal(margins[0, 0, :2], [0., 0.])
        self.assertTrue(np.isnan(margins[0, 0, 2]))
        self.assertTrue(np.isnan(totals[0, 5]))


if __name__ == "__main__":
    unittest.main()
