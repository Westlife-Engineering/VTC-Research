"""Synthetic CPU verification against independently rescored sklearn inputs."""

import hashlib
from itertools import product
from pathlib import Path
import statistics
import sys
import time
import unittest

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from extension.high_endpoint.fast_pairs import evaluate, prepare


def reference(y, low, highs, masks, cells):
    expected = np.empty((len(cells), 2), dtype=np.float64)
    for i, (row, column) in enumerate(cells):
        scores = np.where(masks[row], highs[:, column], low)
        expected[i] = average_precision_score(y, scores), roc_auc_score(y, scores)
    return expected


def synthetic(rng, n, a, b, *, tied):
    y = rng.random(n) < 0.29
    y[:2] = False, True
    low = rng.normal(size=n)
    highs = rng.normal(size=(n, a))
    if tied:
        low = low.round(1)
        highs = highs.round(1)
        highs[::3] = low[::3, None]
    masks = rng.random((b, n)) < 0.41
    masks[0] = False
    masks[-1] = True
    return y, low, highs, masks


class FastPairsTests(unittest.TestCase):
    def assert_reference(self, y, low, highs, masks, *, cells=None, actual=None):
        if cells is None:
            cells = list(product(range(masks.shape[0]), range(highs.shape[1])))
        if actual is None:
            actual = evaluate(y, low, highs, masks)
        self.assertEqual(actual.shape, (masks.shape[0], highs.shape[1], 2))
        self.assertEqual(actual.dtype, np.float64)
        self.assertTrue(((actual >= 0.0) & (actual <= 1.0)).all())
        rows, columns = zip(*cells)
        np.testing.assert_allclose(actual[rows, columns], reference(y, low, highs, masks, cells),
                                   rtol=0.0, atol=3e-15)
        return actual

    def test_exhaustive_masks_mixed_cross_endpoint_ties(self):
        y = np.array([False, True, False, True, True, False])
        low = np.array([-0., 3., 1., 1., -2., 3.])
        highs = np.array([[1., 0., 2., -2.], [3., 4., 2., 0.], [0., 1., 2., 0.],
                          [1., -2., 2., 0.], [-2., 3., 2., 1.], [3., 2., 2., 1.]])
        masks = np.array(list(product([False, True], repeat=y.size)))
        actual = self.assert_reference(y, low, highs, masks)
        np.testing.assert_array_equal(actual[0], np.broadcast_to(actual[0, 0], (4, 2)))
        np.testing.assert_array_equal(actual[-1, 2], [0.5, 0.5])

    def test_group_precision_and_roc_half_wins(self):
        y = np.array([True, False, True, False])
        low = np.array([2., 2., 1., 0.])
        highs = np.array([[3., 0.], [1., 2.], [2., 0.], [0., 2.]])
        masks = np.array([[False] * 4, [True] * 4])
        actual = self.assert_reference(y, low, highs, masks)
        np.testing.assert_array_equal(actual[0, 0], [(0.5 + 2 / 3) / 2, 0.625])
        np.testing.assert_array_equal(actual[1], [[1., 1.], [0.5, 0.]])

    def test_signed_zero_subnormal_and_adjacent_exact_scores(self):
        subnormal = np.nextafter(0., 1.)
        y = np.array([False, True, False, True, False, True, False, True])
        low = np.array([-0., +0., -subnormal, subnormal, -1e300, 1e300,
                        1., np.nextafter(1., 2.)])
        highs = np.stack((-low, low[::-1], np.abs(low)), axis=1)
        masks = np.array(list(product([False, True], repeat=y.size)))
        self.assert_reference(y, low, highs, masks)

    def test_strided_unaligned_and_byte_swapped_inputs(self):
        y, low, highs, masks = synthetic(np.random.default_rng(5841), 27, 7, 19, tied=True)
        payload = bytearray(1 + low.nbytes)
        swapped = np.ndarray(low.shape, dtype=low.dtype.newbyteorder("S"), buffer=payload, offset=1)
        swapped[:] = low
        self.assertFalse(swapped.flags.aligned)
        self.assertFalse(swapped.dtype.isnative)
        self.assert_reference(y[::-2], swapped[::-2], highs[::-2, ::-2], masks[::-2, ::-2])
        self.assert_reference(y, low, np.asfortranarray(highs), np.asfortranarray(masks))

    def test_randomized_and_row_recomputation(self):
        rng = np.random.default_rng(20261217)
        for tied in (False, True):
            with self.subTest(tied=tied):
                y, low, highs, masks = synthetic(rng, 53, 11, 31, tied=tied)
                actual = self.assert_reference(y, low, highs, masks)
                for row in (19, 0, 30, 9, 19):
                    rebuilt = evaluate(y, low, highs, masks[row:row + 1])
                    np.testing.assert_array_equal(rebuilt[0], actual[row])

    def test_full_dimensions_sampled_reference(self):
        rng = np.random.default_rng(94006)
        inputs = synthetic(rng, 1004, 20, 4096, tied=False)
        rng_cells = list(zip(rng.integers(4096, size=64), rng.integers(20, size=64)))
        self.assert_reference(*inputs, cells=[(0, 0), (4095, 19), *rng_cells])

    def test_one_class_and_empty_assignment_axes(self):
        low = np.array([0., 1.])
        highs = np.tile(low[:, None], (1, 2))
        masks = np.array([[True, True], [False, False]])
        for label in (False, True):
            for size in (1, 2):
                y = np.full(size, label)
                actual = evaluate(y, low[:size], highs[:size], masks[:, :size])
                np.testing.assert_array_equal(actual[..., 0], np.full((2, 2), float(label)))
                self.assertTrue(np.isnan(actual[..., 1]).all())
        y = np.array([False, True])
        self.assertEqual(evaluate(y, low, highs, masks[:0]).shape, (0, 2, 2))
        self.assertEqual(evaluate(y, low, highs[:, :0], masks).shape, (2, 0, 2))

    def test_reject_invalid_contract(self):
        y = np.array([True, False])
        low = np.array([1., 0.])
        high = low[:, None]
        masks = y[None, :]
        for args in (
            (y[:, None], low, high, masks),
            (y.astype(int), low, high, masks),
            (y, low.astype(np.float32), high, masks),
            (y, low, high, masks.astype(np.uint8)),
            (y, low, high[:, 0], masks),
            (y, low, high[1:], masks),
            (y, low[:1], high, masks),
            (y, low, high, masks[:, :1]),
            (y, np.array([np.nan, 0.]), high, masks),
            (y, low, np.array([[-np.inf], [0.]]), masks),
            (y[:0], low[:0], high[:0], masks[:, :0]),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                evaluate(*args)

    def test_source_bound_prepare(self):
        target = prepare()
        self.assertEqual(prepare(), target)
        self.assertEqual(target.suffix, ".so")
        self.assertTrue(target.is_file())
        source = Path(__file__).with_name("fast_pairs.cpp").read_bytes()
        digest = hashlib.sha256(source).hexdigest()
        header = target.with_suffix(".build.log").read_text().splitlines()[0]
        self.assertEqual(header, f"source_sha256={digest}")


def benchmark():
    prepare()
    rng = np.random.default_rng(94006)
    for tied in (False, True):
        inputs = synthetic(rng, 1004, 20, 4096, tied=tied)
        evaluate(*inputs)
        elapsed = []
        for _ in range(5):
            start = time.perf_counter()
            result = evaluate(*inputs)
            elapsed.append(time.perf_counter() - start)
        cells = [(0, 0), (97, 4), (2048, 11), (4095, 19)]
        rows, columns = zip(*cells)
        error = np.max(np.abs(result[rows, columns] - reference(*inputs, cells)))
        print(f"tied={tied} median={statistics.median(elapsed):.6f}s "
              f"times={[round(t, 6) for t in elapsed]} sklearn_max_abs_error={error:.3g}")


if __name__ == "__main__":
    if sys.argv[1:] == ["--benchmark"]:
        benchmark()
    else:
        unittest.main()
