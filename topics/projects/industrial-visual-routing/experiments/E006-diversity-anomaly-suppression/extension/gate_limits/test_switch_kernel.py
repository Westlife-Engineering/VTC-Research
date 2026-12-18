"""P13 parity and CPU timing with synthetic data only."""

import argparse
import importlib.util
import platform
import resource
import sys
from time import perf_counter, process_time
from types import ModuleType
import unittest
from unittest.mock import patch

import numpy as np

import switch_kernel as kernel


def _load_p13():
    # P13 only imports the assertion helper. Keep this test independent of
    # E006 runtime.sh, which initializes historical experiment paths.
    path = kernel.HERE.parent / "transmission" / "thresholds.py"
    spec = importlib.util.spec_from_file_location("p13_thresholds", path)
    module = importlib.util.module_from_spec(spec)
    helper = ModuleType("common6")

    def require(condition, message):
        if not condition:
            raise AssertionError(message)

    helper.require = require
    with patch.dict(sys.modules, {"common6": helper}):
        spec.loader.exec_module(module)
    return module


P13 = _load_p13()


def reference(zc, zt, y, cal, test, lo, hi):
    """Materialize the one-switch route using the existing P13 implementation."""
    zc, zt = zc[:, None], zt[:, None]
    right = np.union1d(P13.nodes(zc), P13.nodes(zt))
    values = np.empty((len(lo), len(right), len(kernel.COLUMNS)))
    with np.errstate(over="ignore"):  # P13 validates sorted bounds with np.diff.
        for index, (l, h) in enumerate(zip(lo, hi)):
            cal_table = P13.calibrate(zc, cal[:, [l, h]])
            test_pair = test[:, [l, h]]
            point_estimates = P13.test(zt, test_pair, y, cal_table)
            np.testing.assert_array_equal(point_estimates[:, 0], right)
            cut = cal_table[P13.at(cal_table[:, 0], right), 1]
            values[index, :, 0] = cut
            values[index, :, 1:7] = point_estimates[:, 1:]
            for sl, scores in P13.batches(zt, test_pair, right):
                for offset, delta in enumerate((-1.e-6, 1.e-6)):
                    alarm = scores > (cut[sl] + delta)[:, None]
                    values[index, sl, 7 + 2 * offset] = alarm[:, y == 1].sum(axis=1)
                    values[index, sl, 8 + 2 * offset] = alarm[:, y == 0].sum(axis=1)
    return right, values


def check_output(observed, expected):
    right, values = observed
    ref_right, ref_values = expected
    np.testing.assert_array_equal(right, ref_right)
    assert values.shape == ref_values.shape and values.flags.c_contiguous
    assert right.dtype == values.dtype == np.float64
    exact = [0, 1, 2, 3, 7, 8, 9, 10]
    np.testing.assert_array_equal(values[:, :, exact], ref_values[:, :, exact])
    np.testing.assert_allclose(values[:, :, 4:7], ref_values[:, :, 4:7],
                               rtol=2.e-13, atol=2.e-15)


def sample(seed, n_cal, n_test, arms, discrete, tied_risks):
    rng = np.random.default_rng(seed)
    cal = rng.normal(size=(n_cal, arms))
    test = rng.normal(size=(n_test, arms))
    if discrete:
        cal = np.round(cal, 1)
        test = np.round(test, 1)
    if tied_risks:
        zc = rng.integers(-4, 5, n_cal).astype(np.float64)
        zt = rng.integers(-4, 5, n_test).astype(np.float64)
    else:
        zc = rng.normal(size=n_cal)
        zt = rng.normal(size=n_test)
    y = rng.integers(0, 3, n_test, dtype=np.int8)
    y[:2] = [0, 2]
    return zc, zt, y, cal, test


class SwitchKernelTests(unittest.TestCase):
    def test_small_random_cases(self):
        lo = np.array([0, 5, 2, 2, 4, 5, 1], dtype=np.int32)
        hi = np.array([5, 0, 2, 2, 3, 5, 3], dtype=np.int32)
        for seed, n_cal in enumerate((1, 2, 19, 20, 21, 42, 100, 131)):
            for discrete, tied_risks in ((False, False), (True, False), (True, True)):
                with self.subTest(n_cal=n_cal, discrete=discrete, tied_risks=tied_risks):
                    args = sample(seed, n_cal, 41, 6, discrete, tied_risks)
                    args[3][:, 3] = args[3][:, 1]
                    args[4][:, 3] = args[4][:, 1]
                    check_output(kernel.sweep(*args, lo, hi), reference(*args, lo, hi))

    def test_tied_blocks_and_exact_fpr_boundary(self):
        zc = np.zeros(20)
        zt = np.zeros(25)
        y = np.array([0] * 20 + [1] * 4 + [2], dtype=np.int8)
        cal = np.zeros((20, 2))
        test = np.zeros((25, 2))
        test[[0, 20, 1, 21], 1] = [4., 3., 2., 2.]
        arms = np.arange(2, dtype=np.int32)
        right, values = kernel.sweep(zc, zt, y, cal, test, arms, arms)
        np.testing.assert_array_equal(right, [0., np.inf])
        np.testing.assert_allclose(values[0, 0], [0, 0, 0, 0, .5, .2, .2, 4, 20, 0, 0])
        self.assertEqual(values[1, 0, 6], 1.)
        check_output((right, values), reference(zc, zt, y, cal, test, arms, arms))

    def test_calibration_only_switch_changes_counts(self):
        zc = np.array([0.])
        zt = np.ones(3)
        y = np.array([0, 1, 2], dtype=np.int8)
        cal = np.array([[0., 2.]])
        test = np.array([[2., 1.], [2., 1.], [2., 3.]])
        lo = np.array([0], dtype=np.int32)
        hi = np.array([1], dtype=np.int32)
        right, values = kernel.sweep(zc, zt, y, cal, test, lo, hi)
        np.testing.assert_array_equal(right, [0., 1., np.inf])
        np.testing.assert_array_equal(values[0, :, 0], [2., 0., 0.])
        np.testing.assert_array_equal(values[0, :2, 1:4], [[0, 0, 1], [1, 1, 2]])
        np.testing.assert_array_equal(values[0, 0, 4:7], values[0, 1, 4:7])
        self.assertEqual(values[0, 2, 4], .5)
        check_output((right, values), reference(zc, zt, y, cal, test, lo, hi))

    def test_cutoffs_at_extremes_and_epsilon(self):
        maximum = np.finfo(np.float64).max
        zero_above = np.nextafter(0., 1.)
        step_above = np.nextafter(1.e-6, np.inf)
        step_below = np.nextafter(-1.e-6, np.inf)
        zc = np.array([-maximum, 0., zero_above, maximum, 0.])
        zt = np.array([1., maximum, -maximum, .75, 0., .75, -.50, zero_above, 0., 0.])
        y = np.array([1, 0, 2, 0, 1, 2, 1, 0, 2, 0], dtype=np.int8)
        cal = np.array([[-maximum, maximum], [maximum, 0.], [-0., -maximum],
                        [-maximum, -maximum], [-maximum, 0.]])
        test = np.array([[0., -0.], [1.e-6, .1], [-1.e-6, -1.e-6],
                         [step_above, -maximum], [maximum, maximum], [-.1, -.1],
                         [zero_above, 0.], [step_below, step_below], [.1, 1.e-6],
                         [-maximum, -maximum]])
        lo = np.array([0, 1], dtype=np.int32)
        hi = lo[::-1]
        observed = kernel.sweep(zc, zt, y, cal, test, lo, hi)
        check_output(observed, reference(zc, zt, y, cal, test, lo, hi))
        right, values = observed
        n_cal, n_test = len(zc), len(zt)
        for t in [*right, -np.inf, np.nextafter(0., -1.), np.nextafter(1., np.inf)]:
            state = np.searchsorted(right, t, side="left")
            for pair, (l, h) in enumerate(zip(lo, hi)):
                xc = cal[np.arange(n_cal), np.where(zc >= t, h, l)]
                xt = test[np.arange(n_test), np.where(zt >= t, h, l)]
                cut = np.sort(xc)[(95 * n_cal + 99) // 100 - 1]
                self.assertEqual(values[pair, state, 0], cut)
                for columns, delta in (((1, 2), 0.), ((7, 8), -1.e-6), ((9, 10), 1.e-6)):
                    alarm = xt > cut + delta
                    counts = [(alarm & (y == 1)).sum(), (alarm & (y == 0)).sum()]
                    np.testing.assert_array_equal(values[pair, state, list(columns)], counts)

    def test_empty_pairs_and_no_micro_labels(self):
        zc, zt, y, cal, test = sample(8, 21, 12, 3, True, True)
        y[y == 1] = 2
        cols = np.array([0, 1], dtype=np.int32)
        args = (zc, zt, y, np.asfortranarray(cal), np.asfortranarray(test))
        check_output(kernel.sweep(*args, cols, cols[::-1]), reference(*args, cols, cols[::-1]))
        check_output(kernel.sweep(*args, cols[:0], cols[:0]), reference(*args, cols[:0], cols[:0]))

    def test_invalid_input_and_explicit_build(self):
        arrays = [*sample(9, 20, 11, 3, True, True),
                  np.array([0], np.int32), np.array([1], np.int32)]
        for index, value in ((0, np.full(20, np.inf)), (1, arrays[1][1:]),
                             (2, np.zeros(11, np.int8)), (2, np.full(11, 3, np.int8)),
                             (3, np.full((20, 3), np.nan)), (4, arrays[4].astype(np.float32)),
                             (5, np.array([3], np.int32)), (6, np.array([-1], np.int32))):
            with self.subTest(index=index, value=value.shape):
                bad = arrays.copy()
                bad[index] = value
                with self.assertRaises(ValueError):
                    kernel.sweep(*bad)
        kernel._native.cache_clear()
        with patch.object(kernel, "_library_path", return_value=kernel.BUILD_DIR / "missing.so"):
            with self.assertRaisesRegex(FileNotFoundError, "build"):
                kernel.sweep(*arrays)


def _timed(function, *args):
    start, cpu = perf_counter(), process_time()
    result = function(*args)
    return result, perf_counter() - start, process_time() - cpu


def benchmark():
    print(f"Python {platform.python_version()}, NumPy {np.__version__}", flush=True)
    arms = np.arange(90, dtype=np.int32)
    lo, hi = np.repeat(arms, len(arms)), np.tile(arms, len(arms))
    different = lo != hi
    lo, hi = lo[different], hi[different]
    subset = np.linspace(0, len(lo) - 1, 12, dtype=int)
    for name, n_cal, n_test, discrete in (
        ("MVTec-shaped", 194, 115, False),
        ("VisA-shaped", 578, 180, False),
        ("KSDD2-shaped-discrete", 1668, 1004, True),
        ("KSDD2-shaped-continuous", 1668, 1004, False),
    ):
        args = sample(23, n_cal, n_test, len(arms), discrete, False)
        check_lo, check_hi = lo[subset], hi[subset]
        native, native_wall, native_cpu = _timed(kernel.sweep, *args, check_lo, check_hi)
        p13, p13_wall, p13_cpu = _timed(reference, *args, check_lo, check_hi)
        check_output(native, p13)
        print(f"{name} cal={args[3].shape} test={args[4].shape} "
              f"pairs={len(subset)} parity=passed "
              f"native_wall={native_wall:.4f}s native_cpu={native_cpu:.4f}s "
              f"p13_wall={p13_wall:.4f}s p13_cpu={p13_cpu:.4f}s", flush=True)
        full, wall, cpu = _timed(kernel.sweep, *args, lo, hi)
        check_output((full[0], full[1][subset]), native)
        peak_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        print(f"{name} pairs={len(lo)} states={len(full[0])} "
              f"wall={wall:.4f}s cpu={cpu:.4f}s output_MiB={full[1].nbytes / 2**20:.1f} "
              f"process_peak_MiB={peak_mib:.1f}", flush=True)
        del full


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="store_true")
    if parser.parse_args().benchmark:
        benchmark()
    else:
        unittest.main(argv=[sys.argv[0]], verbosity=2)
