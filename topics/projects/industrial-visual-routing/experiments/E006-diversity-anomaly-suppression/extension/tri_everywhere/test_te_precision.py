"""Check AP against the published paired scorer, using exact FP64 bit patterns."""

import argparse
import json
from time import perf_counter
import unittest

import numpy as np

import te_index
import te_precision
from stats_bootstrap6 import ArmOrder, BATCH, groups_for, product_estimates, row_weights


def assert_bits(actual, expected):
    np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))


def weights_for(part, states):
    _, rng = te_index.draw.reset()
    rng.bit_generator.state = states[1]
    layout = groups_for(part.testgroups, part.y)
    weights = np.concatenate([
        row_weights(layout, rng, a, min(a + BATCH, te_precision.DRAWS))
        for a in range(0, te_precision.DRAWS, BATCH)
    ])
    assert weights.min() >= 0 and weights.max() <= 255
    return np.ascontiguousarray(weights.T, dtype=np.uint8)


def original(part, codes, states):
    recovered = part.recover(codes)
    cal, test = recovered[:part.n], recovered[part.n:]
    rank = (95 * part.n + 99) // 100 - 1
    cuts = np.partition(cal, rank, axis=0)[rank]
    cal_rng, test_rng = te_index.draw.reset()
    cal_rng.bit_generator.state, test_rng.bit_generator.state = states
    return product_estimates(
        cal, test, part.y, part.calgroups, part.testgroups, cuts, te_precision.DRAWS - 1,
        cal_rng, test_rng,
    ).ap.T


def custom_weights_reference(part, codes, weights):
    result = np.empty((len(codes), te_precision.DRAWS))
    cal, test = np.split(part.recover(codes), [part.n])
    for j, (c, t) in enumerate(zip(cal.T, test.T, strict=True)):
        arm = ArmOrder.from_scores(c, t, part.y)
        for a in range(0, te_precision.DRAWS, BATCH):
            b = min(a + BATCH, te_precision.DRAWS)
            w_test = weights[:, a:b].T.astype(np.int32, order='C')
            zeros, positives = (w_test[:, mask].sum(1, dtype=np.int32)
                                for mask in (part.y == 0, part.y > 0))
            w_cal = np.ones((b - a, part.n), np.int32)
            result[j, a:b] = arm.estimates(w_cal, w_test, zeros, positives)[3]
    return result


def case(count, width, group_count, rng):
    n_cal = 13
    labels = np.resize(np.array([0, 2, 0, 1, 0, 0], np.int8), count)
    choices = rng.integers(0, group_count, size=(n_cal + count, width))
    values = np.ascontiguousarray(choices, dtype=np.float64)
    values[n_cal:, 0] = np.resize(np.arange(group_count, dtype=np.float64), count)
    values[values == 0] = -0.0
    values[::2, width - 1] = 0.0
    part = te_index.fold.Product(
        'test', np.arange(n_cal + count), n_cal, values, te_index.fold.canonical(values),
        labels, [f'c{i // 3:04}' for i in range(n_cal)],
        [f't{i // 2:04}' for i in range(count)], {},
    )
    codes = np.stack([np.zeros(n_cal + count, part.reps.dtype), part.reps[-1],
                      rng.integers(0, width, size=n_cal + count, dtype=part.reps.dtype)])
    codes.flags.writeable = False
    return part, codes


class TestPrecision(unittest.TestCase):
    def test_paired_groups(self):
        rng = np.random.default_rng(113)
        for count, width in ((19, 5), (1004, 257)):
            with self.subTest(count=count, width=width):
                part, codes = case(count, width, count, rng)
                states, = te_index.draw.state_order([part])
                weights = weights_for(part, states)
                weights.flags.writeable = False
                assert_bits(te_precision.compute(part, codes[::-1], weights),
                            original(part, codes[::-1], states))

    def test_pairwise_boundaries_and_zero_denominators(self):
        rng = np.random.default_rng(99)
        for groups in (1, 7, 8, 9, 127, 128, 129, 135, 257):
            with self.subTest(groups=groups):
                part, codes = case(1004, 11, groups, rng)
                weights = rng.integers(0, 12, (len(part.y), te_precision.DRAWS), dtype=np.uint8)
                weights[:, 0] = 1
                weights[:, 1] = 0
                weights[part.y > 0, 2] = 0
                weights[part.y == 0, 3] = 0
                weights[:, 4] = 255
                assert_bits(te_precision.compute(part, codes, weights),
                            custom_weights_reference(part, codes, weights))

    def test_empty_and_invalid(self):
        part, codes = case(23, 10, 17, np.random.default_rng(1))
        weights = np.ones((23, te_precision.DRAWS), dtype=np.uint8)
        self.assertEqual(te_precision.compute(part, codes[:0], weights).shape, (0, 2001))
        with self.assertRaisesRegex(ValueError, 'C-contiguous'):
            te_precision.compute(part, codes, weights[:, ::-1])
        bad = codes.copy()
        bad[0, -1] = 255
        with self.assertRaisesRegex(ValueError, 'outside'):
            te_precision.compute(part, bad, weights)
        part.values[-1, codes[0, -1]] = np.inf
        with self.assertRaisesRegex(ValueError, 'finite'):
            te_precision.compute(part, codes, weights)


def real(bench):
    te_index.install()
    _, _, _, (part,), _, _ = te_index.library(te_index.t.K)
    rec, arrays = te_index.read_index(te_index.t.K, ('index', 'code00'))
    codes = arrays['code00']
    refs = arrays['index'][0, :len(te_index.REF)]
    sample = np.r_[refs, np.linspace(0, len(codes) - 1, 32, dtype=int)]
    states, = te_index.draw.state_order([part])
    weights = weights_for(part, states)
    weights.flags.writeable = False
    selected = codes[sample]
    selected.flags.writeable = False
    te_precision.prepare()
    began = perf_counter()
    actual = te_precision.compute(part, selected, weights)
    native_seconds = perf_counter() - began
    began = perf_counter()
    expected = original(part, selected, states)
    original_seconds = perf_counter() - began
    assert_bits(actual, expected)
    prior = te_index.draw.reference(te_index.t.K, te_index.REF)[4].T
    assert_bits(actual[:len(refs)], prior)
    print('real bitwise agreement', rec['run'], len(selected), weights.shape,
          'native seconds', round(native_seconds, 5), 'original seconds', round(original_seconds, 5),
          'positive images', int((part.y > 0).sum()), 'max weight', int(weights.max()), flush=True)
    if bench:
        chosen = codes[np.linspace(0, len(codes) - 1, bench, dtype=int)]
        began = perf_counter()
        te_precision.compute(part, chosen, weights)
        seconds = perf_counter() - began
        print('single-process benchmark', len(chosen), round(seconds, 3),
              round(len(chosen) / seconds, 1), 'codes/s', flush=True)
    print(json.dumps(te_precision.signature(), sort_keys=True), flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--real', action='store_true')
    cli.add_argument('--bench', type=int, default=0)
    opts = cli.parse_args()
    if opts.real:
        real(opts.bench)
    else:
        unittest.main(argv=[__file__])
