import unittest
from dataclasses import replace

import numpy as np

from operations.product_replay import _unique_columns, evaluate
from route_statistics import evaluate as original_evaluate
from statistics6 import _prepare, calibrate


def _fixture(split, arms):
    rng = np.random.default_rng(91 if split == 'cal' else 29)
    samples = []
    scores = []
    for product in reversed(range(10)):
        count = (24 if split == 'cal' else 18) + product
        part = rng.integers(-9, 10, size=(count, len(arms))).astype(np.float64)
        part[:, 3] = part[:, 1]
        if (split == 'cal') == (product % 2 == 0):
            part[:, 4] = part[:, 2]
        if product < 5:
            part[:, 5] = part[:, 0]
        for row in range(count):
            label = 0 if split == 'cal' else (row // 2) % 3
            samples.append(dict(
                id=f'{split}/{product}/{row}', category=f'p{product}',
                group_id=f'{split}/{product}/{row // (product % 3 + 1)}',
                gold=int(label > 0), micro=int(label == 1),
            ))
        scores.append(part)
    return samples, np.concatenate(scores)


class ProductReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        arms = tuple('ABCDEFG')
        cal = _fixture('cal', arms)
        test = _fixture('test', arms)
        cls.cal = _prepare('VisA', 'cal', *cal, arms, None)
        cls.test = _prepare('VisA', 'test', *test, arms, None)
        cls.test.products = dict(reversed(tuple(cls.test.products.items())))
        cls.cuts = calibrate('VisA', *cal, arm_ids=arms).cuts
        cls.cal.scores.flags.writeable = False
        cls.test.scores.flags.writeable = False

    def assert_replay(self, begin, end, reps):
        params = self.cal, self.test, self.cuts, begin, end, reps
        for expected, actual in zip(original_evaluate(*params), evaluate(*params), strict=True):
            self.assertEqual(expected.shape, actual.shape)
            self.assertEqual(expected.dtype, actual.dtype)
            self.assertEqual(expected.tobytes(), actual.tobytes())

    def test_multibatch_byte_match_in_product_order(self):
        self.assert_replay(0, 7, 129)
        self.assert_replay(1, 6, 129)

    def test_observed_only_and_empty_slice(self):
        self.assert_replay(0, 7, 0)
        self.assert_replay(3, 3, 1)

    def test_unique_column_keys_compare_both_vectors_bitwise(self):
        cal = np.array([[0.0, 0.0, -0.0, 0.0, 0.0], [1, 1, 1, 1, 2]])
        test = np.array([[2., 2., 2., 3., 2.], [1, 1, 1, 1, 1]])
        owners, inverse = _unique_columns(cal, test)
        self.assertEqual(owners, [0, 2, 3, 4])
        np.testing.assert_array_equal(inverse, [0, 0, 1, 2, 3])

    def test_duplicate_column_still_validates_its_cutoff(self):
        cuts = {cat: row.copy() for cat, row in self.cuts.items()}
        cuts['p9']['D'] += 1
        for scorer in (original_evaluate, evaluate):
            with self.assertRaisesRegex(ValueError, 'observed calibration cutoff'):
                scorer(self.cal, self.test, cuts, 0, 7, reps=0)

    def test_still_validates_splits(self):
        invalid = (
            replace(self.test, arm_ids=self.test.arm_ids[::-1]),
            replace(self.test, ids=self.test.ids | self.cal.ids),
            replace(self.test, groups=self.test.groups | self.cal.groups),
            replace(self.test, products={}),
        )
        for test in invalid:
            with self.assertRaisesRegex(ValueError, 'splits'):
                evaluate(self.cal, test, self.cuts, 0, 7, reps=0)

    def test_still_validates_output_shape_and_finiteness(self):
        with self.assertRaisesRegex(ValueError, 'missing observed or bootstrap values'):
            evaluate(self.cal, self.test, self.cuts, 0, 8, reps=0)
        normal_only = replace(self.test, labels=np.zeros_like(self.test.labels))
        with self.assertRaisesRegex(ValueError, 'missing observed or bootstrap values'):
            evaluate(self.cal, normal_only, self.cuts, 0, 7, reps=0)


if __name__ == '__main__':
    unittest.main()
