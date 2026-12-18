import unittest

import numpy as np

import su_boxes
import su_uniform


def objective(u, t, rect):
    top, bottom, left, right = rect
    lo_u, hi_u, lo_t, hi_t = su_boxes.split(u, t, rect)
    cells = (bottom - top + 1) * (right - left + 1)
    if not np.isfinite([lo_u, hi_u, lo_t, hi_t]).all():
        return cells, -1., -1.
    du, dt = hi_u - lo_u, hi_t - lo_t
    return cells, du * dt, min(1000. * du, 100. * dt)


def valid(present, draws, rect, floor):
    top, bottom, left, right = rect
    region = np.s_[top:bottom + 1, left:right + 1]
    if not present[region].all():
        return False
    packed = np.bitwise_and.reduce(draws[region].reshape(-1, 3, 250), axis=0)
    return bool(np.all(np.unpackbits(packed, axis=1).sum(axis=1) > floor))


def brute(u, t, present, draws, floor):
    scores = np.full(3, -1.)
    for bottom, right in zip(*np.nonzero(present), strict=True):
        for top in range(bottom + 1):
            for left in range(right + 1):
                rect = top, bottom, left, right
                if valid(present, draws, rect, floor):
                    scores = np.maximum(scores, objective(u, t, rect))
    return scores


class UniformBoxes(unittest.TestCase):
    def check_brute(self, u, t, present, draws, floor):
        rows, cols = np.nonzero(present)
        best = su_uniform.boxes(u, t, rows, cols, draws[rows, cols], floor)
        scores = brute(u, t, present, draws, floor)
        for k, key in enumerate(su_boxes.RULES):
            if scores[k] < 0:
                self.assertNotIn(key, best)
            else:
                self.assertTrue(valid(present, draws, best[key], floor), (key, best, floor))
                self.assertEqual(scores[k], objective(u, t, best[key])[k], (key, best, floor))

    def test_exhaustive_small_grids(self):
        rng = np.random.default_rng(314)
        for trial in range(160):
            axes = [np.cumsum(rng.uniform(.001, 3., rng.integers(1, 8))) for _ in range(2)]
            for axis in axes:
                if rng.random() < .75:
                    axis[-1] = np.inf
            u, t = axes
            shape = len(u), len(t)
            present = rng.random(shape) < rng.uniform(.25, 1.)
            common = rng.random((3, 2000)) < rng.uniform(.15, .75)
            flip = rng.random((*shape, 3, 2000)) < rng.uniform(.001, .15)
            draws = np.packbits(common ^ flip, axis=-1)
            floor = int(common.sum(axis=1).min()) - int(rng.integers(0, 200))
            with self.subTest(trial=trial):
                self.check_brute(u, t, present, draws, floor)

    def test_three_independent_libraries_and_strict_floor(self):
        axis = np.array([.01, .02, .06, np.inf])
        rows = np.array([1, 1])
        cols = np.array([1, 2])
        pair = np.zeros((2, 3, 250), np.uint8)
        # The three libraries have disjoint success sets. The final byte is part of each set.
        pair[:, 0, 0] = 0b1111_0000
        pair[:, 1, 0] = 0b0000_1111
        pair[:, 2, -1] = 0b0011_1111
        self.assertEqual(su_uniform.boxes(axis, axis, rows, cols, pair, 3)['cells'], (1, 1, 1, 2))
        self.assertEqual(su_uniform.boxes(axis, axis, rows, cols, pair, 4), {})
        pair[0, 1, 0] = 0b0001_0111
        self.assertEqual(su_uniform.boxes(axis, axis, rows, cols, pair, 3)['cells'], (1, 1, 1, 1))
        self.assertEqual(su_uniform.boxes(axis, axis, rows, cols, pair[..., ::-1], 3)['cells'],
                         (1, 1, 1, 1))

    def test_constant_truth_matches_binary_kernel_including_ties(self):
        rng = np.random.default_rng(155)
        for trial in range(150):
            # Integer and irregular decimal widths exercise ties and finite clipping.
            cuts = [np.r_[np.cumsum(rng.integers(1, 4, size=rng.integers(1, 12))) * scale, np.inf]
                    for scale in (.1, 1.)]
            u, t = cuts
            coords = np.nonzero(rng.random((len(u), len(t))) < rng.uniform())
            stamps = np.full((len(coords[0]), 3, 250), 255, np.uint8)
            with self.subTest(trial=trial):
                expected = su_boxes.boxes(u, t, *coords)
                self.assertEqual(expected, su_uniform.boxes(u, t, *coords, stamps, 1999))
                self.assertEqual({}, su_uniform.boxes(u, t, *coords, stamps, 2000))
                stamps.fill(0)
                self.assertEqual(expected, su_uniform.boxes(u, t, *coords, stamps, -1))
                self.assertEqual({}, su_uniform.boxes(u, t, *coords, stamps, 0))

    def test_axes_with_only_unbounded_bins(self):
        axis = np.array([np.inf])
        coord = np.array([0])
        masks = np.full((1, 3, 250), 255, np.uint8)
        self.assertEqual(su_uniform.boxes(axis, axis, coord, coord, masks, 1000),
                         {'cells': (0, 0, 0, 0)})
        self.assertEqual(su_uniform.boxes(axis, axis, coord[:0], coord[:0], masks[:0], 1000), {})

    def test_input_checks(self):
        axis = np.array([.01, .05, np.inf])
        rows, cols = np.array([1, 1]), np.array([0, 2])
        masks = np.full((2, 3, 250), 255, np.uint8)
        for bad_axis in ([1., 0.], [1., 1.], [], [1., np.nan], [[1., 2.]], [-np.inf, 0.]):
            with self.assertRaises(ValueError):
                su_uniform.boxes(bad_axis, axis, rows, cols, masks, 1000)
        for bad_coords in ((rows, cols[::-1]), (rows, np.array([0, 0])), (rows[::-1] + [1, 0], cols),
                           (rows, cols[:1]), (rows.astype(float), cols), (rows, np.array([-1, 2])),
                           (rows, np.array([1, 2**63], np.uint64))):
            with self.assertRaises(ValueError):
                su_uniform.boxes(axis, axis, *bad_coords, masks, 1000)
        for bad_masks in (masks[:, :2], masks[:, :, :249], masks[:1], masks.astype(bool)):
            with self.assertRaises(ValueError):
                su_uniform.boxes(axis, axis, rows, cols, bad_masks, 1000)
        for bad_floor in (True, np.bool_(False), 1000., '1000'):
            with self.assertRaises(ValueError):
                su_uniform.boxes(axis, axis, rows, cols, masks, bad_floor)


if __name__ == '__main__':
    unittest.main()
