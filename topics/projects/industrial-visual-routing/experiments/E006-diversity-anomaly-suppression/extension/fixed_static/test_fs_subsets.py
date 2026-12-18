import unittest

import numpy as np

import fs_draw as draw
import fs_subsets as subsets


class SubsetTests(unittest.TestCase):
    def test_all_subsets_against_packed_intersection(self):
        rng = np.random.default_rng(46)
        flags = rng.random((8, draw.OWN, draw.REPS)) < .7
        flags[0] = True
        flags[1, draw.ALL24] = False
        flags[2, :draw.ALL24] = False
        flags[3, 0, :] = False
        flags[3, 0, [0, 7, 8, 1999]] = True
        originals = rng.random(flags.shape[:2]) < .8
        originals[0] = True
        originals[1, draw.ALL24] = False
        packed = np.packbits(flags, axis=2, bitorder='big')
        counts, points = subsets.subset_intersections(packed, originals)
        for mask in range(subsets.SUBSETS):
            names = subsets.subset_names(mask)
            self.assertEqual(subsets.subset_mask(names), mask)
            _, expected, observed = draw.intersections(packed, originals, names)
            np.testing.assert_array_equal(counts[:, mask], expected)
            np.testing.assert_array_equal(points[:, mask], observed)
        self.assertEqual(counts[0, subsets.FULL], draw.REPS)
        self.assertEqual(counts[1, 0], 0)
        self.assertEqual(counts[2, 0], flags[2, draw.ALL24].sum())
        self.assertEqual(counts[3, 1], np.count_nonzero(flags[3, draw.ALL24, [0, 7, 8, 1999]]))

    def test_historical_checks_detect_corruption(self):
        rng = np.random.default_rng(35)
        packed = rng.integers(0, 256, (2, draw.OWN, draw.BYTES), np.uint8)
        originals = np.ones(packed.shape[:2], bool)
        masks = np.array([21, 42], np.uint8)
        own_bits = []
        for row, mask in enumerate(masks):
            own_bits.append(draw.intersections(packed[row], originals[row], subsets.subset_names(mask),
                                               with24=False)[0])
        signed = np.concatenate((packed, np.asarray(own_bits)[:, None]), axis=1)
        points = np.column_stack((originals, np.ones(2, bool)))
        counts, observed = subsets.subset_intersections(packed, originals)
        raw = draw.count(signed)
        row = np.arange(len(packed))
        exact = (counts[:, 0], counts[:, 0], counts[row, masks], observed[row, masks])
        subsets.check_draws(signed, points, raw, counts, observed, masks, exact)
        signed[1, draw.OWN, 0] ^= 1
        with self.assertRaisesRegex(ValueError, 'raw bitmap column counts'):
            subsets.check_draws(signed, points, raw, counts, observed, masks, exact)
        with self.assertRaisesRegex(ValueError, 'historical own-static bitmaps'):
            subsets.check_draws(signed, points, draw.count(signed), counts, observed, masks, exact)

    def test_exact_bitmap_match_and_unmatched_background(self):
        lines = np.array([6, 2, 7, 2, 2, 6, 6, 7])
        # Compare both masks, including the last byte of the concentrated branch.
        bitmaps = np.array([[[255, 128], [127, 0]], [[255, 128], [127, 0]],
                            [[255, 128], [127, 0]], [[255, 128], [125, 0]],
                            [[255, 128], [125, 128]], [[255, 128], [125, 128]],
                            [[255, 128], [127, 128]], [[255, 128], [125, 0]]], np.uint8)
        np.testing.assert_array_equal(subsets.match_routes(lines, bitmaps), [[1, 0], [4, 5]])
        self.assertEqual(subsets.match_routes(lines[:1], bitmaps[:1]).shape, (0, 2))
        bitmaps[6] = bitmaps[0]
        with self.assertRaisesRegex(ValueError, 'duplicate routing bitmap within RGD093'):
            subsets.match_routes(lines, bitmaps)

    def test_change_accounting_uses_same_draw(self):
        before = np.array([[1001, 1400, 1500], [900, 1100, 1200]], np.uint16)
        after = np.array([[1000, 1700, 1800], [1001, 1200, 1300]], np.uint16)
        before_point = np.array([[1, 1, 1], [0, 1, 1]], bool)
        after_point = np.array([[1, 1, 0], [1, 1, 1]], bool)
        overlap = np.array([[100, 1100, 1300], [500, 500, 600]], np.uint16)
        visa, _, _, minimum = list(subsets.transition(before, after, before_point, after_point, overlap))
        self.assertEqual(visa['draw_both'], 600)
        self.assertEqual(visa['draw_before_only'], 1301)
        self.assertEqual(visa['draw_after_only'], 1401)
        self.assertEqual(visa['draw_neither'], 698)
        self.assertEqual(minimum['majority_before_only'], 1)
        self.assertEqual(minimum['majority_after_only'], 1)
        self.assertEqual(minimum['original_before_only'], 1)
        self.assertEqual(minimum['original_after_only'], 1)
        self.assertEqual(minimum['draw_both'], '')


if __name__ == '__main__':
    unittest.main()
