"""Synthetic CPU checks for matched per-pair R142 anchors."""
import json
import unittest

import numpy as np
import torch

import anchor_dose as dose


def bf(rows):
    return torch.tensor(rows, dtype=torch.bfloat16, device="cpu")


class AnchorDose(unittest.TestCase):
    def same(self, x, y):
        self.assertEqual(x.dtype, torch.bfloat16)
        self.assertEqual(x.device.type, "cpu")
        self.assertEqual(x.shape, y.shape)
        self.assertTrue(torch.equal(x.contiguous().view(torch.uint8),
                                    y.contiguous().view(torch.uint8)))

    def compare(self, q, carrier, pairs, ids):
        q0, c0 = q.clone(), carrier.clone()
        anchors, energy, errors = dose.make(q, carrier, pairs, ids)
        other, totals, worst = dose.rebuild(q, carrier, pairs, ids)
        self.same(q, q0)
        self.same(carrier, c0)
        self.assertEqual(set(anchors), set("TtCc"))
        self.assertEqual(set(energy), {*anchors, "nominal"})
        self.assertEqual(set(errors), set(anchors))
        self.assertEqual(energy, totals)
        self.assertEqual(errors, worst)
        json.dumps((energy, errors), allow_nan=False)
        self.assertEqual(len({x.data_ptr() for x in [q, *anchors.values()]}), 5)
        for a in anchors:
            self.same(anchors[a], other[a])
        return anchors, energy, errors

    def test_switched_bottleneck_and_unselected(self):
        q = bf([[2, 3], [-1, 5], [4, 7], [3, 2], [5, 1], [9, 6], [-1, 0]])
        carrier = bf([[8, 11], [-1, 0], [4, 5], [-3, 2], [20, 0], [1, 2], [0, 7]])
        # Radii 5 and 2, with opposite limiting sides. Last pair is outside R.
        pairs = [[0, 1], [2, 3], [6, 4]]
        ids = [0, 1, 2, 3, 5]
        anchors, energy, errors = self.compare(q, carrier, pairs, ids)
        self.assertEqual(energy, dict.fromkeys([*"TtCc", "nominal"], 29.))
        self.assertEqual(errors, dict.fromkeys("TtCc", 0.))
        for a, image in anchors.items():
            expected = q.clone()
            if a == "T":
                expected[0], expected[2] = bf([5, 7]), bf([4, 5])
            if a == "t":
                expected[0], expected[2] = bf([-1, -1]), bf([4, 9])
            if a == "C":
                expected[1], expected[3] = bf([-1, 0]), bf([1, 2])
            if a == "c":
                expected[1], expected[3] = bf([-1, 10]), bf([5, 2])
            self.same(image, expected)
        anchors["T"].zero_()
        self.same(anchors["t"][0], bf([-1, -1]))
        self.same(q[0], bf([2, 3]))

    def test_fp32_midpoint_and_worst_pair(self):
        # 1/sqrt(65537) is just below 1/256. The first coordinate after
        # the addition rounds to the FP32 midpoint -1.00390625, hence -1 BF16.
        q = bf([[-1.0078125, 0], [0, 0], [0, 0], [1, 1]])
        carrier = bf([[-.0078125, 256], [1, 0], [3, 4], [4, 5]])
        anchors, energy, errors = self.compare(q, carrier, [[0, 1], [2, 3]], range(4))
        self.same(anchors["T"][0], bf([-1., 1]))
        self.same(anchors["t"][0], bf([-1.015625, -1]))
        self.assertEqual(energy, dict(nominal=26., T=26.+2.**-14, t=26.+2.**-14,
                                      C=26., c=26.))
        self.assertEqual(errors, dict(T=2.**-14, t=2.**-14, C=0., c=0.))

    def test_empty_radius_and_zero_bits(self):
        q = bf([[-0., 0], [7, -0.], [1, 0], [2, 0]])
        c = bf([[0., 0], [-3, 17], [1, 2], [2, 5]])
        for pairs in ([], [[0, 1]], [[2, 3]], [[0, 1], [2, 3]]):
            anchors, energy, errors = self.compare(q, c, pairs, [0, 1])
            self.assertFalse(any(energy.values()) or any(errors.values()))
            for x in anchors.values():
                self.same(q, x)
        anchors, energy, _ = self.compare(q, c, [[0, 1], [2, 3]], range(4))
        self.assertEqual(energy["nominal"], 4.)
        for x in anchors.values():
            self.same(q[:2], x[:2])

    def test_rounding_can_erase_a_nonzero_dose(self):
        q = bf([[1024.], [0.]])
        carrier = bf([[1032.], [1.]])
        _, energy, errors = self.compare(q, carrier, [[0, 1]], [0, 1])
        self.assertEqual(energy, dict(nominal=1., T=0., t=0., C=1., c=1.))
        self.assertEqual(errors, dict(T=1., t=1., C=0., c=0.))

    def test_pair_permutation_and_layout_width(self):
        rng = np.random.default_rng(142)
        for n, d, k in ((8, 3584, 6), (23, 13, 16), (576, 33, 192)):
            q, c = (bf(rng.normal(size=(n, d))) for _ in range(2))
            ids = np.sort(rng.permutation(n)[:k])
            pairs = rng.permutation(ids).reshape(-1, 2)
            anchors, energy, errors = self.compare(q, c, pairs, ids)
            alt, e, w = self.compare(q, c, torch.from_numpy(pairs[::-1].copy()),
                                     torch.from_numpy(ids))
            self.assertEqual((energy, errors), (e, w))
            for a in anchors:
                self.same(anchors[a], alt[a])

    def test_invalid(self):
        q = bf([[1.], [0.], [2.], [3.]])
        for fn in (dose.make, dose.rebuild):
            for pairs, ids in (([[0, 2]], [0, 1]), ([[0, 1], [1, 2]], range(4)),
                               ([[0, 1], [2, 2]], [0, 1]), ([[0, 4]], [0, 1]),
                               ([[0, -1]], range(4)), ([[False, 1]], [0, 1]),
                               ([[0., 1]], [0, 1]), ([[0]], [0, 1]), ([], [0, 0]),
                               ([], [1, 0]), ([], []), ([], [0, 2.]), ([], {0, 1})):
                with self.assertRaises(ValueError):
                    fn(q, q, pairs, ids)
            for bad in (q.float(), q[:-1], q.flatten(), q * float("inf"),
                        np.zeros((4, 1), dtype=np.float32)):
                with self.assertRaises(ValueError):
                    fn(q, bad, [], [0, 1])
            large = q.repeat(144, 1)
            with self.assertRaises(ValueError):
                fn(large, large, [], range(191))
            extreme = bf([[2.**127], [2.**127]])
            with self.assertRaises(ValueError):
                fn(extreme, -extreme, [[0, 1]], [0, 1])


if __name__ == "__main__":
    unittest.main()
