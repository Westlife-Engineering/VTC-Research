"""R22 synthetic CPU tests. No files, model, library or accelerator required."""
import unittest

import torch

from row_subset import compact, METHODS


def raw_tensor(values):
    return torch.tensor(values, device="cpu", dtype=torch.bfloat16)


class RowSubsetTest(unittest.TestCase):
    def check_choice(self, raw, method, expected):
        before = raw.clone()
        rows, ids = compact(raw, method)
        n, count, width = raw.shape
        self.assertEqual(rows.shape, (n, count//4, width))
        self.assertEqual(ids.shape, (n, count//4))
        self.assertEqual(rows.dtype, torch.bfloat16)
        self.assertEqual(ids.dtype, torch.int64)
        for x in (ids, rows):
            self.assertEqual(x.device.type, "cpu")
            self.assertTrue(x.is_contiguous())
        self.assertEqual(ids.tolist(), expected)
        self.assertTrue(((ids >= 0) & (ids < 4)).all())
        self.assertTrue(torch.equal(raw.view(torch.int16), before.view(torch.int16)))
        # Compare storage bits, including negative zero. No rescaling or averaging.
        for i, image in enumerate(expected):
            for j, offset in enumerate(image):
                self.assertTrue(torch.equal(rows[i,j].view(torch.int16),
                                            before[i,4*j+offset].view(torch.int16)))
        rows.zero_()
        self.assertTrue(torch.equal(raw.view(torch.int16), before.view(torch.int16)))

    def test_cycle_square_and_wrap(self):
        self.assertEqual(METHODS, ("cycle", "typical", "extreme"))
        raw = torch.arange(5*16*3, device="cpu").reshape(5,16,3).bfloat16()
        self.check_choice(raw, "cycle", [[0,1,1,2], [1,2,2,3], [2,3,3,0],
                                         [3,0,0,1], [0,1,1,2]])
        self.check_choice(raw[:1,:4], "cycle", [[0]])
        self.check_choice(raw[:1].repeat(1, 4, 1), "cycle",
                          [[0,1,2,3, 1,2,3,0, 2,3,0,1, 3,0,1,2]])

    def test_cosine_by_hand(self):
        # Unit rows e1, (.6,.8), e2, (-.6,-.8) give off-diagonal sums
        # 0, .4, 0, -2.4. A raw dot product would overweight the final row.
        a = [[2,0], [3,4], [0,7], [-30,-40]]
        b = [a[3], a[2], a[0], a[1]]
        raw = raw_tensor([a+b, b+a])
        self.check_choice(raw, "typical", [[1,3], [3,1]])
        self.check_choice(raw, "extreme", [[3,0], [0,3]])

    def test_zero_rows_ties_and_self_exclusion(self):
        # Scores 0,-1,-1,0. Including self would incorrectly favor the last row.
        a = [[-0.,0.], [2,0], [-8,0], [0,9]]
        # Scores -3,1,1,1. Both signs and repeated directions matter.
        b = [[-1,0], [1,0], [2,0], [3,0]]
        raw = raw_tensor([a+b+[[0,0]]*4+[[4,1]]*4])
        self.check_choice(raw, "typical", [[0,1,0,0]])
        self.check_choice(raw, "extreme", [[1,0,0,0]])

    def test_autocast_and_repeatability(self):
        # Unit scores of the first two rows differ by less than a BF16 rounding
        # step near 1.0. With FP32 the second row has the larger sum.
        raw = raw_tensor([[[1,0], [1,0.03125], [1,0.0625], [1,0.0625]]])
        for method in METHODS:
            first = compact(raw, method)
            with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                again = compact(raw, method)
            self.assertTrue(all(torch.equal(a,b) for a,b in zip(first, again)))
        self.assertEqual(compact(raw, "typical")[1].item(), 1)

    def test_reject_nonfinite_even_in_unselected_rows(self):
        for method in METHODS:
            for value in (float("inf"), -float("inf"), float("nan")):
                raw = raw_tensor([[[0,0]]*4]*2)
                raw[1,3,1] = value
                with self.subTest(method=method, value=value), self.assertRaises(ValueError):
                    compact(raw, method)

    def test_bad_inputs(self):
        raw = raw_tensor([[[0,0]]*8])
        with self.assertRaises(ValueError):
            compact(raw, "cycle")
        with self.assertRaises(ValueError):
            compact(raw, "minimum")
        for x in (None, raw.float(), raw[0], raw.unsqueeze(0), raw[:,:5],
                  raw[:0], raw[:,:0], raw[:,:,:0], raw[:,::2],
                  torch.empty(1,4,2,device="meta",dtype=torch.bfloat16)):
            with self.assertRaises(ValueError):
                compact(x, "typical")


if __name__ == "__main__":
    unittest.main()
