import unittest
import torch
from batchisolate.mask import mask, MODES


class Isolation(unittest.TestCase):
    def test_edges(self):
        for width in (49, 196):
            step = width+2
            end = 5+3*step
            joint = mask(end+8, 5, width, "joint")
            self.assertTrue(torch.equal(joint.eq(0), torch.ones_like(joint).tril().bool()))
            for mode in MODES[1:]:
                m = mask(end+8, 5, width, mode)
                self.assertEqual(int((m != joint).sum()), 3*(width if mode == "visual" else step)**2)
                self.assertTrue(torch.equal(m[end:], joint[end:]))
                self.assertTrue(torch.equal(m[:, :5], joint[:, :5]))
                self.assertTrue((m <= joint).all())

    def test_paths(self):
        for mode in MODES:
            direct = mask(19, 2, 3, mode).eq(0)
            reach = direct.float() @ direct.float() > 0
            self.assertEqual(bool(direct[8, 3]), mode == "joint")
            self.assertEqual(bool(reach[8, 3]), mode != "segment")
            self.assertEqual(bool(direct[7, 6]), mode != "segment")
            self.assertTrue(direct[17, :18].all())
