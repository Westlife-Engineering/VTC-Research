"""M9, finite rotations on synthetic CPU merger rows."""
import unittest

import numpy as np
import torch

from e002 import inc_terminal_angle as op


def sample():
    x = torch.zeros(12,3584,dtype=torch.bfloat16)
    x[:,0] = 2.
    writes = {"a":x}
    for i,k in enumerate(op.NAMES):
        y = x.clone()
        y[:,1+i] = .0625 if not i else .5
        y[0,1+i] = 0.
        y[1,1+i] = .5
        y[2,1+i] = .001
        y[3,1+i] = 0.
        y[3,0] = -2.
        writes[k] = y
    return writes


class Terminal(unittest.TestCase):
    def test_paired_sign_and_common_angle(self):
        data = sample()
        raw = op.encode(data)
        vs,info = op.rotate(raw)
        self.assertEqual(len(raw),op.BYTES)
        self.assertEqual(len(vs),37)
        self.assertEqual(info["active"],9)
        self.assertEqual(info["matched"],9)
        self.assertEqual(info["theta"][:4],[0.,op.CAP,0.,0.])
        self.assertAlmostEqual(info["theta"][4],np.arctan(.0625/2))
        for i,k in enumerate(op.NAMES):
            self.assertTrue(torch.equal(vs[k],data[k]))
            v,w = vs[k+"+"],vs[k+"-"]
            self.assertTrue(torch.equal(v[:,0],w[:,0]))
            self.assertTrue(torch.equal(v[:,1:],-w[:,1:]))
            self.assertTrue(v[4,1+i]>0)
            self.assertTrue(torch.equal(v[[0,2,3]],data["a"][[0,2,3]]))
        self.assertEqual(info,op.rotate(op.encode(dict(reversed(list(data.items())))))[1])

    def test_independent_alignment(self):
        from e002.inc_terminal_check import direction_check
        values,info = op.rotate(op.encode(sample()))
        rows = direction_check(values,info)
        self.assertEqual(len(rows),12)
        for j,row in enumerate(rows):
            self.assertEqual(row["active"],9)
            self.assertAlmostEqual(row["angle_cos"],1. if j%4==0 else 0.)
            self.assertAlmostEqual(row["agreement"],1.)
        values["A0+"],values["A0-"] = values["A0-"],values["A0+"]
        self.assertEqual(direction_check(values,info)[0]["reversed"],9)

    def test_invalid(self):
        writes = sample()
        with self.assertRaises(ValueError):
            op.decode(op.encode(writes)[:-1])
        writes["F0"][3,0] = float("nan")
        with self.assertRaises(ValueError):
            op.rotate(op.encode(writes))
        del writes["A0"]
        with self.assertRaises(ValueError):
            op.encode(writes)

    def test_thresholds(self):
        self.assertTrue(op.gate(2000,1900,1881))
        self.assertFalse(op.gate(2000,1900,1880))
        self.assertFalse(op.gate(2000,1899,1899))
        with self.assertRaises(ValueError):
            op.gate(2000,1899,1900)


if __name__=="__main__":
    unittest.main()
