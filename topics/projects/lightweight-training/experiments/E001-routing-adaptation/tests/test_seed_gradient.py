import unittest
import numpy as np

from lt import seed_gradient as sg


class GradientTest(unittest.TestCase):
    def test_flat(self):
        g=np.ones(96)
        p=sg.segment(g,1)
        self.assertAlmostEqual(p["effective"],96.)
        self.assertAlmostEqual(p["top10"],10./96.)
        self.assertEqual((p["above"],p["removed"]),(0,0))
        self.assertIsNone(sg.paired(g,g)["corr"])

    def test_peak(self):
        g=np.ones(96)
        g[62]=9
        p=sg.segment(g,3)
        self.assertEqual((p["above"],p["max_index"]),(1,63))
        self.assertAlmostEqual(p["removed"],72/176)
        self.assertAlmostEqual(p["effective"],176**2/(81**2+95))

    def test_local(self):
        g=np.arange(1.,97)
        self.assertAlmostEqual(sg.paired(g,1/g)["corr"],-1.)
        h=g*np.repeat(np.arange(1,9),12)
        self.assertAlmostEqual(sg.paired(g,h)["corr"],1.)
        self.assertEqual(sg.paired(g,1/g)["common"],0)

    def test_fail(self):
        with self.assertRaisesRegex(ValueError,"segment"):
            sg.segment(np.ones(95),1.)
        with self.assertRaisesRegex(ValueError,"positive"):
            sg.detrend(np.zeros(96))
        with self.assertRaisesRegex(ValueError,"training grid"):
            sg.trajectory([],{},("m512","repeat",42))

