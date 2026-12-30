import unittest
import numpy as np

from e002.inc_surround_stats import decompose, effects, MODES, REFERENCES


class SurroundStatistics(unittest.TestCase):
    def test_additive(self):
        vals = dict(zip(MODES, np.array([[0,0],[1,1],[2,-1],[4,8],[5,6]])))
        out = decompose(vals)
        np.testing.assert_array_equal(out["binding"],[0,0])
        np.testing.assert_array_equal(out["cp-cc"],[1,-2])

    def test_binding_only_in_one_reference(self):
        vals = {(a,r): float(a=="pp" and r=="full") for a in MODES for r in REFERENCES}
        out = effects(vals)
        self.assertEqual(out["interaction"]["binding"],1)
        self.assertEqual(out["support"]["pc"],0)
        self.assertEqual(out["interaction"]["cp-cc"],0)
        self.assertEqual(out["interaction"]["pp-pc"],1)

    def test_common_shift(self):
        x = {(a,r):float(r=="full")+i*i for i,a in enumerate(MODES) for r in REFERENCES}
        out = effects(x)
        self.assertEqual(out["support"]["core12"],1)
        self.assertFalse(any(out["interaction"].values()))
