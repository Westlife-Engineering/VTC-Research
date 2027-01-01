import unittest
import numpy as np

from projection_audit import check_one, select


class ProjectionTest(unittest.TestCase):
    def test_projection_uses_original_index_at_equal_score(self):
        a = np.array([1.,2.,3.,2.])
        b = np.array([0.,3.,4.,2.])
        free = np.array([8.,6.,5.,7.])
        projected = np.array([1.,2.,3.,2.])
        self.assertEqual(select(projected,2),[1,2])
        item=check_one(a,b,free,projected,2,[[0,3],[1,2]])
        self.assertEqual(item['exchanges'],2)
        self.assertEqual(item['gap'],0.)
        self.assertEqual(item['projected_index_drift'],0)
        with self.assertRaisesRegex(RuntimeError,'selection'):
            check_one(a,b,free,projected,2,[[0,3],[2,3]])
