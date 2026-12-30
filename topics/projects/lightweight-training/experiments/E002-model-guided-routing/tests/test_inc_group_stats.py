import unittest
import numpy as np

from e002.inc_group_stats import POLICIES, FIELD, CODES, menus, one


class Complementary(unittest.TestCase):
    def test_join_before_averaging_halves(self):
        # Policies averaging two independent decisions must not combine different menus.
        a,b = np.zeros((2,len(FIELD))),np.zeros((2,len(FIELD)))
        a[0],b[1] = 1,1
        merged = menus(a,b,"V")
        self.assertEqual(merged[:,FIELD.index("correct")].mean(),0)
        self.assertEqual(merged[:,FIELD.index("concrete")].mean(),0)
        self.assertEqual(merged[:,FIELD.index("gate")].mean(),.5)
        self.assertEqual(menus(a,b,"N")[:,FIELD.index("concrete")].mean(),1)
        self.assertEqual(POLICIES["near"],("near0","near1"))

    def test_linear_cell_terms_cancel(self):
        t = np.random.default_rng(42).standard_normal((24,8))
        z = dict(code=CODES[1],gate=0,actual=CODES[1],truth=CODES[1],library=CODES[1],
                 rank1=0,correct=1,invalid=0,bf16_tie=0,library_changed=0,forced_tie=0)
        def margin(ix):
            x = t[ix].sum(0)
            return one(dict(z,p=x-np.logaddexp.reduce(x)))[FIELD.index("margin")]
        self.assertAlmostEqual(margin(slice(0,12))+margin(slice(12,24)),
                               margin(slice(None,None,2))+margin(slice(1,None,2)),places=10)
