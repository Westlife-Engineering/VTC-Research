"""C10. The decision is symmetric to swapping the two unseen regions."""
import unittest

import numpy as np

from e002 import inc_two_gate as t


class Gate(unittest.TestCase):
    def test_ties(self):
        x = np.array([1.,0.,-1.,-1.,1.])
        y = np.array([1.,-1.,0.,1.,-1.])
        z = -x*2
        np.testing.assert_array_equal(t.resolve(x,y,z),[1.,0.,-1.,2.,-2.])
        np.testing.assert_array_equal(t.resolve(x,y,z),-t.resolve(-x,-y,-z))

    def test_self_selection_reversal(self):
        # Switch follows the truth on errors of g16. It is wrong on every g24 error.
        pairs,native,witness = {},{},{}
        for j in range(8):
            i = str(j)
            pairs[i] = dict(product=i)
            for s in t.d.SUPPORTS:
                v = 1. if j<6 else -1.
                for k,x in (("g16",v),("g24",-v),("h16",v)):
                    native[i,s,k] = x,-1.
                for m in t.d.MODELS:
                    witness[i,s,m] = dict(x=[-v,1.],r=[v,1.])
        tabs = t.summarize(pairs,native,witness,30)
        self.assertTrue(all(not z["complementary"] for z in tabs["decision"]))
        self.assertEqual(len(tabs["examples"]),16)
        for z in tabs["changes"]:
            if z["path"]=="all" and z["arm"]=="ad":
                if z["side"]=="V":
                    self.assertEqual((z["n02"],z["n20"],z["net"]),(2,6,-4.))
                else:
                    self.assertEqual(z["net"],0.)


if __name__=="__main__":
    unittest.main()
