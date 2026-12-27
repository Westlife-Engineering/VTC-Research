"""OX. Synthetic witnesses for class, instance and fixed-text effects."""
import unittest
import numpy as np

from captiontransfer.pairs import designs, margins, omit_name, summary


class Transfer(unittest.TestCase):
    def test_complete_disjoint_swap(self):
        d = designs(4)
        self.assertEqual([len(d[k]) for k in d], [16,144,12])
        self.assertEqual(len(set(map(tuple,d["other"]))),144)
        for i,j,k,l in d["other"]:
            self.assertEqual(len({i,j,k,l}),4)
            self.assertTrue(i<4<=j and k<4<=l)

    def test_instructional_examples(self):
        d = designs(2)
        photo = np.eye(4)
        kind = np.repeat(np.repeat(np.eye(2),2,axis=1),2,axis=0)
        fixed = np.tile([4.,2.,3.,1.],(4,1))
        for sim,expected in ((photo,[2,0,2]),(kind,[2,2,0]),(fixed,[0,0,0])):
            for tests,score in zip(d.values(),expected,strict=True):
                v = margins(sim,tests)
                self.assertTrue(np.all(v[:,0]==score))
                z = summary(v,-v)
                self.assertEqual(z["gain_vs_full"],len(tests) if score else 0)
                self.assertEqual(z["balanced"],1. if score else .5)
                if sim is fixed:
                    self.assertEqual(z["single"],len(tests))
                    self.assertEqual(z["both"],0)

    def test_product(self):
        self.assertEqual(omit_name("Screws unscrewed", "screw"),"unscrewed")


if __name__=="__main__":
    from common import save
    run = unittest.main(exit=False).result
    assert run.wasSuccessful() and run.testsRun==3
    save("summary.json",dict(checks=run.testsRun))
