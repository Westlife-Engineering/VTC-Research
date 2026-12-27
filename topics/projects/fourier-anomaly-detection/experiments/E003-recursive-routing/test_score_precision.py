import unittest
from collections import Counter

import score_precision as s


class Precision(unittest.TestCase):
    def test_monotone_and_even(self):
        values = [i/(s.SCALE*2) for i in range(-70,71)]
        self.assertEqual(s.snap(values[71]),0)
        self.assertEqual(s.snap(values[73]),2/s.SCALE)
        for x in values:
            for y in values:
                r = s.changes(x,y)
                self.assertLessEqual(r["collapsed"],r["strict_near"])
                self.assertEqual(r["collapsed"],int(x>y and s.snap(x)==s.snap(y)))
        with self.assertRaises(ValueError):
            s.snap(float("inf"))

    def test_thresholds(self):
        for n,k in [(1,1),(19,19),(20,19),(21,20),(40,38)]:
            a = [i/(s.SCALE*4) for i in range(n)]
            cut, detail = s.boundary(a[::-1])
            self.assertEqual(cut,a[k-1])
            self.assertEqual(detail["rank"],k)
            self.assertGreaterEqual(detail["cut_ties"],1)
            self.assertGreaterEqual(detail["coarse_ties"],detail["cut_ties"])
        self.assertEqual(s.changes(-1.375,-1.3750000149011612)["collapsed"],1)
        with self.assertRaises(ValueError):
            s.boundary([])

    def test_guard(self):
        a = Counter(n=100,alarm=43,coarsened=40)
        b = Counter(n=100,alarm=45,coarsened=44)
        r = s.guard(a,b,"tiny_recall")
        self.assertEqual((r["passed"],r["passed_new"]),(True,False))
        self.assertFalse(s.guard(b,a,"fpr")["passed"])
        self.assertIsNone(s.guard(b,a,"fpr",(b,a)))
        self.assertFalse(s.guard(a,b,"tiny_recall",(Counter(n=1),Counter(n=1)))["passed"])

    def test_different_branches(self):
        ids, obs = {}, {}
        for i in range(25):
            ids[i] = dict(id=i,role=("A" if i>=20 else "calibration"),dataset="V",product="a",
                          label=int(i>21),tiny=i>23)
            obs[i,"toy"] = (i/(s.SCALE*100),("H" if i%2 else "L"))
        table, cuts, _, cases = s.summarize(ids,obs,["toy"])
        self.assertEqual((len(cuts),len(cases)),(1,5))
        for m, n in zip(s.METRICS,(1,3,2)):
            c=s.metric(table,"V","*","toy",m)
            self.assertEqual((c["n"],c["collapsed"],c["coarsened"]),(n,n,0))


if __name__ == "__main__":
    unittest.main()
