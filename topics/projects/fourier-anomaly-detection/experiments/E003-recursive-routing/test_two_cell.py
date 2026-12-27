"""Synthetic D20 tests. No model, support references or actual data are read."""
import unittest
import numpy as np
import two_cell as t


class Both(unittest.TestCase):
    def test_cut(self):
        self.assertEqual(t.decide(0,t.T-2*t.GAP,0),"L")
        self.assertEqual(t.decide(t.T+2*t.GAP,3,2),"H")
        self.assertEqual(t.decide(t.T,t.T,t.T),"?")
        with self.assertRaises(AssertionError): t.decide(0,1,2)
        with self.assertRaises(AssertionError): t.decide(0,np.nan,1)

    def test_replaced_peak(self):
        p=np.ones((3,576,4),np.float32)
        p[0,4,0]=2
        x=p.copy()
        x[0,4,0]=.25
        lo,hi=t.refine(p,x,np.array([4,15]),1)
        self.assertEqual(lo[0,0],.25)
        self.assertEqual(hi[0,0],1)
        self.assertEqual(p[0,4,0],2)
        self.assertTrue(np.array_equal(t.top(np.zeros(576)),[0,1]))
        lo,hi=t.refine(p,x,np.array([4,15]),4)
        self.assertEqual(lo[0,0],1.)
        self.assertTrue(np.array_equal(lo,hi))

    def test_prior_untouched(self):
        r=np.random.default_rng(4)
        s=r.random((32,t.maps.WIDTH),dtype=np.float32)
        w=s.copy()
        normal=r.uniform(.06,.14,(32,4,576)).astype(np.float32)
        model=t.sg.learn(normal)[0]["p"]
        for dim in [12,32]:
            for j in range(4):
                idx=sorted(r.permutation(dim)[:8])
                report=t.simulate(s[:dim],idx,model)
                self.assertEqual(len(report["decisions"]),len(t.ACTIONS))
                for _,v in t.costs(report,dim):
                    self.assertLessEqual(v["gpu_mode_saved"],v["host_mode_saved"])
                    self.assertLessEqual(v["host_mode_saved"],(dim-8)*t.MIDDLE)
        self.assertTrue(np.array_equal(s,w))

    def test_high_and_low_accounting(self):
        for branch in ("L","H"):
            decisions=["?","?"]+[branch,"H" if branch=="H" else "L"]*3
            row=dict(branch=branch,decisions=decisions)
            v=dict(t.costs(row,32))
            self.assertEqual(v["prefix"]["host_scan_min"],0)
            self.assertEqual(v["upper1"]["host_scan_min"],24*t.MIDDLE)
            self.assertEqual(v["upper1"]["query_return_min"],15360)
            self.assertEqual(v["shift4"]["query_return_min"],61440)
            self.assertEqual(v["merger4"]["gpu_mode_saved"],0)
            self.assertEqual(v["upper4"]["host_mode_extra"],24*t.MIDDLE)


if __name__=="__main__":
    unittest.main()
