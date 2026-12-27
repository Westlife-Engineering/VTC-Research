"""D100. Use direct sorted arrays for all tiny or tied calibration oracles."""
import unittest
import numpy as np

import detector_score as ds
import paired as p


class Tail(unittest.TestCase):
    def test_brackets(self):
        v=np.array([0.,1,1,3,3,3,7])
        x=np.array([0.,1,2,3,4,7,8])
        for m in range(len(v)):
            t,l,h,a,b=ds.bracket(v,x,m)
            self.assertTrue(l<=m<=h)
            self.assertEqual(l,sum(v>t))
            levels=sorted(set((v>s).sum() for s in np.r_[-np.inf,v]))
            self.assertEqual(l,max(z for z in levels if z<=m))
            self.assertEqual(h,min(z for z in levels if z>=m))
            self.assertTrue(np.array_equal(a,x>t))
            self.assertTrue(np.array_equal(b,a if l==m else x>=t))
        for bad in (-1,len(v)):
            with self.assertRaises(AssertionError):
                ds.bracket(v,x,bad)

    def test_signed_cut_and_ties(self):
        x=np.array([1.,1.,1.,2.,2.,2.,3.])
        z=np.array([0.,0.,1.,0.,7.,9.,-2.])
        cal=np.array([0.]*14+[1.]*4+[2.]*2)
        v=np.array([-2.]*14+[0.]*4+[0.,7.])
        wc=np.array([[1]*20,[1]*18+[2,0],[1]*16+[0]*3+[4],[1]*15+[0]*5])
        for use in (True,False):
            scores,rank,e,cut=ds.measure_query(x,cal,wc,*((z,v) if use else ()))
            test=list(zip(x,z)) if use else list(x)
            ctrl=list(zip(cal,v)) if use else list(cal)
            for i,row in enumerate(wc):
                nums=sorted(value for n,value in zip(row,ctrl) for _ in range(n))
                t=nums[(19*len(nums)+19)//20-1]
                self.assertEqual(list(scores[i]),[u>t for u in test])
                if i==0:
                    self.assertEqual(list(e),[u==t for u in test])
                    self.assertEqual(cut["over_cal"],sum(u>t for u in ctrl))
            for i,a in enumerate(test):
                for j,b in enumerate(test):
                    self.assertEqual(a>b,rank[i]>rank[j])
                    self.assertEqual(a==b,rank[i]==rank[j])
        # Breaking ties cannot turn a high vote into a lower one.
        self.assertEqual(ds.rank_ties(x,z).tolist(),[0,0,1,2,3,4,5])

    def test_quotas_and_reversals(self):
        x=np.arange(24,dtype=float)
        y=np.array([True,True,False,False])
        t=np.array([True,False,False,False])
        entries=list(ds.quota_rows("D","p",1,["m"],{"m":x},np.arange(20,24),np.arange(20),y,t))
        self.assertEqual(len(entries),2)
        self.assertEqual([r["cal_alerts"] for r in entries],[1,1])
        self.assertEqual(ds.rollup_quotas(entries)[0]["tiny_tp"],1)
        b=np.array([False,True,False,True])
        row=ds.outcome(np.ones(4,bool),y,~b,b)
        self.assertEqual((row["rescued"],row["lost"],row["both_wrong"]),(2,2,0))

    def test_invalid(self):
        with self.assertRaises(AssertionError):
            ds.rank_ties(np.ones(4),np.ones(5))
        with self.assertRaises(AssertionError):
            ds.array(np.array([np.inf]),1)

    def test_class_absent_and_monotone(self):
        t=np.array([0.,1,1,3])
        w=np.ones((1,4),np.int32)
        self.assertFalse(p.auc(t,np.ones(4,bool),w)[1][0])
        y=np.array([False,True,False,True])
        self.assertEqual(p.auc(t,y,w)[0][0],.875)
        self.assertEqual(p.auc(ds.rank_ties(t,t),y,w)[0][0],.875)


if __name__=="__main__":
    unittest.main()
