import itertools
import unittest
import numpy as np
from contrast.score import P
from frontier.mixture import mixture_nearest,quantile,solve,mass
from subpatch.prioritize import choose
from subpatch.stratify import signed_law


class Controls(unittest.TestCase):
    def test_nearest_with_ties(self):
        t=np.array([4.,1.,7.,4.,3.])
        np.testing.assert_array_equal(mixture_nearest(t,4.),[1.,0.,0.,0.,0.])
        np.testing.assert_allclose(mixture_nearest(t,5.),[0.,0.,1./3.,2./3.,0.])
        for level in np.linspace(1,7,61):
            p=mixture_nearest(t,level)
            self.assertAlmostEqual(p.sum(),1.)
            self.assertAlmostEqual(p@t,level)
            self.assertLessEqual((p>0).sum(),2)
        self.assertIsNone(mixture_nearest(t,7.1))
        self.assertIsNone(mixture_nearest(t,.9))
        self.assertEqual(quantile(t,np.array([.3,.3,.05,.25,.1])),4.)

    def test_budget_and_tail(self):
        # A global law subject to both time and FP caps. Independent grid oracle.
        score=np.array([5.,9.,12.])
        time=np.array([1.,3.,4.])
        fp=np.array([2.,3.,9.])
        tail=np.array([0.,.1,.1])
        cond=[(time,2.5),(fp,4.),(tail,.05)]
        ans=solve(score,cond)
        self.assertIsNone(solve(score,cond+[(time,.9)]))
        grid=np.array([[i,j,200-i-j] for i in range(201) for j in range(201-i)])/200.
        ok=np.logical_and.reduce([grid@r<=b+1.e-10 for r,b in cond])
        gap=score@ans-np.max(grid[ok]@score)
        self.assertTrue(-1.e-8<=gap<=.05)
        sample=[dict(product=p,positive=y) for i,p in enumerate(P) for y in [0]*3+[1]*(i+1)]
        w=mass(sample,.05)
        self.assertAlmostEqual(w@np.array([r["positive"] for r in sample]),.05)
        for p in P:
            self.assertAlmostEqual(sum(v for v,r in zip(w,sample) if r["product"]==p),1/len(P))

    def test_signed_hypergeom(self):
        vals=(1,1,-1,-1,0,0,0)
        for n in range(len(vals)+1):
            for k in range(n+1):
                brute=np.zeros(2*k+1)
                for sub in itertools.combinations(vals[:n],k):
                    brute[sum(sub)+k]+=1
                np.testing.assert_allclose(signed_law(vals[:n],k),brute/brute.sum())

    def test_no_future_information(self):
        scores={k:np.arange(7,dtype=float) for k in ("far","med_grad","med_HR","med_VH","med_VHR","HR_VH",
                                                    "offcenter","edge","low_gap","ambiguous")}
        scores["far"]=np.array([0.,200.,100.,101.,300.,12.,1000.])
        early=np.array([[0,1,1,1,1,0,0],[1,1,1,1,1,1,0]],bool)
        margin=np.ones_like(early,float)
        options={k:(tag,a) for k,tag,a in choose(scores,early,margin)}
        for k,(tag,a) in options.items():
            self.assertFalse((a&~early).any())
        np.testing.assert_array_equal(options["far__100.0"][1],early&(scores["far"]>100))
        for i in range(1,len(scores["far"])):
            partial={k:v[:i] for k,v in scores.items()}
            for k,tag,pick in choose(partial,early[:,:i],margin[:,:i]):
                if tag=="online":
                    np.testing.assert_array_equal(pick,options[k][1][:,:i])


if __name__=="__main__":
    unittest.main()
