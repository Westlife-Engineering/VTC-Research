"""D112 operating point, honest group holdout, early-stop load and counterfactual controls."""
import unittest
import numpy as np
import tail_review as tr
from unittest.mock import patch


class Study(unittest.TestCase):
    def test_shuffle(self):
        q=[dict(group_id=k) for k in ("a","b","c","c","d","d","e","e","e")]
        y=np.array([0,1,1,1,1,1,0,0,1],bool)
        final=np.array([1,0,1,1,0,1,0,1,1],bool)
        s=np.array([0,2,1,2,2,1,1,1,1])
        truth=np.where(s==1,final,s==2)
        v,m=tr.expected(q,s,final,y)
        np.testing.assert_allclose(v,[.5,.5,1,1,.5,1,1,0,1])
        np.testing.assert_array_equal(m,[1,1,1,1,1,1,0,0,0])
        tab=list(tr.per_cost(q,truth,s,final,y,y&False,np.ones(len(y),bool)))
        for k in ("low","high","calls","rescued","lost","shuffled","correct"):
            self.assertAlmostEqual(sum(v[k] for v in tab[:3]),tab[3][k])

    def test_weighted_deletion(self):
        rng=np.random.default_rng(3)
        for n in (8,39,40,101):
            xc=rng.integers(10,size=n).astype(float)
            yc=rng.integers(21,size=n).astype(float)
            members={str(g):list(range(g,min(g+2,n))) for g in range(0,n,2)}
            weights=np.ones((1+len(members),n),int)
            for i,g in enumerate(sorted(members)):
                weights[1+i,members[g]]=0
            t,l,h=tr.ex.bounds(xc,yc,weights)
            for mode in tr.MODES:
                with patch.object(tr.p,"BASE",1):
                    r=tr.normal_check(xc,yc,weights,members,t,l,h,mode)
                totals=np.zeros(4,int)
                for pos in members.values():
                    train=[j for j in range(n) if j not in pos]
                    x,y=xc[train],yc[train]
                    cut=sorted(y)[len(train)-1-len(train)//20]
                    low=min(x[y>=cut])
                    high=max(x[y<=cut])
                    for j in pos:
                        left=mode!="high" and xc[j]<low
                        right=mode!="low" and xc[j]>high
                        val=yc[j]>cut
                        totals+=np.array([left,right,val,right or (val and not left)],int)
                np.testing.assert_array_equal(totals,[r[k] for k in ("loo_low","loo_high","loo_parent","loo_fp")])
                self.assertEqual(r["loo_added"]-r["loo_removed"],r["loo_fp"]-r["loo_parent"])

    def test_all_controls(self):
        gen=np.random.default_rng(700)
        samples=[dict(id=f"{i:03d}",dataset="VisA",product="p",role=("A" if i<12 else "calibration"),
                label=int(i<7),tiny=i<3,group_id=str(i//2)) for i in range(96)]
        mask=np.arange(len(samples))<8
        fields={a:gen.normal(size=len(samples)) for a in (*tr.SINGLE,tr.X)}
        fields[tr.R]=fields[tr.am.CUT]
        rng=[np.random.default_rng(v) for v in np.random.SeedSequence(42).spawn(2)]
        with patch.object(tr.p,"BASE",18),patch.object(tr.p,"REPS",17):
            vals,flags,tables=tr.product("VisA","p",samples,np.arange(12),np.arange(12,len(samples)),
                                       fields,mask,rng)
        self.assertEqual(len(vals),23)
        self.assertEqual(len(tables["cost"]),75)
        for name in tr.AXES:
            low,high,both=(flags["e112_"+name+"_"+mode] for mode in tr.MODES)
            self.assertFalse((low & ~both).any())
            self.assertFalse((both & ~high).any())


if __name__=="__main__":
    unittest.main()
