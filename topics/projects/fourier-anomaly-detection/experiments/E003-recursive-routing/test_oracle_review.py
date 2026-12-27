"""Synthetic response matrices only. No image or split access."""
import unittest

import numpy as np

import action_matrix as am
import oracle_review as study


class Review(unittest.TestCase):
    def test_guard_rounding(self):
        self.assertEqual(study.fence((20,447,228),am.COUNTS["VisA"],False),(26,431,218))
        self.assertEqual(study.fence((5,439,44),am.COUNTS["MVTec"],False),(7,427,43))
        self.assertEqual(study.fence((5,439,44),am.COUNTS["MVTec"],True),(5,439,44))
        self.assertEqual(study.choose([(7,426,60,"a"),(7,427,43,"b")],7,427)[-1],"b")

    def test_fixed_not_per_database(self):
        opts={a:[(3,2,2,"a"),(3,3,1,"b")] for a in am.DS}
        parent={a:(3,3,1) for a in am.DS}
        opts["VisA"][1]=(5,3,2,"b")
        opts["MVTec"][0]=(6,3,2,"a")
        limits={a:(4,2,2) for a in am.DS}
        self.assertIsNone(study.keep_fixed(opts,limits,am.COUNTS,parent))
        opts["MVTec"][0]=(4,2,2,"a")
        self.assertEqual(study.keep_fixed(opts,limits,am.COUNTS,parent),0)

    def test_constant_shift(self):
        cal=np.ones((41,2))
        x=np.array([[0.,7.],[0.,7.]])
        cal[:,1]+=7
        z,w=study.centered(cal,x)
        y=np.array([False,True])
        pts=study.curves(z,w,y,y)
        self.assertEqual(pts["decision"][0][:3],(0,0,0))
        self.assertEqual(pts["mixed"][0][:3],(0,1,1))

    def test_all_pools(self):
        rng=np.random.default_rng(7)
        n=30
        rows=[dict(label=int(i%2),tiny=i%4==1) for i in range(n)]
        a,c=np.arange(10),np.arange(10,n)
        scores=rng.normal(size=(n,len(am.ARMS)))
        actions=np.full(scores.shape,-1,dtype=int)
        for name,act in am.EXPECTED.items():
            j=am.INDEX[name]
            actions[:,j]=rng.choice([am.INDEX[k] for k in act],n)
            scores[:,j]=scores[np.arange(n),actions[:,j]]
        probe=dict(scores=scores,actions=actions)
        products={}
        for name,pool in am.POOLS.items():
            products[name]=study.group_data(probe,rows,a,c,name,pool)
        self.assertEqual(products["duo"]["den"],(5,5,3))
        doubled={q:products for q in ("p","q")}
        for name in products:
            den,parent,points=study.merged(doubled,name)
            self.assertEqual(den,(10,10,6))
            self.assertEqual(study.merged(doubled,name,"q")[0],(5,5,3))
            self.assertEqual(len(points["fixed"]),len(am.POOLS[name]))
            for label in ("decision","mixed"):
                for f,p,t,_ in points["product"]:
                    self.assertTrue(any(v[0]<=f and v[1]>=p and v[2]>=t for v in points[label]))

    def test_dispatch(self):
        cases=[("L",am.LF,None,dict(PKB0131=1.254,MS0297=0.75)),
               ("L",am.LL,None,dict(PKB0131=0.,MS0297=0.749)),
               ("B",am.SIDE,None,dict(PKB0131=1.255,CP31=0.21)),
               ("U",am.UR,3,dict(PKB0131=4.,CP31=0.435696935861624)),
               ("U",am.UB,4,dict(PKB0131=4.,CP31=0.9))]
        for branch,action,x,signals in cases:
            row=dict(branch=branch,action=action,x=x,signals=signals,steps=370 if x else 192)
            for a in (am.P,am.M):
                am.dispatch(a,row,None)
                with self.assertRaises(AssertionError):
                    am.dispatch(a,dict(row,action="other"),None)
            am.dispatch(am.DUO,dict(branch="L" if branch=="L" else "H",
                                action=am.LF if branch=="L" else am.UB,x=None,
                                signals=dict(PKB0131=signals["PKB0131"])),row)
            base=dict(row,action={"U":am.J,"B":am.SIDE,"L":am.LF}[branch],x=None,
                      signals={k:v for k,v in signals.items() if k!="MS0297"})
            am.dispatch(am.JTRIO,base,row)
            am.dispatch(am.TRIO,dict(base,action=am.UB if branch=="U" else base["action"]),row)
        am.dispatch(am.CUT,dict(action=am.UB,branch="H",x=None,signals=dict(pool=.5,cut=.5)),None)

    def test_same_branch_ties(self):
        z=np.zeros((20,3))
        z[-1]=np.array([1.,3.,-1.])
        self.assertEqual(am.cut(z).tolist(),[0.,0.,0.])
        y=np.array([True,False])
        x=np.array([[0.,1.,0.],[0.,1.,0.]])
        pts=study.curves(z,x,y,y)
        self.assertEqual(pts["decision"][0][:3],(0,1,1))
        self.assertEqual([r[:3] for r in pts["fixed"]],[(0,0,0),(1,1,1),(0,0,0)])


if __name__=="__main__":
    unittest.main()
