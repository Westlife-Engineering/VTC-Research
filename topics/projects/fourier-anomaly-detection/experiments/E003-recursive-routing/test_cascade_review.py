"""D117 synthetic study checks. No external inputs."""
import unittest
from unittest.mock import patch

import numpy as np

import cascade_review as cr
from test_cascade_exit import explicit, scalar


class Review(unittest.TestCase):
    def test_group_loo_refits_every_boundary(self):
        g = np.random.default_rng(5)
        x = g.integers(0,22,size=(3,61))
        y = g.integers(0,19,size=61)
        cal = [dict(dataset="z",product="p",role="calibration",group_id=str(i//3),
                    label=0,tiny=False) for i in range(len(y))]
        with patch.object(cr.p,"BASE",5),patch.object(cr.p,"REPS",4):
            wc,groups,_ = cr.p.weights(cal,g)
            for cond in (False,True):
                rule = cr.ex.fit(x,y,wc,survivor=cond)
                stats = cr.normal(rule,x,y,wc,groups,cr.AXES)
                counts = np.zeros(6,int)
                for members in groups.values():
                    w = np.ones(len(y),int)
                    w[members] = 0
                    cut,bounds = explicit(x,y,w,cond)
                    for i in members:
                        got,key = scalar(x[:,i],y[i],cut,bounds)
                        parent = y[i]>cut
                        counts += np.array([key[0]<3,key[0]>3,got,parent,got and not parent,
                                             parent and not got],int)
                np.testing.assert_array_equal(counts,[stats["loo_"+k] for k in
                    ("low","high","fp","parent","added","removed")])

    def test_cost_and_same_budget_counterfactual(self):
        lev = np.array([0,6,1,5,2,4,3],np.int8)
        counts = cr.load_counts(lev,cr.AXES)
        self.assertEqual(counts["vision_layers"],2*8+2*16+3*32)
        self.assertEqual(counts["lm_layer_rows"],28*229)
        self.assertEqual([counts[k] for k in ("field8","field16","field24","field_merger")],[7,5,3,3])
        self.assertEqual(cr.load_counts(np.array([1,3,5]),("d16",))["field8"],1)
        self.assertEqual(cr.load_counts(np.array([0,3,6]),("d8",))["field16"],1)
        y = np.array([0,1,0,1,0,1,1],bool)
        late = np.array([1,1,0,0,1,0,1],bool)
        flags = np.where(lev==3,late,lev>3)
        query = [dict(group_id=i) for i in range(len(y))]
        rows = list(cr.diagnostics(query,flags,lev,late,y,y,np.ones_like(y),cr.AXES))
        all_a = next(r for r in rows if r["size"]=="all")
        baseline = np.mean([sum(np.where(t==3,late,t>3)==y) for t in lev])
        self.assertAlmostEqual(all_a["shuffled"],baseline)
        self.assertEqual(all_a["correct"],len(y))
        self.assertEqual(all_a["calls"],1)

    def test_first_conflict_counts_only_once(self):
        r = cr.ex.Rule(np.array([2.]),np.zeros((3,1)),np.ones((3,1)))
        z = np.array([[-1,1,2,0],[2,2,2,1],[2,-1,-1,1]])
        y = np.array([False,True,False,True])
        f,s = cr.ex.apply(r,z,np.arange(4))
        tab = list(cr.conflicts(z,r,s[0],y,y,np.ones(4,bool)))
        both = next(t for t in tab if t["size"]=="all")
        self.assertEqual(both["conflicts"],3)
        self.assertEqual(both["first_correct"],2)
        self.assertEqual([both[c] for c in ("d8_vs_d16","d8_vs_PKB_p","d16_vs_PKB_p")],[1,1,1])

    def test_product_controls_and_weighted_work(self):
        seed = np.random.default_rng(117)
        n,na = 122,22
        rows = [dict(dataset="VisA",product="toy",id=str(j),role="A" if j<na else "calibration",
                     label=int(j<8),tiny=j<4,group_id=str(j//2)) for j in range(n)]
        ai,ci = np.arange(na),np.arange(na,n)
        signals = {a:seed.normal(size=n) for a in (*cr.AXES,cr.am.P,cr.am.M)}
        timed = np.arange(n)<8
        rng = [np.random.default_rng(i) for i in (42,43)]
        with patch.object(cr.p,"BASE",12),patch.object(cr.p,"REPS",11):
            values,flags,stages,work,tables = cr.product("VisA","toy",rows,ai,ci,signals,timed,rng)
        self.assertEqual(set(values),set(cr.METHODS))
        self.assertEqual(len(tables["cuts"]),5)
        self.assertEqual(len(tables["cost"]),25)
        for a,axes in cr.RULES.items():
            t,bounds = explicit([signals[k][ci] for k in axes],signals[cr.am.P][ci],np.ones(len(ci),int),
                                a==cr.SURV)
            manual = [scalar([signals[k][i] for k in axes],signals[cr.am.P][i],t,bounds)[0] for i in ai]
            np.testing.assert_array_equal(manual,flags[a])
            self.assertEqual(work[a][0,1],int((stages[a]!=3).sum()))
        self.assertTrue((work[cr.SURV][:,1:]>=work[cr.UNION][:,1:]).all())
        cfg = cr.config()
        self.assertEqual(cfg["parents"],["D95","D96","D112"])
        self.assertEqual(set(cr.SINGLES),{a for a in cfg["rules"] if a.startswith("e112_")})


if __name__ == "__main__":
    unittest.main()
