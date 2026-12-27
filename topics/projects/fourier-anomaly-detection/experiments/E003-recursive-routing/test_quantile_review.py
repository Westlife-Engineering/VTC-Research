"""D116 integration checks on controlled, synthetic data. No manifests or GPU."""
import unittest
import itertools
from unittest.mock import patch
import numpy as np
from collections import defaultdict

import quantile_review as q
import paired as p


class QuantileReview(unittest.TestCase):
    def test_visible_tie_auc(self):
        rng=np.random.default_rng(45)
        for n in (1,4,51):
            val=rng.integers(-3,3,size=(24,n)).astype(float)
            stage=rng.integers(0,3,size=val.shape)
            labels=np.arange(n)%2==0
            weights=rng.integers(0,4,size=val.shape)
            scores=q.auc(val,stage,labels,weights)
            for v,s,w,r in zip(val,stage,weights,scores,strict=True):
                keys=[(k==2,z) for k,z in zip(s,v,strict=True)]
                twice=total=0
                for i,a in enumerate(labels):
                    for j,b in enumerate(labels):
                        if a and not b:
                            total+=w[i]*w[j]
                            twice+=w[i]*w[j]*(2*int(keys[i]>keys[j])+int(keys[i]==keys[j]))
                if total:
                    self.assertEqual(r,twice/(2*total))
                else:
                    self.assertTrue(np.isnan(r))
            mid=q.median(val[0],weights[weights.any(1)])
            for outcome,w in zip(mid,weights[weights.any(1)],strict=True):
                expanded=sorted(np.repeat(val[0],w))
                self.assertEqual(outcome,expanded[(len(expanded)-1)//2])

    def test_group_preserving_match(self):
        # Only the first four slots can move. Columns 4..5 have no normal support
        # or are forced high. Slot 6 has nobody with a group of the same size.
        rows=[dict(group_id=i//2) for i in range(7)]
        stage=np.array([0,0,0,1,1,2,0])
        can=np.array([1,1,1,1,0,0,1],bool)
        late=np.array([0,1,0,1,0,1,0],bool)
        proxy=~late
        y=np.array([1,1,1,1,1,1,0],bool)
        def predict(s):
            return np.where(s==2,True,np.where(s==0,proxy,late))
        score,best,movable=q.match(rows,stage,can,late,proxy,y,predict(stage))
        patterns=[]
        for a,b in ((0,1),(1,0)):
            for left,right in itertools.product((False,True),repeat=2):
                s=stage.copy()
                s[:2]=stage[2*a:2*a+2][::-1 if left else 1]
                s[2:4]=stage[2*b:2*b+2][::-1 if right else 1]
                patterns.append(predict(s)==y)
        np.testing.assert_array_equal(np.mean(patterns,axis=0),score)
        np.testing.assert_array_equal(movable,np.arange(7)<4)
        self.assertFalse(best[4])
        self.assertTrue(best[6])  # Oracle can change usage, unlike the matched null.

    def test_synthetic_two_domains(self):
        rng=np.random.default_rng(2026)
        rows=[]
        parts,tables=defaultdict(dict),defaultdict(list)
        # Each domain has enough rows for a synthetic 100-image timer sample.
        for d in q.am.DS:
            for prod in ("a","b"):
                for role,n in (("A",50),("calibration",42)):
                    for i in range(n):
                        sid=f"{d}-{prod}-{role}-{i}"
                        rows.append(dict(id=sid,dataset=d,product=prod,role=role,group_id=sid,
                                         label=int(role=="A" and i<38),tiny=role=="A" and i<12))
        fields={a:rng.normal(size=len(rows)) for a in q.BASE}
        fields[q.X]=np.round(fields[q.X],1)
        timed=np.array([r["role"]=="A" for r in rows])
        seen={a:np.zeros(len(rows),np.int8) for a in q.ARMS}
        rgens=[np.random.default_rng(x) for x in (12,13)]
        with patch.object(p,"BASE",22),patch.object(p,"REPS",21):
            for d in q.am.DS:
                for name in ("a","b"):
                    i,j=(np.array([k for k,r in enumerate(rows) if
                             (d,name,role)==(r["dataset"],r["product"],r["role"])])
                             for role in ("A","calibration"))
                    part,obs,block=q.product(d,name,rows,i,j,fields,0.,timed,rgens)
                    parts[d][name]=part
                    for a,u in obs.items():
                        seen[a][i]=2*u.astype(np.int8)-1
                    for k,val in block.items():
                        tables[k].extend(val)
            with patch.dict(q.am.COUNTS,{d:(24,76,24) for d in q.am.DS}):
                q.gather(parts,rows,tables,seen)
        self.assertEqual(set(tables),set(q.TABLES))
        self.assertEqual(len(tables["admission"]),2*len(q.RULES))
        for z in tables["admission"]:
            self.assertEqual(z["timed_skip"],z["skipped"])
        for z in tables["reflow"]:
            self.assertEqual(z["own"]-z["parent"],z["direct_up"]-z["direct_down"]+z["refit_up"]-z["refit_down"])
        for z in tables["assignment"]:
            self.assertEqual(z["best"],z["correct"]+z["headroom"])
            if z["arm"].endswith("both"):
                self.assertEqual(z["movable"],0)

    def test_cost_and_sources(self):
        self.assertEqual(len(q.RULES),12)
        self.assertEqual(len(set(q.PAIRS)),len(q.PAIRS))
        self.assertTrue(all(a!=b and a in q.ARMS and b in q.ARMS for a,b in q.PAIRS))
        self.assertEqual(q.config()["samples"],["A","calibration","latency_A"])
        self.assertIn("D113a",q.config()["parents"])


if __name__=="__main__":
    unittest.main()
