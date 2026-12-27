"""Protocol and factored intervention checks, using synthetic inputs only."""
from __future__ import annotations

import math
from io import StringIO
import unittest
import numpy as np

import budget_anchors as src
import budget_verify as v
import budget_score as score


class Budgets(unittest.TestCase):
    def setUp(self):
        self.ranks=dict(id="x",sha256="a"*64,role="A",branch="L",L=list(range(191,-1,-1)),H=list(range(192,384)))
        self.item=dict(id="x",sha256="a"*64,role="A",label=1,target=([191,201],[7,13]))
        self.sig=dict(n=576,text_rows=37,grid=[24,24])

    def test_quota(self):
        for d in src.COUNTS:
            counts=src.COUNTS[d]
            for gate in src.ACTIONS:
                a=src.plan(d,gate)
                b=list(v.expected(d,dict(self.ranks,branch=gate)))
                self.assertEqual(set(a),set(src.RAW))
                self.assertEqual([(k,*r) for k,r in a.items()],[(k,t,n) for k,t,n,q in b])
                for k,t,n,q in b:
                    self.assertEqual(len(set(q)),n)
                    if t!="U":
                        self.assertEqual(self.ranks[t][:n],q)
                for side in ("L","H"):
                    target=sum(n*(72 if side==u else 192) for u,n in counts.items())/sum(counts.values())
                    self.assertEqual(a["b109_"+side+"lo"],(gate,math.floor(target)))
                    self.assertEqual(a["b109_"+side+"hi"],(gate,math.ceil(target)))
        from ivt.route import uniform
        self.assertEqual(uniform(24,24,72).tolist(),v.UNIFORM)

    def test_independent_points(self):
        self.assertEqual(src.fixed(["L"]*47+["H"]*5),src.NORMAL)
        for d in src.COUNTS:
            for b in src.ACTIONS:
                plan=src.plan(d,b)
                self.assertEqual(plan["b109_Hnormal"],(b,180))
                self.assertEqual(plan["b109_Lnormal"],(b,84))
        self.assertEqual(src.fixed(["L","H"])["b109_Hnormal"],132)
        self.assertEqual(src.fixed(["H"]*5+["L"]*11)["b109_Hnormal"],155)
        with self.assertRaises(AssertionError):
            src.fixed(["L","?"])

    def test_roles_and_selection(self):
        first,u,k,o=next(v.expected("VisA",self.ranks))
        r=dict(**self.sig,id="x",sha256="a"*64,role="A",arm=first,readout_arm=first,order=o,selected=sorted(o),
               yes=-1.,no=-2.,score=1.,gate="L",branch=u,action=src.ACTIONS[u],k=k,
               hit=1,defect=2,coverage=7/20,active_sha="f"*64)
        check=lambda z:v.verify_record(z,self.item,self.ranks,self.sig,u,k,o)
        check(r)
        score.verify(self.item,r,first,k,o)
        for change in (dict(order=o[::-1]),dict(role="B"),dict(sha256="b"*64),dict(gate="H"),
                       dict(k=192),dict(score=0.),dict(hit=0),dict(coverage=1.),dict(selected=o),
                       dict(visual_hash="ignored",n=192)):
            with self.assertRaises(AssertionError):
                check({**r,**change})
        self.assertEqual(score.value(self.item,r)[4].bit_count(),72)
        self.assertEqual(score.value(dict(self.item,role="calibration"),r),1.)

    def test_constant_suppression(self):
        from bank.native import PARAMETERS, schedule
        for a in src.ACTIONS.values():
            self.assertEqual(PARAMETERS[a][1],"fixed")
            for k in [72,*sum(v.BOUNDS.values(),[])]:
                np.testing.assert_array_equal(schedule("fixed",192)[:k],schedule("fixed",k))

    def test_parent_lock(self):
        asset="synthetic"
        parent=dict(config=dict(assets=[asset]),code=dict.fromkeys(v.INHERIT,"a"*64),
                    assets={str(v.R/asset):"b"*64})
        v.check_lock(parent,parent)
        for group,name in (("code","frontend.py"),("code","simple_medoid.py"),
                           ("assets",str(v.R/asset))):
            bad={**parent,group:{**parent[group],name:"c"*64}}
            with self.assertRaises(AssertionError):
                v.check_lock(parent,bad)

    def test_gate_receipt(self):
        sig=dict(self.sig,**{k:"b"*64 for k in src.COMMON if k.endswith("_hash") or k=="position_hash_full"})
        for b,pool in (("L",math.nextafter(3.,0.)),("H",3.)):
            g=dict(self.ranks,branch=b)
            a=src.ACTIONS[b]
            base=dict(id=g["id"],role=g["role"],sha256=g["sha256"],branch=b,action=a,**sig,
                      gate_arm="r66_typical_uen_mad",signals=dict(pool=pool,cut=3.),
                      residual_used=b=="L",bank_bytes=123,bank_signature="e"*64,
                      maps_sha="c"*64,merger_sha="d"*64,gram_sha="f"*64,fit_sha="1"*64,fits_sha="2"*64)
            parent=dict(base,arm=src.PARENT,order=g[b],k=192)
            row=dict(base,order=g[b][:72],steps=72,tracks={a:72})
            v.verify_gate(row,parent,g,sig)
            for change in (dict(signals=dict(pool=pool,cut=4.)),dict(maps_sha="9"*64),
                           dict(merger_sha="9"*64),dict(gram_sha="9"*64),dict(bank_signature="9"*64),
                           dict(fit_sha="9"*64),dict(order=row["order"][::-1]),dict(steps=192)):
                with self.assertRaises(AssertionError):
                    v.verify_gate(dict(row,**change),parent,g,sig)

    def test_fixed_branch_pairing(self):
        pairs=[[a,b] for a,b in zip(src.RAW[:3],score.FIXED,strict=True)]
        arms=[a for pair in pairs for a in pair]
        d=dict(arms=arms,pairs=pairs)
        score.paired.design(d)
        samples={}
        pred={a:{} for a in arms}
        for j in range(5):
            sid=str(j)
            s=dict(self.item,id=sid,role="A" if j<3 else "calibration",label=int(j in (1,2)),
                   dataset="sample",product="p",group_id=sid,tiny=j==1)
            samples[sid]=s
            for short,long in pairs:
                for a,k in ((short,72),(long,192)):
                    row=dict(id=sid,role=s["role"],sha256=s["sha256"],arm=a,action=long,k=k,
                             selected=list(range(k)),branch=score.FIXED[long] if k==72 else "single",
                             yes=-1.,no=-2.,score=1.,hit=int(k==192) if s["label"] else None,
                             defect=2 if s["label"] else None)
                    score.verify(s,row,a,k)
                    pred[a][sid]=score.value(s,row)
        _,detail=score.paired.quality(samples,pred,d,StringIO())
        cases=detail["products"][0]["branches"]
        self.assertEqual({r["branch"] for r in cases},{"L","H","U"})
        self.assertTrue(all(r["branch"]==r["ref_branch"] and not r["branch_flip"] for r in cases))

    def test_score_pairs(self):
        d=score.design()
        self.assertEqual(d["arms"],score.ALL)
        for a in score.DYNAMIC:
            self.assertIn([score.SHORT,a],d["pairs"])
            for b in score.ALL:
                self.assertEqual([a,b] in d["pairs"],a!=b)
        for k in [score.SHORT,*src.RAW[:3]]:
            self.assertEqual(d["budgets"][k],72)


if __name__=="__main__":
    unittest.main()
