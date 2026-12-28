"""K2 CPU controls. Optional parent test never opens a K2 prediction."""
from collections import defaultdict
from copy import deepcopy
import os
from pathlib import Path
import unittest

import numpy as np
import torch

from lt import key_gain_audit as kg
from lt import mass, key_access


class KeyGain(unittest.TestCase):
    def test_gain_masks(self):
        # Two unequal question lengths exercise the right padding and causal boundary.
        def packed(k,suffix):
            n=1+16+2+k+suffix
            return torch.empty(n,1,dtype=torch.bfloat16),torch.zeros(3,n),None,[(1,17),(19,19+k)]
        bias=torch.tensor(4.).log().to(torch.bfloat16)
        for k in kg.BUDGETS:
            batch=[packed(k,7),packed(k,2)]
            q=dict(idx=torch.arange(k),z=batch[0][0],meta={})
            for m in kg.MODES:
                spec=mass.intervention(None,[{},q],m)
                if m=="native":
                    self.assertIsNone(spec)
                    continue
                masks=mass.mask(batch,spec)
                for i,(x,_,_,_) in enumerate(batch):
                    expected=torch.zeros_like(masks[i,0])
                    if m in ("q4","tail4"):
                        expected[19+k:len(x),19:19+k]=bias
                    if m in ("q4","inner4"):
                        expected[19:19+k,19:19+k]=bias
                    expected.masked_fill_(torch.ones_like(expected,dtype=torch.bool).triu(1),
                                          torch.finfo(x.dtype).min)
                    self.assertTrue(torch.equal(masks[i,0],expected))
        core=torch.arange(0,64,4)
        spec,_=key_access.restriction(torch.arange(64),core,"compensate")
        mask=mass.mask([packed(64,7)],spec)[0,0]
        self.assertTrue((mask[83:,19+core]==bias).all())
        self.assertTrue(torch.isneginf(mask[83:,19:83]).sum()==48*7)
        self.assertTrue((mask[82,19:83]==0).all())

    def test_layout(self):
        groups=kg.k1.pool_groups(448,16)
        ref=dict(sources=groups,idx=[g[0] for g in groups],meta=dict(name="pool",grid=[4,4],hw=[16,16],k=16))
        locks=defaultdict(dict)
        row=dict(view_id="q",support_view_ids=["r"])
        for n in kg.BUDGETS:
            idx=list(range(n))
            q=dict(idx=idx,sources=[[i] for i in idx],meta=dict(name="div",k=n,hw=[16,16]),feature_sha256="a"*64)
            t=dict(id=1,view_id="q",route="div",positions=["pos"],slots=[ref,q])
            kg.k1.layout(row,t,"div",n,"native"+str(n),locks)
            for mode in kg.MODES:
                tr=deepcopy(t)
                tr["route"]="div__"+mode
                stub=dict(meta=tr["slots"][-1]["meta"],idx=torch.arange(n),z=torch.empty(n))
                mass.intervention(None,[{},stub],mode)
                kg.layout(row,tr,"div",n,mode,locks)
            for k,v in (("scope","tail"),("query",[4.]*(n-1)+[1.]),("reference",4.)):
                bad=deepcopy(tr)
                bad["slots"][-1]["meta"]["multiplicity"][k]=v
                with self.assertRaises(ValueError):
                    kg.layout(row,bad,"div",n,"q4",locks)
            for k,v in (("feature_sha256","f"*64),("idx",list(range(1,n+1)))):
                bad=deepcopy(tr)
                bad["slots"][-1][k]=v
                with self.assertRaises(ValueError):
                    kg.layout(row,bad,"div",n,"q4",locks)
            with self.assertRaises(ValueError):
                kg.layout(row,dict(tr,positions=["other"]),"div",n,"q4",locks)

    def test_contrasts(self):
        x=np.zeros((1,len(kg.ARMS)))
        for k,v in dict(zero_16=1,tail4_16=4,inner4_16=2,q4_16=8,tail4_64=5,tail=2,compensate=3).items():
            x[0,kg.ARMS.index(k)]=v
        deltas={name:(b-a).item() for name,(a,b) in kg.contrasts(x).items()}
        self.assertEqual(deltas["interaction_16"],3)
        self.assertEqual(deltas["tail_mean_16"],4.5)
        self.assertEqual(deltas["inner_mean_16"],2.5)
        self.assertEqual(deltas["tail4_vs_compensate"],1)
        self.assertEqual(deltas["tail_gain_16_vs_64"],-2)
        self.assertEqual(deltas["tail_gain_16_vs_K1"],2)

    def test_match_and_separation(self):
        row=dict(category="p",camera="c",support_view_ids=["r"],visibility="normal",questions={"vis":{"prompt":"AB"}})
        rows=[dict(row,visibility="visible"),row,dict(row,visibility="invisible"),dict(row,camera="x"),
              dict(row,category="q"),dict(row,support_view_ids=["s"]),dict(row,questions={"vis":{"prompt":"BA"}})]
        self.assertEqual(kg.matched(rows,"both"),[(0,1),(0,2)])
        self.assertEqual(kg.matched(rows,"normal"),[(0,1)])
        point,reps=kg.separation(np.array([1,1,1,0,1])[:,None,None],
                                 [1,1,0,1,0],["x","x","x","y","y"],200,7)
        self.assertAlmostEqual(point.item(),-1/3)
        self.assertEqual(set(reps.flatten().round(3)),{-1.,-.333,0.})

    def test_aggregate_can_hide_opposite_shifts(self):
        rows=[]; by={name:{} for name in kg.ARMS}
        for i in (0,1):
            qs={f:dict(question_id=f+str(i),target=0) for f in kg.FIELDS}
            rows.append(dict(questions=qs,visibility="visible"))
            for field,q in qs.items():
                order=["No","Yes"] if field=="vis" else ["X","Y",kg.NONE]
                for name in by:
                    delta=(int(name=="compensate")-int(name=="tail4_16"))*(1-2*i)
                    by[name][q["question_id"]]=dict(option_order=order,logits=[0.,delta] if field=="vis" else [delta,0.,0.])
        record=next(kg.alignment(rows,by,{}))
        self.assertEqual((record["k1"],record["k2"],record["opposite"]),(0.,0.,2))

    @unittest.skipUnless(os.getenv("K2_PARENT_AUDIT")=="1","registered K1/A2 CPU replay")
    def test_parents(self):
        panels,arms,locks,meta=kg.parents(Path(os.environ["LT_ROOT"]))
        self.assertEqual((len(locks["idx"]),len(meta["runs"])),(1536,12))
        expected=(.0336,-.0624,.0459,-.0561)
        for w in kg.k1.WEIGHTS:
            for base in kg.k1.ROUTES:
                for n in kg.BUDGETS:
                    for mode in kg.MODES:
                        arms[w,base,f"{mode}_{n}"]=arms[w,base,"native"+str(n)]
        tables=kg.summarize(panels,arms,2000,20261228)
        results=[r for r in tables["effects"] if r["effect"]=="K1_compensate_vs_dense" and
                 r["panel"]=="pooled" and r["metric"]=="AUROC" and r["subset"]=="visible_vs_both"]
        self.assertEqual(tuple(round(r["delta"],4) for r in results),expected)
        self.assertEqual([(round(v["lo"],4),round(v["hi"],4)) for v in results],
                         [(.0096,.062),(-.1032,-.0314),(.0218,.0736),(-.0989,-.0174)])
        self.assertTrue(all(r["delta"]==r["lo"]==r["hi"]==0 for r in tables["effects"]
                            if r["effect"] in ("tail4_vs_zero_16","interaction_16","tail_gain_16_vs_64")))
        print("matched counts",[len(kg.matched(x,"both")) for x in (*panels.values(),sum(panels.values(),[]))])


if __name__=="__main__":
    unittest.main()
