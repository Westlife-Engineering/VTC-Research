"""Z11 audit tests. Synthetic responses and registered Z7 endpoints only."""
from collections import defaultdict
from copy import deepcopy
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from lt import residual_deploy_audit as a


def layout():
    data=defaultdict(dict)
    idx=list(range(64))
    q=dict(idx=idx,meta=dict(name="wide",k=64,hw=[16,16]),feature_sha256="12"*32,sources=[[i] for i in idx])
    r=dict(view_id="v",category="a")
    data["ref"]["v"]=dict(a=2)
    data["layout"]["v",False]=(idx,["positions"])
    data["base"]["v","m512"]={k:v for k,v in q.items() if k!="feature_sha256"}
    data["raw"]["v","TW"]=q["feature_sha256"]
    data["edited"]["m512","v","identity"]=deepcopy(q)
    z=dict(slots=[dict(a=2),deepcopy(q)],positions=["positions"])
    z["slots"][1]["meta"]["context_residual"]=dict(mode="tile",raw_sha256=q["feature_sha256"],
        state_sha256="state",template_sha256="template",cos=[1.]*64,norm_ratio=[1.]*64)
    return data,r,z


def fixtures():
    rows=[]
    answers={ad:{m:{} for m in a.COLUMNS} for ad in a.ADS}
    for i in range(24):
        subset=("visible","normal","invisible")[i%3]
        row=dict(view_id=str(i),visibility=subset,category=str(i//3),questions={})
        rows.append(row)
        for field in a.FIELDS:
            names=["Yes","No"] if field=="vis" else ["x","y",a.NONE]
            letters=list("ABC"[:len(names)])
            qid=field+str(i)
            k=0 if subset=="visible" else len(names)-1
            row["questions"][field]=dict(question_id=qid,option_ids=dict(zip(letters,names)),
                                          letters=letters,answer=letters[k],target=k)
            for ad in a.ADS:
                for m in a.COLUMNS:
                    positive=m in ("pure","center") and ad=="m512"
                    logits=[3.,1.] if field=="vis" else [2.,2. if m=="pure_angle" else 1.,1. if positive else 3.]
                    answers[ad][m][qid]=dict(logits=logits,pred=letters[np.argmax(logits)],option_order=names)
    return rows,answers


class Checks(unittest.TestCase):
    def test_config(self):
        self.assertEqual(a.digest(a.SPEC),a.PLAN)
        self.assertEqual(a.digest(a.EXP/"lt/residual_deploy.py"),a.OPERATOR)
        priors=a.read(a.HISTORY/"summary.json")
        plan=a.read(a.SPEC)
        self.assertEqual(len(a.jobs(plan,priors)),8)
        plan["jobs"][0]["routes"].reverse()
        with self.assertRaises(ValueError):
            a.jobs(plan,priors)

    def test_exclusion(self):
        f=dict(kind="product",product="part",index=0,train=list(range(5,120)),test=list(range(5)),
               file="product-00.pt")
        self.assertEqual(len(a.split(f,"part",0)),115)
        f["train"][0]=0
        with self.assertRaises(ValueError):
            a.split(f,"part",0)
        x=dict(layers=[dict(w=torch.tensor([2.]))])
        a.compare(x,x)
        with self.assertRaises(ValueError):
            a.compare(x,dict(layers=[dict(w=torch.tensor([3.]))]))

    def test_geometry(self):
        data,row,z=layout()
        def validate(z):
            a.verify_layout(data,row,"m512","tile",z,"state","template")
        validate(deepcopy(z))
        for key,value in (("state_sha256","x"),("raw_sha256","3"*64),("template_sha256","xx"),
                          ("norm_ratio",[1.01]*64),("mode","other"),("cos",[float("nan")]*64)):
            q=deepcopy(z)
            q["slots"][-1]["meta"]["context_residual"][key]=value
            with self.assertRaises(ValueError):
                validate(q)
        for key,value in (("positions",["moved"]),("slots",[{},z["slots"][1]])):
            with self.assertRaises(ValueError):
                validate(deepcopy({**z,key:value}))

    def test_answers(self):
        before={"q":dict(pred="A",first_id=1,logits=[1.,0.],target=0,option_order=["x","y"],
                         prompt_sha256="s",length=123,layout_id=2)}
        after=deepcopy(before)
        after["q"]["layout_id"]=3
        self.assertEqual(a.replay_questions(before,after),1)
        after["q"]["logits"][1]=.5
        with self.assertRaises(ValueError):
            a.replay_questions(before,after)

    def test_operator_independent(self):
        gen=torch.Generator().manual_seed(722)
        tile=torch.randn(256,13,generator=gen).bfloat16()
        x=F.normalize(torch.randn(8,256,13,generator=gen),dim=-1)
        diff=torch.randn(x.shape,generator=gen)*.08
        state=a.fit.fit(a.fit.parts(x),a.fit.parts(diff),list(range(7)),a.fit.projection(13,7))
        idx=torch.arange(0,256,4)
        old=state["base"][0]
        y=dict(a.independent(tile,old,state,idx))
        self.assertEqual(set(y),set(a.MODES))
        self.assertTrue(torch.equal(y["tile"],tile[idx]))
        for name in ("template","ridge","scalar","scalar_angle"):
            ref=a.fit.correct(tile,state,name)[idx]
            self.assertLess((ref.float()-y[name].float()).abs().max().item(),1e-5)
        state2=deepcopy(state)
        for w in state2["layers"]:
            w["alpha"].zero_()
        for name in ("pure","pure_angle","pure_misplace"):
            ref=a.fit.correct(tile,state2,name.replace("pure","ridge"))[idx]
            self.assertLess((ref.float()-y[name].float()).abs().max().item(),1e-5)
        def cos(name):
            return F.cosine_similarity(tile[idx].float(),y[name].float())
        for m in ("spatial","center","fixed"):
            self.assertLess((cos(m)-cos("legacy")).abs().max().item(),.002)
        self.assertFalse(torch.equal(y["pure"],y["pure_misplace"]))

    def test_interaction(self):
        x=np.zeros(len(a.COLUMNS))
        for m,v in dict(fixed=.3,legacy=.1,center=.25,spatial=.2).items():
            x[a.COLUMNS.index(m)]=v
        left,right=a.contrasts(x)["center_interaction"]
        self.assertAlmostEqual(right-left,-.15)

    def test_summary(self):
        rows,pred=fixtures()
        stats=a.summarize(rows,pred,32,42)
        self.assertEqual(len(stats["primary"]),2*8*11)
        lookup={(e["adapter"],e["term"],e["metric"]):e for e in stats["effects"]
                if e["panel"]=="pooled" and e["group"]=="visible"}
        self.assertEqual(lookup["m512","pure_minus_template","loc_hit"]["delta"],1)
        self.assertEqual(lookup["m512","pure_minus_template","loc_strict"]["delta"],0)
        self.assertEqual(lookup["m512","pure_minus_pure_angle","loc_strict"]["delta"],1)
        self.assertEqual(lookup["m512","center_interaction","singles"]["delta"],1)
        self.assertEqual(lookup["e1_map_minus_m512","center_interaction","singles"]["delta"],-1)
        r,=[r for r in stats["transitions"] if r["adapter"]=="m512" and r["term"]=="pure_minus_template"]
        self.assertEqual((r["before"],r["after"],r["n"]),("blank","true",8))


if __name__=="__main__":
    unittest.main()

