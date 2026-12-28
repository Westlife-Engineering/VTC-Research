"""Synthetic L3 grid. The opt-in replay only uses already registered A1 and L2."""
from collections import defaultdict
from copy import deepcopy
import csv
import json
import os
import unittest
from unittest.mock import patch

import numpy as np
import torch

from lt import focus_training as a
from lt.host import Adapter,slot_info
from lt.evidence import Comparison,add_evidence
from lt.mass import intervention
from lt.routes import Routes
from lt.score_io import NONE


def tiny():
    panels={"dev1":[],"dev2":[]}
    pred={}
    for name in panels:
        for product in range(4):
            for visibility in ("visible","normal","invisible"):
                gid=name+str(product)+visibility
                items={}
                for field in a.FIELDS:
                    qid=gid+field
                    opts=["Yes","No"] if field=="vis" else ["u","v","w","x",NONE]
                    letters=list("ABCDE"[:len(opts)])
                    t=0 if visibility=="visible" else len(opts)-1
                    items[field]=dict(question_id=qid,letters=letters,option_ids=dict(zip(letters,opts)),
                                      answer=letters[t],target=t,semantic_answer=opts[t])
                    pred[qid]=dict(pred="A",logits=[1.,1.] if field=="vis" else [4.,2.,2.,2.,1.],
                                   option_order=opts)
                panels[name].append(dict(group_id=gid,visibility=visibility,category=product,questions=items))
    return panels,{m:{key:deepcopy(pred) for key in a.CELLS} for m in a.METHODS}


def source():
    torch.manual_seed(60)
    def img():
        return dict(z=torch.randn(256,3584).bfloat16(),hw=(16,16))
    r=Routes(img(),[img()])
    r.wide=torch.rand(256).tolist()
    return r


def layout(r,m,p):
    ss=[a.route("pool",r.refs[0],[],16),r.route("wide",64)]
    if m=="map":
        q=add_evidence(r,ss[1],"map")
        q["adapted"]=q["z"].clone()
    intervention(r,ss,p)
    return slot_info(ss)


class Cases(unittest.TestCase):
    def test_policy(self):
        locks=defaultdict(dict)
        r=source()
        for m in a.METHODS:
            for p in a.POLICIES:
                a.slot(layout(r,m,p),"q",m,"zero",p,locks)
        d=locks["map"]["q"][0]
        idx=locks["images"]["q"][1]["idx"]
        mass={p:locks["bias"]["q",p] for p in a.POLICIES}
        _,err,gap=a.coefficients(mass,d,np.asarray(r.wide),idx)
        self.assertLess(err,1e-5)
        self.assertEqual(gap,0.)
        for p in a.POLICIES:
            bad=dict(mass)
            bad[p]=mass["focus1" if p!="focus1" else "reverse1"]
            with self.assertRaises(ValueError):
                a.coefficients(bad,d,np.asarray(r.wide),idx)
        for bad in ("scope","extra_sha256","adapted_sha256","feature_sha256"):
            s=layout(r,"map","focus1")
            if bad=="scope":
                s[1]["meta"]["multiplicity"][bad]="all"
            else:
                s[1][bad]="aa"*32
            with self.assertRaises(ValueError):
                a.slot(s,"q","map","zero","focus1",locks)

    def test_checkpoint(self):
        for mode in a.METHODS:
            m=Adapter("m512")
            m.up.weight.data[0,0]=1
            base=a.core.weights(m.state_dict())
            if mode=="map":
                m=Comparison(m,"map")
            group=dict(lr=a.LR[mode],weight_decay=0.,params=list(range(4)))
            s=dict(weights=m.state_dict(),step=0,stream="s",scheduler=dict(last_epoch=0),arch=m.name,
                   opt=dict(param_groups=[group],state={}))
            h=a.state(s,mode,0,"s",base)
            self.assertEqual(h==base,mode=="mlp")
            with self.assertRaises(ValueError):
                a.state(s,mode,0,"other",base)
            s["weights"]["up.weight"][0,0]+=1.
            s["step"]=s["scheduler"]["last_epoch"]=48
            s["opt"]["state"]={i:dict(step=48,exp_avg=torch.zeros(1),exp_avg_sq=torch.zeros(1)) for i in range(4)}
            self.assertNotEqual(a.state(s,mode,48,"s",base),h)
            if mode=="map":
                s["weights"]["base.up.bias"][0]+=1.
                with self.assertRaises(ValueError):
                    a.state(s,mode,48,"s",base)
            else:
                group["lr"]=.001
                with self.assertRaises(ValueError):
                    a.state(s,mode,48,"s",base)

    def test_endpoint(self):
        t=dict(run="train",states={48:dict(checkpoint="h",weights="w")})
        for m,p in a.JOBS.values():
            cfg=dict(adapter=f"l3_{m}_{p}",mass_base="wide",routes=a.ROUTES,fields=list(a.FIELDS),
                     panels=["dev1","dev2"],init=str(a.ROOT/"runs/train/step-00048.pt"),parents=["train"],
                     init_sha256="h")
            a.deployed(cfg,{"weights":"w"},t,m,p)
            for changes in (dict(routes=a.ROUTES[::-1]),dict(micro_eval=1),dict(parents=[]),
                            dict(init_sha256="z"),dict(train_mass=p),dict(adapter="wrong")):
                with self.assertRaises(ValueError):
                    a.deployed(dict(cfg,**changes),{"weights":"w"},t,m,p)
        with patch.object(a,"registration",return_value={"label":next(iter(a.JOBS))}):
            with self.assertRaises(ValueError):
                a.grid(["one"]*8)
            with self.assertRaises(ValueError):
                a.grid(["one"])

    def test_interaction(self):
        x=np.zeros(len(a.CELLS))
        for i,(t,d) in enumerate(a.CELLS):
            x[i]=2*(t=="focus1")+3*(d=="focus1")+4*(d==t=="focus1")+1*(d==t=="reverse1")
        out={k:b-a0 for k,(a0,b) in a.contrasts(x).items()}
        self.assertEqual(out["focus1_interaction"],4)
        self.assertEqual(out["focus1_train_zero"],2)
        self.assertEqual(out["focus1_train_fixed"],6)
        self.assertEqual(out["focus1_total"],9)
        self.assertEqual(out["focus_specific_vs_reverse1"],4)
        self.assertEqual(out["match_focus_vs_reverse1"],5)
        self.assertEqual(out["reverse1_interaction"],1)
        self.assertEqual(out["roll1_interaction"],0)

    def test_flows(self):
        panels,arms=tiny()
        before=arms["mlp"]["zero","focus1"]
        after=arms["mlp"]["focus1","focus1"]
        for i,(b,c) in enumerate(zip("EEBA","ABAB")):
            q=panels["dev1"][i*3]["questions"]["loc"]["question_id"]
            before[q]["pred"]=b
            after[q]["pred"]=c
        first=panels["dev1"][0]
        qid=first["questions"]["loc"]["question_id"]
        after[qid]["logits"][1]=4.
        self.assertFalse(a.outcomes(first,after)["loc_strict"])
        self.assertTrue(a.outcomes(first,after)["loc_hit"])
        for row in sum(panels.values(),[]):
            if row["visibility"]=="visible":
                after[row["questions"]["vis"]["question_id"]]["logits"][0]=2.
        tables=a.summarize(panels,arms,128,20261228)
        self.assertEqual(len(tables["primary"]),54)
        self.assertEqual(len(tables["counts"]),96)
        self.assertEqual(len(tables["specificity"]),216)
        main={(x["effect"],x["metric"]):x for x in tables["primary"]
              if x["panel"]=="dev1" and x["method"]=="mlp"}
        self.assertEqual(main["focus1_interaction","loc_hit"]["delta"],.25)
        self.assertEqual(main["focus1_interaction","loc_strict"]["delta"],-.25)
        self.assertEqual(main["focus1_interaction","AUROC"]["delta"],.5)
        cell,=[v for v in tables["flows"] if v["method"]=="mlp" and v["panel"]=="dev1" and
               v["effect"]=="focus1_train_fixed" and v["readout"]=="actual"]
        self.assertEqual([cell[key] for key in ("none_to_true","none_to_wrong","wrong_to_true","true_to_wrong")],
                         [1,1,1,1])
        after[qid]["pred"]="?"
        self.assertTrue(a.outcomes(first,after)["loc_invalid"])
        self.assertFalse(a.outcomes(first,after)["loc_none"])
        del arms["map"]["roll1","focus1"]
        with self.assertRaises(ValueError):
            a.summarize(panels,arms,100,1)


@unittest.skipUnless(os.getenv("L3_AUDIT_HISTORY")=="1","opt-in registered L2 controls")
class History(unittest.TestCase):
    def test_e1_state(self):
        d=a.ROOT/"runs/20261227T213605Z-gpu41-a01366f3ff1542128a29f51e9e209f77"
        self.assertEqual(a.registration(d,"train")["label"],"E1-map")
        c,r,proof=a.receipt(d,"train")
        res=a.read(d/"result.json")
        self.assertEqual(c["init"],str(a.BASE))
        for step in (0,24,48):
            f=f"step-{step:05d}.pt"
            self.assertEqual(a.digest(d/f),r[f]["sha256"])
            s=a.torch.load(d/f,map_location="cpu",weights_only=False)
            h=a.state(s,"map",step,res["stream"],a.rank.vs.rs.WEIGHTS)
        self.assertEqual(h,res["model_hash"])

    def test_l2(self):
        panels,train,locks,meta,tok,pred=a.historical()
        self.assertEqual(meta["dev_cache"]["max_inversion"],0.)
        self.assertEqual(len(train),384)
        self.assertEqual(len(locks["bias"]),1536)
        # With the same weights for every training label all training effects must vanish.
        arms={m:{key:pred[m][key[1]] for key in a.CELLS} for m in a.METHODS}
        tables=a.summarize(panels,arms,2000,20261228)
        self.assertTrue(all(x["delta"]==x["lo"]==x["hi"]==x["item_lo"]==x["item_hi"]==0.
                            for x in tables["primary"]))
        counts={(v["method"],v["panel"],v["deployment"]):v for v in tables["counts"] if v["training"]=="zero"}
        n=0
        with (a.EXP/"results/focus.csv").open() as f:
            for row in csv.DictReader(f):
                m={"l2q64_m512":"mlp","l2q64_e1_map":"map"}.get(row["adapter"])
                p=row["route"].split("__")[-1]
                if m and p in a.POLICIES:
                    expected=counts[m,row["panel"],p]
                    for k in ("visible_loc","visible_type","visible_binding","visible_singles","normal_vis_alarm",
                              "invisible_vis_alarm","visible_loc_concrete"):
                        field=k if k in row else k+"_accuracy"
                        metric=k+("_hit" if k not in expected else "")
                        self.assertEqual(int(row[field]),expected[metric])
                    self.assertAlmostEqual(float(row["auc_vs_both"]),expected["auc_both"],places=6)
                    n+=1
        self.assertEqual(n,16)
        print("L2",n,len(tables["effects"]),meta["dev_cache"],flush=True)
        json.dumps(meta,allow_nan=False)


if __name__=="__main__":
    unittest.main()
