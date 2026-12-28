"""K6 CPU audit tests. The historical option reads A2/K2 and their locked caches only."""
from collections import defaultdict
from copy import deepcopy
import csv
import json
import os
import unittest
from unittest.mock import patch

import numpy as np
import torch

from lt import core_context_audit as a
from lt.core_context import CoreContext
from lt.host import Adapter,slot_info,tensor_hash
from lt.mass import intervention
from lt.routes import Routes
from lt.score_io import NONE


def matrix():
    panels={"dev1":[],"dev2":[]}
    ref={}
    for name in panels:
        for product in range(3):
            for visibility in ("visible","normal","invisible"):
                group=name+str(product)+visibility
                items={}
                for field in a.FIELDS:
                    q=group+"-"+field
                    choices=["Yes","No"] if field=="vis" else ["p","q",NONE]
                    letters=list("ABC"[:len(choices)])
                    target=0 if visibility=="visible" else len(choices)-1
                    items[field]=dict(question_id=q,letters=letters,option_ids=dict(zip(letters,choices)),
                                      answer=letters[target],target=target)
                    ref[q]=dict(pred="A",first_id=1,logits=[2,1] if field=="vis" else [4,3,2],
                                option_order=choices)
                panels[name].append(dict(group_id=group,visibility=visibility,category=product,questions=items))
    return panels,{arm:deepcopy(ref) for arm in a.ARMS}


def geometry():
    torch.manual_seed(42)
    def image():
        return dict(hw=(16,16),z=torch.randn(256,3584).bfloat16())
    r=Routes(image(),[image()])
    r.wide=torch.rand(256).tolist()
    i=r.route("wide",16)["idx"].tolist()
    j=sorted(set(r.route("wide",64)["idx"].tolist())-set(i))
    proof=dict(idx=i,keys=j,external=tensor_hash(r.z[j]),internal=tensor_hash(r.z[i*3]))
    return r,proof


def layout(r,m,arm):
    gain=arm in a.GAIN
    route="wide__"+arm
    cfg=dict(action="eval",arch="m512",side=448,k=16,taps=[16],slots=[0],ref_k=[16],
             routes=[route],core_version=a.cc.VERSION,core_context=m.mode)
    if gain:
        cfg["mass_base"]="wide"
    slots=m.slots(r,"wide" if gain else route,16,cfg)
    if gain:
        intervention(r,slots,arm)
    q=slots[-1]
    q["adapted"]=m(q["z"],q["extra"])
    return dict(view_id="query",id=0,route=route,slots=slot_info(slots),positions=list("abcd"))


class Synthetic(unittest.TestCase):
    def test_geometry_and_off(self):
        r,proof=geometry()
        locks=defaultdict(dict)
        row=dict(view_id="query",support_view_ids=["support"])
        for mode in a.MODES:
            torch.manual_seed(42)
            m=CoreContext(Adapter("m512"),mode)
            torch.nn.init.normal_(m.up.weight,std=.025)
            for phase in ("dev","gain"):
                for op in a.variants(phase,mode):
                    t=layout(r,m,op)
                    a.layout(row,t,mode,op,{"query":proof},locks)
        self.assertEqual((len(locks["side"]),len(locks["donors"]),len(locks["off"])),(13,1,1))

        counts=a.activation([row],locks)
        self.assertEqual(len(counts),8)
        self.assertTrue(all(v["adapted_changed"]==1 for v in counts.values()))

    def test_tampering(self):
        r,proof=geometry()
        m=CoreContext(Adapter("m512"),"cross")
        torch.nn.init.normal_(m.up.weight,std=.025)
        def verify(t,ctl):
            a.layout(dict(view_id="query",support_view_ids=["support"]),t,"cross",ctl,{"query":proof},locks)
        locks=defaultdict(dict)
        verify(layout(r,m,"aligned"),"aligned")
        for what in ("donor","control","scope","query","idx","extra"):
            t=layout(r,m,"tail4")
            q=t["slots"][1]
            meta=q["meta"]
            if what=="donor":
                meta["core_context"]["keys"][0]=-1
            elif what=="control":
                meta["core_context"]["control"]="reverse"
            elif what=="idx":
                q["idx"][0]=-1
            elif what=="extra":
                q["extra_sha256"]="03"*32
            else:
                meta["multiplicity"][what]="wrong"
            with self.assertRaises(ValueError):
                verify(t,"tail4")
        t=layout(r,m,"off")
        t["slots"][1]["extra_sha256"]="11"*32
        with self.assertRaises(ValueError):
            verify(t,"off")

    def test_state_provenance(self):
        m=CoreContext(Adapter("m512"),"future")
        base=a.weights(m.base.state_dict())
        optimizer=dict(param_groups=[dict(params=[0,1],lr=.001,weight_decay=0.)],state={})
        obj=dict(arch=m.name,step=0,stream="ordered",weights=m.state_dict(),opt=optimizer)
        def run(mode="future",total=0):
            ledger={f"step-{total:05d}.pt":dict(sha256="file")}
            with patch.object(a,"digest",return_value="file"),patch.object(a.torch,"load",return_value=obj):
                return a.state_proof(a.ROOT,mode,ledger,base,total,"ordered")
        self.assertEqual(run()["weights"],a.weights(m.state_dict()))
        with self.assertRaises(ValueError):
            run("cross")
        obj["step"]=48
        obj["weights"]["up.weight"][0,0]=1
        optimizer.update(state={p:dict(step=48) for p in (0,1)})
        run(total=48)
        optimizer["state"][1]["step"]=47
        with self.assertRaises(ValueError):
            run(total=48)
        optimizer["state"][1]["step"]=48
        obj["weights"]["base.down.bias"][1]+=1
        with self.assertRaises(ValueError):
            run(total=48)

    def test_job_protocol(self):
        original=dict(run="training",states={48:dict(weights="model",checkpoint="file")})
        for phase,m in a.JOBS.values():
            cfg=dict(core_context=m,adapter="k6_"+m,routes=["wide__"+k for k in a.variants(phase,m)],
                     init=str(a.ROOT/"runs/training/step-00048.pt"),parents=["training"],init_sha256="file",
                     mass_base="wide" if phase=="gain" else None)
            res=dict(processed=384,weights="model")
            a.validate_test(cfg,res,m,phase,original)
            for changes in (dict(core_control="off"),dict(routes=cfg["routes"][::-1]),
                            dict(init_sha256="other"),dict(parents=[])):
                with self.assertRaises(ValueError):
                    a.validate_test({**cfg,**changes},res,m,phase,original)

    def test_sign_and_interaction(self):
        x=np.arange(len(a.ARMS),dtype=float)**2
        c=a.contrasts(x)
        diff=lambda k:c[k][1]-c[k][0]
        self.assertEqual(diff("future_total"),diff("cross_reverse")+diff("future_retrain"))
        self.assertEqual(diff("cross_minus_future"),-diff("future_total"))
        self.assertEqual(diff("gain_interaction_both"),diff("cross_gain")-diff("both_gain"))
        self.assertEqual(diff("cross_minus_both"),x[a.ARMS.index("cross_aligned")]-x[a.ARMS.index("both_aligned")])

    def test_paired_and_strict(self):
        panels,arms=matrix()
        # One actual flip and one tie. Only the flip is an actual loss.
        for name in panels:
            arms["both_aligned"][name+"0visible-loc"].update(pred="B",first_id=2,logits=[1,2,0])
            arms["both_aligned"][name+"0visible-type"].update(logits=[3,3,0])
            arms["both_aligned"][name+"1visible-type"].update(logits=[3,3,0])
            arms["cross_zero"][name+"1visible-loc"].update(logits=[3.875,3,2])
        t=a.summarize(panels,arms,2000,42)
        self.assertEqual((len(t["counts"]),len(t["primary"])),(99,24))
        rows={r["metric"]:r for r in t["primary"] if r["panel"]=="pooled" and r["effect"]=="cross_minus_both"}
        self.assertEqual((rows["loc_hit"]["up"],rows["loc_hit"]["down"]),(2,0))
        self.assertAlmostEqual(rows["joint_strict"]["delta"],2/3)
        self.assertEqual(rows["loc_hit"]["products"],3)
        self.assertEqual(rows["loc_hit"]["n"],6)
        self.assertGreater(rows["loc_hit"]["hi"],rows["loc_hit"]["item_hi"])
        for v in t["effects"]:
            if v["metric"]=="AUROC":
                self.assertEqual((v["before"],v["after"]), (0.,0.) if "interaction" in v["effect"] else (.5,.5))
                self.assertEqual((v["delta"],v["lo"],v["hi"],v["item_lo"],v["item_hi"]),(0.,)*5)
        self.assertEqual(a.drift(t)["mask"]["changed_scores"],2)
        self.assertEqual(a.drift(t)["mask"]["max_abs"],.125)
        self.assertEqual(a.drift(t)["replay"]["changed"],2)

    def test_incomplete(self):
        p,z=matrix()
        z.pop("cross_off")
        with self.assertRaises(ValueError):
            a.summarize(p,z,32,42)
        with self.assertRaises(ValueError):
            a.job_plan([])


@unittest.skipUnless(os.getenv("K6_AUDIT_HISTORY")=="1","replay published A2 and K2 jobs")
class Historical(unittest.TestCase):
    def test_k2(self):
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"],"")
        self.assertTrue(set(os.sched_getaffinity(0))<=set(range(24,28)))
        panels,by,locks,meta,c=a.historical()
        self.assertEqual(a.train_parent(c)["weights"],locks["model"]["wide"]["weights"])
        self.assertEqual(len(a.tune(meta["files"])),384)
        _,proof=a.reference_images(sum(panels.values(),[]),locks)
        self.assertEqual(proof["rank_drift"],0)
        self.assertEqual(proof["layout_sha256"],"8cc86bba0d418a46f7362dc5ce76f9d3bb004d8fa164ef5e6d9fcf4b794b80cf")
        # Fabricate every new arm from historical predictions, never querying K6.
        arms=dict(by)
        for name in a.ARMS:
            op=name.split("_")[-1]
            arms.setdefault(name,by["K2_"+op] if op in a.GAIN else by["A2_16"])
        tables=a.summarize(panels,arms,2000,20261228)
        self.assertTrue(all(v["delta"]==v["lo"]==v["hi"]==v["item_lo"]==v["item_hi"]==0
                            for v in tables["primary"]))
        actual={(v["panel"],v["subset"],v["metric"]):v for v in tables["effects"] if v["effect"]=="cross_gain"}
        used=0
        with (a.EXP/"results/key_gain_effects.csv").open() as f:
            for row in csv.DictReader(f):
                key=row["panel"],row["subset"],row["metric"]
                if row["train"]==row["route"]=="wide" and row["effect"]=="tail4_vs_zero_16" and key in actual:
                    for field in ("delta","lo","hi"):
                        self.assertAlmostEqual(actual[key][field],float(row[field]),places=10)
                    used+=1
        self.assertEqual(used,12)
        self.assertEqual(a.drift(tables)["replay"]["changed"],0)
        print("Historical K2",used,proof,a.drift(tables),flush=True)
        history=[v for v in tables["endpoints"] if v["panel"]=="pooled" and v["effect"]=="K2_zero"]
        self.assertEqual(sum(v["first_changed"] for v in history),14)
        self.assertEqual(sum(v["nonzero"] for v in history),1252)
        json.dumps(a.drift(tables),allow_nan=False)


if __name__=="__main__":
    unittest.main()

