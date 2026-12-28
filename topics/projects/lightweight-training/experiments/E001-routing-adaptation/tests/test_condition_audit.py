"""A4 synthetic audit and optional A3 training-only replay."""
from copy import deepcopy
import json
import os
import unittest
from unittest.mock import patch

import numpy as np
import torch

from lt import condition_audit as a
from lt.host import Adapter,slot_info
from lt.routes import Routes
from lt.route_conditioning import Conditioned


def tiny():
    panels={"dev1":[],"dev2":[]}
    original=[]
    for panel in panels:
        for product in range(3):
            for vis in ("visible","normal","invisible"):
                q={}
                pred={}
                gid=panel+str(product)+vis
                for f in a.FIELDS:
                    opts=["Yes","No"] if f=="vis" else ["p","q",a.NONE]
                    letters=list("ABC"[:len(opts)])
                    target=0 if vis=="visible" else len(opts)-1
                    q[f]=dict(letters=letters,target=target,answer=letters[target],question_id=f,
                              semantic_answer=opts[target],option_ids=dict(zip(letters,opts)))
                    scores=[3.,1.] if f=="vis" else [3.,2.,4.]
                    pred[f]=dict(pred="A" if f=="vis" else "C",option_order=opts,logits=scores)
                row=dict(visibility=vis,category=product,questions=q,group_id=gid)
                panels[panel].append(row)
                original.append(a.outcome(row,pred))
    by={(k,route):{} for k in a.A3 for route in a.spec.ROUTES}
    for k in a.A3:
        for mode in a.MODES:
            for name,(r,_) in a.decoding(mode).items():
                key=a.BASE if mode==a.BASE else mode+"_"+name.split("__")[1]
                by[k,r][key]=deepcopy(original)
    return panels,by


class Checks(unittest.TestCase):
    def test_code(self):
        rows=[dict(view_id="v"+str(i)) for i in range(3072)]
        for m in a.MODES[1:]:
            order=[dict(route=a.ROUTES[i%3],**r) for i,r in enumerate(rows)]
            a.rc.assign(order,m)
            np.testing.assert_array_equal(a.codes(rows,m),[x["training_code"] for x in order])
            expected=a.decoding(m)
            self.assertEqual(list(expected),a.rc.deploy(m))
            self.assertEqual(expected,{n:a.rc.decode(n,m) for n in expected})
            if m=="shuffle":
                counts=np.bincount(np.arange(len(rows))%3*3+a.codes(rows,m))
                self.assertEqual(sorted(counts),[341]*6+[342]*3)

    def test_marker_and_layout(self):
        torch.manual_seed(9)
        def image():
            return dict(z=torch.randn(256,3584).bfloat16(),hw=(16,16))
        routes=Routes(image(),[image()])
        routes.wide=torch.rand(256).tolist()
        for k in (16,64):
            query=a.rc.make_slots(routes,"wide",k,[16])[1]
            raw=slot_info([query])[0]
            for name in ("wide__true","wide__plus","wide__minus","wide__off"):
                slot=a.rc.slots(routes,name,k,dict(action="eval",code_policy="true"))[1]
                slot["adapted"]=slot["z"]
                info=slot_info([slot])[0]
                code=a.decoding("true")[name][1]
                self.assertEqual(a.strip(info,"wide",k,code),raw)
                proper=deepcopy(info)
                with self.assertRaises(ValueError):
                    a.strip(info,"wide",k,(code+1)%3)
                info["extra_sha256"]="00"*32
                with self.assertRaises(ValueError):
                    a.strip(info,"wide",k,code)
                proper["idx"].reverse()
                with self.assertRaises(ValueError):
                    a.strip(proper,"wide",k,code)

    def test_weights(self):
        torch.manual_seed(42)
        m=Conditioned(Adapter("m512"),"true",16)
        opt=torch.optim.AdamW(m.parameters(),lr=1e-4,weight_decay=0.)
        schedule=torch.optim.lr_scheduler.LambdaLR(opt,lambda _:1.)
        def object_at(i):
            return dict(arch=m.name,weights=m.state_dict(),opt=opt.state_dict(),
                        scheduler=schedule.state_dict(),step=i,stream="s")
        proof=a.checkpoint(object_at(0),16,"true",0,"s")
        self.assertEqual(proof["base"],a.spec.INITIAL)
        self.assertEqual(proof["shift_rms"],[0.,0.,0.])
        for par in m.parameters():
            par.grad=torch.randn_like(par)
        opt.step()
        schedule.step()
        x=object_at(1)
        updated=a.checkpoint(x,16,"true",1,"s")
        self.assertGreater(min(updated["scale_rms"]),0)
        with self.assertRaises(ValueError):
            a.checkpoint(x,16,"shared",1,"s")
        with self.assertRaises(ValueError):
            a.checkpoint(x,16,"true",1,"bad")
        x["weights"]["table"].zero_()
        with self.assertRaises(ValueError):
            a.checkpoint(x,16,"true",1,"s")

    def test_registration(self):
        with patch.object(a,"registration",return_value={"label":next(iter(a.JOBS))}):
            with self.assertRaises(ValueError):
                a.grid(["d"]*8)
            with self.assertRaises(ValueError):
                a.grid(["d"])
        for k,m in a.JOBS.values():
            name=f"a3d{k}_{k}_widemix" if m==a.BASE else f"a4_{k}_{m}"
            parent=dict(run="train",hashes={"step-00384.pt":"sha"},weights="id")
            c=dict(adapter=name,fields=list(a.FIELDS),micro_eval=4,panels=list(a.k1.DEVS),
                   routes=list(a.decoding(m)),init=str(a.ROOT/"runs/train/step-00384.pt"),
                   parents=["train"],init_sha256="sha",manifests={str(a.ROOT/"manifests"/(s+".jsonl")):s
                                                               for s in a.k1.DEVS})
            a.deployment(c,dict(weights="id"),k,m,parent)
            for changed in (dict(adapter="other"),dict(init_sha256="bad"),dict(micro_eval=1),dict(parents=[]),
                            dict(routes=c["routes"][::-1])):
                with self.assertRaises(ValueError):
                    a.deployment(dict(c,**changed),dict(weights="id"),k,m,parent)

    def test_components(self):
        _,by=tiny()
        for route in ("wide","global"):
            y=dict.fromkeys(by[16,route],0.)
            tag="wide" if route=="global" else "true"
            y.update(true_off=2.,shared_off=1.)
            y["true_"+tag]=7.
            y["shared_"+tag]=4.
            if route!="global":
                y.update(true_plus=1.,true_minus=3.,shuffle_true=3.,shuffle_plus=1.,shuffle_minus=2.)
            gaps={name:b-x for name,(x,b) in a.contrast(y,route).items()}
            self.assertEqual(gaps["true_total"],gaps["true_trajectory"]+gaps["true_switch"])
            self.assertEqual(gaps["switch_vs_shared"],2)
            if route!="global":
                self.assertEqual(gaps["true_vs_wrong"],5)
                self.assertEqual(gaps["match_vs_shuffle"],3.5)
                self.assertEqual(gaps["true_vs_shuffle_avg"],5)

    def test_alarms(self):
        panels,by=tiny()
        # Both visible attributes were already uniquely highest among concrete answers.
        # Change only the null decision. A strict concrete metric must remain unchanged.
        for i,row in enumerate(sum(panels.values(),[])):
            if row["visibility"]!="visible":
                continue
            p={f:dict(pred="A",option_order=list(q["option_ids"].values()),
                      logits=[3.,1.] if f=="vis" else [3.,2.,1.]) for f,q in row["questions"].items()}
            by[16,"wide"]["true_true"][i]=a.outcome(row,p)
        tables=a.summaries(panels,by,50,20261228)
        self.assertEqual(len(tables["primary"]),24)
        self.assertEqual(len(tables["switch"]),48)
        self.assertEqual(len(tables["counts"]),240)
        delta={r["metric"]:r for r in tables["primary"] if r["route"]=="wide"
               and r["effect"]=="true_total" and r["subset"]=="visible"}
        self.assertEqual(delta["singles"]["delta"],1.)
        self.assertEqual(delta["singles"]["lo"],1.)
        self.assertEqual(delta["joint_strict"]["item_hi"],0.)
        cell,=[r for r in tables["flows"] if r["route"]=="wide" and r["k"]==16 and r["panel"]=="pooled"
               and r["effect"]=="true_switch"]
        self.assertEqual(cell["gained_empty"],6)
        self.assertEqual(cell["gained_already_strict"],6)
        del by[16,"wide"]["shuffle_plus"]
        with self.assertRaises(ValueError):
            a.summaries(panels,by,50,42)


@unittest.skipUnless(os.getenv("A4_AUDIT_HISTORY")=="1","opt-in registered A3 training")
class History(unittest.TestCase):
    def test_a3(self):
        rows=a.load_manifest(a.ROOT/"manifests"/(a.spec.PANEL+".jsonl"),a.FIELDS,[],1)[0]
        tok=a.Tokenizer.from_file(str(a.spec.fo.TOKENIZER))
        locks={}
        for k in a.A3:
            rec,ce,h=a.base_training(a.ROOT/"runs"/a.A3[k],k,rows,tok,locks)
            self.assertEqual(len(set(h)),3072)
            self.assertEqual(ce.shape,(3072,3))
            json.dumps(rec,allow_nan=False)
            self.assertAlmostEqual(ce.mean(),{16:1.0791713817297426,64:1.0100538651221125}[k])
            stats=list(a.train_stats(rows,ce,ce,k,"true",50,42))
            self.assertTrue(all(item["delta"]==item["lo"]==item["hi"]==0. for item in stats))


if __name__=="__main__":
    unittest.main()
