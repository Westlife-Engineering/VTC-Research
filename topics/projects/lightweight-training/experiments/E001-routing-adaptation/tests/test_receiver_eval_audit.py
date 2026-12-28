"""I1 CPU tests. No formal deployments or quality scores."""
import unittest

import numpy as np
import torch

from lt import receiver_eval_audit as a


def keys():
    return [(site,name) for site in a.DEPLOY for name in ("none",*a.ARMS)
            if not (name=="none" and site.startswith("global"))]


def request(k=64,m="qv12v11",t="task"):
    return dict(arch=m,objective=t,k=k,action="eval",receiver=a.train.VERSION,side=448,taps=[16],
                slots=[0],ref_k=[16],panels=list(a.k1.DEVS),fields=list(a.FIELDS),micro_eval=4,seed=42,
                start=0,stop=None,stride=1,require_cache=True,deterministic=True,adapter=f"i1_{m}_{t}",
                label=f"I1-dev-{k}-{m}-{t}",routes=list(a.ROUTES[k]),source_dir="x",source_hash="x",
                commit="x",env_hash="x",parents=["train-id"],init_sha256="x",precision="x",attention="x",
                dataset_revision="x",model_revision="x",soft_limit=1580,timeout_seconds=1740,
                init=str(a.ROOT/"runs/train-id/step-00096.pt"),
                manifests={str(a.ROOT/"manifests"/(p+".jsonl")):a.k1.rs.LOCKS[p] for p in a.k1.DEVS})


class ReceiverEvalAudit(unittest.TestCase):
    def test_protocol(self):
        a.source(a.EXP)
        for m,t in a.train.TRAIN:
            for k in (16,64):
                c = request(k,m,t)
                self.assertEqual(a.config(c)[:2],((m,t),k))
                for change in (dict(routes=["wide"]),dict(adapter="none"),dict(feature="map"),
                               dict(receiver=""),dict(parents=[]),dict(micro_eval=1),dict(init="bad")):
                    with self.assertRaises(ValueError):
                        a.config(dict(c,**change))
        with self.assertRaises(ValueError):
            a.config(request(64,"qv16","joint"))

    def test_frozen_dynamic_weights(self):
        with torch.random.fork_rng(devices=[]),torch.no_grad():
            model = a.train.worker.build("qv12v11","cpu").eval().requires_grad_(False)
            with self.assertRaises(ValueError):
                a.nonzero(model,"qv12v11")
            for layers in model.branches:
                for branch in layers:
                    branch.up.weight[0,0] = .2
            out = a.nonzero(model,"qv12v11")
            self.assertEqual(out["branches"],56)
            model.branches[-1][-1].down.weight[0].zero_()
            with self.assertRaises(ValueError):
                a.nonzero(model,"qv12v11")

    def test_activation_gate(self):
        pred = {key:{"q":dict(logits=[float(i),1.],first_id=2)} for i,key in enumerate(keys())}
        moved = a.movement(pred)
        self.assertEqual(len(moved),54)
        self.assertTrue(all(r["logits_changed"] and r["first_changed"]==0 for r in moved))
        self.assertTrue(all(r["base"]=="mlp_task" for r in moved if r["site"].startswith("global")))
        pred["wide64","qv16_task"] = pred["wide64","none"]
        with self.assertRaises(ValueError):
            a.movement(pred)

    def test_cross_route(self):
        k = keys()
        self.assertEqual(len(k),61)
        x = np.zeros((4,1,len(k)))
        x[:,0,k.index(("wide64","qv12v11_task"))] = [1,1,0,1]
        x[:,0,k.index(("wide64","mlp_task"))] = [0,0,1,0]
        x[:,0,k.index(("full256","qv12v11_task"))] = [1,0,0,0]
        r = [dict(group_id=i,category=i//2) for i in range(4)]
        out = list(a.contrasts(x,k,["singles"],r,100,7,{}))
        main = [z for z in out if z["before"]=="wide64/mlp_task" and z["after"]=="wide64/qv12v11_task"]
        direct = [z for z in main if z["kind"]=="weights"]
        self.assertEqual(len(direct),2)
        self.assertTrue(all((z["up"],z["down"],z["delta"])==(3,1,.5) for z in direct))
        diff = [z for z in main if z["reference_before"]=="full256/mlp_task"]
        self.assertEqual([z["delta"] for z in diff],[.25,.25])
        self.assertTrue(all(z["products"]==2 and z["n"]==4 for z in diff))

    def test_full_synthetic_tables(self):
        panels = {"dev1":[],"dev2":[]}
        pred = {k:{} for k in keys()}
        for i,state in enumerate(["visible","visible","invisible","normal"]*2):
            qs = {}
            for field in a.FIELDS:
                qid = field+str(i)
                vis = field=="vis"
                options = ["Yes","No"] if vis else ["a","b","no-visible-defect"]
                target = 0 if state=="visible" else len(options)-1
                letters = "ABC"[:len(options)]
                qs[field] = dict(question_id=qid,answer=letters[target],letters=letters,target=target,
                                 option_ids=dict(zip(letters,options)))
                for name in pred:
                    scores = [float(j==target) for j in range(len(options))]
                    pred[name][qid] = dict(pred=letters[target],logits=scores,option_order=options)
            panels["dev1" if i<4 else "dev2"].append(dict(group_id=i,view_id=i,category=i%2,
                visibility=state,questions=qs,mask_pixels=10))
        table = a.performance(panels,pred,4,33)
        self.assertTrue(any(v["kind"]=="objective_interaction" for v in table))
        self.assertTrue(all(v["delta"]==0 for v in table))
        self.assertTrue(any(v["metric"]=="AUROC" and v["start"]==1. for v in table))
        self.assertTrue(any(v["metric"]=="joint_strict" and v["n"]==4 for v in table))

    def test_auc(self):
        k = [("wide64","mlp_task"),("wide64","qv12v11_task")]
        x = np.array([[[1.,2.]],[[1.,0.]],[[1.,2.]],[[1.,0.]]])
        rows = [dict(group_id=i,category=i//2) for i in range(4)]
        output = list(a.contrasts(x,k,["AUROC"],rows,100,123,{},[True,False,True,False]))
        self.assertEqual(len(output),2)
        self.assertTrue(all((z["start"],z["end"],z["delta"],z["up"])==(.5,1.,.5,None)
                            for z in output))


if __name__=="__main__":
    unittest.main()
