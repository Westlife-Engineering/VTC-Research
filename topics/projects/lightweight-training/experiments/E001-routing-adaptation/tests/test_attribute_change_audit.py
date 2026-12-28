"""J4 CPU preflight. No trained J4 jobs, predictions or new split required."""
from copy import deepcopy
import os
import unittest

import numpy as np
import torch

from lt import attribute_change as worker, attribute_change_audit as a


def synthetic_batch(rows,step):
    generator = torch.Generator().manual_seed(77+step)
    items = []
    for j in range(0,8,2):
        pair = rows[j:j+2]
        logits = torch.randn(6,9,generator=generator).bfloat16().float()
        examples = [((None,None,list(range(len(q["letters"])))),q) for r in pair for q in r["questions"].values()]
        ce = worker.task_ce(logits,examples).reshape(2,3)
        info = None if j%4 else worker.local(logits,examples,pair[0]["pair_kind"])[1]
        for i in (0,1):
            scores = [logits[h,p[2]].tolist() for h,(p,q) in enumerate(examples) if h//3==i]
            items.append(dict(ce=ce[i].tolist(),logits=scores,pair=info if not i else None))
    avg = np.mean([r["ce"] for r in items])
    aux = {k:sum(items[i]["pair"]["values"][k]/2 for i in (0,4)) for k in worker.FACTORS}
    u = dict(step=step+1,ce=avg,auxiliary=aux,objective=avg+(aux["change"]+aux["keep"])/2,
             grad=1.,up=.2,down=.1 if step else 0.,lr=.001)
    return items,u


def fake_answers(rows):
    answers = {}
    for r in rows:
        for field,menu in a.swap.MENUS.items():
            t = a.swap.truth(r,field)
            for order in ("forward","reverse"):
                answers[r["view_id"],field,order] = (t,[float(x==t) for x in menu])
    return answers


def b4_answers(rows):
    answers = {}
    for r in rows:
        for q in r["questions"].values():
            order = [q["option_ids"][x] for x in q["letters"]]
            answers[q["question_id"]] = dict(pred=q["answer"],option_order=order,
                logits=[int(k==q["semantic_answer"]) for k in order])
    return answers


class Formula(unittest.TestCase):
    def test_independent(self):
        for scale in (0.,.01,1.,12.):
            x = torch.arange(16,dtype=torch.float).reshape(2,8)*scale
            y = torch.arange(8,dtype=torch.float).reshape(2,4).pow(2)*scale
            for z,w in ((x,y),(y,x)):
                v,stats = worker.penalties(z,[0,1],w)
                vals,r,s = a.independent(z.numpy(),[0,1],w.numpy())
                a.close([r,s],[stats["r"],stats["s"]],"scales")
                a.close([vals[k] for k in a.TERMS],[float(v[k]) for k in a.TERMS],"penalties")

    def test_normalized_gap_and_kept_errors(self):
        x,y = [dict(view_id=str(i),questions=dict(vis=dict(semantic_answer="Yes"),type=dict(semantic_answer=t),
            loc=dict(semantic_answer="upper-left"))) for i,t in enumerate(("AK","BX"))]
        arm = fake_answers([x,y])
        good = a.pair_outcome(x,y,"type",arm)
        self.assertTrue(good["eight_actual"] and good["eight_strict"])
        self.assertAlmostEqual(good["gap"],2)
        self.assertAlmostEqual(good["normalized_gap"],16/np.sqrt(7))
        for key,(t,z) in arm.items():
            if key[1]=="loc":
                arm[key] = ("lower-right",z)
            elif key[1]=="type" and key[2]=="reverse":
                arm[key] = (t,[0]*len(z))
        bad = a.pair_outcome(x,y,"type",arm)
        self.assertTrue(bad["changed_actual"] and bad["kept_strict"] and bad["kept_same_wrong"])
        self.assertFalse(bad["eight_actual"] or bad["changed_strict"] or bad["eight_strict"])
        self.assertEqual(bad["changed_floor_rate"],.5)
        self.assertAlmostEqual(bad["normalized_gap"],good["normalized_gap"]/2)

    def test_calibration(self):
        probes = []
        for i,z in enumerate((1,3,2)):
            n = dict(task=10*z,**{k:z*(j+1) for j,k in enumerate(a.TERMS)})
            probes.append(dict(batch=i,norms=n,cos={k:.5 for k in a.TERMS},ce=1.,
                gradient_sha256={k:"fa"*32 for k in n},penalties={k:1. for k in a.TERMS}))
        cal = {k:worker.scales(probes,.15,names=(k,)) for k in a.TERMS}
        data = dict(probe=probes,beta=.15,floor=.25,calibration=cal,
                    weights={k:cal[k]["all_weights"][k] for k in a.TERMS})
        self.assertAlmostEqual(a.calibration(data)["keep"],.3)
        self.assertEqual(a.calibration(data)["raw_point"],1.)
        for field,value in (("weights",{}),("probe",probes[::-1]),("floor",.5)):
            with self.assertRaises(ValueError):
                a.calibration(dict(data,**{field:value}))

    def test_product_bootstrap(self):
        obs = []
        for i,product in enumerate(("x","x","x","y")):
            block = {(f,m):dict(hit=(m=="point")==(product=="x")) for f,m in a.ARMS}
            obs.append((("shared",str(i)),product,block))
        row = next(r for r in a.effects("O5_pairs","type",obs,2000,42)
                   if r["term"]=="change_minus_point")
        self.assertEqual((row["up"],row["down"],row["estimate"]),(1,3,-.5))
        self.assertEqual((row["products"],row["views"],row["max_reuse"]),(2,5,4))
        self.assertEqual((row["lo"],row["hi"]),(-1.,1.))


@unittest.skipUnless(os.environ.get("J4_AUDIT_TEST")=="1","registered origin and opened panels")
class Preflight(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert os.environ["CUDA_VISIBLE_DEVICES"]=="" and set(os.sched_getaffinity(0))<=set(range(16,20))
        cls.train = a.manifest([])

    def test_origin(self):
        base,proof = a.original()
        self.assertEqual(a.digest(a.EXP/"lt/attribute_change.py"),a.OPERATOR)
        for f in a.FEATURE:
            self.assertEqual(a.digest(a.EXP/"configs"/("j4-train-"+f+".json")),a.PLANS[f])
            model = a.initial(f,base)
            opt,sch = worker.optimizer(model,.001)
            obj = dict(arch=model.name,step=0,stream="mock",opt=opt.state_dict(),scheduler=sch.state_dict(),
                       weights=deepcopy(model.state_dict()))
            h = a.state_proof(obj,model,0,"mock")
            print(f,"synthetic step 0",h)
            obj["weights"]["base.up.bias"][0]+=1
            with self.assertRaises(ValueError):
                a.state_proof(obj,model,0,"mock")

    def test_all_batches(self):
        spec = a.read(a.EXP/"configs/j4-train-map.json")
        c = dict(**spec["common"],**spec["jobs"][0],init_sha256=a.A2,seed=42,taps=[16],
                 slots=[0],ref_k=[16],side=448,start=0,stop=None,stride=1,manifests={"x":a.TRAIN})
        self.assertEqual(worker.bind(self.train,c),[a.request(i,r) for i,r in enumerate(self.train)])
        for step in range(48):
            rows = self.train[8*step:8*step+8]
            items,u = synthetic_batch(rows,step)
            run = lambda: a.batch(rows,items,step,u,"map","change_keep",{k:.5 for k in a.TERMS})
            run()
            items[3]["logits"][1][0]+=10
            with self.assertRaises(ValueError):
                run()
            items,u = synthetic_batch(rows,step)
            items[4]["pair"]["stable"][0][1]+=1
            with self.assertRaises(ValueError):
                run()

    def test_cache(self):
        locks = {}
        for row in self.train:
            q = a.cache(row["view_id"],row["image_sha256"])[0]
            ref = a.cache(row["support_view_ids"][0],row["support_sha256s"][0])[0]
            routes = a.Routes(q,[ref])
            slots = worker.inputs(routes,"wide",64,dict(feature="map",ref_k=[16]))
            slots[-1]["adapted"] = slots[-1]["z"]
            a.layout(row,a.slot_info(slots),"map",locks)
        print("synthetic training layouts",a.replay(self.train,locks))

    def test_synthetic_deployment(self):
        panels = a.fo.load_panels(a.PANEL,a.DEVS,1,[])
        _,rows = a.swap.panels(a.PANEL,[])
        b4 = b4_answers(sum(panels.values(),[]))
        b1 = fake_answers(rows)
        normal = next(r for r in panels["dev1"] if r["visibility"]=="normal")
        q = normal["questions"]["vis"]
        b4[q["question_id"]]["pred"] = "bad"
        check = a.outcome(normal,b4)
        self.assertTrue(check["invalid"] and not check["vis_hit"] and not check["wrong_alarm"])
        b4[q["question_id"]]["pred"] = next(k for k,v in q["option_ids"].items() if v=="Yes")
        tables = a.summarize(panels,dict.fromkeys(a.ARMS,b4),rows,dict.fromkeys(a.ARMS,b1),2000,20261228)
        self.assertTrue(all(r["estimate"]==0 and r["hits"]==r["n"] for r in tables["primary"]))
        self.assertEqual(len(tables["edges"]),167*16)
        r = next(r for r in tables["effects"] if r["panel"]=="B4" and r["group"]=="all"
                 and r["metric"]=="wrong_alarm" and r["term"]=="task")
        self.assertEqual((r["hits"],r["n"]),(1,384))
        print("synthetic outputs",{k:len(v) for k,v in tables.items()})


if __name__=="__main__":
    unittest.main()
