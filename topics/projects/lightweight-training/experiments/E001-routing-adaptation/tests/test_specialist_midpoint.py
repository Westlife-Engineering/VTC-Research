"""CPU-only A13g synthetic comparisons and plan checks."""
import unittest
from unittest.mock import patch

import numpy as np

from lt import specialist_midpoint as mid
from lt.score_io import NONE


def fixture():
    parents = {}
    for a,t,m in mid.GRID:
        for k in (96,192):
            run = f"A13-{a}-{t}-{m}"
            parents[a,t,m,k] = dict(owner=run,run=run,init=f"{run}/step-{k:05d}.pt",
                                     weights=f"{run}-{k}",sha256=f"file-{run}-{k}")
    fixed = mid.sr.configurations({k:p for k,p in parents.items() if k[-1]==192})[mid.FIXED]
    return parents,fixed


def synthetic():
    panels = {panel:[dict(group_id=f"{panel}-{i}",category=str(i//4),visibility=state)
                     for i,state in enumerate(("visible","normal","visible","invisible")*4)]
              for panel in ("dev1","dev2")}
    obs = {}
    for g in mid.GRID:
        for k in (96,192):
            for route in mid.sr.ROUTES:
                key = (*g,k,route)
                rows = obs[key] = []
                for i in range(32):
                    hit = int(g==("m512","wide","base") and
                              ((route=="wide" and i in ({4} if k==96 else {0,16})) or
                               (route=="div" and k==96 and i==6)))
                    x = dict.fromkeys(mid.sr.nr.OUTCOMES["visible"],hit)
                    rows.append(dict(**x,ce=1.-hit/3,vis_ce=1.-hit,type_ce=1.,loc_ce=1.,binding_hit=1,
                                     type_conditional_ce=.3,loc_conditional_ce=.4,vis_score=0.))
    return panels,obs


class SpecialistMidpoint(unittest.TestCase):
    def test_only_midpoint(self):
        parents,fixed = fixture()
        spec = mid.config(parents,fixed)
        self.assertEqual((spec["reserve_gib"],len(spec["jobs"])),(32,8))
        self.assertEqual(spec["common"],fixed["common"])
        for j in spec["jobs"]:
            key, = [k for k in parents if mid.sr.label(k).replace("A13-dev-","A13g-dev-")==j["label"]]
            self.assertEqual(key[-1],96)
            self.assertEqual((j["init"],j["init_sha256"]),(parents[key]["init"],parents[key]["sha256"]))
            self.assertNotIn("specialist_choice",j)
            self.assertNotIn("specialist_blend",j)
        parents["m512","wide","slow",96]["run"] = "other"
        self.assertRaises(ValueError,mid.config,parents,fixed)

    def test_real_label_enforced_by_deployment(self):
        parents,fixed = fixture()
        spec = mid.config(parents,fixed)
        key = "m512","div","base",96
        parent = parents[key]
        job, = [j for j in spec["jobs"] if j["init"]==parent["init"]]
        settings = dict(spec["common"],**job)
        alias = mid.sr.label(key)
        plan = {alias:("run",mid.SPEC,settings)}
        resolved = dict(mid.sr.st.COMMON,**settings,parents=[parent["run"]],manifests=mid.sr.MANIFESTS,
                        seed=42,source_dir="src",source_hash="hash",commit="commit",soft_limit=1580)
        old = dict(definitions={},runs=[dict(protocol=dict(env_hash=resolved["env_hash"]))])
        result = dict(weights=parent["weights"],processed=384,cache_hits=768,cache_writes=0)
        card = dict(parent_run_ids=resolved["parents"],acceptance=dict(weights=result["weights"]))
        with patch.object(mid.sr.vs,"registered",return_value=(resolved,result,{})), \
             patch.object(mid.sr.nt,"planned",return_value="hash"), \
             patch.object(mid.sr.nr,"definitions",return_value={}),patch.object(mid.sr,"read",return_value=card):
            args = key,parent,old,plan,{}
            self.assertEqual(mid.sr.deployment(*args)[1]["label"],"A13g-dev-m512-div-base-96")
            for field,bad in (("label",alias),("init_sha256","bad"),("micro_eval",3),("parents",["bad"])):
                with patch.dict(resolved,{field:bad}):
                    self.assertRaises(ValueError,mid.sr.deployment,*args)
            result["weights"] = "bad"
            self.assertRaises(ValueError,mid.sr.deployment,*args)

    def test_conditional_and_binding(self):
        q,p = {},{}
        for field,ids,z in (("vis",["Yes","No"],[1.,0.]),("type",["HS","BX",NONE],[1.,1.,3.]),
                            ("loc",["UL","LR",NONE],[2.,1.,3.]),("binding",["a","b"],[0.,1.])):
            letters = list("ABC"[:len(ids)])
            q[field] = dict(question_id=field,letters=letters,option_ids=dict(zip(letters,ids)),
                            answer="A",target=0)
            p[field] = dict(pred=letters[np.argmax(z)],option_order=ids,logits=z,target=0)
        row = dict(questions=q,visibility="visible")
        obs = mid.observe(row,p)
        self.assertEqual((obs["singles"],obs["loc_strict"],obs["joint_strict"]),(0,1,0))
        self.assertAlmostEqual(obs["type_conditional_ce"],np.log(2))
        self.assertAlmostEqual(obs["loc_conditional_ce"],np.logaddexp(0.,-1.))
        p["binding"]["pred"] = "A"
        self.assertEqual(obs["ce"],mid.observe(row,p)["ce"])

    def test_time_direction_and_products(self):
        panels,obs = synthetic()
        tables = mid.analyze(panels,obs,draws=100)
        self.assertEqual(len(tables["primary"]),8)
        pooled = next(r for r in tables["primary"] if r["up"])
        self.assertEqual((pooled["arch"],pooled["mode"],pooled["train"],pooled["route"]),
                         ("m512","base","wide","wide"))
        self.assertEqual((pooled["n"],pooled["products"],pooled["up"],pooled["down"]),(16,4,2,1))
        self.assertEqual(pooled["delta"],1/16)
        deltas = np.zeros(16)
        deltas[[0,8,2]] = [1,1,-1]
        products = np.tile(np.repeat(np.arange(4),2),2)
        ci = mid.sr.fc.ci(mid.sr.fc.product_matrix(products,draws=100)@deltas)
        np.testing.assert_allclose((pooled["lo"],pooled["hi"]),ci)
        swapped = next(r for r in tables["effects"] if r["panel"]=="pooled" and r["metric"]=="singles"
                       and r["subset"]=="visible" and r["train"]!=r["route"] and r["down"])
        self.assertEqual((swapped["up"],swapped["down"],swapped["delta"]),(0,1,-1/16))
        self.assertTrue(all(r["delta"]==0. for r in tables["effects"] if r["metric"]=="auc"))

    def test_coverage(self):
        panels,obs = synthetic()
        obs.pop(next(iter(obs)))
        self.assertRaises(ValueError,mid.analyze,panels,obs)
        panels,obs = synthetic()
        panels["dev2"][0]["group_id"] = panels["dev1"][0]["group_id"]
        self.assertRaises(ValueError,mid.analyze,panels,obs)

    def test_final_replay(self):
        panels,obs = synthetic()
        full = mid.analyze(panels,obs,draws=40)
        prior = mid.analyze(panels,{k:v for k,v in obs.items() if k[3]==192},steps=(192,),draws=40)
        saved = [{k:"" if v is None else str(v) for k,v in r.items()} for r in prior["counts"]
                 if r["metric"] not in mid.EXTRA]
        self.assertEqual(mid.parity(full["counts"],saved),1008)
        saved[0]["lo"] = "-1"
        self.assertRaises(ValueError,mid.parity,full["counts"],saved)
        self.assertRaises(ValueError,mid.parity,full["counts"],saved[1:])


if __name__=="__main__":
    unittest.main()
