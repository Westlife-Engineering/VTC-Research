"""A6c. Synthetic checks only. No training or held-out examples."""
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from lt import fit_deployment as fd
from lt.score_io import NONE


def choice_map(step=96):
    return {(a,p):step for a in fd.fp.ARCHES for p in fd.fc.PHASES}


def synthetic():
    q,p = {},{}
    for name,ids,values,answer in (
            ("vis",["No","Yes"],[1.,3.],"B"),
            ("type",["HS","BX",NONE],[1.,1.,3.],"A"),
            ("loc",[NONE,"UL","LL"],[3.,2.,1.],"B"),
            ("binding",["dummy","extra"],[0.,-10000.],"B")):
        letters = list("ABC"[:len(ids)])
        q[name] = dict(question_id=name,letters=letters,option_ids=dict(zip(letters,ids)),
                       answer=answer,target=letters.index(answer))
        p[name] = dict(pred=letters[np.argmax(values)],option_order=ids,logits=values,
                       target=letters.index(answer))
    return dict(questions=q,visibility="visible"),p


class Deployment(unittest.TestCase):
    def test_reduce_cells_and_plan(self):
        for step,n in [(96,24),(384,24),(0,32),(24,32),(192,40)]:
            cells = fd.endpoints(choice_map(step))
            names = [fd.label(*cell) for cell in cells]
            self.assertEqual(len(cells),n)
            self.assertEqual(len(set(names)),n)
            plans = fd.scheduled(cells)
            self.assertEqual(set(plans),set(names)-set(fd.REUSED))
            for name,file in plans.items():
                self.assertTrue(name.startswith("A6c-"))
                self.assertEqual(name.split("-")[1],file.split("-")[1])
                self.assertLessEqual(list(plans.values()).count(file),8)
        self.assertEqual(len(fd.REUSED),14)
        self.assertEqual(fd.label("m512","original",288,64),"A2-dev-original-288")
        self.assertEqual(fd.label("m512","original",288,16),"A6c-16-m512-original-288")
        self.assertEqual(fd.label("t320","repeat",0,16),"A6c-16-t320-shared-0")
        self.assertRaises(ValueError,fd.endpoints,choice_map(42))
        self.assertRaises(ValueError,fd.endpoints,choice_map(False))
        self.assertRaises(ValueError,fd.endpoints,{})

    def test_receipt(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(fd,"ROOT",Path(folder)):
            d = Path(folder)/"scores"/"synthetic"
            d.mkdir(parents=True)
            path = d/"choices.json"
            chosen = choice_map(48)
            keys = fd.fc.unique_keys((0,48,96,384))
            data = dict(version=fd.fp.VERSION,select=fd.fp.LOCK["a6_select"],recheck=fd.fp.LOCK["a6_recheck"],
                        decisions=[dict(arch=a,phase=p,minimum=s) for (a,p),s in chosen.items()],
                        needed=keys,evaluations={fd.fp.plan("recheck",*k)["label"]:"0"*64 for k in keys})
            def write():
                path.write_text(json.dumps(data))
                (d/"summary.json").write_text(json.dumps(dict(stage="select",version=fd.fp.VERSION,
                    seed=fd.fc.SEED,draws=fd.fc.DRAWS,outputs={"choices.json":fd.digest(path)})))
            write()
            self.assertEqual(fd.choice(path)[0],chosen)
            path.write_text(path.read_text()+" ")
            self.assertRaises(ValueError,fd.choice,path)
            data["decisions"].append(data["decisions"][0])
            write()
            self.assertRaises(ValueError,fd.choice,path)

    def test_three_questions(self):
        row,p = synthetic()
        item = fd.observe(row,p)
        self.assertEqual((item["singles"],item["loc_hit"],item["loc_strict"],item["type_strict"],
                          item["joint_strict"],item["vis_alarm"]),(0,0,1,0,0,1))
        e = math.e
        loss = (math.log(1+e**-2)+math.log(2+e**2)+math.log(e+1+1/e))/3
        self.assertAlmostEqual(item["ce"],loss)
        p["loc"]["target"] = 0
        self.assertRaises(ValueError,fd.observe,row,p)

    def test_independent_selection_interaction(self):
        chosen = choice_map(96)
        chosen["t320","repeat"] = 192
        chosen["m512","repeat"] = 48
        x = {(*cell,r):0 for cell in fd.endpoints(chosen) for r in fd.nt.ROUTES}
        x["t320","shared",96,16,"div"] = 3
        x["m512","shared",96,16,"wide"] = 1
        x["t320","repeat",192,16,"wide"] = 2
        x["m512","shared",48,16,"div"] = 1
        out = dict(fd.contrasts(x,chosen))
        def term(p,k,name,ref):
            return out["t320",p,k,name,ref]
        self.assertEqual(term("repeat",16,"change_selected",""),(-3,2))
        self.assertEqual(term("repeat",16,"change_selected","m512"),(-2,5))
        self.assertEqual(term("original",16,"change_selected","m512"),(0,0))
        self.assertEqual(term("repeat",64,"change_selected","m512"),(0,0))
        self.assertEqual(term("repeat",16,"selected","m512"),(-1,2))

    def test_product_pairing_and_transitions(self):
        chosen = choice_map(384)
        rows = [dict(category=str(i),visibility=v) for i in range(5)
                for v in ("visible","normal","visible","invisible")]
        obs = {}
        for cell in fd.endpoints(chosen):
            for route in fd.nt.ROUTES:
                arm = (*cell,route)
                data = obs[arm] = []
                for i,row in enumerate(rows+rows):
                    hit = int((arm==("t320","original",384,16,"wide") and i in (0,2))
                              or (arm==("t320","original",384,16,"div") and i==4))
                    item = {m:hit for m in fd.nr.OUTCOMES["visible"]}
                    data.append(dict(**item,ce=1.,vis_score=0.))
        tables,history = fd.analyze(dict(dev1=rows,dev2=rows),obs,chosen,draws=80)
        self.assertEqual(len(history),108)
        def find(effect,reference=""):
            return next(r for r in tables["effects"] if (r["panel"],r["k"],r["arch"],r["phase"],r["effect"],
                r["reference"],r["metric"],r["subset"])==("pooled",16,"t320","original",effect,reference,
                                                         "singles","visible"))
        r = find("selected")
        self.assertEqual((r["up"],r["down"],r["products"],r["n"]),(2,1,5,20))
        self.assertAlmostEqual(r["delta"],1/20)
        self.assertEqual((r["lo"],r["hi"]),(find("change_selected","m512")["lo"],
                                              find("change_selected","m512")["hi"]))
        self.assertTrue(all(x["value"]==.5 for x in tables["counts"] if x["metric"]=="auc"))
        self.assertTrue(all(x["delta"]==0 for x in tables["effects"] if x["effect"]=="selected_vs_384"))
        obs.popitem()
        self.assertRaises(ValueError,fd.analyze,dict(dev1=rows,dev2=rows),obs,chosen)


if __name__=="__main__":
    unittest.main()
