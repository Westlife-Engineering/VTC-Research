"""Synthetic A13 development checks. No predictions, registrations or score files."""
import csv
from io import StringIO
import unittest
from unittest.mock import mock_open,patch

import numpy as np

from lt import specialist_routes as sr
from lt.score_io import NONE


def fixture(steps=(48,192,96,192)):
    parents,decisions,selected = {},[],[]
    for a in sr.NETS:
        for r in sr.ROUTES:
            for m,t in [("start",0)]+[(m,t) for m in sr.st.RATES for t in sr.st.STEPS]:
                key = a,r,m,t
                name = a if t==0 else str(key)
                parents[key] = dict(weights=name,sha256=name,init=name,run=name)
            mode = "base" if r=="wide" else "slow"
            step = steps[len(decisions)]
            decisions.append(dict(arch=a,route=r,mode=mode,step=step,selected=1))
            for m,t in {("start",0),("base",192),("slow",192),(mode,step)}:
                selected.append([a,r,m,t,parents[a,r,m,t]["sha256"]])
    return parents,dict(decisions=decisions,selected_weights=selected)


def synthetic():
    mapping,sources = sr.bind(*fixture())
    rows = [dict(category=str(i),visibility=v) for i in range(5)
            for v in ("visible","normal","visible","invisible")]
    obs = {}
    for key in sources:
        for r in sr.ROUTES:
            arm = (*key,r)
            items = obs[arm] = []
            for i,_ in enumerate(rows+rows):
                hit = int((arm==("t320","wide","base",96,"wide") and i in (0,2))
                          or (arm==("t320","div","slow",192,"div") and i==4)
                          or (arm==("m512","shared","start",0,"wide") and i==8))
                item = {f:hit for f in sr.nr.OUTCOMES["visible"]}
                items.append(dict(**item,ce=1.-hit/2,vis_ce=.5,type_ce=1.,loc_ce=1.5-1.5*hit,
                                  binding_hit=1-hit,vis_score=0.))
    return dict(dev1=rows,dev2=rows),obs,mapping


class SpecialistRoutes(unittest.TestCase):
    def test_fixed_and_selected(self):
        for steps,n in (((48,192,96,192),2),((48,)*4,4),((192,)*4,0)):
            parents,choice = fixture(steps)
            _,fixed = sr.bind(parents)
            mapping,sources = sr.bind(parents,choice)
            self.assertEqual((len(mapping),len(sources)),(16,10+n))
            fixed_spec = sr.configurations(fixed)["a13-dev-fixed"]
            specs = sr.configurations(sources,dict(sha256="x"))
            self.assertEqual(specs["a13-dev-fixed"],fixed_spec)
            self.assertEqual(len(fixed_spec["jobs"]),8)
            self.assertTrue(all("specialist_choice" not in v for v in fixed_spec["jobs"]))
            self.assertEqual(fixed_spec["common"],dict(action="eval",deterministic=True,require_cache=True,
                fields=["vis","type","loc","binding"],k=16,micro_eval=4,
                panels=["dev1","dev2"],routes=["wide","div"]))
            selected = specs.get("a13-dev-selected",{}).get("jobs",[])
            self.assertEqual(len(selected),n)
            self.assertTrue(all(v["specialist_choice"]==dict(sha256="x") for v in selected))
            if n:
                self.assertRaises(ValueError,sr.configurations,sources)
            self.assertEqual(sr.label(mapping["t320","wide","start"]),"A6c-16-t320-original-384")
            self.assertEqual(sr.label(mapping["m512","div","start"]),"A2-low-original-384")

    def test_bad_sources(self):
        parents,choice = fixture()
        choice["selected_weights"][0][4] = "changed"
        self.assertRaises(ValueError,sr.bind,parents,choice)
        parents,choice = fixture()
        choice["decisions"][0]["step"] = 144
        self.assertRaises(ValueError,sr.bind,parents,choice)
        parents["m512","wide","start",0]["init"] = "other"
        self.assertRaises(ValueError,sr.bind,parents)

    def test_registered_job(self):
        _,sources = sr.bind(*fixture())
        spec = sr.configurations(sources,dict(sha256="x"))["a13-dev-selected"]
        job = spec["jobs"][0]
        key, = [k for k in sources if sr.label(k)==job["label"]]
        parent = sources[key]
        settings = dict(spec["common"],**job)
        plan = {job["label"]:("run","a13-dev-selected",settings)}
        resolved = dict(sr.st.COMMON,**settings,parents=[parent["run"]],manifests=sr.MANIFESTS,
                        seed=42,source_dir="src",source_hash="sha",commit="commit",soft_limit=1580)
        old = dict(definitions={},runs=[dict(protocol=dict(env_hash=resolved["env_hash"]))])
        result = dict(weights=parent["weights"],processed=384,cache_hits=768,cache_writes=0)
        card = dict(parent_run_ids=resolved["parents"],acceptance=dict(weights=result["weights"]))
        with patch.object(sr.vs,"registered",return_value=(resolved,result,{})), \
             patch.object(sr.nt,"planned",return_value="digest"), \
             patch.object(sr.nr,"definitions",return_value={}),patch.object(sr,"read",return_value=card):
            self.assertEqual(sr.deployment(key,parent,old,plan,{})[-1],["wide","div"])
            resolved["micro_eval"] = 3
            self.assertRaises(ValueError,sr.deployment,key,parent,old,plan,{})
            resolved["micro_eval"] = 4
            result["weights"] = "different"
            self.assertRaises(ValueError,sr.deployment,key,parent,old,plan,{})

    def test_fields(self):
        q,p = {},{}
        for f,ids,z,y in (("vis",["No","Yes"],[1.,3.],1),("type",["HS","BX",NONE],[1.,1.,3.],0),
                          ("loc",[NONE,"UL","LR"],[3.,2.,1.],1),("binding",["a","b"],[-9999.,1.],1)):
            letters = list("ABC"[:len(ids)])
            q[f] = dict(question_id=f,letters=letters,option_ids=dict(zip(letters,ids)),
                        answer=letters[y],target=y)
            p[f] = dict(pred=letters[np.argmax(z)],option_order=ids,logits=z,target=y)
        row = dict(questions=q,visibility="visible")
        item = sr.observe(row,p)
        self.assertEqual((item["loc_hit"],item["loc_strict"],item["type_strict"],item["binding_hit"]),
                         (0,1,0,1))
        self.assertEqual(item["ce"],sr.rd.fd.observe(row,p)["ce"])
        p["binding"]["pred"] = "invalid"
        self.assertEqual(sr.observe(row,p)["invalid"],1)
        self.assertEqual(sr.observe(row,p)["ce"],item["ce"])
        p["loc"]["target"] = 0
        self.assertRaises(ValueError,sr.observe,row,p)

    def test_axes(self):
        mapping,sources = sr.bind(*fixture())
        data = {(*key,r):0 for key in sources for r in sr.ROUTES}
        for (train,r),v in {("div","div"):1,("div","wide"):3,
                            ("wide","div"):5,("wide","wide"):8}.items():
            data[(*mapping["t320",train,"chosen"],r)] = v
        data["t320","shared","start",0,"div"] = 2
        diffs = dict(sr.contrasts(data,mapping))
        for effect,pair in dict(diagonal=(1,8),fixed_wide=(5,8),fixed_div=(1,3),
                                train_at_div=(1,5),train_at_wide=(3,8),gain_div=(2,1),
                                gain_wide=(0,8),diagonal_change=(-2,7),interaction=(2,3)).items():
            self.assertEqual(diffs["t320","chosen",effect,""],pair)
        self.assertEqual(diffs["t320","chosen","diagonal_change","m512"],(0,9))

    def test_product_pairing(self):
        panels,obs,mapping = synthetic()
        tables = sr.analyze(panels,obs,mapping,draws=80)
        self.assertEqual(len(tables["primary"]),18)
        def get(name,ref=""):
            return next(r for r in tables["effects"] if (r["panel"],r["arch"],r["policy"],r["effect"],
                r["reference"],r["metric"],r["subset"])==("pooled","t320","chosen",name,ref,"singles","visible"))
        gap = get("diagonal")
        self.assertEqual((gap["products"],gap["n"],gap["up"],gap["down"]),(5,20,2,1))
        self.assertAlmostEqual(gap["delta"],1/20)
        joint = get("diagonal_change","m512")
        self.assertAlmostEqual(joint["delta"],2/20)
        vector = np.zeros(20)
        vector[:2],vector[2],vector[4] = 1,-1,1
        products = np.tile(np.repeat(np.arange(5),2),2)
        draws = sr.fc.product_matrix(products,draws=80)@vector
        np.testing.assert_allclose((joint["lo"],joint["hi"]),sr.fc.ci(draws),atol=1e-12)
        self.assertTrue(all(x["value"]==.5 for x in tables["counts"] if x["metric"]=="auc"))
        obs.popitem()
        self.assertRaises(ValueError,sr.analyze,panels,obs,mapping)

    def test_historic_parity(self):
        panels,obs,mapping = synthetic()
        effects = sr.analyze(panels,obs,mapping,draws=32)["effects"]
        chosen = {(a,p):384 for a in sr.rd.fp.ARCHES for p in sr.fc.PHASES}
        old = {(*cell,r):obs[cell[0] if cell[0] in sr.NETS else "m512","shared","start",0,r]
               for cell in sr.rd.fd.endpoints(chosen) for r in sr.ROUTES}
        legacy,_ = sr.rd.fd.analyze(panels,old,chosen,draws=32)
        text = StringIO()
        writer = csv.DictWriter(text,fieldnames=list(legacy["effects"][0]))
        writer.writeheader()
        writer.writerows(legacy["effects"])
        with patch.object(sr,"digest",return_value="test"),patch.object(
                sr.Path,"open",mock_open(read_data=text.getvalue())):
            summary = dict(outputs={"effects.csv":"test"})
            sr.baseline_replay(effects,summary)
            next(r for r in effects if r["policy"]=="start")["lo"] = -3
            self.assertRaises(ValueError,sr.baseline_replay,effects,summary)


if __name__=="__main__":
    unittest.main()
