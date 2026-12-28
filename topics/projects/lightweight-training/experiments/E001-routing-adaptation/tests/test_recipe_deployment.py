"""A11. Synthetic policy receipts, aliases, paired estimands and A6c parity."""
import unittest
from unittest.mock import patch, mock_open
from io import StringIO
from contextlib import ExitStack
import csv

import numpy as np

from lt import recipe_deployment as rd


def mock_choices(rate=("base",96),schedule=("historic",96)):
    weights = rd.fc.product_matrix(np.arange(6),draws=8)

    def data(keys,best):
        return {k:dict(ce=np.full(6,.1 if k[1:]==best else .5)) for k in keys}

    def receipt(decisions,keys):
        return dict(required=keys,decisions=decisions,
                    selected_weights=[[a,m,t,"0"*64] for a,m,t in keys if t])

    rates = [(a,m,t) for a in rd.rg.ARCHES for m,t in rd.rg.ALL]
    _,rate_decisions,required = rd.rg.choose(data(rates,rate),weights)
    _,schedule_decisions = rd.sc.choose(data(rd.sc.candidates(),schedule),weights)
    schedules = sorted(set(rd.sc.endpoints(schedule_decisions).values()))
    return receipt(rate_decisions,required),receipt(schedule_decisions,schedules)


def scenarios():
    mapping = rd.recipes()
    for a in rd.NETS:
        mapping[a,"nine"] = a,"fast",384
        mapping[a,"winner"] = (a,"base",384) if a=="m512" else (a,"warm_cosine",192)
    return mapping


def synthetic(mapping):
    rows = [dict(category=str(i),visibility=v) for i in range(5)
            for v in ("visible","normal","visible","invisible")]
    obs = {}
    for key in rd.cells(mapping):
        for route in rd.nt.ROUTES:
            arm = (*key,route)
            items = obs[arm] = []
            for i,_ in enumerate(rows+rows):
                hit = int((arm==("t320","fast",384,16,"wide") and i in (0,2))
                          or (arm==("t320","fast",384,16,"div") and i==4)
                          or (arm==("m512","base",384,16,"wide") and i==8))
                values = {f:hit for f in rd.nr.OUTCOMES["visible"]}
                items.append(dict(**values,ce=1.-hit/2,vis_score=0.))
    return dict(dev1=rows,dev2=rows),obs


class RecipeDeployment(unittest.TestCase):
    def test_plan(self):
        def make(mapping,locks):
            parents = {key:dict(init=str(key),init_sha256="e"*64) for key in mapping.values()}
            return rd.configurations(mapping,parents,locks)
        specs = make(rd.recipes(),{})
        self.assertEqual(len(rd.cells(rd.recipes())),24)
        self.assertEqual(len(specs),6)
        self.assertEqual(sum(len(s["jobs"]) for s in specs.values()),20)
        for part in rd.PARTS:
            self.assertEqual(make(rd.recipes(part),{}),{n:s for n,s in specs.items() if n.endswith(part)})
        for spec in specs.values():
            c = spec["common"]
            self.assertEqual(c["panels"],["dev1","dev2"])
            self.assertEqual(c["routes"],["wide","div"])
            self.assertEqual(c["micro_eval"],4)
            self.assertEqual(c["fields"],["vis","type","loc","binding"])
            self.assertTrue(all("recipe_choices" not in j and "fit_probe" not in j for j in spec["jobs"]))
        self.assertRaises(ValueError,make,scenarios(),{})
        extra = make(scenarios(),dict(rate={},schedule={}))
        self.assertEqual({n:extra[n] for n in specs},specs)
        jobs = [j for name,s in extra.items() if name.endswith("selected") for j in s["jobs"]]
        self.assertEqual(len(jobs),2)
        self.assertTrue(all(j["arch"]=="t320" and "recipe_choices" in j for j in jobs))

    def test_shared_early_aliases(self):
        rate,schedule = mock_choices()
        chosen,refs = rd.decision_map(rate,schedule)
        self.assertEqual(len(chosen),4)
        self.assertEqual(len(refs),2)
        for a in rd.NETS:
            self.assertEqual(chosen[a,"nine"],(a,"base",96))
            self.assertEqual(chosen[a,"winner"],(a,"base",96))
            for k in rd.nt.KS:
                self.assertIn(rd.reused((a,"base",96,k)),rd.fd.REUSED)
        self.assertEqual(rd.owner("m512","base",96),"A1-m512")
        self.assertEqual(rd.owner("t320","base",288),"A6-original-t320")
        self.assertEqual(rd.owner("m512","tail_cosine",384),"A8-tail_cosine-m512")
        self.assertEqual(rd.owner("m512","fast",192),"A7-fast-m512")
        self.assertRaises(ValueError,rd.owner,"t320","tail_cosine",288)
        self.assertRaises(ValueError,rd.owner,"m128","base",384)
        self.assertRaises(ValueError,rd.owner,"m512","warm_cosine",336)
        self.assertIsNone(rd.reused(("m512","base",288,16)))
        self.assertEqual(rd.reused(("m512","base",288,64)),"A2-dev-original-288")
        self.assertEqual(rd.reused(("t320","base",384,16)),"A6c-16-t320-original-384")
        self.assertEqual(rd.reused(("m512","base",384,64)),"A2-dev-original-384")
        bad = next(w for w in schedule["selected_weights"] if w[2]==96)
        bad[3] = "d"*64
        self.assertRaises(ValueError,rd.decision_map,rate,schedule)

    def test_choice_boundaries(self):
        rate,schedule = mock_choices(("fast",192),("warm_constant",288))
        chosen,refs = rd.decision_map(rate,schedule)
        self.assertEqual(set(refs),set(chosen.values()))
        self.assertEqual(chosen["m512","nine"],("m512","fast",192))
        self.assertEqual(chosen["t320","winner"],("t320","warm_constant",288))
        rate["selected_weights"].pop()
        self.assertRaises(ValueError,rd.decision_map,rate,schedule)
        self.assertRaises(ValueError,rd.prepare,None,"rate",None)
        self.assertRaises(ValueError,rd.prepare,"fork","rate","schedule")

    def test_locked_receipts(self):
        paths = [rd.ROOT/"scores"/f"synthetic-{tag}"/(tag+"_choices.json")
                 for tag in ("rate","schedule")]
        old = dict(fit_selection=str(rd.ROOT/"scores"/"synthetic"/"choices.json"),
                   fit_selection_sha256="x")
        files = {}
        rate,schedule = mock_choices(("fast",384),("warm_cosine",192))
        rate["training_grid"] = rd.rp.TRAIN_SHA
        for path,c,h in zip(paths,(rate,schedule),(rd.rp.PLAN_SHA,rd.rp.SCHEDULE_SHA)):
            c.update(preregistration=h,version=rd.rp.VERSION,panels=rd.fp.LOCK,a6_choices="x")
            files[path] = c
            fields = [path.name,"grid.csv","training.csv","metrics.csv","sources.csv","decisions.csv"]
            files[path.parent/"summary.json"] = dict(stage="select",version=rd.rp.VERSION,a6="x",
                draws=rd.fc.DRAWS,seed=rd.fc.SEED,outputs=dict.fromkeys(fields,"x"))
        with ExitStack() as stack:
            for module in (rd,rd.rg,rd.sc):
                stack.enter_context(patch.object(module,"digest",return_value="x"))
                stack.enter_context(patch.object(module,"read",side_effect=files.__getitem__))
            chosen,refs,locks = rd.choices(*paths,old)
            self.assertEqual(set(locks),{"rate","schedule"})
            self.assertEqual(chosen["t320","nine"],("t320","fast",384))
            self.assertEqual(refs["m512","warm_constant",384],"0"*64)
            files[paths[0].parent/"summary.json"]["stage"] = "recheck"
            self.assertRaises(ValueError,rd.choices,*paths,old)
            files[paths[0].parent/"summary.json"]["stage"] = "select"
            files[paths[1].parent/"summary.json"]["outputs"]["schedule_choices.json"] = "y"
            self.assertRaises(ValueError,rd.choices,*paths,old)

    def test_independent_weights_and_sign(self):
        mapping = scenarios()
        x = {(*cell,r):0 for cell in rd.cells(mapping) for r in rd.nt.ROUTES}
        x["t320","base",384,16,"div"] = 3
        x["m512","base",384,16,"wide"] = 1
        x["t320","warm_cosine",192,16,"wide"] = 2
        out = dict(rd.contrasts(x,mapping))
        self.assertEqual(out["t320","winner",16,"change",""],(-3,2))
        self.assertEqual(out["t320","winner",16,"change","m512"],(0,5))
        self.assertEqual(out["t320","winner",16,"gap","m512"],(1,2))
        self.assertEqual(out["t320","winner",16,"div",""],(3,0))
        self.assertEqual(out["t320","winner",16,"wide",""],(0,2))
        self.assertEqual(out["m512","winner",16,"change",""],(1,1))
        self.assertEqual(out["t320","winner",64,"change","m512"],(0,0))

    def test_paired_products(self):
        mapping = scenarios()
        panels,obs = synthetic(mapping)
        tables = rd.analyze(panels,obs,mapping,draws=80)
        self.assertEqual(len(tables["primary"]),24)
        self.assertTrue(all(r["metric"]=="singles" and r["subset"]=="visible"
                            for r in tables["primary"]))
        def get(policy,effect,ref=""):
            return next(r for r in tables["effects"] if (r["panel"],r["arch"],r["policy"],r["k"],
                r["effect"],r["reference"],r["metric"],r["subset"])==
                ("pooled","t320",policy,16,effect,ref,"singles","visible"))
        gap = get("fast","gap")
        self.assertEqual((gap["products"],gap["n"],gap["up"],gap["down"]),(5,20,2,1))
        self.assertAlmostEqual(gap["delta"],1/20)
        joint = get("nine","change","m512")
        self.assertAlmostEqual(joint["delta"],2/20)
        self.assertEqual((joint["up"],joint["down"]),(3,1))
        vector = np.zeros(20)
        vector[:2],vector[2],vector[4] = 1,-1,1
        products = np.tile(np.repeat(np.arange(5),2),2)
        draws = rd.fc.product_matrix(products,draws=80)@vector
        np.testing.assert_allclose((joint["lo"],joint["hi"]),rd.fc.ci(draws),atol=1e-12)
        self.assertTrue(all(x["value"]==.5 for x in tables["counts"] if x["metric"]=="auc"))
        self.assertTrue(all(x["delta"]==0 for x in tables["effects"] if
                            x["arch"]=="m512" and x["policy"]=="winner" and x["effect"]=="change"))
        obs.popitem()
        self.assertRaises(ValueError,rd.analyze,panels,obs,mapping)

    def test_a6c_parity(self):
        mapping = scenarios()
        panels,obs = synthetic(mapping)
        effects = rd.analyze(panels,obs,mapping,draws=32)["effects"]
        chosen = {(a,p):384 for a in rd.fp.ARCHES for p in rd.fc.PHASES}
        old = {(*cell,r):obs[cell[0] if cell[0] in rd.NETS else "m512","base",384,cell[3],r]
               for cell in rd.fd.endpoints(chosen) for r in rd.nt.ROUTES}
        legacy,_ = rd.fd.analyze(panels,old,chosen,draws=32)
        text = StringIO()
        writer = csv.DictWriter(text,fieldnames=list(legacy["effects"][0]))
        writer.writeheader()
        writer.writerows(legacy["effects"])
        with patch.object(rd,"digest",return_value="test"), patch.object(
                rd.Path,"open",mock_open(read_data=text.getvalue())):
            summary = dict(outputs={"effects.csv":"test"})
            rd.baseline_replay(effects,summary)
            next(r for r in effects if r["policy"]=="base")["lo"] = -3
            self.assertRaises(ValueError,rd.baseline_replay,effects,summary)


if __name__=="__main__":
    unittest.main()
