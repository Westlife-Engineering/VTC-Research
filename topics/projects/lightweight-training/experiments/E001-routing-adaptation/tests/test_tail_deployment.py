"""A14b. Synthetic data only. No training, evaluation or selection artifacts."""
from itertools import product
import unittest
from unittest.mock import patch

import numpy as np

from lt import tail_deployment as td


def spec(k):
    parents = {}
    for (a,s),m in product(td.ts.CELLS,td.MODES):
        name = f"A14-tail-{a}-{s}" if m=="tail_cosine" else f"A9-original-{a}-{s}"
        parents[a,s,m] = dict(owner=name,init=f"/runs/{name}/step-00384.pt",init_sha256=name)
    return td.configuration(k,parents,"training-digest")


def synthetic(budgets):
    panels = {}
    for panel,cats in (("dev1","AAB"),("dev2","ACC")):
        panels[panel] = [dict(visibility=state,category=cat) for state in td.nr.OUTCOMES for cat in cats]
    obs = {key:[dict.fromkeys(td.nr.OUTCOMES["visible"],0) for _ in range(18)]
           for key in product(budgets,td.SEEDS,td.rd.NETS,td.MODES,td.nt.ROUTES)}
    if 16 in budgets:
        for s,i in ((42,0),(17,2),(2026,2)):
            obs[16,s,"m512","tail_cosine","wide"][i]["singles"] = 1
        obs[16,17,"m512","base","wide"][9]["singles"] = 1
        obs[16,17,"m512","base","div"][0]["singles"] = 1
        obs[16,17,"t320","tail_cosine","wide"][3]["vis_alarm"] = 1
        obs[16,17,"t320","base","wide"][6]["vis_alarm"] = 1
    if 64 in budgets:
        obs[64,17,"m512","tail_cosine","div"][1]["singles"] = 1
    return panels,obs


def row(tables,k=16,a="m512",s=17,e="wide",metric="singles",subset="visible"):
    item, = [v for v in tables["effects"] if v["panel"]=="pooled" and
             (v["k"],v["arch"],v["seed"],v["effect"],v["metric"],v["subset"])==(k,a,s,e,metric,subset)]
    return item


class TailDeployment(unittest.TestCase):
    def test_grid(self):
        labels = set()
        for k in (16,64):
            plan = spec(k)
            self.assertEqual(plan["batch"],f"A14b.{k}")
            common = plan["common"]
            self.assertEqual((common["k"],common["seed"],common["micro_eval"]),(k,42,4))
            self.assertEqual(common["panels"],["dev1","dev2"])
            self.assertEqual(common["routes"],["wide","div"])
            self.assertEqual(common["fields"],["vis","type","loc","binding"])
            self.assertEqual(len(plan["jobs"]),8)
            self.assertEqual({j["training_seed"] for j in plan["jobs"]},{17,2026})
            for j in plan["jobs"]:
                labels.add(j["label"])
                self.assertEqual(j["parents"],[j["training_owner"]])
                self.assertTrue(j["init"].endswith("/step-00384.pt"))
        self.assertEqual(len(labels),16)
        self.assertRaises(ValueError,spec,32)

    def test_config_drift(self):
        plan = spec(16)
        c = {**td.ts.HOST,**plan["common"],**plan["jobs"][0],**dict.fromkeys(td.ts.META,"metadata")}
        c.update(manifests={"dev1":"a","dev2":"b"},soft_limit=1580)
        td.validate(c,plan,c["manifests"])
        for change in (dict(k=64),dict(seed=17),dict(training_seed=2026),dict(init_sha256="bad"),
                       dict(parents=[]),dict(tail_probe=True),dict(manifests={}),dict(training_owner="wrong"),
                       dict(tail_training_sha256="wrong"),dict(panels=["dev1"]),dict(micro_eval=3)):
            self.assertRaises(ValueError,td.validate,dict(c,**change),plan,c["manifests"])

    def test_checkpoint_identity(self):
        owner = "A14-tail-m512-17"
        c = dict(label=owner,arch="m512",seed=17,panels=[td.ts.PANEL],k=64,env_hash=td.ts.ft.ENV)
        point = dict(run="20261228T000000Z-gpu41-"+"1"*32,model="weights",file="file")
        r = dict(step=384,total_steps=384,stream=td.ts.rt.STREAM,model_hash="weights")
        with patch.object(td.fit_read,"receipt",return_value=(c,{})),patch.object(td,"read",return_value=r), \
             patch.object(td,"digest",return_value="file"),patch.object(td.fit_read,"weight",return_value=("weights","file")):
            self.assertEqual(td.endpoint("m512",17,owner,point)["model"],"weights")
            self.assertRaises(ValueError,td.endpoint,"m512",2026,owner,point)
            self.assertRaises(ValueError,td.endpoint,"m512",17,owner,dict(point,file="other"))
            r["step"] = 336
            self.assertRaises(ValueError,td.endpoint,"m512",17,owner,point)

    def test_parent_chain(self):
        old,controls,reports = [],{},{}
        def source(name):
            return dict(owner=name,init=f"/runs/{name}/step-00384.pt",init_sha256=name,model=name)
        def part(name):
            return dict(run=name,register="hash",evidence="hash")
        for a,m in product(td.rd.NETS,td.MODES):
            name = td.rd.owner(a,m,384)
            old.append(dict(**source(name),registration="hash",evidence="hash",config="hash",stream=td.ts.rt.STREAM))
            if m=="base":
                controls[name] = dict(saved={"384":dict(run=name,file=name,weights=name)})
        for a,s in td.ts.CELLS:
            tail = f"A14-tail-{a}-{s}"
            name = td.ts.seed.owner(a,"original",s)
            controls[name] = dict(runs=[part(name)])
            reports[tail] = dict(prefix=dict(run=name,file="hash"),control=dict(label=name,run=name),
                saved={"384":dict(label=tail,run=tail)},runs=[part(tail)],full_exposure=dict(input_trace="same"))
        anchors = {a:(td.rd.owner(a,"tail_cosine",384),"hash") for a in td.rd.NETS}
        args = dict(training=old),dict(a9="/synthetic",reports=reports)
        with patch.object(td,"read",return_value=dict(runs=controls)),patch.object(td,"digest",return_value="hash"), \
             patch.object(td.ts,"run_dir",side_effect=lambda n: td.Path("/runs")/n),patch.object(td.ts,"A8",anchors), \
             patch.object(td.ts.ft,"chain",side_effect=lambda d:[d]), \
             patch.object(td,"endpoint",side_effect=lambda a,s,n,p:source(n)):
            self.assertEqual(len(td.parents(*args)),12)
            reports[tail]["full_exposure"]["input_trace"] = "different"
            self.assertRaises(ValueError,td.parents,*args)
            reports[tail]["full_exposure"]["input_trace"] = "same"
            reports[tail]["runs"].append(part("other"))
            self.assertRaises(ValueError,td.parents,*args)

    def test_direct_seed_and_product_average(self):
        tables = td.analyze(*synthetic((16,)),(16,),draws=128)
        r = row(tables)
        self.assertEqual((r["n"],r["products"],r["before_count"],r["after_count"],r["up"],r["down"]),
                         (6,3,1,1,1,1))
        avg = row(tables,s="mean")
        self.assertEqual(avg["n"],6)
        self.assertIsNone(avg["up"])
        self.assertAlmostEqual(avg["delta"],2/18)
        # Case deltas averaged across seeds are [1,0,2,-1,0,0]/3 in A,A,B,A,C,C order.
        draws = np.random.default_rng(td.fc.SEED).multinomial(3,[1/3]*3,128)
        expected = (draws[:,1]*2/3)/(draws@[3,1,2])
        np.testing.assert_allclose([avg["lo"],avg["hi"]],np.quantile(expected,[.025,.975]),atol=1e-14)
        self.assertEqual(row(tables,a="t320",metric="vis_alarm",subset="normal")["up"],1)
        self.assertEqual(row(tables,a="t320",metric="vis_alarm",subset="invisible")["down"],1)

    def test_difference_in_differences(self):
        both = td.analyze(*synthetic((16,64)),(16,64),draws=12)
        for k in (16,64):
            single = td.analyze(*synthetic((k,)),(k,),draws=12)
            self.assertEqual([r for r in both["effects"] if r["k"]==k],single["effects"])
        self.assertAlmostEqual(row(both,e="change")["delta"],1/6)
        self.assertAlmostEqual(row(both,k=64,e="change")["delta"],-1/6)
        cross = row(both,k="16-64",a="t320-m512",e="change")
        self.assertAlmostEqual(cross["delta"],-2/6)
        self.assertIsNone(cross["down"])

    def test_replay(self):
        tables = td.analyze(*synthetic((16,)),(16,),draws=8)
        old = [dict(v,policy="tail_cosine",reference="") for v in tables["effects"]
               if v["arch"] in td.rd.NETS and v["seed"]==42]
        td.replay(tables["effects"],old)
        self.assertRaises(ValueError,td.replay,tables["effects"],old[1:])
        old[0]["up"] += 1
        self.assertRaises(ValueError,td.replay,tables["effects"],old)

    def test_coverage(self):
        panels,obs = synthetic((16,))
        arm = next(iter(obs))
        obs[arm][0]["singles"] = 2
        self.assertRaises(ValueError,td.analyze,panels,obs,(16,),8)
        obs[arm].pop()
        self.assertRaises(ValueError,td.analyze,panels,obs,(16,),8)
        obs.pop(arm)
        self.assertRaises(ValueError,td.analyze,panels,obs,(16,),8)

    def test_actual_symbol(self):
        qs,preds = {},{}
        for f in td.FIELDS:
            ids = ["Yes","No"] if f=="vis" else ["truth","other","no-visible-defect"]
            letters = "ABC"[:len(ids)]
            qs[f] = dict(question_id=f,letters=list(letters),option_ids=dict(zip(letters,ids)),target=0,answer="A")
            preds[f] = dict(pred="A",option_order=ids,target=0,logits=[1]+[0]*(len(ids)-1))
        sample = dict(questions=qs,visibility="visible")
        preds["binding"]["pred"] = "B"
        self.assertEqual(td.rd.fd.observe(sample,preds)["singles"],1)
        preds["loc"]["pred"] = "?"
        obs = td.rd.fd.observe(sample,preds)
        self.assertEqual((obs["singles"],obs["loc_hit"],obs["joint_strict"],obs["invalid"]),(0,0,1,1))
