"""A8c synthetic calibration, paired product resampling and acceptance checks."""
from collections import defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from lt import schedule_cal as ac


def fixture():
    panels = {name:[dict(category=i,visibility=label) for i in range(24)
                    for label in ("visible","normal","visible","invisible")*2] for name in ("dev1","dev2")}
    panels["cal"] = [dict(category=i,visibility="normal") for i in range(24) for _ in range(20)]
    dev,cal = {},{}
    for cell in ac.CELLS:
        for route in ac.rd.nt.ROUTES:
            key = (*cell,route)
            cal[key] = [dict(vis_score=2 if i<40 else int(i<60),vis_alarm=i<55,vis_invalid=False)
                        for i in range(480)]
            items = dev[key] = []
            for i in range(384):
                raw = i%4==0
                hit = i%8!=0
                margin = int(i%4==0)
                if route=="wide" and cell[1]=="tail_cosine" and i<192 and i%2==0:
                    margin = 2
                items.append(dict(vis_alarm=raw,vis_invalid=False,vis_score=margin,
                                  type_hit=hit,loc_hit=True,singles=raw and hit))
    return panels,dev,cal


def select(table,**kwargs):
    row, = [r for r in table if all(r[k]==v for k,v in kwargs.items())]
    return row


class ScheduleCal(unittest.TestCase):
    def test_spec(self):
        src = {cell[:3]:dict(init=cell[0],init_sha256=cell[1]) for cell in ac.CELLS}
        spec = ac.configuration(src)
        self.assertEqual(spec["batch"],"A8c.cal")
        self.assertEqual(spec["common"],dict(action="eval",deterministic=True,require_cache=True,
                         panels=["cal"],fields=["vis"],routes=["wide","div"],micro_eval=1))
        self.assertEqual(len({r["adapter"] for r in spec["jobs"]}),8)
        for row in spec["jobs"]:
            self.assertIn(row["k"],(16,64))
            self.assertEqual(row["calibration_preregistration"],ac.PLAN)
            self.assertEqual(row["init"],row["arch"])

    def test_refit_per_product_draw(self):
        panels,dev,cal = fixture()
        key = (*ac.CELLS[0],"wide")
        items = dev[key]
        rows = panels["dev1"]+panels["dev2"]
        dw,cw = ac.gc.sample_weights(rows,panels["cal"],60)
        scores = np.array([r["vis_score"] for r in cal[key]])
        th = []
        gates = dict(ac.policies(items,cal[key],cw,{},th))["cal10"]
        self.assertEqual((th[0]["threshold"],th[0]["fit_alarms"],th[0]["ties"]), (1,40,20))
        seen = set()
        for i,copies in enumerate(cw):
            self.assertTrue(np.array_equal(copies[::20],dw[i,:192:8]))
            cut = sorted(scores.repeat(copies),reverse=True)[48]
            seen.add(cut)
            self.assertTrue(np.array_equal(gates[i,:480],scores>cut))
            self.assertEqual(gates[i,480],1>cut)
            self.assertLessEqual(copies@gates[i,:480],48)
        self.assertGreater(len(seen),1)
        for row in items:
            row["vis_score"] = 1000
        other = dict(ac.policies(items,cal[key],cw,{},[]))["cal10"]
        self.assertTrue(np.array_equal(other[:,:480],gates[:,:480]))
        self.assertTrue(other[:,480:].all())

    def test_measures_and_interactions(self):
        panels,dev,cal = fixture()
        tables = ac.analyze(panels,dev,cal,draws=60)
        self.assertEqual([len(tables[k]) for k in ("counts","thresholds","effects","primary")],
                         [16*3*13,16,4*3*13*3,8])
        for row in tables["primary"]:
            self.assertEqual((row["effect"],row["policy"],row["panel"],row["k"]), ("wide","cal10","pooled",16))
            expected = .375 if row["metric"]=="singles" else .5 if row["subset"]=="visible" else 0
            self.assertEqual(row["delta"],expected)
            self.assertEqual(row["up"],row["n"]*expected)
            self.assertEqual(row["down"],0)
        filters = dict(arch="m512",k=64,metric="vis_alarm",subset="visible",panel="dev1",policy="cal10")
        change = select(tables["effects"],**filters,effect="gap_change")
        self.assertEqual((change["delta"],change["up"]), (1,None))
        self.assertEqual(select(tables["effects"],**filters,effect="div")["delta"],0)
        base = dict(arch="m512",k=64,mode="base",route="wide",metric="singles",subset="visible",panel="pooled")
        self.assertEqual(select(tables["counts"],**base,policy="raw")["count"],48)
        self.assertEqual(select(tables["counts"],**base,policy="margin0")["count"],48)
        self.assertEqual(select(tables["counts"],**base,policy="cal10")["count"],0)
        for row in tables["effects"]:
            if row["policy"]=="raw":
                self.assertEqual((row["lo"],row["delta"],row["hi"]), (0,0,0))

    def test_no_calibration_tie_splitting_and_bad_inputs(self):
        panels,dev,cal = fixture()
        key = next(iter(dev))
        for row in cal[key]:
            row["vis_score"] = 1
        w = np.ones((3,480),int)
        gates = dict(ac.policies(dev[key],cal[key],w,{},[]))
        self.assertFalse(gates["cal10"].any())
        cal[key][0]["vis_score"] = float("nan")
        with self.assertRaises(ValueError):
            dict(ac.policies(dev[key],cal[key],w,{},[]))
        del dev[key]
        with self.assertRaises(ValueError):
            ac.analyze(panels,dev,cal,draws=20)

    def test_receipt_and_native_replay(self):
        with TemporaryDirectory(dir=ac.ROOT/"tmp") as tmp, patch.object(ac,"ROOT",Path(tmp)):
            d = ac.ROOT/"scores"/"a11"
            d.mkdir(parents=True)
            endpoints = [dict(arch=a,policy=m,mode=m,step=t,k=k,run=str(i))
                         for i,(a,m,t,k) in enumerate(ac.CELLS)]
            counts = ac.analyze(*fixture(),draws=20)["counts"]
            raw = [r for r in counts if r["policy"]=="raw" and r["panel"]!="cal"]
            for name,rows in (("counts",raw),("effects",[dict(dummy=1)]),("primary",[dict(dummy=1)]),
                              ("endpoints",endpoints)):
                ac.rd.fc.save(d,name,rows)
            receipt = d/"summary.json"
            ac.new(receipt,dict(preregistration=ac.rd.PLAN,a6c_sha256=ac.rd.RECEIPT,groups=384,
                   bootstrap=ac.gc.DRAWS,seed=ac.gc.SEED,outputs={p.name:ac.digest(p) for p in d.glob("*.csv")}))
            sha = ac.digest(receipt)
            self.assertEqual(len(ac.accepted(receipt,sha)[1]),8)
            with self.assertRaises(ValueError):
                ac.accepted(receipt,"0"*64)
            ac.check_native(d/"counts.csv",counts)
            raw[0]["count"] += 1
            with self.assertRaisesRegex(ValueError,"raw count"):
                ac.check_native(d/"counts.csv",counts)
            (d/"counts.csv").write_text("modified")
            with self.assertRaisesRegex(ValueError,"A11 acceptance"):
                ac.accepted(receipt,sha)


    def test_synthetic_calibration_ingestion_and_order(self):
        # Exercise the real prediction, position, tie and layout checks using synthetic artifacts.
        with TemporaryDirectory(dir=ac.ROOT/"tmp") as tmp, patch.object(ac,"ROOT",Path(tmp)), \
                patch.object(ac,"EXP",Path(tmp)):
            d = ac.ROOT/"runs/run1"
            d.mkdir(parents=True)
            (ac.EXP/"results/runs").mkdir(parents=True)
            manifest = ac.ROOT/"manifests/cal.jsonl"
            manifest.parent.mkdir()
            manifest.write_text("stub")
            h = ac.digest(manifest)
            cell = ac.CELLS[0]
            a,m,t,k = cell
            cfg = dict(action="eval",label="job",arch=a,init="ckpt",init_sha256="sha",parents=["train"],
                       env_hash="env",source_hash="abc",taps=[16],routes=["wide","div"],k=k,side=448,ref_k=[16],
                       panels=["cal"],manifests={str(manifest):h},adapter="mock",fields=["vis"],
                       slots=[0],start=0,stop=None,stride=1,micro_eval=1)
            ac.new(d/"config.json",cfg)
            ac.new(d/"request.json",dict(config_sha256=ac.digest(d/"config.json")))
            ac.new(d/"exit.json",dict(status="passed"))
            res = dict(weights="model",processed=480,cache_hits=960,cache_writes=0,complete=True,
                       predictions=960,layouts=960,correct={name:{"vis":480} for name in cfg["routes"]})
            ac.new(d/"result.json",res)
            ac.new(ac.EXP/"results/runs/run1.json",dict(parent_run_ids=["train"],acceptance=dict(weights="model")))
            tok = Mock()
            tok.encode.return_value.ids = [1,151655,2,151655,3]
            tok.decode.return_value = "B"
            def slot(name):
                groups = ac.rd.vs.pool_groups(448,16) if name=="pool" else [[i] for i in range(k)]
                return dict(meta=dict(name=name,k=len(groups),grid=[4,4],hw=[16,16]),sources=groups,
                            idx=[g[0] for g in groups],feature_sha256="0"*64)
            rows,lines = [],[]
            with gzip.open(d/"layouts.jsonl.gz","wt") as layouts:
                for i in range(480):
                    q = dict(question_id=str(i),prompt="mock",letters=["A","B"],target=1,
                             option_ids=dict(A="Yes",B="No"))
                    ids = dict(view_id=str(i),object_id=str(i),group_id=str(i),support_view_ids=["ref"])
                    rows.append(dict(**ids,supports=["ref"],questions={"vis":q}))
                    for route in cfg["routes"]:
                        slots = [slot("pool"),slot(route)]
                        pos,n = ac.rd.vs.fo.positions([1,3,5],slots,16)
                        layouts.write(json.dumps(dict(id=len(lines),route=route,view_id=str(i),
                                                      slots=slots,positions=[pos]))+"\n")
                        lines.append(json.dumps(dict(**ids,adapter="mock",route=route,layout_id=len(lines),
                                     question_id=str(i),pred="B",first_id=1,length=n,logits=[0,1],
                                     kr=[16],kq=k,kextra=0,option_order=["Yes","No"],field="vis",
                                     prompt_sha256=sha256(b"mock").hexdigest(),target=1,run_id=d.name))+"\n")
            def ingest():
                (d/"pred.jsonl").write_text("".join(lines))
                old = dict(definitions={},runs=[dict(protocol=dict(env_hash="env"))])
                source = dict(init="ckpt",init_sha256="sha",model="model")
                return ac.calibration_job(d,cell,source,{"cal":rows},[],defaultdict(dict),tok,old)
            with patch.dict(ac.cs.LOCK,cal=h), patch.object(ac.rd.vs,"registered",return_value=(cfg,res,{})), \
                    patch.object(ac.rd.nr,"definitions",return_value={}), \
                    patch.object(ac.rd.nt,"planned",return_value=ac.CONFIG_SHA), \
                    patch.object(ac.cs,"model_lock",return_value={}):
                obs,meta = ingest()
                self.assertEqual(meta["batches"],[1])
                self.assertEqual(obs["wide"][0]["vis_score"],-1)
                lines[0],lines[1] = lines[1],lines[0]
                with self.assertRaisesRegex(ValueError,"calibration order"):
                    ingest()
