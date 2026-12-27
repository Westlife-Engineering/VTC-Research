"""C08 synthetic checks. No files from the actual study or manifests are used."""
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

import gate_cross as g

SPEC = dict(gate="b6_p_bin",high="A192",low="fg",ref="fg",branch_high=["H"])


def fake(arm,score,high):
    shift = int(high)
    v = g.m.Value(score, "H" if high else "L",arm,(),())
    return g.Reading(v,str(shift)*64,"d"*64)


def problem(n=12, nc=21, products=1, gates=1, random=False):
    comparisons = [dict(SPEC,gate=f"b6_{k}") for k in range(gates)]
    ids, data = {}, {key:{} for key in g.m.design(comparisons)}
    rng = np.random.default_rng(321)
    for role,total in (("A",n),("calibration",nc)):
        for j in range(total):
            k, prod = divmod(j,products)
            sid = role+str(j)
            group = 1 if k==0 else k
            y = role=="A" and k%4!=3
            tiny = y and k%4<2
            ids[sid] = dict(id=sid,group_id=f"{role}.{prod}.{group}",role=role,sha256="a"*64,
                            dataset="VisA" if prod%2==0 else "MVTec",product=str(prod),label=int(y),tiny=tiny)
            lo,hi = map(float,rng.integers(0,8,2)) if random else (1.,3.)
            data["fg"][sid] = fake("fg",lo,False)
            data["A192"][sid] = fake("A192",hi,True)
            for c in comparisons:
                high = rng.random()<.5 if random else role=="A"
                data[c["gate"]][sid] = data["A192" if high else "fg"][sid]
    return ids,data,comparisons


def evaluation(problem):
    patterns, cases = io.StringIO(),io.StringIO()
    summary,details = g.analyze(*problem,patterns,cases)
    json.dumps([summary,details],allow_nan=False)
    return summary,details,list(csv.DictReader(io.StringIO(patterns.getvalue()))),[
        json.loads(line) for line in cases.getvalue().splitlines()]


class CrossTests(unittest.TestCase):
    def test_same_input_rescued_only_by_threshold(self):
        summary,detail,patterns,cases = evaluation(problem())
        actual = next(x for x in summary["rows"] if x["reference"]=="A192" and x["endpoint"]=="tiny_recall")
        self.assertEqual(actual["rescued_same_set"],6)
        self.assertEqual(actual["changed_groups"],5)
        self.assertEqual(actual["recalibration"]["created_rescue"],6)
        self.assertEqual(actual["effects"]["threshold_mean"]["point"],100.)
        self.assertEqual(actual["effects"]["readout_mean"]["point"],0.)
        self.assertEqual(actual["effects"]["threshold_first"]["point"],100.)
        self.assertTrue(all(d["bitmap"]=="0011" for d in cases if d["reference"]=="A192"))
        self.assertEqual(detail["thresholds"][1]["ref_ties"],21)
        self.assertEqual(detail["thresholds"][1]["ref_exceeds"],0)
        fpr = next(x for x in summary["rows"] if x["reference"]=="A192" and x["endpoint"]=="fpr")
        self.assertEqual(fpr["lost_same_set"],3)
        match = next(y for y in patterns if y["reference"]=="A192" and y["product"]=="ALL" and
                     y["endpoint"]=="tiny_recall" and y["bitmap"]=="0011" and y["branch"]=="H"
                     and y["same_set"]=="1")
        self.assertEqual((match["images"],match["groups"],match["rescued"]),("6","5","6"))

    def test_four_cells_and_interactions(self):
        # A gate score of 3 unlocks positives only when its threshold is also lowered.
        v = np.repeat([[0.,0.,0.,100.]],2001,axis=0)
        result = g.effects(v)
        self.assertEqual(result["full"]["point"],100)
        self.assertEqual(result["interaction"]["point"],100)
        self.assertEqual(result["readout_mean"]["point"],50)
        self.assertEqual(result["threshold_mean"]["point"],50)
        rng = np.random.default_rng(42)
        rates = rng.integers(100,size=(2001,4)).astype(float)
        rows = g.effects(rates)
        self.assertEqual(rows["full"],rows["mean_sum"])
        self.assertEqual(rows["interaction"],g.p.interval(rates @ np.array([1.,-1.,-1.,1.])))

    def test_recalibration_can_cancel_either_direction(self):
        ids,data,comps = problem()
        for r in ids.values():
            sid = r["id"]
            if r["role"]=="A":
                data["fg"][sid] = fake("fg",1.,False)
                data["A192"][sid] = fake("A192",2.,True)
            data["b6_0"][sid] = data["A192"][sid]
        result,_,_,_ = evaluation((ids,data,comps))
        for rec in result["rows"]:
            if rec["reference"]=="fg":
                key = "canceled_loss" if rec["endpoint"]=="fpr" else "canceled_rescue"
                self.assertEqual(rec["recalibration"][key],rec["images"])
                self.assertEqual(rec["effects"]["full"]["point"],0)
                self.assertEqual(rec["effects"]["readout_first"]["point"],100)

    def test_paired_implementation_and_csv_recheck(self):
        args = problem(90,106,3,2,random=True)
        ids,data,comps = args
        result,_,_,_ = evaluation(args)
        # Derive the original paired.py input schema independently from synthetic predictions.
        # paired.predictions builds its internal map in the declared arm order.
        arms = list(data)
        design = dict(arms=arms,pairs=[[c["gate"],c[key]] for c in comps for key in ("low","high")])
        pred = {a:{sid:(x.value.score,x.value.branch,1,1,1) if ids[sid]["role"]=="A" else x.value.score
                   for sid,x in d.items()} for a,d in data.items()}
        base,_ = g.p.quality(ids,pred,design,io.StringIO())
        table = []
        for rec in base["pairs"]:
            if rec["dataset"]=="equal":
                continue
            row = {k:rec[k] for k in ("dataset","candidate","reference")}
            for ep in g.m.ENDPOINTS:
                for prefix,group in (("",rec),("fixed_",rec["fixed_threshold"])):
                    for name,value in group[ep].items():
                        row[prefix+ep+"_"+name] = str(value) if name=="valid" else format(value,".7g")
                for name in ("rescued","lost","n"):
                    row[ep+"_"+name] = str(rec["transitions"][ep][name])
                row[ep+"_changed_groups"] = str(rec["guard"][ep]["changed_groups"])
            table.append(row)
        self.assertEqual(g.check_pairs(result["rows"],table),24)
        table[0]["fixed_recall_hi"] = "bad"
        with self.assertRaises(ValueError):
            g.check_pairs(result["rows"],table)

    def test_sparse(self):
        args = problem()
        for r in args[0].values():
            r["tiny"] = False
        summary,_,_,_ = evaluation(args)
        for row in summary["rows"]:
            if row["endpoint"]=="tiny_recall":
                self.assertEqual(row["images"],0)
                self.assertEqual(row["effects"]["full"]["valid"],0)
                self.assertIsNone(row["cells"]["rg"]["point"])

    def test_validated_load_and_sha(self):
        ids, data, specs = problem(2,2)
        def make(sid,arm):
            r = ids[sid]
            a = data[arm][sid].value
            idx = list(range(192)) if a.branch=="L" else list(range(1,193))
            return dict(id=sid,arm=arm,role=r["role"],sha256=r["sha256"],k=192,n=576,
                        selected=idx,order=idx,score=a.score,yes=a.score,no=0,branch=a.branch,
                        action=a.action,grid=[24,24],text_rows=37,hit=None,defect=None,
                        **{k:"a"*64 for k in g.m.HASHES})
        with tempfile.TemporaryDirectory() as tmp:
            r01, g06 = Path(tmp)/"a",Path(tmp)/"b"
            r01.write_text("".join(json.dumps(make(sid,a))+"\n" for sid in ids for a in ("fg","A192")))
            rows = [make(sid,"b6_0") for sid in ids]
            def read():
                g06.write_text("".join(json.dumps(x)+"\n" for x in rows))
                return g.load(ids,dict(R01=[r01],G06=[g06]),specs)
            checked,audit = read()
            self.assertEqual(checked["b6_0"]["A0"].row_sha,hashlib.sha256(json.dumps(rows[0]).encode()).hexdigest())
            self.assertEqual(audit["verified"],len(ids))
            rows[0]["yes"] += 1
            rows[0]["score"] += 1
            with self.assertRaisesRegex(ValueError,"same-set"):
                read()

    @unittest.skipUnless(os.environ.get("CROSS_STRESS")=="1","optional full scale synthetic study")
    def test_scale(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with (folder/"patterns.csv").open("w") as f,(folder/"cases.jsonl").open("w") as a:
                result,detail = g.analyze(*problem(2381,9840,27,6,random=True),f,a)
            self.assertEqual(len(result["rows"]),72)
            self.assertEqual(len(detail["rows"]),972)
            g.p.write(folder/"summary.json",result)
            g.p.write(folder/"details.json",detail)
            self.assertLess(sum(f.stat().st_size for f in folder.iterdir()),150_000_000)


if __name__=="__main__":
    unittest.main()
