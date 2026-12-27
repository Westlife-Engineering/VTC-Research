"""CPU synthetic C11 checks. Nothing is loaded from a registered study."""
import csv
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

import tail_match as t
from tail_match import cross, m, p


def sample(n=30, nc=51, products=3, missing=False):
    ids = {}
    data = {name:{} for name in (t.GATE,t.LF,t.UB)}
    rng = np.random.default_rng(402)
    for j in range(products):
        for role, count in (("A",n),("calibration",nc)):
            for i in range(count):
                sid = f"{role}-{j}-{i}"
                label = int(role=="A" and i%3!=1)
                ids[sid] = dict(id=sid, dataset="VisA" if j%2==0 else "MVTec", product=str(j),
                    group_id=f"{role}-{j}-{i//2}", role=role, label=label, tiny=bool(label and i%2),
                    sha256="a"*64,image=sid)
                for a,offset in ((t.LF,0),(t.UB,1)):
                    score = float(rng.integers(-4,7) + 3*label + offset)
                    v = m.Value(score,"L" if a==t.LF else "H",a,(),())
                    data[a][sid] = cross.Reading(v,str(offset)*64,"e"*64)
                high = (i%3==0) if role=="A" else (not missing and i%5==0)
                data[t.GATE][sid] = data[t.UB if high else t.LF][sid]
    return ids,data


def scalar(real, alt, weights, cut):
    x, y = np.repeat(real,weights), np.sort(np.repeat(alt,weights))
    n, target = len(x), int((x>cut).sum())
    if not n:
        return (0,0,0,0,cut,cut)
    attainable = {int((y>value).sum()):value for value in sorted(set(y))}
    attainable[n] = -np.inf
    lo = max(x for x in attainable if x<=target)
    hi = min(x for x in attainable if x>=target)
    return n,target,lo,hi,attainable[lo],attainable[hi]


def run(ids, data):
    cases = io.StringIO()
    summary,details = t.analyze(ids,data,cases)
    json.dumps((summary,details),allow_nan=False)
    return summary,details,[json.loads(row) for row in cases.getvalue().splitlines()]


def paired_csv(ids,data):
    pred = {arm:{i:(v.value.score,v.value.branch,1,1,1) if ids[i]["role"]=="A" else v.value.score
                 for i,v in part.items()} for arm,part in data.items()}
    design = dict(arms=list(data),pairs=[[t.GATE,k] for k in (t.LF,t.UB)])
    actual,_ = p.quality(ids,pred,design,io.StringIO())
    table = []
    for r in actual["pairs"]:
        if r["dataset"]=="equal":
            continue
        row = {k:r[k] for k in ("dataset","candidate","reference")}
        for ep in m.ENDPOINTS:
            for prefix,source in (("",r),("fixed_",r["fixed_threshold"])):
                for field,val in source[ep].items():
                    row[prefix+ep+"_"+field] = str(val) if field=="valid" else format(val,".7g")
            for field in ("rescued","lost","n"):
                row[ep+"_"+field] = r["transitions"][ep][field]
            row[ep+"_changed_groups"] = r["guard"][ep]["changed_groups"]
        table.append(row)
    return table


class TailTests(unittest.TestCase):
    def test_rank_boundaries_ties_and_absent_scores(self):
        real = np.array([4.,2.,0.,0.,0.])
        alt = np.array([1.,1.,3.,3.,9.])
        w = np.array([[1,1,1,1,1],[1,1,0,0,0],[0,0,0,1,1],[0,0,0,0,0],
                      [1,0,0,0,1],[1,0,1,1,0]])
        gate = np.array([1.,1.,1.,8.,1.,1.])
        result = t.tail_cuts(real,alt,w,gate)
        np.testing.assert_array_equal(result["m"], [2,2,0,0,1,1])
        np.testing.assert_array_equal(result["lo"], [1,2,0,0,1,0])
        np.testing.assert_array_equal(result["hi"], [3,2,0,0,1,2])
        np.testing.assert_array_equal(result["cut_lo"], [3,-np.inf,9,8,1,3])
        np.testing.assert_array_equal(result["cut_hi"], [1,-np.inf,9,8,1,1])
        self.assertEqual(t.marker(result["cut_lo"][1]), "-inf")

    def test_scalar_enumeration(self):
        rng = np.random.default_rng(404)
        for size in (0,1,2,7,101):
            gate = rng.integers(-5,6,200)
            real, candidate = rng.integers(-4,5,(2,size))
            w = rng.integers(0,4,(200,size))
            result = t.tail_cuts(real,candidate,w,gate)
            expected = [scalar(real,candidate,row,cut) for row,cut in zip(w,gate)]
            np.testing.assert_array_equal(np.column_stack(list(result.values())), expected)
        with self.assertRaises(ValueError):
            t.tail_cuts(real,candidate,-w,gate)

    def test_shared_draws_and_cross_check(self):
        ids,data = sample()
        summary,detail,cases = run(ids,data)
        prior,_ = cross.analyze(ids,data,t.SPECS,io.StringIO(),io.StringIO())
        self.assertEqual(t.verify_cross(summary,prior),12)
        self.assertEqual(cross.check_pairs(summary["rows"],paired_csv(ids,data)),12)
        prior["rows"][0]["alarms"]["gg"] += 1
        with self.assertRaisesRegex(ValueError,"C08"):
            t.verify_cross(summary,prior)
        self.assertEqual(len(cases), 2*90)
        self.assertEqual(len(detail["thresholds"]), 6)
        for r in summary["rows"]:
            self.assertEqual(r["deltas"]["gg_minus_rr"],r["effects"]["full"])
            self.assertEqual(r["cells"]["tail_lo"]["valid"],2000)
            self.assertLessEqual(r["alarms"]["tail_lo"],r["alarms"]["tail_hi"])
            sizes = dict(tiny_recall=("tiny",),recall=("tiny","other"),fpr=("normal",))[r["endpoint"]]
            group = [x for x in cases if x["dataset"]==r["dataset"] and x["size"] in sizes
                     and x["reference"]==r["reference"]]
            for i in (4,5):
                for dest,key in (("0","lost"),("1","rescued")):
                    if r["endpoint"]=="fpr":
                        key = "rescued" if key=="lost" else "lost"
                    hit = lambda j: {x["id"] for x in group if x["bitmap"][j]==dest!=x["bitmap"][0]}
                    first, second = hit(3),hit(i)
                    obs = r["overlap"][t.CELLS[i]][key]
                    self.assertEqual([obs[k]["point"] for k in ("both","gate_only","replacement_only")],
                                     [len(first & second),len(first-second),len(second-first)])
        for x in cases:
            if not x["replaced"]:
                self.assertEqual(len(set(x["bitmap"][3:])),1)
            self.assertEqual(x["replaced"],x["branch"]==t.REPLACE[x["reference"]])

    def test_no_branch_and_zero_denominator(self):
        ids,data = sample(missing=True,products=1)
        for x in ids.values():
            x["tiny"] = False
        summary,details,cases = run(ids,data)
        row = next(x for x in details["thresholds"] if x["reference"]==t.LF)
        self.assertTrue(row["missing"])
        self.assertEqual(row["missing_draws"],p.REPS)
        for x in cases:
            if x["reference"]==t.LF and x["replaced"]:
                self.assertTrue(x["unsupported"])
                self.assertEqual(x["bitmap"][4:6],x["bitmap"][2]*2)
                self.assertEqual(x["bitmap"][6:],"01")
        for x in summary["rows"]:
            if x["endpoint"]=="tiny_recall":
                self.assertEqual(x["deltas"]["gg_minus_tail_lo"]["valid"],0)
            if x["reference"]==t.LF:
                self.assertEqual(x["alarms"]["bound_hi"]-x["alarms"]["bound_lo"],
                                 x["support"]["missing"]["point"])

    def test_sparse_branch_recomputed_inside_each_draw(self):
        ids,data = sample(nc=21,products=1)
        for i in range(1,21):
            sid = f"calibration-0-{i}"
            data[t.GATE][sid] = data[t.LF][sid]
        _,details,_ = run(ids,data)
        rec = next(x for x in details["thresholds"] if x["reference"]==t.LF)
        self.assertFalse(rec["missing"])
        self.assertGreater(rec["missing_draws"],0)
        self.assertLess(rec["missing_draws"],2000)
        self.assertEqual(rec["branch_groups"],1)

    def test_every_draw_against_explicit_resampling(self):
        ids,data = sample(n=15,nc=23,products=1)
        summary,_,_ = run(ids,data)
        item = next(r for r in summary["rows"] if r["reference"]==t.LF and r["endpoint"]=="fpr")
        rng,cal_rng = map(np.random.default_rng,np.random.SeedSequence(42).spawn(2))
        rows,cal = ([ids[i] for i in sorted(ids) if ids[i]["role"]==role] for role in ("A","calibration"))
        def values(part,arm):
            return np.array([data[arm][r["id"]].value.score for r in part])
        def high(part):
            return np.array([data[t.GATE][r["id"]].value.branch=="H" for r in part])
        real,alt = values(cal,t.GATE),values(cal,t.LF)
        query = values(rows,t.LF)
        use,replace = high(cal),high(rows)
        normal = np.array([not r["label"] for r in rows])
        calls = []
        for w,wc in zip(p.weights(rows,rng)[0][:p.BASE],p.weights(cal,cal_rng)[0][:p.BASE],strict=True):
            sorted_real = np.sort(np.repeat(real,wc))
            cut = sorted_real[len(sorted_real)-len(sorted_real)//20-1]
            _,_,_,_,lo,hi = scalar(real[use],alt[use],wc[use],cut)
            calls.append([sum(w[normal & (query > np.where(replace,c,cut))])/sum(w[normal])
                          for c in (lo,hi)])
        for k,v in zip(("tail_lo","tail_hi"),np.array(calls).T,strict=True):
            self.assertEqual(item["cells"][k],p.interval(v*100))

    def test_main_with_fake_registry(self):
        ids,data = sample(products=2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for tag in ("R01","G06"):
                (root/tag).mkdir()
            for role in ("A","calibration"):
                (root/(role+".jsonl")).write_text("".join(json.dumps(r)+"\n" for r in ids.values()
                                                          if r["role"]==role))
            def prediction(sid, arm):
                value = data[arm][sid].value
                i = int(value.action==t.UB)
                idx = list(range(i,i+192))
                return dict(id=sid,arm=arm,role=ids[sid]["role"],sha256=ids[sid]["sha256"],k=192,n=576,
                            order=idx,selected=idx,score=value.score,yes=value.score,no=0,branch=value.branch,
                            action=value.action,grid=[24,24],text_rows=37,hit=None,defect=None,
                            **{k:"b"*64 for k in m.HASHES})
            for tag,arms in (("R01",(t.LF,t.UB)),("G06",(t.GATE,))):
                (root/tag/"predictions.jsonl").write_text("".join(json.dumps(prediction(i,a))+"\n"
                    for i in ids for a in arms))
            prior,_ = cross.analyze(ids,data,t.SPECS,io.StringIO(),io.StringIO())
            p.write(root/"C08.json",prior)
            table = paired_csv(ids,data)
            (root/t.S06).parent.mkdir(parents=True)
            with (root/t.S06).open("w") as f:
                writer = csv.DictWriter(f,fieldnames=table[0])
                writer.writeheader()
                writer.writerows(table)
            sha = lambda path:p.digest(path)["sha256"]
            manifest = lambda key:root/(key+".jsonl")
            samples = {k:sha(manifest(k)) for k in ("A","calibration")}
            receipts = {tag:tag+"-hash" for tag in ("R01","G06","C08")}
            def info(tag):
                src = dict(R01=dict(model=m.MODEL,size=672,k=192,backend="sdpa",dtype="BF16",tf32=False,
                                    readout="all; FP32 log_softmax Yes 9454 - No 2753"),
                           G06=dict(program="binary_gate.py"),C08=dict(program="gate_cross.py"))[tag]
                return (root/tag,dict(config=src,samples=samples,receipts=receipts),dict(receipt=receipts[tag]),
                        [root/tag/"predictions.jsonl"] if tag!="C08" else [])
            api = SimpleNamespace(info=info,sha=sha,E=root,check_stop=lambda:None,manifest=manifest,
                    get=lambda x:json.loads(Path(x).read_text()),path_for=lambda tag,name:root/"C08.json")
            for name in ("gate_cross.py","paired.py","match_gate.py"):
                (root/name).write_text("synthetic source")
            code = {k:sha(root/k) for k in ("gate_cross.py","paired.py","match_gate.py",t.S06)}
            cfg = dict(kind="analysis",program="tail_match.py",parents=list(receipts),pred=["R01","G06"],
                      samples=list(samples),comparisons=t.SPECS,outputs=list(t.OUTPUTS),seed=p.SEED)
            path = root/"study.json"
            p.write(path,dict(config=cfg,code=code,parents=list(receipts),receipts=receipts,
                              samples=samples,config_hash="fake"))
            t.main(path,api)
            out = root/"out"
            self.assertEqual(set(t.OUTPUTS),{x.name for x in out.iterdir()})
            audit = api.get(out/"audit.json")
            self.assertEqual(audit["checks"],{"S06":12,"C08":12})
            for x in audit["outputs"]:
                self.assertEqual(sha(x["path"]),x["sha256"])


if __name__=="__main__":
    unittest.main()
