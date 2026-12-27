"""D12 CPU tests. Build all images, trajectories and records in memory or scratch."""
import csv
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

import joint_diagnostics as d


def sample(i=0):
    role = "A" if i<3 else "calibration"
    return dict(id=str(i),dataset="sim",product="widget",group_id=f"{role}-{i//2}",role=role,
                label=int(i<2),tiny=i==0,sha256="a"*64,image=str(i))


def prediction(s, arm, order, counts=(191,0,0), first=1., last=.25):
    indices = sorted(order)
    score = float(sum(indices))
    hit = int(192 in indices) if s["label"] else None
    row = dict(id=s["id"],sha256=s["sha256"],role=s["role"],arm=arm,action=arm,
               k=192,grid=[24,24],n=576,text_rows=37,order=order,selected=indices,readout_arm=arm,
               yes=score,no=0.,score=score,hit=hit,defect=1 if s["label"] else None,coverage=hit,
               steps={d.BASE:0,d.FROZEN:2}.get(arm,192),x=None,branch="single",
               **{k:"d"*64 for k in d.m.HASHES})
    row["position_hash"] = hashlib.sha256(str(indices).encode()).hexdigest()
    if arm!=d.BASE:
        row.update(maps_sha="c"*64,gram_sha="f"*64,first_score=first,last_score=last,
                   nonincreasing=True,**dict(zip(d.LIMIT,counts)))
    return row


def toy(s, changed=True):
    order = list(range(192))
    base = prediction(s,d.BASE,order)
    merger = dict(base,arm="merger-only",maps_sha="c"*64)
    current = order[:-1]+[192] if changed else order
    varied = order.copy()
    varied[4],varied[5] = varied[5],varied[4]
    rows = {d.JOINT:prediction(s,d.JOINT,current,last=.2),
            d.FROZEN:prediction(s,d.FROZEN,order),
            d.DIVERSE:prediction(s,d.DIVERSE,varied,(190,0,1),last=1.3)}
    for row in rows.values():
        if row["selected"]==order:
            row["readout_arm"] = "@R01/A192"
    return base,merger,rows


def event(s,base,rows):
    return d.diagnose(s,d.Selection.parse(s,base),rows,{d.BASE:d.fingerprint(base)},"c"*64)


class Diagnostics(unittest.TestCase):
    def test_replacement_vs_order(self):
        s = sample()
        base,_,rows = toy(s)
        x = event(s,base,rows)
        self.assertEqual((x["set_mask"],x["order_mask"]),("011","010"))
        self.assertEqual(x["pairs"][0]["first_difference"],192)
        self.assertEqual(x["pairs"][0]["common"],191)
        self.assertEqual(x["pairs"][2]["first_difference"],5)
        self.assertEqual(x["pairs"][0]["hit_delta"],1)
        self.assertEqual(x["pairs"][0]["coverage_delta"],1)
        summary,patterns = d.summarize("sim","ALL","A","tiny",[x])
        self.assertEqual(summary[0]["a_lt_d_rate"],1)
        self.assertEqual(summary[0]["zero_gt_changed_set"],1)
        self.assertEqual(summary[0]["score_up"],1)
        self.assertEqual(summary[2]["same_set_reordered"],1)
        self.assertEqual(patterns["order_mask"],{"010":1})

    def test_invariants(self):
        s = sample()
        base,_,rows = toy(s)
        for arm,edit in ((d.JOINT,{"a_eq_d":1}), (d.JOINT,{"maps_sha":"b"*64}),
                         (d.JOINT,{"last_score":.5}), (d.DIVERSE,{"a_lt_d":0,"a_gt_d":191}),
                         (d.DIVERSE,{"scores":9,"yes":9,"score":9}),
                         (d.FROZEN,{"steps":192}), (d.JOINT,{"gram_sha":"0"*64}),
                         (d.JOINT,{"readout_arm":"@R01/A192"})):
            changed = deepcopy(rows)
            changed[arm].update(edit)
            with self.assertRaises(ValueError):
                event(s,base,changed)
        base,_,rows = toy(s,False)
        rows[d.JOINT]["order"] = rows[d.DIVERSE]["order"]
        with self.assertRaisesRegex(ValueError,"unclipped"):
            event(s,base,rows)
        for arm in (d.JOINT,d.FROZEN):
            rows[arm].update(a_lt_d=190,a_gt_d=1)
        event(s,base,rows)
        rows[d.JOINT]["order"] = base["order"]
        rows[d.JOINT].update(a_lt_d=191,a_gt_d=0)
        with self.assertRaisesRegex(ValueError,"count bound"):
            event(s,base,rows)

    def test_random_unit_grams_and_ties(self):
        # An independent implementation recomputes D against all selected features.
        s = sample()
        rng = np.random.default_rng(42)
        for scale in (.1,1,2,0):
            f = rng.normal(size=(576,12)).astype("f")
            f /= np.linalg.norm(f,axis=1,keepdims=True)
            D = 1-np.clip(f@f.T,-1.,1.)
            a = np.round(scale*rng.random(576),2).astype("f")
            order = np.argsort(-a,kind="stable")[:192].tolist()
            base = prediction(s,d.BASE,order)
            rows = {}
            for arm in d.ARMS:
                chosen = [order[0]]
                counters = [0,0,0]
                for _ in range(191):
                    dist = D[chosen[:1] if arm==d.FROZEN else chosen].min(0)
                    value = dist.copy() if arm==d.DIVERSE else np.minimum(a,dist)
                    value[chosen] = -np.inf
                    j = int(value.argmax())
                    chosen.append(j)
                    counters[0 if a[j]<dist[j] else 1 if a[j]==dist[j] else 2] += 1
                rows[arm] = prediction(s,arm,chosen,counters,float(a[order[0]]),float(value[j]))
            result = event(s,base,rows)
            self.assertGreaterEqual(result["pairs"][3]["prefix"],2)

    def test_fake_registered_entry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ids = [sample(i) for i in range(5)]
            read = lambda p:json.loads(Path(p).read_text())
            sha = lambda path:d.p.digest(path)["sha256"]
            manifest = lambda name:root/(name+".jsonl")
            arms = [d.BASE,"merger-only"]
            files = {}
            samples = {}
            for role in ("A","calibration"):
                path = manifest(role)
                path.write_text("".join(json.dumps(s)+"\n" for s in ids if s["role"]==role))
                samples[role] = sha(path)
            for tag in ("R01","R12"):
                folder = root/tag
                folder.mkdir()
                files[tag] = folder/"predictions.jsonl"
                with files[tag].open("w") as f:
                    for i,s in enumerate(ids):
                        base,merger,rows = toy(s,i%2==0)
                        for row in ([base,merger] if tag=="R01" else rows.values()):
                            f.write(json.dumps(row)+"\n")
            def info(tag):
                cfg = dict(model=d.m.MODEL,size=672,k=192,backend="sdpa",dtype="BF16",tf32=False,
                           audit=False,readout="all; FP32 log_softmax Yes 9454 - No 2753")
                if tag=="R01":
                    cfg.update(arms=arms,write_cache=True,cache_run=None)
                else:
                    cfg.update(extension="joint_router",arms=list(d.ARMS),check_arms=True,
                               cache_run="R01",reuse_index={"source":"R01"})
                return root/tag,dict(config=cfg,samples=samples),dict(receipt=tag),[files[tag]]
            api = SimpleNamespace(info=info,sha=sha,get=read,manifest=manifest,check_stop=lambda:None)
            cfg = dict(kind="analysis",program="joint_diagnostics.py",parents=list(files),pred=list(files),
                       samples=list(samples),outputs=list(d.OUTPUTS))
            path = root/"study.json"
            d.p.write(path,dict(config=cfg,samples=samples,parents=list(files),receipts={k:k for k in files},
                                config_hash="sim",code={}))
            d.main(path,api)
            out = root/"out"
            self.assertEqual({x.name for x in out.iterdir()},set(d.OUTPUTS))
            summary = read(out/"summary.json")
            self.assertEqual(len(summary["rows"]),5*len(d.PAIRS))
            self.assertEqual(summary["images"],5)
            with (out/"products.csv").open() as f:
                records = list(csv.DictReader(f))
            self.assertEqual(len(records),len(summary["rows"]))
            self.assertEqual(len((out/"cases.jsonl").read_text().splitlines()),5)
            audit = read(out/"audit.json")
            self.assertEqual(audit["verified_rows"],20)
            for item in audit["outputs"]:
                self.assertEqual(sha(item["path"]),item["sha256"])
            with files["R12"].open("a") as f:
                f.write(json.dumps(next(iter(rows.values())))+"\n")
            with self.assertRaises(ValueError):
                d.analyze({s["id"]:s for s in ids},{t:[path] for t,path in files.items()},
                          arms,io.StringIO(),io.StringIO())


if __name__=="__main__":
    unittest.main()
