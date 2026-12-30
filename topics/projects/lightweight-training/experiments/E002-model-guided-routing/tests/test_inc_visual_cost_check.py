"""CPU-only fixtures for S8. No model, image or run files are needed."""
from copy import deepcopy
from hashlib import sha256
import unittest
from unittest.mock import patch

import numpy as np

from e002 import inc_visual_cost_check as audit
from e002.config import YES, NO


def fixture():
    q = dict(pair_id="p",view_id="v",role="normal",product="part",kind="binary",
             camera="C2",truth_letter="No",truth_semantic="No",area_bin="normal",body="Defect?",
             question_id="v::binary",menu={},max_new_tokens=3)
    answer = dict(first_token=NO,ids=[NO,13],text="No.",decode_ok=True,steps=2,
                  bf16_tie=False,library_token=NO,stop="limit")
    cells = list(range(12))
    windows,pos = audit.crop.layout(cells)
    rows = {k:["r","ri","new" if k in ("sparse","support") else "base",pos["cells"]]
            for k in audit.pad.crop.ARMS}
    selection = dict(support_view_id="ref",ref_anchors=list(range(16)),query_cells=cells,
                     row_hashes=rows["original"],template_sha256="t",pos_sha256="positions")
    parent = dict(**q,answer=answer,support="R1",variant="base",arm=audit.pad.ROUTE,
                  scores={"Yes":-1.25,"No":-.25},margin=-1.,status="passed",selection=selection,
                  input=dict(rows_ref=16,rows_query=12,length=84),
                  body_sha256=sha256(q["body"].encode()).hexdigest())
    sparse = deepcopy(parent)
    sparse.update(test="inc-crop",mode="sparse")
    sparse["selection"]["row_hashes"] = rows["sparse"]
    sparse["answer"].update(first_token=YES,ids=[YES,13],text="Yes.",library_token=YES)
    sparse.update(scores={"Yes":-.25,"No":-1.25},margin=1.)
    tail = dict(cells=cells,windows=windows,n_windows=len(windows),padded=64*(12-len(windows)),
                hashes=dict(**pos,support_h31="h",sparse="new",support="new"))
    layout = dict(cells=cells,anchors=list(range(16)),rows=rows,tail=tail,same=audit.pad.origin(rows,{}))
    geometry = {k:dict(cells=cells[:4],score=.5,quadrant="upper-left") for k in audit.c.ORDER}
    item = dict(support="R1",view_id="v",support_view="ref",layouts={audit.pad.ROUTE:layout},
                geometry=geometry,ref={"h31":"h"})
    return item,parent,q,{("sparse","v::binary"):sparse}


def sequence(expected,s="R1",v="v"):
    result = []
    for b in range(3):
        for a in audit.worker.order(s,v,b):
            delta = (0,1,100)[b]
            visual = dict(stock=10,dense=11,support=8,sparse=7)[a]+delta
            result.append(dict(start=(len(result)+1)*200_000_000,vision=visual*1_000_000,
                               elapsed=(visual+10)*1_000_000,rep=b,arm=a,
                               response=deepcopy(expected["endpoints"][a])))
    return result


class Endpoints(unittest.TestCase):
    def test_resolve_reuse_and_replay(self):
        z,parent,q,rows = fixture()
        replay = deepcopy(parent)
        replay.update(test="inc-crop",mode="original")
        rows["original",q["question_id"]] = replay
        expected = audit.resolve(z,parent,q,rows,True)
        self.assertEqual(rows,{})
        self.assertEqual(expected["aliases"]["support"],"sparse")
        self.assertEqual(expected["endpoints"]["support"]["answer"]["text"],"Yes.")
        self.assertEqual(expected["endpoints"]["stock"],expected["endpoints"]["dense"])
        self.assertEqual(expected["endpoints"]["stock"]["answer"]["text"],"No.")

    def test_reject_changed_sources(self):
        for what in ("alias","row","position","template","support","replay"):
            z,parent,q,rows = fixture()
            d = z["layouts"][audit.pad.ROUTE]
            sel = rows["sparse","v::binary"]["selection"]
            if what=="alias":
                d["same"]["support"] = "original"
            if what=="row":
                d["rows"]["support"][2] = "different"
            if what=="position":
                sel["pos_sha256"] = "different"
            if what=="template":
                sel["template_sha256"] = "different"
            if what=="support":
                z["support_view"] = "different"
            with self.subTest(what=what), self.assertRaises((AssertionError,KeyError)):
                audit.resolve(z,parent,q,rows,what=="replay")

    def test_timed_order_content_and_boundaries(self):
        expected = audit.resolve(*fixture(),False)
        common = dict(support="R1",view="v",role="N")
        data = sequence(expected)
        self.assertEqual([x["arm"] for x in data[:4]],[x["arm"] for x in data[7:3:-1]])
        samples,timings,prev = audit.measurements(data,expected,common,0)
        self.assertEqual((len(samples),len(timings)),(4,12))
        self.assertEqual(samples[0]["vision"],11)
        self.assertEqual(samples[2]["elapsed_minus_stock"],-2)
        self.assertEqual(samples[0]["strict"],"invalid")
        self.assertEqual(samples[0]["period"],"No")
        self.assertEqual(prev,data[-1]["start"]+data[-1]["elapsed"])
        for what in ("clock","overlap","order","duplicate","answer","geometry","rows","position","warmup"):
            bad = deepcopy(data)
            x = bad[-1]
            if what=="clock":
                x["vision"] = x["elapsed"]
            if what=="overlap":
                x["start"] = bad[-2]["start"]+1
            if what=="order":
                bad[-2],bad[-1] = bad[-1],bad[-2]
            if what=="duplicate":
                x["rep"] = 1
            if what=="answer":
                x["response"]["answer"]["ids"][-1] += 1
            if what=="geometry":
                x["response"]["geometry"]["g16"]["score"] += 1e-9
            if what=="rows":
                x["response"]["rows"][0] = "other"
            if what=="position":
                x["response"]["positions"] = "other"
            if what=="warmup":
                bad.insert(0,deepcopy(bad[0]))
            with self.subTest(what=what), self.assertRaises(AssertionError):
                audit.measurements(bad,expected,common,0)

    def test_support_bank(self):
        hashes = {k:"sha-"+k for k in audit.SIZES}
        meta = dict(refs={"ref":dict(hashes=hashes,sizes=dict(audit.SIZES),ns=1,pixels="px")})
        req = [("p","normal","v","ref")]
        refs = {("R1","ref"):dict(pixels="px",hashes={k:x for k,x in hashes.items() if k!="h31"},
                                   bytes=sum(audit.SIZES.values())-audit.SIZES["h31"])}
        expected = {("R1","v"):dict(ref=dict(hashes))}
        audit.verify_refs(meta,"R1",req,refs,expected)
        hashes["h31"] = "wrong-normal"
        with self.assertRaises(AssertionError):
            audit.verify_refs(meta,"R1",req,refs,expected)

    def test_worker_ledger_and_warmups(self):
        views = ["v","n"]
        plan = dict(gpu="GPU-123",pid=120,torch="2.4.1+cu121",gpu_name="NVIDIA GeForce RTX 3090",
                    dtype="bfloat16",batch=1,backend="sdpa",arms=list(audit.ARMS),warm=8,repeats=3,
                    warmups=audit.warmups("R1",views),refs={"ref":dict(ns=100)})
        job = dict(uuid="GPU-123",gpu=0,pid=120,passed=True,seen=True,peak_mib=17000,samples=3,
                   code=0,reason=None,name="test")
        common = dict(host="gpu41",pid=120,support="R1",name="inc-visual-cost")
        start = dict(**common,event="start",gpus=["GPU-123"])
        raw = b"fixture"
        end = dict(**common,event="end",notes=dict(sha=audit.sha(raw)),status="passed",
                   peak_alloc_mib=16000,peak_reserved_mib=16700,
                   counts=dict(pairs=1,supports=1,warmups=32,queries=2,calls=24))
        def validate():
            return audit.check_worker(plan,job,[start,end],raw,"R1",["p"],views)
        self.assertEqual(validate()["calls"],24)
        for obj,key,value in ((plan,"warmups",plan["warmups"][::-1]),(plan,"backend","eager"),
                              (job,"pid",321),(start,"gpus",["GPU-456"]),(end["counts"],"calls",56)):
            with self.subTest(key=key), patch.dict(obj,{key:value}), self.assertRaises(AssertionError):
                validate()


class Statistics(unittest.TestCase):
    def test_grouped_estimates_and_matched_flips(self):
        expected = audit.resolve(*fixture(),False)
        cases,timings = [],[]
        for s in ("R1","R2"):
            for i in range(18):
                for role in ("V","N"):
                    v = str(i)+role
                    common = dict(support=s,view=v,pair_id=str(i),role=role,product=i,gpu=i%2,
                                  batch=1,windows=3)
                    x,y,_ = audit.measurements(sequence(expected,s,v),expected,common,0)
                    cases.extend(x)
                    timings.extend(y)
        result = audit.aggregate(cases,timings)
        self.assertTrue(all(z["timing_pass"] for z in result["decision"]))
        def select(name,**filters):
            row, = [z for z in result[name] if all(z[k]==value for k,value in filters.items())]
            return row
        ci = select("ci",support="both",arm="support",reference="stock",role="all",
                    boundary="vision",metric="mean")
        self.assertEqual(ci["n"],72)
        self.assertAlmostEqual(ci["ratio"],9/11)
        np.testing.assert_allclose([ci[k] for k in ("delta","lo","hi")],-2.)
        answers = select("answers",support="R1",arm="support",role="all")
        self.assertEqual((answers["rescued"],answers["lost"]),(18,18))
        third = select("repeats",support="R1",arm="support",axis="rep",level=2,boundary="elapsed")
        self.assertEqual(third["mean"],118.)
        cases[-1]["gpu"] = 9
        with self.assertRaises(AssertionError):
            audit.aggregate(cases,timings)

    def test_timing_thresholds_per_support(self):
        ci = [dict(support=s,boundary=b,metric="mean",arm="support",reference="stock",
                   role="all",ratio=.95,delta=-1. if b=="vision" else 0.,hi=-.001)
              for s in ("R1","R2") for b in ("vision","elapsed")]
        self.assertEqual([r["timing_pass"] for r in audit.decision(ci)],[1,1])
        for idx,k,v in ((2,"ratio",.950001),(2,"hi",0.),(3,"delta",.00001)):
            with self.subTest(k=k), patch.dict(ci[idx],{k:v}):
                self.assertEqual([r["timing_pass"] for r in audit.decision(ci)],[1,0])


if __name__ == "__main__":
    unittest.main()
