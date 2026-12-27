"""D104j synthetic checks. No manifests or model imports."""
from __future__ import annotations

import io
import json
import unittest
from unittest.mock import patch

import numpy as np
import paired
import partition_check
import partition_effects as pe


def vertical():
    a = np.arange(576).reshape(24,24)[1::3].ravel()
    return a,np.column_stack((a-24,a,a+24,np.full(len(a),-1)))


class TestPartition(unittest.TestCase):
    def test_discrete_mask(self):
        g = pe.target(dict(label=1,target=[[0,24],[1.25,2.5]]))
        anchors,members = vertical()
        d,ev = pe.geometry(g,anchors,members)
        self.assertEqual(ev,(1,2,2/3))
        self.assertEqual(d["clusters_3"],192)
        self.assertNotIn("sse",d)
        self.assertNotIn("split_share",d)
        self.assertEqual(d["singleton_share"],0)
        self.assertEqual(d["inverse_size_share"],1/3)
        self.assertEqual(d["_anchor"],2*d["_avg"])
        mask = pe.target(dict(label=1,target=[[0,24],[.25,.125]]))
        d,_ = pe.geometry(mask,anchors,members)
        self.assertEqual(d["_anchor"],d["_avg"])
        members[0,0] = 24
        with self.assertRaises(AssertionError):
            pe.geometry(g,anchors,members)
        for target in ([[1,1],[1,1]],[[0],[np.nan]],[[576],[1]],[[0],[0]]):
            with self.assertRaises(AssertionError):
                pe.target(dict(label=1,target=target))

    def test_plan(self):
        plans = partition_check.plans(np.zeros((144,6),np.float32),np.zeros(576,np.float32))
        mask = pe.target(dict(label=1,target=[list(range(576)),[1]*576]))
        for name,p in plans.items():
            d,ev = pe.geometry(mask,p.anchors,p.members,p.counts,p.loss)
            self.assertEqual(ev,(192,576,1/3))
            self.assertEqual(d["inverse_size_share"],1/3)
            self.assertEqual(d["singleton_share"],d["clusters_1"]/576)
            self.assertEqual(d["split_share"],(144-d["blocks_1"])/144)
            self.assertEqual(sum(k*d[f"blocks_{k}"] for k in range(1,5)),192)
            self.assertEqual(sum(k*d[f"clusters_{k}"] for k in range(1,5)),576)
            self.assertEqual(d["sse"],0)

    def test_cut_and_calls(self):
        for n in (1,19,20,21,39,40):
            x = np.arange(n,dtype=float)[:,None]
            self.assertEqual(pe.threshold(x)[0],n-n//20-1)
        with self.assertRaises(AssertionError):
            pe.threshold(np.array([[np.inf]]))
        # Same-score loss, canceled gain, true loss, true gain; ties at either cut.
        s = np.array([[1,1],[1,0],[0,2],[2,0]],float)
        cut = np.tile([1.,0.],(4,1))
        pos = np.zeros_like(s)
        active = np.tile([1,0],(4,1))
        def run(size):
            return pe.changes(dict(size=size),pe.MATCHED[0],s,cut,pos,active,np.arange(4),
                              None if size=="normal" else active)
        row,flags = run("tiny")
        self.assertEqual((row["cut_only"],row["canceled"],row["same_score_flip"]),(1,1,1))
        self.assertEqual((row["own_rescued"],row["own_lost"]),(1,2))
        self.assertEqual((row["fixed_rescued"],row["fixed_lost"]),(2,1))
        self.assertEqual(row["up_missed"],3)
        self.assertEqual(flags["up_lost_both"].tolist(),[False,False,True,False])
        row,_ = run("normal")
        self.assertEqual((row["own_rescued"],row["own_lost"]),(2,1))
        self.assertEqual(row["own_pp"],-25.)
        self.assertNotIn("proxy_up",row)
        active[1,0] = 0
        with self.assertRaises(AssertionError):
            run("normal")
        active[1,0],pos[0,0] = 1,1
        with self.assertRaises(AssertionError):
            run("normal")

    def test_interaction(self):
        # All possible score/threshold pairings on a three-level score grid.
        x = np.indices((3,)*8).reshape(8,-1).T
        s,c = x[:,:4],x[:,4:]
        values = pe.interactions(s,c)
        for key,cc in (("own",c),("matched",c[:,[0,1,0,1]]),("common",c[:,[0]*4])):
            calls = (s>cc).astype(int)
            expected = (calls[:,3]-calls[:,1])-(calls[:,2]-calls[:,0])
            np.testing.assert_array_equal(values[key],expected)
        np.testing.assert_array_equal(values["recalibration"],values["own"]-values["matched"])
        self.assertEqual(values["own"].min(),-2)
        self.assertEqual(values["own"].max(),2)

    def test_against_paired(self):
        data,ids,pred = [],{}, {a:{} for a in pe.NAMES}
        for p in ("p1","p2"):
            sizes = ["normal","normal","tiny","other"] if p=="p1" else ["normal","other"]
            for j,size in enumerate(["normal"]*20+sizes):
                sid = f"{p}-private-{j:02d}"
                role = "calibration" if j<20 else "A"
                item = dict(id=sid,group_id=sid,role=role,product=p,dataset="test",
                            label=int(size!="normal"),tiny=size=="tiny",target=[[0,24],[1,1]])
                ids[sid] = item
                geo,_ = pe.geometry(pe.target(item),*vertical())
                scores = [float(j+k%3 if j<20 else 18+k%3) for k in range(len(pe.NAMES))]
                if role=="A":
                    # Product removal turns a +1 pooled recall margin into a negative margin.
                    if p=="p1":
                        scores[0]+=1
                    else:
                        scores[1]+=1
                data.append(dict(id=sid,group=sid,dataset="test",product=p,role=role,size=size,
                                 positions=["pos"]*12,active=list(range(11)),scores=scores,layouts=[geo]*6))
                h,t = (1,2) if item["label"] else (None,None)
                for arm,value in zip(pe.NAMES,scores):
                    pred[arm][sid] = value if j<20 else (value,"x",h,t,None)
        # Only scoring point values are used. Keep the synthetic bootstrap short.
        with patch.object(paired,"REPS",4), patch.object(paired,"BASE",5):
            summary,details = paired.quality(ids,pred,pe.config(),io.StringIO())
        tables,cases = pe.summarize(data,summary,details)
        self.assertTrue(cases)
        self.assertIn("private",json.dumps(cases,allow_nan=False))
        self.assertNotIn("private",str(tables))
        self.assertEqual(len(tables["cuts"]),24)
        a,b = pe.MATCHED[0]
        rows = [r for r in tables["leave_product"] if r.get("candidate")==a and r["reference"]==b
                and r["removed"]=="p1"]
        by_size = {r["size"]:r for r in rows}
        self.assertEqual(by_size["anomaly"]["reversed"],1)
        self.assertIsNone(by_size["tiny"]["own_pp"])
        details["products"][0]["thresholds"][a]["point"] += .01
        with self.assertRaises(AssertionError):
            pe.summarize(data,summary,details)


if __name__ == "__main__":
    unittest.main()
