"""CPU control tests and one archived B5 workpiece. Does not open B5c predictions."""
from collections import defaultdict
from copy import deepcopy
import gzip
import os
from pathlib import Path
import unittest

import numpy as np
import torch

from lt import remainder_audit as a
from lt.host import slot_info
from lt.learn import inputs
from lt.routes import Routes
from lt.routes_map_extract import load


def sample(q,r):
    pair = Routes(q,[r])
    arms = {}
    for name in ("wide","wide_partition",*a.routes("near").values(),*a.routes("second").values()):
        for ad in a.ADS:
            c = dict(ref_k=[16],feature="map" if ad=="e1_map" else None)
            slots = inputs(pair,name,70,c)
            if ad=="e1_map":
                slots[-1]["adapted"] = slots[-1]["z"]  # mock hash only, no Adapter run
            arms[ad,name,False]=(dict(slots=slot_info(slots),positions=[]),[])
    return arms


class TestRemainder(unittest.TestCase):
    def test_layout(self):
        torch.manual_seed(103)
        def one():
            return dict(hw=(16,16),z=torch.randn(256,64).bfloat16(),h16=torch.randn(256,4,32).bfloat16())
        q,r = one(),one()
        arms = sample(q,r)
        moved = a.audit_row(arms,q,r)
        self.assertEqual(len(moved),2)
        for m in moved:
            self.assertGreater(m["inversions"],0)
            self.assertGreaterEqual(m["common_sparse"],62)
        for key in ("idx","sources","feature_sha256","extra_sha256"):
            copy=deepcopy(arms)
            copy["e1_map","rest_near_value",False][0]["slots"][-1][key]=None
            with self.assertRaises((ValueError,TypeError)):
                a.audit_row(copy,q,r)

    def test_equal_and_permutation(self):
        d=[0.]*256
        x,y=[dict(zip(("idx","sources","peaks"),a.expected(d,[0,63],m))) for m in ("base","anchor")]
        self.assertEqual(a.rerank(x,y),dict(moved=0,changed_order=0,inversions=0))
        y["sources"][0],y["sources"][1]=y["sources"][1],y["sources"][0]
        self.assertEqual(a.rerank(x,y),dict(moved=2,changed_order=2,inversions=1))

    def test_factorial(self):
        grid={n:i for i,n in enumerate(a.routes("second").values())}
        self.assertEqual(a.factorial(grid,"second"),0)
        grid["rest_second_peak"]=7
        self.assertEqual(a.factorial(grid,"second"),4)

    def test_registered_B5(self):
        root=Path(os.environ["LT_ROOT"])
        row=a.load_panels(root/"manifests",["dev1"],1,[])["dev1"][0]
        tok=a.Tokenizer.from_file(str(a.TOKENIZER))
        q=load(row["view_id"],row["image_sha256"])[0]
        r=load(row["support_view_ids"][0],row["support_sha256s"][0])[0]
        arms=sample(q,r)
        a.audit_row(arms,q,r)
        for ad,run in a.old.RUNS.items():
            parent=root/"runs"/run
            a.old.receipt(parent,["score/summary.json"])
            for name in a.read(parent/"config.json")["parents"][:2]:
                d=root/"runs"/name
                a.old.receipt(d,["layouts.jsonl.gz","panel-dev1.jsonl"])
                c=a.read(d/"config.json")
                with gzip.open(d/"layouts.jsonl.gz") as t,(d/"panel-dev1.jsonl").open("rb") as p:
                    a.stream_row(row,0,d,c,True,t,p,tok,arms)
            for route in a.HISTORY:
                t,p=arms[ad,route,True]
                cpu=arms[ad,route,False][0]
                for u,v in zip(t["slots"],cpu["slots"],strict=True):
                    for key in ("idx","sources","feature_sha256"):
                        self.assertEqual(u[key],v[key])
                arms[ad,route,False]=deepcopy((t,p))
        stats,mismatch=defaultdict(lambda:defaultdict(int)),[]
        a.replay(row,arms,stats,mismatch)
        self.assertEqual(len(stats),18)
        self.assertFalse(mismatch)
        arms["m512","wide",False][1][0]["logits"][0]+=.125
        a.replay(row,arms,stats,mismatch)
        self.assertEqual(len(mismatch),1)
        self.assertEqual(stats["m512","wide","vis"]["first_changes"],0)
        value=a.observe(row,arms["m512","wide",True][1])
        self.assertIn("type_margin",value)
        self.assertIn("strict_both",value)

    def test_workpiece_bootstrap(self):
        names=["wide","wide_partition",*a.routes("near").values(),*a.routes("second").values()]
        rows=[]
        for dev in a.DEVS:
            for i,state in enumerate(("visible","visible","normal","normal","invisible","invisible")):
                row=dict(group_id=dev+str(i),visibility=state,mask_pixels=100)
                data={(ad,n):dict(margin=float(i),singles=int(i==0)) for ad in a.ADS for n in names}
                rows.append((dev,row,data))
        report=defaultdict(list)
        a.tables(rows,report,50,42)
        for name in ("paired","interaction"):
            self.assertTrue(all(x["delta"]==x["lo"]==x["hi"]==0 for x in report[name]))


if __name__=="__main__":
    unittest.main()
