"""CPU-only checks for J1 factorization, threshold isolation and readout identity."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from e002 import inc_cross as j, inc_cross_check as audit, inc_cross_stats as stats


class CrossTests(unittest.TestCase):
    def test_pure_factors_and_interaction(self):
        x = stats.factorial(dict(zip(("11","12","21","22"),(0,2,5,7))))
        self.assertEqual((x["selection"],x["reading"],x["joint"],x["compatibility"]),(5,2,7,0))
        z = stats.factorial({"11":3,"12":1,"21":1,"22":3})
        self.assertEqual((z["selection"],z["reading"],z["joint"],z["compatibility"]),(0,0,0,2))
        y = stats.factorial({"11":-4,"12":3,"21":1,"22":0})
        self.assertEqual(y["selection"]+y["reading"],y["joint"])

    def test_coordinates_for_both_budgets(self):
        for n,edge in ((16,33),(64,36)):
            _,pos = audit.positions(torch.arange(24)*24,n,56+24+n)
            self.assertEqual(pos[:,0,14+n].tolist(),[15,edge,edge])
            self.assertEqual(pos[:,0,15+n].tolist(),[39]*3)
            self.assertEqual(pos[:,0,40+n].tolist(),[41,64,41])
            self.assertEqual(pos[:,0,-1].tolist(),[103]*3)

    def test_crossed_groups(self):
        def inp(s):
            return (s,s+1,s+2,s+3,dict(ref_mode="pool",query_mode="late24",
                     reference={"source":"pool"},reference_stats=s,ref_anchors=s+1,query_cells=s+3))
        r,ri,v,vi,sel = j.combine(inp(1),inp(10))
        self.assertEqual((r,ri,v,vi),(10,11,3,4))
        self.assertEqual((sel["ref_anchors"],sel["reference_stats"],sel["query_cells"]),(11,10,4))
        a = inp(1)
        a[-1]["reference"]["source"]="query"
        with self.assertRaises(ValueError):
            j.combine(a,inp(1))

    def test_holdout_and_transport(self):
        cases = [dict(batch=batch,product=product,arms={c:dict(n=i+k,v=4) for k,c in enumerate(j.CELLS)})
                 for batch,offset in (("a",0),("b",40)) for i,product in ((offset,"foo"),(offset+1,"bar"))]
        cuts = stats.calibrate(cases,{"foo":{10:4,5:5},"bar":{10:2,5:5}})
        self.assertEqual(cuts["a/foo"]["thresholds"]["22"]["own10"],2)
        self.assertEqual(cuts["a/foo"]["thresholds"]["22"]["fixed11_10"],1)
        self.assertEqual(cuts["b/foo"]["thresholds"]["11"]["own5"],41)
        self.assertEqual(cases[0]["arms"]["22"]["hit_parent_10"],0)
        self.assertEqual(cases[0]["arms"]["22"]["fp_fixed11_10"],0)

    def test_binary_and_three_question_contributions(self):
        pairs = [dict(pair_id=str(i),product=str(i),batch="expand_1",
                      normal=dict(view_id=f"n{i}"),visible=dict(view_id=f"v{i}")) for i in range(2)]
        rows,parent = {},{}
        for i in range(2):
            for t in ("n","v"):
                for cell in j.CELLS:
                    correct = cell[0]=="2"
                    pred = "Yes" if correct==(t=="v") else "No"
                    rows["b",cell,f"{t}{i}::binary"] = dict(m=1 if pred=="Yes" else -1,library=0,
                          tie=False,correct=correct,cells=list(range(24)),strict=pred,period=pred,**{"first-token":pred})
                for sup in j.SUPPORTS:
                    for k in ("type","location"):
                        if i==1 and t=="v" and k=="location":
                            continue
                        parent[sup,"b",f"{t}{i}::{k}"] = dict(correct=sup=="R2",invalid=False,state="none")
        cases = stats.make_cases(pairs,"b",rows,parent)
        stats.calibrate(cases,{})
        summary = stats.summary(cases)
        z = summary["choice"]["V"]["three_correct_count_change"]
        self.assertEqual((z["selection"],z["reading"],z["choice"],z["total"],z["n"]),(.5,0,.5,1,1))
        self.assertEqual(summary["choice"]["N"]["all_three"]["n"],2)
        self.assertEqual(summary["transitions"]["joint"]["V_correct"]["up"],2)
        self.assertEqual(summary["arms"]["11"]["fp"],2)
        self.assertEqual(summary["arms"]["22"]["fp"],0)
        self.assertEqual(stats.clusters(cases)["hit"]["selection"]["macro"],1)

    def test_cache_identity_and_negative_zero(self):
        sample = SimpleNamespace(manifest_sha256="m",support_rows={s:{"image_sha256":"rgb"} for s in j.SUPPORTS})
        pair = {"support":{s:s for s in j.SUPPORTS}}
        item = {"image_sha256":"x","view_id":"y"}
        data = [dict(view_id="y",manifest="m",image="x",pixels_sha256="p",support=s,support_view_id=s,
                     ref_z="f",taps=j.native.TAPS,z=torch.zeros((576,3584),dtype=torch.bfloat16)) for s in j.SUPPORTS]
        def check():
            with patch.object(j,"cache_file",return_value="file"),patch.object(j,"digest",return_value="digest"), \
                    patch.object(torch,"load",side_effect=data):
                j.cache_data(sample,pair,item,"cpu")
        check()
        data[1]["z"][0,0] = -0.
        self.assertTrue(torch.equal(data[0]["z"],data[1]["z"]))
        with self.assertRaisesRegex(ValueError,"different query"):
            check()
