import copy
import json
import unittest

import torch

from lt.fused_reference import NAMES, accounting, inputs
from lt.routes import Routes, route


class FusedReferenceTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        def data():
            return dict(z=torch.randn(256,19,dtype=torch.bfloat16),
                        h16=torch.randn(256,4,7,dtype=torch.bfloat16),hw=(16,16))
        self.q,self.a,self.b=data(),data(),data()
        self.pair=Routes(self.q,[self.a,self.b])
        self.cfg=dict(slots=[0,1],ref_k=[8,8],action="eval")
        self.row=dict(group_id="Q",view_id="Q1",image_sha256="q",
                      support_group_ids=["A","B"],support_view_ids=["A1","B1"],support_sha256s=["a","b"])

    def arm(self,name):
        return inputs(self.pair,name,64,self.cfg)

    def test_all_arms_hold_query_and_donors(self):
        self.assertEqual(len(set(NAMES)),12)
        control=self.pair.route("wide",64)
        for name in NAMES:
            slots=self.arm(name)
            _,kind,count=name.split("_")
            query=slots[-1]
            self.assertTrue(torch.equal(control["idx"],query["idx"]))
            self.assertTrue(torch.equal(control["z"],query["z"]))
            self.assertEqual(control["sources"],query["sources"])
            costs=accounting(self.row,name,slots)
            json.dumps(costs)
            self.assertEqual(costs["kr"],[8,8])
            self.assertEqual(costs["physical_shot"],2)
            self.assertEqual(costs["slot_kr"],[16//int(count)]*int(count))
            self.assertEqual(costs["rendered_kr"],{"a":[16,0],"b":[0,16],"mean":[16,16]}.get(kind,[8,8]))
            self.assertEqual(costs["rendered_weight"],{"a":[16,0],"b":[0,16]}.get(kind,[8,8]))
            covered=[[],[]]
            for slot in slots[:-1]:
                self.assertEqual(slot["idx"].tolist(),[g[0] for g in slot["sources"]])
                for x,g,refs in zip(slot["z"],slot["sources"],slot["meta"]["donors"],strict=True):
                    values=[]
                    for j in refs:
                        covered[j].extend(g)
                        values.append(self.pair.refs[j]["z"][g].float().mean(0).bfloat16())
                    expected=torch.stack(values).float().mean(0).bfloat16()
                    self.assertTrue(torch.equal(x,expected))
            for j,ids in enumerate(covered):
                self.assertEqual(sorted(ids),list(range(256)) if costs["rendered_kr"][j] else [])

    def test_slot_split_preserves_order(self):
        for kind in ("ab","ba","mean","zipab","zipba"):
            single=self.arm("fused_"+kind+"_1")[0]
            two=self.arm("fused_"+kind+"_2")[:-1]
            for key in ("idx","z"):
                self.assertTrue(torch.equal(single[key],torch.cat([s[key] for s in two])))
            self.assertEqual(single["sources"],two[0]["sources"]+two[1]["sources"])
            self.assertEqual(single["meta"]["donors"],two[0]["meta"]["donors"]+two[1]["meta"]["donors"])
            self.assertEqual(len(single["idx"].unique()),16 if kind=="mean" else 8)

    def test_r2_layout_and_ba(self):
        for kind,refs in (("ab",[self.a,self.b]),("ba",[self.b,self.a])):
            actual=self.arm("fused_"+kind+"_2")
            legacy=[route("pool",r,[],8) for r in refs]+[Routes(self.q,refs).route("wide",64)]
            for old,new in zip(legacy,actual,strict=True):
                self.assertTrue(torch.equal(old["z"],new["z"]))
                self.assertTrue(torch.equal(old["idx"],new["idx"]))
                self.assertEqual(old["sources"],new["sources"])
            interleaved=self.arm("fused_zip"+kind+"_1")[0]
            for j in range(2):
                for key in ("idx","z"):
                    self.assertTrue(torch.equal(interleaved[key][j::2],legacy[j][key]))

    def test_mean_uses_rounded_fine_banks(self):
        expected=torch.stack([self.arm(k)[0]["z"] for k in ("fused_a_1","fused_b_1")]).float().mean(0).bfloat16()
        actual=self.arm("fused_mean_1")[0]["z"]
        self.assertTrue(torch.equal(actual,expected))
        other=Routes(self.q,[self.b,self.a])
        self.assertTrue(torch.equal(actual,inputs(other,"fused_mean_1",64,self.cfg)[0]["z"]))

    def test_bad_provenance_or_cfg(self):
        name="fused_ab_2"
        s=self.arm(name)
        for key in ("support_group_ids","support_view_ids","support_sha256s"):
            row=copy.deepcopy(self.row)
            row[key][1]=row[key][0]
            with self.assertRaises(ValueError):
                accounting(row,name,s)
        s[0]["meta"]["donors"][0]=[1]
        with self.assertRaises(ValueError):
            accounting(self.row,name,s)
        for changes in ({"slots":[0,0]},{"ref_k":[16]},{"action":"train"},{"feature":"xy"},{"spatial":"wide"}):
            with self.assertRaises(ValueError):
                inputs(self.pair,name,64,{**self.cfg,**changes})
        for badname in ("fused_a_2","fused_zz_1","wide"):
            with self.assertRaises(ValueError):
                self.arm(badname)
        with self.assertRaises(ValueError):
            inputs(Routes(self.q,[self.a,self.a]),name,64,self.cfg)


if __name__=="__main__":
    unittest.main()
