from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from lt import reference_format_audit as audit
from lt.host import slot_info
from lt.learn import inputs, question_record
from lt.routes import Routes


class FormatAuditTest(unittest.TestCase):
    def setUp(self):
        gen = torch.Generator().manual_seed(42)
        def sample():
            return dict(hw=(16,16),z=torch.randn(256,22,generator=gen).bfloat16(),
                        h16=torch.randn(256,4,19,generator=gen).bfloat16())
        self.pair = Routes(sample(),[sample()])
        self.c = dict(action="eval", slots=[0], ref_k=[16], adapter="m512")
        self.row = dict(support_view_ids=["A"], view_id="q", image_sha256="p", support_sha256s=["s"],
                        object_id="q", group_id="q")
        self.z = self.pair.refs[0]["z"]

    def test_real_operator_layout(self):
        locks = defaultdict(dict)
        def cache(_,vid,sha):
            return self.z if vid=="A" else self.pair.q["z"]
        audit.reference.cache_clear()
        audit.query_digest.cache_clear()
        with patch.object(audit.rs,"cached",side_effect=cache):
            for route,shape in audit.SHAPES.items():
                slots = slot_info(inputs(self.pair,route,64,self.c))
                t = dict(route=route,slots=slots)
                audit.layout("fake",self.row,t,"m512",shape,False,locks)
                if route=="format_wide_repeat_1":
                    slots[0]["idx"][8] += 1
                    with self.assertRaisesRegex(ValueError,"anchors"):
                        audit.layout("fake",self.row,t,"m512",shape,False,locks)
        self.assertEqual(len(locks["ordered"]),4)
        self.assertEqual(len(locks["query"]),2)

    def test_repeated_positions(self):
        pos = {}
        for kind in audit.KINDS:
            slot,_ = audit.rebuild(self.z,kind,1)
            pos[kind] = audit.rs.position(([5,9],15),slot+[dict(idx=list(range(64)))])
        self.assertEqual(pos["tile"],pos["fine"])
        self.assertNotEqual(pos["tile"][0],pos["repeat"][0])
        self.assertEqual(pos["tile"][1],pos["repeat"][1])

    def test_support_not_number_of_slots(self):
        route="format_wide_tile_2"
        slots=inputs(self.pair,route,64,self.c)
        tok=SimpleNamespace(decode=lambda x,**kw:"A")
        host=SimpleNamespace(text=SimpleNamespace(tok=tok))
        q=dict(question_id="x", target=0, option_ids={"A":"No","B":"Yes"},letters=["A","B"],prompt="p")
        self.row["questions"]={"vis":q}
        p=question_record(host,Path("d"),self.c,self.row,"vis",q,route,slots,2,[2.,1.],120,1)
        def validate(item):
            audit.check_prediction(item,self.row,"vis","m512",route,"d",dict(id=1,slots=slot_info(slots)),
                                   120,2,False,tok,99)
        validate(p)
        for change in (dict(support_view_ids=["A","A"]),dict(kr=[8,8]),dict(slot_kr=[16])):
            with self.assertRaises(ValueError):
                validate(dict(p,**change))

    def test_replay_distinguishes_logit_change(self):
        a=dict(first=9,scores=[2.,1.],position="a",query_start=3,length=99)
        b=dict(a,scores=[3.,1.])
        r=audit.difference({"x":a},{"x":b},"replay")
        self.assertEqual((r["first_changes"],r["logit_changes"]),(0,1))
        with self.assertRaisesRegex(ValueError,"position"):
            audit.difference({"x":a},{"x":b},"split")
        c=dict(a,position="b",query_start=20,length=107)
        d=audit.difference({"x":a},{"x":c},"split")
        self.assertEqual((d["length_delta"],d["query_position_delta"]),(8,17))

    def test_contrasts(self):
        self.assertEqual(len(list(audit.contrasts("m512"))),12)
        self.assertEqual(len(list(audit.contrasts("e1_map"))),11)
        self.assertTrue(all(x[1][1]==x[2][1] for x in audit.contrasts("m512") if x[0]!="split"))


if __name__=="__main__":
    unittest.main()
