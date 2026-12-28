from unittest import TestCase
from unittest.mock import patch

import torch

from lt.frozen_policy import BASE, MODEL, read_policy
from lt.learn import inputs, stream
from lt.routes import Routes


class PolicyTest(TestCase):
    def setUp(self):
        gen = torch.Generator().manual_seed(74)
        def gen_data():
            return dict(hw=(16,16), z=torch.randn(256,31,generator=gen).bfloat16(),
                        h16=torch.randn(256,4,20,generator=gen).bfloat16())
        self.routes = Routes(gen_data(),[gen_data()])
        self.c = dict(parents=[BASE],ref_k=[16],slots=[0],action_sha256=MODEL,feature="map")

    def test_select_image(self):
        with patch("lt.frozen_policy.read_policy",return_value={}),patch("lt.action_score.choose_one") as choose:
            for arm in ("action_near","action_second"):
                choose.return_value=arm
                s=inputs(self.routes,"policy_image",70,self.c)
                t=inputs(self.routes,arm,70,self.c)
                self.assertEqual(len(choose.call_args.args),2)
                for a,b in zip(s,t,strict=True):
                    for f in ("idx","z","extra"):
                        if f in b:
                            self.assertTrue(torch.equal(a[f],b[f]))
                    self.assertEqual(a["sources"],b["sources"])
                self.assertEqual(s[-1]["meta"]["name"],arm)
                self.assertEqual(s[-1]["meta"]["action_sha256"],MODEL)

    def test_lock(self):
        for field,change in (("parents",[]),("ref_k",[64]),("action_sha256","bad"),("slots",[1])):
            with self.assertRaises(ValueError):
                inputs(self.routes,"policy_image",70,dict(self.c,**{field:change}))
        with self.assertRaises(ValueError):
            inputs(self.routes,"policy_image",64,self.c)
        rows=[dict(view_id="v",support_view_ids=["s"],questions={})]
        p=stream(rows,dict(self.c,k=70,routes=["policy_image"],fields=["vis"]))
        self.assertEqual(p[0]["action_sha256"],MODEL)
