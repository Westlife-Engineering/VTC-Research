from collections import defaultdict
from unittest import TestCase

import torch

from lt.control_score import reference_lock
from lt.learn import inputs
from lt.routes import Routes
from lt.support_cross import NAMES


class U2(TestCase):
    def test_exact_factorial(self):
        gen = torch.Generator().manual_seed(29)
        def data():
            return dict(hw=(16,16), z=torch.randn(256,17,generator=gen).bfloat16(),
                        h16=torch.randn(256,4,20,generator=gen).bfloat16())
        q,r = data(),data()
        pair = Routes(q,[r])
        cfg = dict(action="eval",ref_k=[16],feature="map")
        all_slots = {name:inputs(pair,name,16,cfg) for name in NAMES}
        for support,query in all_slots.values():
            self.assertEqual(support["idx"].tolist(),sorted(set(support["idx"].tolist())))
            for key in ("idx","z","extra"):
                self.assertTrue(torch.equal(all_slots["ref_pool"][1][key],query[key]))
        m,g = all_slots["ref_match"][0],all_slots["ref_grid"][0]
        self.assertFalse(torch.equal(m["idx"],g["idx"]))
        for name,src,dest in (("cross_match_grid",m,g),("cross_grid_match",g,m),
                              ("cross_match_shuffle",m,m)):
            slot = all_slots[name][0]
            x = torch.roll(src["z"],8,0) if name.endswith("shuffle") else src["z"]
            self.assertTrue(torch.equal(slot["z"],x))
            self.assertTrue(torch.equal(dest["idx"],slot["idx"]))
            self.assertTrue(torch.equal(x,r["z"][[s[0] for s in slot["sources"]]]))
            for k,action in ((64,"eval"),(16,"train")):
                with self.assertRaises(ValueError):
                    inputs(pair,name,k,dict(cfg,action=action))

    def test_query_locks_scope(self):
        locks=defaultdict(dict)
        a=dict(meta={"name":"ref_match"},idx=list(range(16)),feature_sha256="a")
        b=dict(a,feature_sha256="b")
        def validate(label,view,slot):
            reference_lock(locks,label,"ref",view,slot,1)
        for label in ("u2_map/ref_match","u2_map/ref_grid","legacy/ref_match"):
            validate(label,"v1",a)
            with self.assertRaises(ValueError):
                validate(label,"v1",b)
            if label=="u2_map/ref_match":
                validate(label,"v2",b)
            else:
                with self.assertRaises(ValueError):
                    validate(label,"v2",b)
        with self.assertRaises(ValueError):
            validate("u2_map/ref_ring","v1",a)
