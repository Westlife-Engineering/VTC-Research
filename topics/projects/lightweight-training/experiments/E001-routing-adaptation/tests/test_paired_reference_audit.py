from collections import defaultdict
import unittest
from unittest.mock import patch

import numpy as np
import torch

from lt import paired_reference_audit as audit
from lt.host import slot_info
from lt.learn import inputs
from lt.routes import Routes


class ReferenceAudit(unittest.TestCase):
    def test_replay_real_operators_synthetic_inputs(self):
        generator = torch.Generator().manual_seed(314)
        def sample():
            return dict(hw=(16,16), z=torch.randn(256,20,generator=generator).bfloat16(),
                        h16=torch.randn(256,4,24,generator=generator).bfloat16())
        q, r = sample(), sample()
        row = dict(view_id="v", group_id="g", support_view_ids=["s"], image_sha256="q", support_sha256s=["r"])
        locks = defaultdict(dict)
        for k in (16,64):
            for route in audit.ROUTES:
                ref, query = slot_info(inputs(Routes(q, [r]), "ref_"+route, k,
                                                 dict(action="eval", ref_k=[16], feature="map")))
                locks["raw"][k,"v"] = query["idx"], query["feature_sha256"]
                locks["query"][k,"v","e1_map"] = query
                audit.stable(locks["ref"], ("v",route), ref, "reference")
        with patch("lt.routes_map_extract.load", side_effect=[(q, "q", "q"), (r, "r", "r")]):
            checks, _ = audit.replay({"dev1": [row]}, locks)
        self.assertEqual(len(checks),16)
        by = {s["route"]:s for s in checks if s["k"]==16}
        self.assertEqual(by["pool"]["source_cells"],256)
        self.assertEqual(by["aligned"]["query_anchor_overlap"],16)
        self.assertEqual(by["shuffle"]["query_source_overlap"],16)
        self.assertEqual(by["grid"]["anchor_bins"],16)
        self.assertEqual(by["blur"]["source_cells"],16*by["aligned"]["anchor_bins"])

    def test_cross_budget_protocol_and_drift(self):
        locks = defaultdict(dict)
        p = dict(arch="m512", k=16, ref_k=[16], weights="x")
        audit.lock_protocol(locks,"m512",16,p)
        audit.lock_protocol(locks,"m512",64,dict(p,k=64))
        self.assertEqual(p["k"],16)
        for changed in (p,dict(p,k=64,weights="y"),dict(p,k=64,ref_k=[8,8])):
            with self.assertRaises(ValueError):
                audit.lock_protocol(locks,"m512",64,changed)

    def test_blur_and_shuffle(self):
        ordered = list(reversed([16*i+j for i in range(4) for j in range(4)]))
        idx, donors = audit.expected("blur", ordered)
        self.assertEqual(len(set(map(tuple, donors))),1)
        self.assertEqual(audit.metrics(idx,donors,ordered)["source_area"],1/16)
        idx, donors = audit.expected("shuffle", ordered)
        self.assertEqual(donors[0],[idx[8]])
        offset,_ = audit.expected("offset",ordered)
        self.assertEqual(offset[0],136)

    def test_assignment_and_near_tie(self):
        scores = np.eye(16)
        scores[1,0] = 1.+1e-7
        meta = dict(ordered_support=list(range(16)), quality=[1.]*16, collisions=1)
        self.assertEqual(audit.assignment(scores,meta)["collisions"],1)
        scores[0,1] = 1.+1e-7
        self.assertEqual(audit.assignment(scores,meta)["cpu_diff"],1)
        scores[0,1] = 1.1
        with self.assertRaisesRegex(ValueError,"greedy"):
            audit.assignment(scores,meta)

    def test_replay_predictions(self):
        a = {"one":dict(question_id="one",first_id=1,logits=[1.,2.])}
        b = {"one":dict(question_id="one",first_id=1,logits=[1.,3.])}
        info = audit.comparison(a,b)
        self.assertEqual((info["first_changes"], info["logit_changes"], info["max_abs"]),(0,1,1.))
        b["one"]["question_id"] = "two"
        with self.assertRaisesRegex(ValueError,"identity"):
            audit.comparison(a,b)

    def test_subset_and_rescue(self):
        rows = [dict(visibility="visible", code=c, mask_pixels=4, group_id=i, category=f"cat{i}")
                for i,c in enumerate(("QS","CH","HS","PS"))]
        answers = {(16, "m512", s): {i: dict(loc=i==1 if s=="pool" else i==2) for i in range(4)}
                   for s in audit.ROUTES}
        found = list(audit.contrasts({"dev1":rows}, answers,20,0))
        p = next(r for r in found if r["subset"]=="surface_HS_CH" and r["route"]=="aligned")
        self.assertEqual((p["up"],p["down"],p["n"]),(1,1,2))
        self.assertTrue(all(r["n"]==1 and r["lo"] is None for r in found if r["subset"]=="code_QS"))
        self.assertNotIn("surface_HS_CH", list(audit.strata(rows[-1])))


if __name__ == "__main__":
    unittest.main()
