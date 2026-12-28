from collections import defaultdict
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from lt import vision_subset_audit as audit

z5 = audit.z5


class VisionSubsetAudit(unittest.TestCase):
    def test_registry(self):
        extra = audit.plans(audit.ONLY+audit.OMIT)
        self.assertEqual(extra,audit.subset.PLANS)
        self.assertEqual(extra["omit7_v"],("v",(15,23,31)))
        self.assertEqual(extra["only31_h"],("h",(31,)))
        orig = z5.vp.PLANS
        with self.assertRaisesRegex(ValueError,"prior plan"):
            with audit.registry(extra):
                self.assertEqual(z5.vp.cache_key("v","f"*64,"omit7_v")["blocks"],[15,23,31])
                with audit.registry(extra):
                    pass
        self.assertIs(z5.vp.PLANS,orig)
        self.assertNotIn("omit7_v",orig)
        with self.assertRaises(ValueError):
            audit.plans(["only8"])

    def test_direct_parentage(self):
        todo,records = {},{}
        for plan in ("global_h","global_v","only7_h"):
            cache = ("Z5" if plan.startswith("global") else "Z9")+"-cache-"+plan
            records[cache] = {"label":cache}
            for ad in z5.PARENTS:
                ident = "identity_"+ad
                todo[ad,"identity"] = Path(ident),{}
                records[ident] = {"label":ident}
                name = plan+"_"+ad
                parents = [cache]
                if plan=="only7_h":
                    parents.extend([ident,"Z5-cache-global_h","global_h_m512","global_h_e1_map"])
                todo[ad,plan] = Path(name),dict(parents=parents)
                records[name] = dict(label=name,parent_run_ids=parents)
        with patch.object(audit,"registration",side_effect=records.__getitem__), patch.object(audit,"prepared"):
            self.assertEqual(len(audit.provenance(todo,["only7_h"],[],{})),3)
            todo["m512","only7_h"][1]["parents"].remove("global_h_e1_map")
            with self.assertRaisesRegex(ValueError,"missing Z5"):
                audit.provenance(todo,["only7_h"],[],{})

    def test_contrasts(self):
        m = dict(identity=12,window=14,all=24,only7=13,only15=14,only23=15,only31=16)
        m["global"] = 22
        def diff(effect):
            a,b = audit.contrasts(m)[effect]
            return b-a
        self.assertEqual(diff("nonadditive"),0)
        self.assertEqual(diff("only31_minus_only7"),3)
        self.assertNotIn("add7",audit.contrasts(m))
        m.update(omit7=21,omit15=20,omit23=19,omit31=18)
        for i,j in enumerate(audit.BLOCKS,1):
            self.assertEqual(diff(f"only{j}"),i)
            self.assertEqual(diff(f"add{j}"),i)
            self.assertEqual(diff(f"context{j}"),0)
        m["global"] += 3
        self.assertEqual(diff("nonadditive"),3)
        self.assertEqual(diff("context7"),3)
        del m["omit7"]
        with self.assertRaisesRegex(ValueError,"partial"):
            audit.contrasts(m)

    def test_prefix(self):
        self.assertEqual(audit.prefix("omit15_h"),"only7_h")
        self.assertEqual(audit.prefix("omit7_v"),"only15_v")
        self.assertEqual(audit.prefix("omit23_h"),"global_h")
        self.assertEqual(audit.prefix("only23_v"),"identity")
        cache = [dict(view_id=1,plan=p,h16="same",z=p) for p in ("identity","only31_v")]
        locks = defaultdict(dict)
        values = {}
        for p in ("identity","only31_v"):
            for t in z5.ROUTES:
                locks["input"][1,p,t] = [[1],"digest","position"]
                locks["map"][1,p,t] = [0.5]
                for ad in z5.PARENTS:
                    values[ad,t,p] = {1:{"letter":"A"}}
        def run():
            return audit.verify_prefix(["only31_v"],[dict(view_id=1)],cache,locks,values)
        self.assertTrue(run()[0]["paired_routes"])
        values["m512",z5.FIXED,"only31_v"][1]["letter"] = "B"
        with self.assertRaisesRegex(ValueError,"disagreement"):
            run()
        locks["map"][1,"only31_v",z5.ACTIVE] = [0.4]
        with self.assertRaisesRegex(ValueError,"active input"):
            run()
        cache[0]["h16"] = "wrong"
        with self.assertRaisesRegex(ValueError,"pre-H16"):
            run()

    def test_direction_and_ties(self):
        modes = ("identity",*z5.MODES,*audit.ONLY,*audit.OMIT)
        rows = [dict(view_id=i,category=i//4,camera=i%2,visibility="visible",loc=q)
                for i,q in enumerate(z5.px.QUADS*2)]
        by = defaultdict(lambda:defaultdict(dict))
        for route in z5.ROUTES:
            for mode in modes:
                for axis in "hv":
                    p = mode if mode=="identity" else mode+"_"+axis
                    for r in rows:
                        y = r["loc"]
                        follow = mode in ("global","only7","omit15","omit23","omit31")
                        pred = z5.px.mirror(y,axis) if follow and route==z5.FIXED else y
                        tied = mode=="only7" and axis=="v"
                        scores = {k:float(k==pred or (tied and k==y)) for k in z5.px.QUADS}
                        by[route][p][r["view_id"]] = {"loc":dict(raw=pred,forced=pred,scores=scores,tied=tied)}
        result = list(audit.specificity(rows,by,modes,32,42,{}))
        def get(effect,metric="forced",basis="observed",route=z5.FIXED):
            record, = [r for r in result if (r["anchor"],r["effect"],r["metric"],r["basis"],r["route"])
                       == ("truth",effect,metric,basis,route)]
            self.assertEqual(record["lo"],record["hi"])
            return record["value"]
        self.assertEqual(get("only7"),1)
        self.assertEqual(get("only7","unique"),.5)
        self.assertEqual(get("only7",basis="within_product_null"),0)
        self.assertEqual(get("only7",basis="camera_excess"),.5)
        self.assertEqual(get("add7",route=z5.DIFF),-1)
        self.assertEqual(get("nonadditive"),0)
        self.assertEqual(get("context7"),0)

    def test_product_pairing(self):
        labels = ("identity","global","window","all",*audit.ONLY)
        mat = np.zeros((len(labels),4,1))
        mat[4,:,0] = [1,2,3,4]
        mat[5,:,0] = mat[4,:,0]+1
        est = list(audit.paired(labels,mat,["test"],["A","A","A","B"],50,1,{}))
        diff, = [r for r in est if r["effect"]=="only15_minus_only7"]
        self.assertEqual((diff["delta"],diff["lo"],diff["hi"],diff["products"]),(1,1,1,2))


if __name__=="__main__":
    unittest.main()
