"""Small synthetic checks for single-branch diagnostics, without a run registry."""
import copy
import unittest
from unittest.mock import patch

import one_side as mod


PAIR = [("new","ref")]


def sample(sid="u", role="A", label=0):
    item = dict(id=sid,sha256="abc",role=role,dataset="demo",product="p",label=label,tiny=bool(label))
    if label:
        item["target"] = [[0,192],[2,2]]
    return item


def reading(item, value, branch="L", first=0):
    order = list(range(first, first+192))
    hit = len(set(order) & {0,192}) if item["label"] else None
    row = dict(item, order=order,selected=order,k=192,hit=hit,defect=2 if item["label"] else None,
               coverage=hit/2 if item["label"] else None, visual_hash="vis",branch=branch,action="synthetic",signals={"s":1},
               maps_sha="m",yes=value,no=0,score=value,position_hash=str(first))
    return mod.parse(row, item, 192)


class OneSide(unittest.TestCase):
    def test_configuration(self):
        base = dict(name="S26",program="paired.py",decision="records/R26.md",
                    pred=["G18","R26"],samples=["A","calibration"])
        with patch.object(mod.st,"get",return_value=base):
            cfg = mod.config("S26","D26h",PAIR,"H")
            self.assertEqual(cfg["parents"],["S26","G18","R26"])
            self.assertEqual(cfg["pairs"],[["new","ref"]])
            with self.assertRaises(ValueError):
                mod.config("S26","D26h",PAIR,"other")

    def test_strict_unchanged_threshold_only(self):
        item = sample()
        x = reading(item, 2)
        c = mod.compare(item, x, x, 2, 1, "H")
        self.assertEqual((c["rescued"],c["lost"],c["fixed_alarm_flip"]), (True,False,False))
        self.assertTrue(c["same_score_flip"] and c["threshold_rescued"] and c["tie_flip"])
        for change in ("order","position","logits","gate","branch"):
            q = copy.deepcopy(x)
            if change == "order":
                q.value.order = q.value.order[::-1]
            elif change == "position":
                q.value.position = "mismatch"
            elif change == "logits":
                q.logits = (3,1)
            elif change == "branch":
                q.value.branch = "H"
            else:
                q.gate = ("new", [])
            with self.subTest(change=change), self.assertRaises(ValueError):
                mod.compare(item, q, x, 2, 1, "H")
        with self.assertRaises(ValueError):
            mod.compare(item, reading(item,2,first=1), x, 2, 1, "H")

    def test_mask_replacement_and_cancellation(self):
        item = sample(label=1)
        ref, new = reading(item,1), reading(item,2,first=1)
        c = mod.compare(item,new,ref,2,1,"L")
        self.assertTrue(c["mask_change"] and not c["hit_count_change"] and not c["coverage_change"])
        self.assertEqual((c["mask_added"],c["mask_removed"]),(1,1))
        self.assertTrue(c["fixed_rescued"] and c["threshold_canceled"] and c["threshold_lost"])
        self.assertFalse(c["rescued"] or c["lost"])

    def test_shared_cut_and_tied_tail(self):
        ids, obs = {}, {}
        for i in range(20):
            sid = str(i)
            item = ids[sid] = sample(sid,"calibration")
            obs[sid,"ref"] = reading(item,i,"H")
            obs[sid,"new"] = reading(item,min(18,i),"H",first=1)
        ids["u"] = sample()
        for a in ("new","ref"):
            obs["u",a] = reading(ids["u"],18)
        p = dict(dataset="demo",product="p",calibration=20,
                 thresholds={a:dict(point=18) for a in ("new","ref")})
        cuts = mod.impact.thresholds(ids,dict(products=[p]),{k:o.value for k,o in obs.items()},["new","ref"])
        pooled, by = mod.aggregate(ids,obs,PAIR,cuts,"H")
        tail, = mod.tails([p],by,PAIR,cuts)
        self.assertEqual((tail["rank"],tail["ref_slack"],tail["slack"]),(19,0,1))
        self.assertEqual((tail["H_ref_equal"],tail["H_equal"],tail["H_rescued"]),(1,2,1))
        exported = list(mod.export(pooled,PAIR,"H"))
        self.assertEqual(len(exported),8)
        self.assertEqual(sum(r["images"] for r in exported),21)
        self.assertTrue(all(r["mean_score_delta"] is None for r in exported if not r["images"]))
        p["thresholds"]["new"]["point"] = 19
        with self.assertRaises(AssertionError):
            mod.impact.thresholds(ids,dict(products=[p]),{k:o.value for k,o in obs.items()},["new"])

    def test_endpoint_directions_and_missing_tiny(self):
        ids = {"u":sample()}
        obs = {("u","ref"):reading(ids["u"],2), ("u","new"):reading(ids["u"],1,first=1)}
        pooled, by = mod.aggregate(ids,obs,PAIR,{("demo/p",a):1 for a in ("new","ref")},"L")
        result = dict(dataset="demo",candidate="new",reference="ref",
                      tiny_recall=dict(point=None),recall=dict(point=None),fpr=dict(point=-100))
        result["fixed_threshold"] = {k:dict(result[k]) for k in mod.ENDPOINTS}
        result["transitions"] = {k:dict(n=int(k=="fpr"),rescued=int(k=="fpr"),lost=0) for k in mod.ENDPOINTS}
        obj = dict(pairs=[result])
        self.assertEqual(mod.verify(pooled,obj,PAIR),3)
        self.assertEqual(mod.verify(by,obj,PAIR,("p",)),3)
        result["transitions"]["fpr"]["lost"]=1
        with self.assertRaises(ValueError):
            mod.verify(pooled,obj,PAIR)


if __name__ == "__main__":
    unittest.main()
