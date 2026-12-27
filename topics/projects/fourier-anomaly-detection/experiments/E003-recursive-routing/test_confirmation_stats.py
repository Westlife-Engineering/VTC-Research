"""Synthetic full-precision summaries. No run/manifest or model imports."""
from copy import deepcopy
import json
import unittest

import confirmation_stats as cs


C,R,M,P,F,S,Z = "method","parent","merger-only","P61-160510","Full","static","resize"
KW = dict(candidate=C,parent=R,anchors=[F,P,M,S,Z,"AP192"],static=[S],resize=Z,scale_matched=True)
ARM = [C,R,M,P,F,S,"AP192",Z]


def ci(x,span=.2):
    return dict(point=x,lo=x-span,hi=x+span,valid=2000)


def fixture(split="B"):
    data = dict(split=split,seed=42,resamples=2000,quality=[],support=[],pairs=[],ratios=[],timing=[],
                design=dict(arms=ARM,timed_arms=ARM,pairs=[[C,a] for a in ARM[1:]]))
    hits = {a:(650,850,30) for a in ARM}
    hits[M] = (620,840,36)
    for ds in cs.DATA:
        data["support"].append(dict(dataset=ds,**{k:dict(images=1000,groups=999,step_pp=.1)
                                                     for k in cs.LIMITS}))
        for a in ARM:
            counts = dict(zip(cs.LIMITS,hits[a]))
            data["quality"].append(dict(dataset=ds,arm=a,numerator=counts,
                denominator=dict.fromkeys(counts,1000),**{k:ci(n/10) for k,n in counts.items()}))
        for ref in (R,M,P):
            row = dict(dataset=ds,candidate=C,reference=ref,transitions={},guard={})
            for k,x,y in zip(cs.LIMITS,hits[C],hits[ref]):
                point = (x-y)/10
                row[k] = ci(point)
                row["guard"][k] = dict(changed_groups=abs(x-y)+6,point_pass=True,ci_pass=True,
                                      flags=[],delete_min=point-.1,delete_max=point+.1)
                row["transitions"][k] = dict(n=1000,rescued=3+abs(x-y),lost=3)
            data["pairs"].append(row)
    for ref in (R,M,P):
        delta = {k:ci((x-y)/10) for k,x,y in zip(cs.LIMITS,hits[C],hits[ref])}
        data["pairs"].append(dict(dataset="equal",candidate=C,reference=ref,**delta))
    times = {C:90,R:89,M:88,P:120,F:100,S:92,Z:94,"AP192":110}
    for ds,n in (("VisA",100),("MVTec",100),("mixed",200)):
        for a,ms in times.items():
            data["timing"].append(dict(dataset=ds,arm=a,images=n,groups=n,observations=2*n,
                  p95_tail_groups=8,p50=ci(ms),p95=ci(ms+2),resident_bytes=120))
    for ref in (R,M,P,F):
        item = dict(dataset="mixed",candidate=C,reference=ref,delete_unstable=dict(p50=[],p95=[]))
        for key,z in (("p50",0),("p95",2)):
            item[key] = ci((times[C]+z)/(times[ref]+z),.01)
        if ref==F:
            item["p50"]["hi"] = .90
        data["ratios"].append(item)
    return data


def proof():
    parent = dict(branches=2,layers=3,parameters=5,resident_bytes=120)
    return dict(candidate=dict(parent,parameters=4),parent=parent,verified=True,removed=["one coefficient"])


def assess(data,**kwargs):
    return cs.assess(data,**{**KW,"structure":proof(),"parent_progress":"structure",**kwargs})


def find(table,**conditions):
    row, = [r for r in table if all(r.get(k)==v for k,v in conditions.items())]
    return row


class TestConfirmation(unittest.TestCase):
    def test_screen_vs_confirmation(self):
        d = fixture()
        result = assess(d)
        self.assertEqual(result["status"],"confirmed")
        self.assertEqual(len(result["checks"]),24)
        self.assertTrue(result["robust"])
        json.dumps(result,allow_nan=False)
        self.assertEqual(assess(d,parent_progress=None)["status"],"incomplete")
        self.assertEqual(assess(d,structure=None)["status"],"incomplete")
        self.assertEqual(assess(d,parent_progress="p50")["status"],"failed")
        self.assertEqual(assess(d,merger_progress="fpr")["status"],"failed")
        q = find(d["pairs"],reference=M,dataset="equal")
        q["tiny_recall"]["lo"] = 1.999
        r = assess(d)
        self.assertEqual(r["status"],"unconfirmed")
        self.assertTrue(r["point_pass"])
        self.assertFalse(r["conservative_pass"])
        d["split"] = "A"
        self.assertEqual(assess(d,parent_progress=None)["status"],"screen_pass")
        self.assertFalse(assess(d)["confirmed"])

    def test_deletion_equal_uses_one_side_at_a_time(self):
        d = fixture()
        for lib in cs.DATA:
            find(d["pairs"],reference=M,dataset=lib)["guard"]["tiny_recall"]["delete_min"] = 1.
        result = assess(d)
        r = find(result["progress"],role="merger",metric="tiny")
        self.assertEqual(r["delete_min"],2.)
        self.assertTrue(result["confirmed"])
        find(d["pairs"],reference=M,dataset="VisA")["guard"]["tiny_recall"]["delete_min"] = .9
        result = assess(d)
        self.assertEqual(result["status"],"unconfirmed")
        self.assertTrue(result["conservative_pass"])
        self.assertIn("delete_group_unstable",find(result["progress"],role="merger",metric="tiny")["flags"])

    def test_sparse_and_invalid(self):
        d = fixture()
        q = find(d["pairs"],reference=P,dataset="MVTec")
        q["transitions"]["tiny_recall"].update(rescued=1,lost=1)
        q["guard"]["tiny_recall"].update(changed_groups=1,flags=["few_changed_groups"])
        result = assess(d)
        row = find(result["checks"],reference=P,dataset="MVTec",metric="tiny_recall")
        self.assertEqual(row["warnings"],["few_changed_groups"])
        self.assertTrue(result["confirmed"])
        q["tiny_recall"].update(lo=0.,hi=0.)
        self.assertEqual(assess(d)["status"],"unconfirmed")
        q["tiny_recall"] = ci(0)
        q["tiny_recall"]["valid"] = 1999
        self.assertFalse(assess(d)["robust"])
        q["tiny_recall"] = ci(0)
        q["guard"]["tiny_recall"]["delete_min"] = -2.1
        self.assertEqual(assess(d)["status"],"unconfirmed")
        q["transitions"]["tiny_recall"]["rescued"] += 1
        with self.assertRaises(ValueError):
            assess(d)

    def test_time_and_dominance(self):
        d = fixture()
        t = find(d["ratios"],reference=F)
        t["delete_unstable"]["p50"] = [1.05]
        self.assertTrue(assess(d)["confirmed"])
        t["delete_unstable"]["p50"] = [.90]
        self.assertEqual(assess(d)["status"],"unconfirmed")
        t["delete_unstable"]["p50"] = []
        t["p50"]["hi"] = .91
        self.assertFalse(assess(d)["conservative_pass"])
        t["p50"]["hi"] = .90
        z = find(d["timing"],dataset="mixed",arm=Z)
        z.update(p50=ci(88.),p95=ci(91.))
        self.assertTrue(assess(d)["dominated"])
        self.assertTrue(assess(d,scale_matched=False)["confirmed"])
        z.update(p50=ci(82.))
        self.assertTrue(assess(d)["confirmed"])
        self.assertFalse(assess(d)["resize_matched"])
        anchor = find(d["timing"],dataset="mixed",arm=S)
        anchor.update(p50=ci(90.),p95=ci(92.))
        self.assertFalse(assess(d)["dominated"])
        anchor.update(p95=ci(91.))
        self.assertTrue(assess(d)["dominated"])

    def test_increases_block_structure(self):
        d = fixture()
        s = proof()
        s["candidate"]["layers"] = 4
        self.assertEqual(assess(d,structure=s)["status"],"failed")
        s["candidate"]["resident_bytes"] = 75
        with self.assertRaises(ValueError):
            assess(d,structure=s)
        d["pairs"].append(deepcopy(d["pairs"][0]))
        with self.assertRaises(ValueError):
            assess(d)

    def test_order_and_missing_data(self):
        d = fixture("A")
        a = assess(d)
        rows = [dict(a,candidate=z) for z in "abcdef"]
        rows[1]["worst_tiny_pp"] = .5
        rows[2]["mixed_p50_ms"] = 80.
        rows[5]["status"] = "failed"
        order = cs.ranking(rows,dict.fromkeys("abc",4)|dict(d=2,e=2))
        self.assertEqual(order,["b","c","d","e","a"])
        with self.assertRaises(ValueError):
            cs.ranking([assess(fixture())],{C:4})
        d["timing"].pop()
        self.assertEqual(assess(d)["status"],"incomplete")
        with self.assertRaises(cs.Missing):
            cs.ranking([assess(d)],{C:4})


if __name__=="__main__":
    unittest.main()
