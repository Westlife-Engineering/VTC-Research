"""Synthetic CPU tests of semantic contrasts, constant denominators and paired gains."""
import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
import json

from lt import exposure_audit as ea


def sample(i, code="AK", loc="ul", state="visible", camera="C1"):
    row = dict(category="product", camera=camera, group_id=str(i), code=code, loc=loc,
               view_id="v"+str(i), visibility=state, mask_pixels=100 if state == "visible" else 0,
               questions={}, support_view_ids=["normal-"+camera])
    menus = dict(vis=["Yes", "No"], type=["AK", "HS", "PS", ea.NONE],
                 loc=["ul", "ur", "ll", ea.NONE], binding=["AK@ul", "HS@ur", "PS@ll", ea.NONE])
    for f, menu in menus.items():
        if i%2:
            menu.reverse()
        row["questions"][f] = dict(option_ids=dict(zip("ABCD",menu)), letters=list("ABCD"[:len(menu)]),
                                     question_id=f"{i}-{f}")
    return row


def predictions(rows, constant=False):
    arm = {}
    for r in rows:
        for f, q in r["questions"].items():
            value = ea.semantic(sample(0) if constant else r, f)
            if not constant and f != "vis" and r["visibility"] != "visible":
                value = ea.NONE
            pred = next(k for k, v in q["option_ids"].items() if v == value)
            arm[q["question_id"]] = dict(pred=pred, logits=[int(k == pred) for k in q["letters"]])
    return arm


def pick(table, **cond):
    item, = [r for r in table if all(r[k] == v for k,v in cond.items())]
    return item


class ExposureTests(unittest.TestCase):
    def setUp(self):
        self.rows = [sample(1), sample(2,"HS","ur"), sample(3,"PS","ll"),
                     sample(4,state="normal"), sample(5,state="invisible")]
        self.train = [sample(0)]*768 + [sample(1,"HS","ur")]*2304
        self.arms = {("base","wide"): predictions(self.rows, True), ("new","wide"): predictions(self.rows)}
        self.meta = [dict(name=name, route=r, kq=64, unique=n)
                     for (name,r),n in zip(self.arms,(768,3072))]

    def test_prior_ties_and_fallback(self):
        rows = self.rows + [sample(9,camera="C2")]
        P, seen = ea.prior(self.rows[:2], rows, "type")
        self.assertEqual(P.tolist(), ["AK"]*6)
        self.assertEqual(seen.tolist()[:3], [True, True, False])
        self.assertFalse(seen[-1])
        self.assertEqual(ea.prior([self.rows[1],self.rows[3]], rows, "vis")[0][0], "No")

    def test_shared_cohorts_and_rescues(self):
        data = ea.score(self.rows, self.train, self.arms, self.meta, [("scale","base","new")], 30, 42)
        def part(subset):
            return pick(data["paired"], field="loc", mode="first", subset=subset)
        self.assertEqual([part("seen_"+s)["n"] for s in ("warm","added","never")], [1,1,1])
        self.assertEqual([part("prior_"+s)["n"] for s in ("00","01","10","11")], [1,1,1,0])
        self.assertIsNone(part("prior_11")["delta"])
        self.assertEqual(part("all")["rescued"], 2)
        self.assertEqual(part("all")["lost"], 0)
        self.assertEqual(part("all")["retained"], 1)
        self.assertEqual(part("prior_00")["rescued"], 1)
        self.assertEqual(part("all")["delta"], 1-1/3)
        x = pick(data["prior"], field="loc", mode="first", name="base", prior="actual")
        y = pick(data["prior"], field="loc", mode="first", name="new", prior="actual")
        self.assertEqual((x["n"],x["seen"],y["n"],y["seen"]), (3,1,3,2))
        for name, n in (("base",0),("new",3)):
            p = pick(data["matched"], name=name, field="joint", mode="specific")
            self.assertEqual((p["pairs"],p["both"]),(3,n))

    def test_concrete_and_invalid(self):
        r = self.rows[0]
        arm = self.arms["base","wide"]
        arm["1-type"] = dict(pred="A",logits=[3,0,1,2])
        self.assertEqual(ea.answer(r, arm, "type","first"), ea.NONE)
        self.assertEqual(ea.answer(r, arm, "joint","specific"), "AK@ul")
        arm["1-type"]["pred"] = "?"
        self.assertEqual(ea.answer(r, arm, "type","first"), "?")

    def test_comparisons(self):
        keys = [*self.arms, ("new","full")]
        self.assertEqual(len(ea.pairs(keys,self.meta,[("ok","base","new")])),1)
        for bad in ([("bad","base","absent")], [("dup","base","new")]*2):
            with self.assertRaises(ValueError):
                ea.pairs(keys,self.meta,bad)
        self.meta[1]["kq"] = 16
        with self.assertRaisesRegex(ValueError,"budget"):
            ea.pairs(keys,self.meta,[("bad","base","new")])

    def test_stream_and_checkpoint(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            rows=[sample(i) for i in range(768)]
            routes=["global","div","pool"]
            stream=[dict(i=i,epoch=0,view_id=r["view_id"],k=64,route=routes[i%3],
                         supports=r["support_view_ids"],qids=[r["questions"][f]["question_id"] for f in ea.FIELDS[:3]])
                    for i,r in enumerate(rows)]
            cfg=dict(label="A1-m512",panels=["warm"],fields=list(ea.FIELDS[:3]),objects_per_step=8,
                     lr=.0001,routes=routes,k=64,manifests={str(root/"manifests/warm.jsonl"):ea.LOCKS["warm"]})
            ckpt=root/"step-00096.pt"
            ckpt.write_bytes(b"fake")
            (root/"stdout.log").write_text(json.dumps(dict(saved=ckpt.name,sha256=ea.digest(ckpt),model="ok")))
            (root/"config.json").write_text(json.dumps(cfg))
            def run(weights):
                file=root/"stream.json"
                file.write_text(json.dumps(stream))
                with patch.object(ea,"training",return_value=rows), patch.object(
                        ea,"passed",return_value=(cfg,dict(step=96,stream=ea.digest(file)))):
                    return ea.exposure(root,root,"a1",96,weights)
            self.assertEqual(run("ok")["unique"],768)
            with self.assertRaisesRegex(ValueError,"weights"):
                run("bad")
            stream[0]["route"]="wrong"
            with self.assertRaisesRegex(ValueError,"route"):
                run("ok")
