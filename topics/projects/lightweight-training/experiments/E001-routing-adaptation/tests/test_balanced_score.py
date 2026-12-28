"""Synthetic balanced panels and layout/identity failures, CPU only."""
from collections import defaultdict
from copy import deepcopy
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

from lt.balanced_score import add_costs, ceilings, collect, decision, digest, question, tables, validate

if __package__:
    from .test_score import pick, predictions, view, write
else:
    from test_score import pick, predictions, view, write


def block(tag, count):
    rows = []
    for i, index in enumerate([0,1,2,3] if count==4 else [0,3]):
        p = view(f"{tag}-{i}p","visible",119)
        n = view(f"{tag}-{i}n","normal" if i%2==0 else "invisible",0)
        for r,m in ((p,n),(n,p)):
            q = question(r)
            q["prompt"] += tag
            r.update(block_id=tag, block_size=count*2, pair_id=f"{tag}-{i}", mate_view_id=m["view_id"],
                     code="no-visible-defect", loc="no-visible-defect")
        q = question(p)
        answer = q["letters"][index]
        q.update(answer=answer,target=index,semantic_answer=q["option_ids"][answer])
        p["code"],p["loc"] = q["semantic_answer"].split("@")
        n["support_view_ids"] = [["s","t"],["s","v"],["x","v"],["x","t"]][i]
        rows += [p,n]
    return rows


def responses(rows):
    records = {}
    for r in rows:
        p = predictions([r])[-1]
        p["option_order"] = list(question(r)["option_ids"].values())
        records[p["question_id"]] = p
    return records


class BalancedTest(unittest.TestCase):
    def setUp(self):
        self.rows = block("a",4) + block("b",2)
        self.pred = responses(self.rows)

    def test_matched_coverage_and_text_ceiling(self):
        matches = validate(list(reversed(self.rows)))
        result = list(ceilings(matches))
        def select(scope, match, target):
            return pick(result,scope=scope,match=match,target=target,side="prompt")
        self.assertEqual(select("all","all","all")["max_hits"],6)
        self.assertEqual(select("all","all","visible")["max_hits"],2)
        self.assertEqual(select("full","all","visible")["max_hits"],1)
        self.assertEqual(select("residual","all","loc")["max_hits"],1)
        self.assertEqual(select("full","same_first","all")["n"],4)
        self.assertEqual(select("full","same_both","all")["n"],2)

    def test_missing_or_broken_blocks(self):
        with self.assertRaisesRegex(ValueError, "incomplete block"):
            validate(self.rows[1:])
        self.rows[0]["mate_view_id"] = "wrong"
        with self.assertRaisesRegex(ValueError, "wrong mate"):
            validate(self.rows)
        self.rows[0]["loc"] = self.rows[2]["loc"]
        with self.assertRaisesRegex(ValueError, "unbalanced cells"):
            validate(self.rows)

    def test_block_resampling_and_direction(self):
        test = deepcopy(self.pred)
        for r in self.rows[:8]:
            p = test[question(r)["question_id"]]
            p["pred"] = " E"
        result = tables(self.rows,{"base":self.pred,"test":test},"base",500,42)
        row = pick(result["paired"],arm="test",scope="all",match="all",group="pair",metric="both_correct")
        self.assertEqual([row[k] for k in ("n","blocks","rescued","lost","lo","hi")],[6,2,0,4,-1,0])
        self.assertAlmostEqual(row["delta"],-4/6)
        row = pick(result["arm"],arm="test",scope="all",match="all",group="block",metric="balanced_accuracy")
        self.assertEqual(row["value"],.5)
        row = pick(result["arm"],arm="test",scope="full",match="all",group="visible",metric="forced")
        self.assertEqual((row["count"],row["lo"]),(4,None))
        row = pick(result["arm"],arm="test",scope="full",match="all",group="block",metric="three_forced")
        self.assertEqual(row["count"],1)

    def test_strict_token_and_forced_ties(self):
        r = self.rows[0]
        p = self.pred[question(r)["question_id"]]
        p.update(pred=" A",logits=[1,1,1,1,4])
        scores, _, margin = decision(r,p)
        self.assertTrue(scores["invalid"] and scores["tie"] and scores["forced"])
        self.assertEqual((margin,scores["tie_credit"]),(-3,.25))
        self.assertFalse(scores["alarm"] or scores["accuracy"])

    def test_missing_base(self):
        with self.assertRaisesRegex(ValueError,"missing baseline"):
            tables(self.rows,{"arm":self.pred},"missing",0,0)

    def test_worker_order_and_panel_projection(self):
        with TemporaryDirectory() as root, mock.patch("lt.balanced_score.model_lock") as model:
            d = Path(root)
            manifest = d/"bind_dev1.jsonl"
            write(manifest,self.rows)
            sha = digest(manifest)
            model.return_value = dict(model_revision="x",dataset_revision="x",side=448,precision="x",
                                      attention="x",template_sha256="x",weights="none")
            c = dict(action="eval",source_hash="synthetic",fields=["binding"],slots=[0],start=0,stop=None,stride=1,adapter="none",
                     manifests={str(manifest):sha},routes=["global"],panels=["bind_dev1"],side=448,ref_k=[16],k=49)
            (d/"config.json").write_text(json.dumps(c))
            (d/"request.json").write_text(json.dumps(dict(config_sha256=digest(d/"config.json"))))
            (d/"exit.json").write_text(json.dumps(dict(status="passed")))
            (d/"result.json").write_text(json.dumps(dict(processed=12,layouts=12,predictions=12,complete=True)))
            items = []
            with gzip.open(d/"layouts.jsonl.gz","wt") as stream:
                for i,r in enumerate(self.rows):
                    slots = [dict(idx=list(range(n)),feature_sha256="a"*64) for n in (16,49)]
                    stream.write(json.dumps(dict(slots=slots,positions=["sig"],id=i,
                                                 view_id=r["view_id"],route="global"))+"\n")
                    p = self.pred[question(r)["question_id"]]
                    items.append(dict(p,object_id=r["object_id"],run_id=d.name,layout_id=i,
                                      first_id=ord(p["pred"]),length=124,kextra=0))
            raw = write(d/"pred.jsonl",items)
            split = write(d/"panel-bind_dev1.jsonl",items)
            tok = mock.Mock()
            tok.decode.side_effect = lambda ids,**kw:chr(ids[0])
            def load():
                with mock.patch.dict("lt.balanced_score.LOCK",bind_dev1=sha), \
                     mock.patch("lt.balanced_score.positions",return_value=("sig",124)), \
                     mock.patch("lt.balanced_score.tokens"):
                    return collect(split,"bind_dev1",{"bind_dev1":self.rows},1,tok,defaultdict(dict),[],defaultdict(dict))
            self.assertEqual(load()["projection_sha256"],digest(raw))
            write(split,items[::-1])
            with self.assertRaisesRegex(ValueError, "projection drift"):
                load()
            write(raw,items[::-1])
            with self.assertRaisesRegex(ValueError, "request order"):
                load()
            items[3]["support_view_ids"] = ["wrong"]
            write(raw,items)
            with self.assertRaisesRegex(ValueError, "support_view_ids"):
                load()

    def test_full_reference_is_explicit_and_others_must_match(self):
        arms = {k:self.pred for k in ("m/wide", "m/global", "m/full")}
        scores = tables(self.rows,arms,"m/wide",0,1)
        lengths = {"m/wide":[16,64],"m/global":[16,64],"m/full":[16,256]}
        add_costs(scores,lengths)
        for r in scores["paired"]:
            if r["arm"]=="m/full":
                self.assertFalse(r["same_budget"])
                self.assertTrue(r["full_reference"])
                self.assertEqual((r["comparison"],r["total"],r["base_total"]),("unequal_budget_reference",272,80))
            else:
                self.assertTrue(r["same_budget"])
                self.assertEqual(r["comparison"],"matched")
        lengths["m/global"] = [16,16]
        with self.assertRaisesRegex(ValueError,"mixed budget"):
            add_costs(scores,lengths)
        lengths["m/global"] = [16,64]
        lengths["m/full"] = [32,256]
        with self.assertRaisesRegex(ValueError,"mixed reference"):
            add_costs(scores,lengths)
