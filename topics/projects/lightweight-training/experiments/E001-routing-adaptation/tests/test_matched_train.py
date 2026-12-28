"""J2 CPU checks. Source restricted to the frozen train-only 1536 stream."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from lt.data import load_rows
from lt.matched_train import FIELDS, KINDS, NAME, build, grouped_pairs, serialize, summary
from lt.score_io import load_manifest


EXPECTED = "bd095af6457b287b9d9c438800ef870d078ba6ff3ef3ec21cecd454fb444b8f8"


class Matched(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = Path(os.environ["LT_ROOT"])/"manifests/tune_plus_1536.jsonl"
        cls.rows, cls.counts = build(cls.source)

    def test_source_and_determinism(self):
        self.assertEqual(sha256(serialize(self.rows)).hexdigest(), EXPECTED)
        self.assertEqual(build(self.source), (self.rows, self.counts))
        parents = {r["group_id"]:r for r in load_rows(self.source)}
        for r in self.rows:
            parent = parents[r["group_id"]]
            for k,v in parent.items():
                if k not in ("questions", "version"):
                    self.assertEqual(r[k],v)
            self.assertEqual(tuple(r["questions"]),FIELDS)
            for f,q in r["questions"].items():
                p = parent["questions"][f]
                self.assertEqual(q["parent_question_id"],p["question_id"])
                self.assertEqual(q["semantic_answer"], p["semantic_answer"])
                self.assertEqual(set(q["option_ids"].values()),set(p["option_ids"].values()))
                for i in (0,-1):
                    self.assertEqual(q["prompt"].splitlines()[i],p["prompt"].splitlines()[i])

    def test_batch_text_and_matching(self):
        report = summary(self.rows,self.counts)
        self.assertEqual(report["product_cameras"],120)
        self.assertEqual(report["stats"]["all"]["visibility"],dict(normal=96,visible=192,invisible=96))
        for kind in KINDS:
            self.assertEqual(set(report["stats"][kind]["products"].values()), {2})
            pairs = [(a,b) for a,b in grouped_pairs(self.rows) if a["pair_kind"]==kind]
            if kind!="VV":
                self.assertEqual(sum(a["visibility"][0].upper()==kind[0] for a,_ in pairs),24)
        for i in range(0,384,8):
            rows = self.rows[i:i+8]
            self.assertEqual(Counter(r["pair_kind"] for r in rows),{k:2 for k in KINDS})
            for f in FIELDS:
                self.assertEqual(len({r["questions"][f]["prompt"] for r in rows}),1)
            positive = [r for r in rows if r["visibility"]=="visible"]
            self.assertEqual(len(positive),4)
            for f in ("code","loc"):
                self.assertGreaterEqual(len({r[f] for r in positive}),2)
        for a,b in grouped_pairs(self.rows):
            for f in FIELDS:
                differ = a["questions"][f]["answer"]!=b["questions"][f]["answer"]
                self.assertEqual(differ, a["pair_kind"] in ("VI","VN") or
                                 (a["pair_kind"]=="VV" and f!="vis"))

    def test_reject_drift(self):
        for field,value in (("pair_side",0), ("role","design"), ("support_view_ids",["new"]),
                            ("image_sha256",self.rows[0]["image_sha256"])):
            altered = self.rows.copy()
            altered[1] = dict(altered[1],**{field:value})
            with self.assertRaises(ValueError):
                grouped_pairs(altered)
        altered = self.rows.copy()
        altered[0] = deepcopy(altered[0])
        altered[0]["questions"]["vis"]["prompt"] += " changed"
        with self.assertRaises(ValueError):
            grouped_pairs(altered)
        with self.assertRaises(ValueError):
            grouped_pairs(self.rows[:-2])

    def test_worker_route_cpu(self):
        # Exercise worker.main through train dispatch, never initialize a device or model.
        from lt import learn, worker
        class Stop(Exception):
            pass
        def train(host, rows, config, out, now):
            self.assertEqual(rows,self.rows)
            order = learn.stream(rows,config)
            self.assertEqual(len(order),384)
            for r,item in zip(rows,order,strict=True):
                self.assertEqual(item["qids"],[r["questions"][f]["question_id"] for f in FIELDS])
                self.assertEqual(item["supports"],r["support_view_ids"][:1])
            raise Stop
        with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as directory:
            out = Path(directory)
            path = out/NAME
            path.write_bytes(serialize(self.rows))
            self.assertEqual(load_rows(path),self.rows)
            _,qs,meta = load_manifest(path,FIELDS,[])
            self.assertEqual((len(qs),meta["groups"]),(1152,384))
            config = dict(action="train",seed=42,manifests={str(path):EXPECTED},side=448,taps=[16],
                          fields=list(FIELDS), slots=[0],routes=["wide"],k=64,ref_k=[16],
                          start=0,stop=None,stride=1,soft_limit=1200)
            (out/"config.json").write_text(json.dumps(config))
            with (patch.object(sys,"argv",["worker",str(out)]), patch.object(worker,"Host"),
                  patch.object(worker,"seed_all"), patch.object(worker,"disk"),
                  patch.object(worker.torch,"use_deterministic_algorithms"),
                  patch.object(learn,"train",side_effect=train), self.assertRaises(Stop)):
                worker.main()


if __name__ == "__main__":
    unittest.main()
