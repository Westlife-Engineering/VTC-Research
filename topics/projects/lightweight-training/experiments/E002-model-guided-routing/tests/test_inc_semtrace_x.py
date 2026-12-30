"""Optional local preflight over the sealed J8 sample, without replaying models."""
import csv
import os
from pathlib import Path
import unittest

from e002 import inc_semtrace as w, inc_semtrace_check as check
from e002.config import run_dir


@unittest.skipUnless("E002_RUN" in os.environ and
                     (Path(os.environ["E002_RUN"])/"summary/label-grid/audit.json").is_file(),
                     "requires the X parent J8 archive")
class Parent(unittest.TestCase):
    def test_every_j8_ss_record_and_path(self):
        root = run_dir()
        sample = w.Sample(root/"dataset")
        donors,questions,coords,proof = w.inputs(sample)
        with (root/"summary/label-grid/cases.csv").open() as f:
            source = {(r["model"],r["question_id"],r["menu"]):r for r in csv.DictReader(f) if r["arm"]=="SS"}
        self.assertEqual(len(source),2880)
        for model in check.MODELS:
            lm = check.tokenizer(model)
            old = w.parents(sample,model,questions,proof)
            for p in sample.pairs:
                pid,rid = p["pair_id"],p["support"]["R1"]
                for side,item in sample.sides(p):
                    view = item["view_id"]
                    qid = view+"::type"
                    data = coords[view+"::binary"]
                    endpoints = check.endpoints(model,lm,pid,rid,donors[pid],questions[qid],data,old)
                    hashes = dict(Z=old["DD","base",qid][0]["selection"]["row_hashes"][::2],
                                  H24=[data["choices"]["a"]["ref_h24"],data["query_h24"]])
                    w.check_source(hashes,model,old,qid,data)
                    for m,endpoint in endpoints.items():
                        src = source.pop((model,qid,m))
                        self.assertEqual(endpoint["locations"],
                            dict(query=list(range(81,105)),sep=105,stem=137,pred=192,token_ids=[151653,5267,198]))
                        self.assertEqual(endpoint["parent"]["path"],src["path"])
                        self.assertEqual(endpoint["parent"]["line"],int(src["line"]))
                        self.assertEqual(src["pair_id"],pid)
                        self.assertEqual(src["role"],side[0].upper())
                        self.assertEqual(src["truth"],endpoint["replay"]["truth_semantic"])
                        self.assertEqual(src["menu_pair_id"],donors[pid])
        self.assertFalse(source)


if __name__=="__main__":
    unittest.main()
