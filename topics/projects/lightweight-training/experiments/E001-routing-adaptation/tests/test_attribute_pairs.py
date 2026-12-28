from collections import Counter
from copy import deepcopy
from itertools import combinations
import json
import os
from pathlib import Path
import unittest

from lt import attribute_pairs as ap


class Matching(unittest.TestCase):
    def test_endpoint_conflict(self):
        # The two edges share their first endpoint. The fourth image changes both attributes.
        src = [dict(visibility="visible",code=t,loc=l) for t,l in (("a",1),("b",1),("a",2),("c",3))]
        src += [dict(visibility=v) for v in ("normal","invisible")*2]
        result = ap.options(src,range(8),set(range(8)))
        self.assertEqual(result.keys(),{(0,0),(1,0),(0,1)})
        self.assertEqual(result[0,0][0],1)
        self.assertEqual(result[1,0][0],0)
        self.assertIsNone(ap.attribute(src[0],src[3]))

    def test_reserve(self):
        src = [dict(visibility="visible",code=t,loc=l) for t,l in (("a",1),("b",1),("c",2),("c",3))]
        src += [dict(visibility=v) for v in ("normal","invisible")*2]
        fresh = {2,3,4,5}
        opt = ap.options(src,range(8),fresh)
        self.assertEqual(opt[1,0][0],1)
        self.assertEqual(opt[0,1][0],0)
        self.assertTrue(fresh.isdisjoint(opt[1,0][1][0][1:]))
        self.assertEqual(len(opt[1,1][1]),2)
        self.assertNotIn((1,1),ap.options(src,range(7),fresh))


@unittest.skipUnless(os.environ.get("J4_TRAIN_TEST")=="1","requires locked training files")
class Draft(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(os.environ["LT_ROOT"])
        cls.src,cls.prior = ap.read_sources(root)
        out = ap.build(root)
        cls.rows = list(map(json.loads,out[ap.NAME].splitlines()))
        cls.diag = list(map(json.loads,out["diagnostic_indices.jsonl"].splitlines()))
        cls.report = json.loads(out["summary.json"])

    def test_capacity(self):
        import networkx as nx
        cap=0
        for c in {ap.cell(r) for r in self.src}:
            cell = [r for r in self.src if ap.cell(r)==c]
            edges = [(i,j) for i,j in combinations(range(len(cell)),2) if ap.attribute(cell[i],cell[j])]
            maximum = len(nx.max_weight_matching(nx.Graph(edges),maxcardinality=True))
            cap+=min(maximum,*(sum(r["visibility"]==k for r in cell) for k in ("normal","invisible")))
        self.assertEqual(self.report["capacity"],cap)
        self.assertEqual(cap,160)

    def test_batches(self):
        self.assertEqual(len(ap.grouped_quartets(self.rows)),96)
        for i in range(0,len(self.rows),8):
            batch=self.rows[i:i+8]
            self.assertEqual(Counter(r["visibility"] for r in batch),dict(visible=4,normal=2,invisible=2))
            self.assertEqual(len({r["category"] for r in batch}),2)
            for f in ap.FIELDS:
                self.assertEqual(len({r["questions"][f]["prompt"] for r in batch}),1)
        for f in ap.FIELDS:
            ids = [r["questions"][f]["option_ids"] for r in self.rows[::8]]
            for label in ids[0]:
                counts = Counter(m[label] for m in ids)
                self.assertEqual(len(counts),len(ids[0]))
                self.assertLessEqual(max(counts.values())-min(counts.values()),1)

    def test_independent_queries(self):
        avoid = {r["group_id"] for p in [*self.prior.values(),self.rows] for r in p}
        self.assertEqual(len(self.diag),49)
        reserved = [self.src[i]["group_id"] for d in self.diag for i in d["source_indices"]]
        self.assertEqual(len(set(reserved)),196)
        self.assertTrue(avoid.isdisjoint(reserved))

    def test_reject_drift(self):
        for k,v in (("version","v2"),("role","dev"),("support_view_ids",["unmatched"]),("pair_side",1)):
            items = deepcopy(self.rows[:1])+self.rows[1:]
            items[0][k] = v
            with self.assertRaises(ValueError):
                ap.grouped_quartets(items)
        items = deepcopy(self.rows[:1])+self.rows[1:]
        items[0]["questions"]["loc"]["prompt"]+=" "
        with self.assertRaises(ValueError):
            ap.grouped_quartets(items)


if __name__=="__main__":
    unittest.main()
