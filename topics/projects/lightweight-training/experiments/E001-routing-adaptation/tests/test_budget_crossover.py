"""A5 protocol checks for the two exposure periods, including the true A2 prefix."""
import json
from collections import Counter
from pathlib import Path
import unittest

from lt import budget_crossover as bc
from lt.learn import stream
from lt.locks import ROOT, digest


class Crossover(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=Path(__file__).resolve().parents[1]/"configs/a5.json"
        spec=json.loads(p.read_text())
        cls.configs={j["crossover"]["policy"]:dict(**spec["common"],**j,ref_k=[16],
                      slots=[0],taps=[16],seed=42,side=448,start=0,stride=1,stop=None,
                      manifests={bc.PANEL:bc.LOCK}) for j in spec["jobs"]}
        cls.rows=[dict(group_id=f"g{i}",view_id=f"v{i}",role="train",support_view_ids=["s"],
                       visibility=("normal","invisible","visible","visible")[i%4],
                       questions={t:dict(question_id=f"{i}-{t}") for t in ("vis","type","loc")})
                  for i in range(1536)]

    def common_checks(self,rows):
        self.assertEqual(set(self.configs),set(bc.SCHEDULES))
        runs={k:stream(rows,c) for k,c in self.configs.items()}
        base=runs["ll"]
        for k,s in runs.items():
            self.assertEqual(len(s),3072)
            for before,after in zip(base,s,strict=True):
                self.assertEqual(before,dict(after,k=16))
            if k not in ("ll","hh"):
                self.assertEqual(Counter(t["k"] for t in s),{16:1536,64:1536})
            if k[0] in "ab":
                for i in range(0,len(s),8):
                    for b in (16,64):
                        self.assertEqual(Counter(rows[t["i"]]["visibility"] for t in s[i:i+8] if t["k"]==b),
                                         dict(normal=1,invisible=1,visible=2))
            self.assertTrue(all((t["k"]==u["k"])==(k[0]==k[1])
                                for t,u in zip(s[:1536],s[1536:],strict=True)))
        for x,y in ("ab","lh"):
            self.assertEqual(runs[x+x][:1536],runs[x+y][:1536])
            self.assertEqual(runs[x+x][1536:],runs[y+x][1536:])
            for a,b in ((x+x,y+y),(x+y,y+x)):
                self.assertTrue(all(i["k"]+j["k"]==80 for i,j in zip(runs[a],runs[b],strict=True)))

    def test_factorial(self):
        self.common_checks(self.rows)

    def test_prevent_scope_changes(self):
        rows=self.rows
        c=self.configs["ab"]
        for change in (dict(epochs=1),dict(budgets=[16]),dict(arch="m128"),dict(init="x"),
                       dict(label="A5-bb"),dict(manifests={"x":"wrong"})):
            with self.assertRaises(ValueError):
                stream(rows,dict(c,**change))
        for invalid in (dict(visibility="invisible"),dict(group_id="g1"),dict(role="design")):
            with self.assertRaises(ValueError):
                stream([dict(rows[0],**invalid)]+rows[1:],c)

    @unittest.skipUnless((ROOT/"manifests"/(bc.PANEL+".jsonl")).is_file(),"local A2 evidence")
    def test_frozen_prefix(self):
        from lt.data import load_rows
        from lt.records import labels,read
        p=ROOT/"manifests"/(bc.PANEL+".jsonl")
        self.assertEqual(digest(p),bc.LOCK)
        self.assertTrue((ROOT/"manifests/a2_stratified_3072.jsonl").read_bytes().startswith(p.read_bytes()))
        rows=load_rows(p)
        self.common_checks(rows)
        for tag,l in (("ll","A2-wide16"),("hh","A2-wide")):
            raw=read(labels(l)[0]/"stream.json")
            self.assertEqual(raw[:1536],stream(rows,self.configs[tag])[:1536])
