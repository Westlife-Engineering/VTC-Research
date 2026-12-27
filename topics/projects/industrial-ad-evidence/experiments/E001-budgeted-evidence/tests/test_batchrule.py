"""Check the batch switch independently of model behavior and the OC00 photographs."""
from itertools import product
import unittest

from batchrule.design import FACTORS,code,evidence,dialog,controls
from batchrule.measure import linked,record,score,TRANSITIONS
from batchrule.schedule import jobs,JOBS


class BatchRule(unittest.TestCase):
    def test_identifiability(self):
        for r,j,t,o in FACTORS:
            u = evidence(r,j,t,o)
            feasible = [(a,b) for a,b in product(range(2),repeat=2)
                      if all(code(w,a,b)==y for _,w,y in u)]
            self.assertEqual(feasible,[(r,j)])
            self.assertEqual(dialog(r,j,t,o),dialog(1-r,j,t,o))
            a = evidence(1-r,j,t,o)
            b = evidence(1-r,j,1-t,o)
            self.assertEqual(sum(s!=z for (_,s,y),(_,z,g) in zip(u,a)),1)
            self.assertEqual([v[2] for v in a],[v[2] for v in u])
            self.assertEqual([v[1] for v in b],[v[1] for v in u])
            self.assertEqual(sum(y!=g for (_,s,y),(_,z,g) in zip(u,b)),1)
            self.assertEqual(code("FT",r,j),code("TF",r,j))

    def test_counterbalance(self):
        for arm in ("triad","pivot","base","known"):
            rows = [v for v in controls() if v["arm"]==arm]
            self.assertEqual(len(rows),96)
            self.assertEqual(sum(v["answer"]=="B" for v in rows),48)

    def test_role_order(self):
        for f in FACTORS:
            def sequence(first):
                return "".join(y if p=="text" else "<"+y+">" for p,y in dialog(*f,query_first=first))
            u,v = sequence(False),sequence(True)
            block = "Test bottle: <query>\n"
            self.assertLess(u.index("Example 1"),u.index(block))
            self.assertLess(v.index(block),v.index("Example 1"))
            self.assertEqual(u.replace(block,""),v.replace(block,""))

    def test_equal_extra_budget(self):
        demos = {"Y":{w:dict(ticket=w) for w in ("FT","EE","FE","ET")}}
        x = dict(query=dict(ticket="test"),demo="Y",flip=0)
        plan,keys = jobs(x,demos,"codes")
        self.assertEqual(len(plan),96)
        for arm in JOBS["codes"]:
            for f in FACTORS:
                _,_,refs = plan[keys[arm][f]]
                k = sum(n for _,_,n in refs)
                name = arm.split(".")[1]
                self.assertEqual(k,{"full":784,"mean":196}.get(name,343))
                if k==343:
                    self.assertEqual([r for r,_,n in refs if n==196],[name])

    def test_semantics(self):
        def response(y):
            return dict(scores=[float(y=="A"),float(y=="B")],raw=y+".",stop="eos",tokens=[32,13,151645])
        u = {f:response("AB"[f[0]^f[1]]) for f in FACTORS}
        s = record("FE",u)
        self.assertEqual(sum(v["hit"] for v in s.values()),16)
        self.assertEqual(sum(v["bare"] for v in s.values()),0)
        t = linked(s,TRANSITIONS["change_label"])
        self.assertEqual((len(t),sum(k["both"] for k in t)),(8,8))
        out = score([dict(q="FE",obs={"test":u})])
        self.assertEqual(out[0][0]["all_sites_codes"],4)
        self.assertEqual(out[0][0]["all_variants"],1)
