import itertools
import unittest
from collections import Counter
from fractions import Fraction
from types import SimpleNamespace

import tail_transfer as t


class FixedSide(unittest.TestCase):
    def test_all_states(self):
        x = Counter()
        for a,b,c in itertools.product([False,True],[False,True],[False,True,None]):
            row = t.contribution(a,b,c,n=3)
            t.report(row)
            x.update(row)
        y = t.report(x)
        self.assertEqual([y[k] for k in ("n","unknown","flips","caught","false_flips","unknown_flips")],
                         [36,12,18,6,6,6])
        with self.assertRaises(ValueError):
            t.report(x+Counter(n=1))

    def test_disjoint(self):
        cal = {("A","a"):([0],[99],[]), ("B","a"):([0],[1],[]),
               ("B","b"):([0,0],[-2,-2],[]), ("B","c"):([],[],[5])}
        transfer, keys, missing = t.sources(cal,"A")
        self.assertEqual(transfer.shift,Fraction(-1,2))
        self.assertEqual(missing,[("B","c")])
        self.assertEqual(keys,[("B","a"),("B","b")])
        cal["A","a"][1].clear()
        newer = t.sources(cal,"A")[0]
        self.assertEqual(newer.shift,transfer.shift)
        self.assertEqual(t.forecast(transfer,[0],[0],0),t.forecast(newer,[0],[0],0))
        self.assertEqual(t.forecast(transfer,[],[0],1)[0],dict(identity=True,mean=True,curve=None))
        with self.assertRaises(ValueError):
            t.sources({("A","a"):([0],[0],[])}, "A")

    def test_mini(self):
        ids, obs, cuts = {}, {}, {}
        for d in ("A","B"):
            for i,(role,kind,x) in enumerate((("calibration","L",0), ("calibration","H",-1),
                                              ("A","H",1), ("A","H",1), ("A","L",-1))):
                sid = d+str(i)
                ids[sid] = dict(id=sid,dataset=d,product="z",role=role,label=int(role=="A"),tiny=True)
                for arm in t.ARMS:
                    obs[sid,arm] = SimpleNamespace(branch=kind,score=x+2*(arm!=t.PARENT and kind=="L"))
                    cuts[d+"/z",arm] = 2*(arm!=t.PARENT)
        table, src, _ = t.analyze(ids,obs,cuts)
        self.assertEqual(len(src),2*len(t.CHILD))
        for r in table:
            self.assertEqual((r["down"],r["up"],r["n"]),(2,0,2))
            if r["method"] in ("local_mean","mean"):
                self.assertEqual(r["caught"],2)
            if r["method"] == "curve":
                self.assertEqual(r["unknown_flips"],2)
        obs["A2",t.CHILD[0]].score = 3
        with self.assertRaises(ValueError):
            t.analyze(ids,obs,cuts)


if __name__ == "__main__":
    unittest.main()
