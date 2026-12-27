"""Independent QA truth table and density checks for controlled code-reading probes."""
import unittest
from collections import Counter
import numpy as np
import torch

from batchcode.design import PAIRS,codes,qa,goals
from batchcode.read import spans,formats
from batchcode.score import interpret,result
from batchcode.recheck import notes,header
from reallocateqa.multiread import locations


class BatchCode(unittest.TestCase):
    def test_truth_table_and_record(self):
        words = codes("image",1)
        self.assertEqual([j for j,(a,b) in enumerate(zip(*words)) if a!=b],[1])
        d = dict(codes=words,questions=qa(words))
        counts = Counter()
        for a,b in PAIRS:
            truth = goals(words,(a,b))
            e = dict(selection=(a,b),goals=truth)
            self.assertEqual(truth["equal"],truth["match"])
            self.assertEqual(truth["different"],truth["mixed"])
            self.assertNotEqual(truth["match"],truth["mixed"])
            self.assertEqual(truth["left0"],"Yes" if not a else "No")
            self.assertEqual(truth["right0"],"Yes" if not b else "No")
            counts.update({k:int(v=="Yes") for k,v in truth.items()})
            ans = [dict(raw=s+("." if s in ("Yes","No") else ""),scores=[1.,0.],stop="eos") for s in truth.values()]
            items = result(d,e,ans)
            self.assertEqual([items[k] for k in ("all","combined","verify","orders","rel")],[1]*5)
            prev = dict(arms=dict(mean=dict(answers=ans)))
            record = notes(d,e,prev)
            self.assertEqual(record["record"],record["gold"])
            self.assertEqual(record["flip"],words[a]+" "+words[1-b])
            self.assertNotEqual(header(record["gold"],True),header(record["flip"],True))
        self.assertEqual(list(counts.values())[3:],[2]*8)
        for answer in ("Yes...", "yes but", "Yes. No.", "Y", " No ."):
            self.assertFalse(interpret("match",answer))
        self.assertEqual(interpret("mixed","no."),"No")
        self.assertEqual(interpret("both"," 235\n 215 "), "235 215")
        self.assertEqual(interpret("both"," 235, 215 "),"")

    def test_geometry(self):
        for y in (5,7,9):
            xy = ((3,y),(11,y))
            v = torch.arange(196).half()[:,None]
            out = {a:(x,i) for a,x,i in formats(xy,v)}
            self.assertTrue(torch.equal(out["both"][1],out["repeat"][1]))
            self.assertEqual((out["repeat"][0]!=out["both"][0]).sum(),8)
            for arm,(x,idx) in out.items():
                self.assertTrue((idx[1:]>idx[:-1]).all())
                if arm in ("full","mean"):
                    continue
                p = spans(xy,arm)
                self.assertEqual(Counter(len(s) for s,t in p),Counter({4:39,16:2,1:8}))
                self.assertEqual(sorted(i for s,t in p for i in s),list(range(196)))

    def test_rotate_entire_allocation(self):
        m = locations(np.random.default_rng(100).normal(size=196))
        for group in ("own","mirror"):
            current,other = m[group],m["mirror" if group=="own" else "own"]
            self.assertEqual(set(current["hot"]),{48-i for i in other["hot"]})
            coarsened = [i for g in current["coarse"] for i in g]
            self.assertEqual(len(set(coarsened+current["hot"])),20)
            self.assertEqual(set(coarsened),{48-i for g in other["coarse"] for i in g})


if __name__=="__main__":
    unittest.main()
