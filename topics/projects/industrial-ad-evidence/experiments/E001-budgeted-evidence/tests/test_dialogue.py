"""Small CPU-only tests of two-turn scoring, visual deletion and role interventions."""
import unittest

import numpy as np
import torch

from dialogue.cache import cost,splice
from dialogue.part_score import allocate
from dialogue.parts import FACTORS,patch,sites
from dialogue.read import FIELDS
from dialogue.score import truth,split
from firstlook.score import measures,target
from fruitqa.design import targets,DECISIONS


class TestDialog(unittest.TestCase):
    def test_splice(self):
        a = torch.arange(72,dtype=torch.half).reshape(1,2,9,4)
        original = ((a,a+20),)
        evicted = splice(original,original,2,6)
        expected = a[:,:,[0,1,6,7,8]]
        self.assertTrue(torch.equal(expected,evicted[0][0]))
        self.assertEqual(cost(evicted),dict(rows=5,logical_bytes=160,storage_bytes=160))
        changed = patch(evicted,((expected+5,expected+25),),[1,4])
        self.assertTrue(torch.equal(expected,evicted[0][0]))
        self.assertTrue(torch.equal((changed[0][0]-expected)[0,0,:,0],torch.tensor([0,5,0,0,5])))

    def test_sites(self):
        rows = sites([151653]+[44]*30+[151645,198,151644,44,198,21,220,19,151645,198],8)
        self.assertEqual(len(rows["100"]),30)
        self.assertEqual(len(rows["001"]),3)
        self.assertEqual(len(rows["010"]),8)
        self.assertEqual(sorted(rows["100"]+rows["010"]+rows["001"]),rows["111"])
        self.assertEqual(rows["110"][-2:],rows["stop2"])

    def test_labels(self):
        for s in FIELDS:
            t = targets(*map(int,s.split()))
            self.assertEqual(truth(s).tolist(),[1 if t[k]=="Yes" else -1 for k in DECISIONS])
        x = np.array([truth(p) for p in FIELDS])
        a,b = np.broadcast_arrays(x[:,None],x[None,:])
        np.testing.assert_allclose(split(3*a+7*b,a),np.full(6,6))
        np.testing.assert_allclose(split(3*a+7*b,b),np.full(6,14))

    def test_effects(self):
        vals = {}
        for k in FACTORS:
            a,b,c = map(int,k)
            vals[k] = a+2*b+5*c+9*a*b*c+4*a*b
        np.testing.assert_allclose(allocate(vals),[6,7,8])

    def test_comparison(self):
        m = measures(["E","T","F"],np.eye(3),["E","T","F"],[0,1,2])
        self.assertEqual(m["excess"],3)
        self.assertEqual(m["shift"],1)
        self.assertEqual(m["rank"],1)
        self.assertEqual(target("reverse","A","bottle"),"E")
        self.assertEqual(target("both","2 3","fruit"),"2")
        n = measures(["T"]*3,np.ones((3,3)),["E","T","F"],[0,1,2])
        self.assertEqual(n["excess"],0)
        self.assertEqual(n["rank"],.5)
        self.assertEqual(n["different"],3)


if __name__=="__main__":
    unittest.main()
