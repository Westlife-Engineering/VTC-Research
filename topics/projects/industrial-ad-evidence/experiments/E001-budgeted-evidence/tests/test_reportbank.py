"""PM. Replacing variable-width visual states is reversible and reads only the observed text."""
import unittest
import torch
from transformers import DynamicCache
from reportbank.bank import POLICIES,stage,replace,check_prefix


class ReportBank(unittest.TestCase):
    def test_switch(self):
        def kv(n,offset):
            return tuple(tuple(torch.arange(n*6).view(1,2,n,3)+offset+130*a+70*b
                        for a in range(2)) for b in range(3))
        old = kv(14,0)
        goal = kv(10,192)
        initial = DynamicCache.from_legacy_cache(old)
        middle = replace(initial,goal,3,2,7,True)
        self.assertEqual(middle.get_seq_length(),19)
        fixed = tuple(tuple(x[:,:,:5].clone() for x in layer) for layer in old)
        back = replace(middle,fixed,3,7,2,True)
        self.assertEqual(back.get_seq_length(),14)
        for a,b in zip(back.to_legacy_cache(),old,strict=True):
            for x,y in zip(a,b,strict=True):
                self.assertTrue(torch.equal(x,y))
        self.assertEqual(middle.get_seq_length(),19)
        self.assertEqual(initial.get_seq_length(),14)

    def test_trigger(self):
        tail = ' {"label":"tear", "bbox_2d"'
        self.assertFalse(stage('{"label":"bbox_2d"'))
        self.assertFalse(stage(tail[:-1]))
        self.assertTrue(stage(tail))
        self.assertTrue(stage(tail+': ['))
        self.assertFalse(stage(tail+': [120'))

    def test_prefix_guard(self):
        arms = {p:dict(tokens=[0,1,7],trigger=2,swaps=[k for k in (1,2) if p[k]!=p[k-1]])
                for p in POLICIES}
        check_prefix(arms)
        arms["MMF"]["tokens"][1] = 2
        with self.assertRaises(AssertionError):
            check_prefix(arms)


if __name__=="__main__":
    unittest.main()
