import unittest
from dataclasses import make_dataclass
import torch

from e002.inc_tail import layout, PICK, ARMS
from e002.inc_tail_check import choice_stats


def fixture():
    p = make_dataclass("P",["ref_rows","query_rows","embeds","pos","index"])
    n = 104
    return p(torch.arange(3,67),torch.arange(69,93),torch.arange(n)[None,:,None],
             torch.arange(n).repeat(3,1,1),[torch.arange(64),torch.arange(600,624)])


class TailTest(unittest.TestCase):
    def test_uniform(self):
        self.assertEqual(len(ARMS),17)
        self.assertEqual(set(x//8 for x in PICK),set(range(8)))
        self.assertEqual(set(x%8 for x in PICK),set(range(8)))
        q=[2*(x//8>=4)+(x%8>=4) for x in PICK]
        self.assertEqual([q.count(i) for i in range(4)],[2]*4)

    def test_order(self):
        orig=fixture()
        front,fc,fq=layout(orig,"front")
        back,bc,bq=layout(orig,"back")
        self.assertLess(max(fc),min(fq))
        self.assertLess(max(bq),min(bc))
        self.assertTrue(torch.equal(front.pos[:,:,fc],back.pos[:,:,bc]))
        self.assertTrue(torch.equal(front.embeds[:,fc],orig.embeds[:,orig.ref_rows[list(PICK)]]))
        self.assertTrue(torch.equal(front.embeds[:,fq],back.embeds[:,bq]))
        for x in (front,back):
            self.assertEqual(len(x.ref_rows),56)
            self.assertEqual(len(x.query_rows),32)
            self.assertTrue(torch.equal(x.embeds[:,59:61],orig.embeds[:,67:69]))
            self.assertTrue(torch.equal(x.embeds[:,93:],orig.embeds[:,93:]))
            self.assertEqual(sorted(torch.cat(x.index).tolist()),sorted(torch.cat(orig.index).tolist()))

    def test_bad_slots(self):
        orig=fixture()
        orig.query_rows+=1
        with self.assertRaises(ValueError):
            layout(orig,"front")
        self.assertEqual(choice_stats([]),{"n":0})


if __name__=="__main__":
    unittest.main()
