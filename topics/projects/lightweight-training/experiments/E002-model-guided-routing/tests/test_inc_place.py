import unittest
from dataclasses import make_dataclass
import torch

from e002.inc_place import ARMS, mapping, quadrant, vote, flip, transform
from e002.inc_place_check import contrast


class Place(unittest.TestCase):
    def test_rank_tie(self):
        self.assertEqual(vote([575,0,1,574]), ("lower-right",[2,0,0,2]))
        self.assertEqual(flip("upper-right","x"),"upper-left")
        self.assertEqual(flip("lower-left","y"),"upper-left")

    def test_mapping_and_packed_index(self):
        indices = torch.arange(24)*25
        pos = torch.zeros(3,1,600,dtype=torch.long)
        pos[1,0,10:586]=torch.arange(576)//24
        pos[2,0,10:586]=torch.arange(576)%24
        pos[:,:,-1]=50
        P = make_dataclass("P",["pos","embeds","query_rows","index"])
        query = torch.arange(576)[:,None]
        support = query+1
        token_rows = torch.arange(24)+1
        packed = P(pos[:,:,[0]+(indices+10).tolist()+[599]], torch.cat([query[:1],query[indices],query[:1]])[None],
                   token_rows,[None,indices+10])
        for arm in ARMS:
            moved,m = transform(packed,pos,indices.tolist(),query,support,arm)
            self.assertTrue(torch.equal(moved.index[1],indices+10))
            self.assertEqual(moved.embeds[0,token_rows,0].tolist(),[i+(arm=="support") for i in m["src"]])
            if arm in ("support","intact"):
                self.assertTrue(torch.equal(moved.pos,packed.pos))
            else:
                self.assertEqual(m["moved"],24)
                self.assertTrue(all(flip(quadrant(i),arm[0])==quadrant(j) for i,j in zip(m["src"],m["dest"])))
                if arm.endswith("sort"):
                    self.assertEqual(m["dest"],sorted(m["dest"]))
                else:
                    self.assertTrue(torch.equal(moved.embeds,packed.embeds))

    def test_contrast(self):
        b=dict(scores={"upper-left":2,"upper-right":1},actual="upper-left")
        a=dict(scores={"upper-left":1,"upper-right":2},actual="upper-right")
        self.assertEqual(contrast(b,a,"upper-left","x")["drop"],2)
        self.assertTrue(contrast(b,a,"upper-left","x")["from_label"])
        with self.assertRaises(ValueError):
            mapping([1]*24,"x")


if __name__=="__main__":
    unittest.main()
