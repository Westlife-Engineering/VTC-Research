"""No model or GPU. Check the timing protocol and paths on local independent windows."""
import unittest
from unittest.mock import patch
import torch

from e002 import inc_visual_cost as job
from tests.test_inc_window_tail import dense,fixture,IDS


class VisualCost(unittest.TestCase):
    def test_order(self):
        for i in range(33):
            a=[job.order("R1",str(i),r) for r in range(3)]
            self.assertTrue(all(set(seq)==set(job.ARMS) for seq in a))
            self.assertEqual(a[0],a[1][::-1])

    def test_full_and_padded(self):
        h,p=fixture()
        h.device="cpu"
        q=dense(p)
        ref=dict(q)
        ref["h31"]=torch.zeros_like(q["h31"])
        ids=torch.tensor(IDS[:12]).sort().values
        with patch.object(job.crop,"prefix",return_value=({},{})),patch.object(job.crop,"indices",return_value=ids):
            by={a:job.visual(h,p,ref,a)[0] for a in ("dense","support","sparse")}
        self.assertTrue(torch.equal(q["z"][ids],by["dense"][2]))
        self.assertFalse(torch.equal(by["support"][2],by["sparse"][2]))
        self.assertTrue(all(torch.equal(ids,rows[3]) for rows in by.values()))
        for rows in by.values():
            self.assertEqual(len(rows[0]),16)
            self.assertEqual(len(rows[2]),12)

    def test_synchronization(self):
        with patch.object(job.hot,"clock",side_effect=[80,100,130]),patch.object(job,"visual",return_value=(None,{})), \
                patch.object(job.hot,"answer",return_value=({},torch.tensor([0]))),patch.object(job,"identity",return_value=[]):
            t=job.time_one(None,None,None,None,"support")
            self.assertEqual((t["start"],t["vision"],t["elapsed"]),(80,20,50))
