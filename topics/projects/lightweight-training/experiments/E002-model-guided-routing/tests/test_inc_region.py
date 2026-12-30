"""K8 enrollment, matching and source invariants. No external files."""
import unittest

import torch

from e002 import inc_region as worker


def choice(order,scores=None):
    dev = [0.]*576
    for c,x in zip(order,scores or range(24,0,-1),strict=True):
        dev[c] = x
    return dict(order=order,cells=sorted(order),dev=dev)


class RegionTests(unittest.TestCase):
    def setUp(self):
        self.votes = ["upper-left"]*4
        self.order = [0,12,13,1,2,14]+list(range(24,36))+list(range(36,42))

    def test_balance_prefers_h24_match_to_first_rank(self):
        scores = [50,45,44,43,42,41]+list(range(18,0,-1))
        p = worker.partition(choice(self.order,scores),self.votes)
        self.assertEqual(p["ranks"],[[4,5],[3,2]])
        self.assertEqual(p["gap"],0)
        self.assertEqual(p["groups"][:2],[[1,2],[13,14]])
        self.assertEqual(worker.partition(choice(self.order),self.votes)["ranks"],[[0,1],[3,2]])

    def test_ineligible(self):
        order = sum(([i,i+12] for i in range(12)),[])
        p = worker.partition(choice(order),self.votes)
        self.assertEqual((p["count"],p["gap"],p["groups"]),(0,0,[[],[],list(range(24))]))
        with self.assertRaises(ValueError):
            worker.rows(sorted(order),p)

    def test_layout_faults(self):
        with self.assertRaises(ValueError):
            worker.partition(dict(choice(self.order),order=self.order[::-1]),self.votes)
        with self.assertRaises(ValueError):
            worker.rows(list(range(24)),dict(groups=[[0],[0],list(range(2,24))]))

    def test_source_bits(self):
        a = choice(self.order)
        slots = worker.rows(a["cells"],worker.partition(a,self.votes))
        x = torch.arange(1,97).view(24,4).bfloat16()
        y = -x
        self.assertEqual(len(worker.dose(x,y,slots)),3)
        for arm in (*worker.ARMS,"000","111"):
            z = worker.mix(x,y,slots,arm)
            for j,idx in enumerate(slots):
                self.assertTrue(torch.equal(z[idx],(x if arm[j]=="1" else y)[idx]))
        y[2] = x[2]
        with self.assertRaises(ValueError):
            worker.mix(x,y,slots,"100")
        with self.assertRaises(ValueError):
            worker.dose(x,y,slots)

    def test_shard_schedule(self):
        p = {k:dict(view_id=k) for k in worker.ROLES}
        for first in (False,True):
            jobs = list(worker.keys(p,first))
            self.assertEqual(len(set(jobs)),32+6*first)
            anchors = [k for k in jobs if k[1] not in worker.ARMS]
            self.assertEqual(len(anchors),6*first)
            self.assertTrue(all(k[3]=="visible::type" for k in anchors))
