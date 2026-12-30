"""N8 corner allocation, membership and the physical swap."""
import unittest

import numpy as np
import torch

from e002 import inc_corner_input as n


class CornerInputTest(unittest.TestCase):
    def test_edges(self):
        x=np.zeros((672,672,3),dtype=np.uint8)
        d=np.full_like(x,100)
        c=n.combined(x,d)
        self.assertEqual(c.sum(),100*112*112*4*3)
        self.assertEqual(n.jump(c),100)
        self.assertEqual(n.jump(n.combined(x,x)),0)
        self.assertFalse(x.any())
        self.assertEqual(set(n.CORNERS),set(np.flatnonzero(c[::28,::28,0])))
        # Touch only the inside pixel along one seam, single colour.
        x[111,112,0]=8
        self.assertAlmostEqual(n.jump(x),8/(112*8*3))

    def test_mix(self):
        a=torch.zeros((2304,1176),dtype=torch.bfloat16)
        b=torch.ones_like(a)
        c=n.mix(a,b)
        self.assertFalse(a.any())
        self.assertTrue(b.all())
        self.assertEqual(float(c.float().sum()),256*1176)
        self.assertTrue(torch.equal(n.mix(c,a),a))
        with self.assertRaises(AssertionError):
            n.mix(a.float(),b)

    def test_order(self):
        block={f"{p}-{i}":dict(pair_id=f"{p}-{i}",product=p,camera=0,support=[p],
                         visible=dict(view_id=f"v{p}-{i}",group_id=i),
                         normal=dict(view_id=f"n{p}-{i}",group_id=i+4))
                    for p in range(90) for i in (3,0,2,1)}
        plan=list(n.allocation(block))
        self.assertEqual(len(plan),720)
        self.assertEqual(plan[0][2],dict(zip(n.CELLS,["n0-0","v0-1","n0-1","n0-3"])))
        self.assertEqual(plan[7][2],dict(zip(n.CELLS,["v0-3","v0-0","n0-0","n0-2"])))
        block["0-1"]["normal"]["group_id"]=0
        with self.assertRaises(AssertionError):
            list(n.allocation(block))
