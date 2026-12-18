"""CPU-only checks of image-level exclusion, reference decomposition and ties."""
import sys
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from bank_response import drop, route
from common6 import cohort, digest, require
from contract6 import unpack
from features6 import normalize
from normal_support import LAYERS, self_test
from response_plan import ARMS, partitions, sources


class ReferenceCheck(unittest.TestCase):
    def test_loo(self):
        self_test()

    def test_boundaries(self):
        for width in (576,2304):
            data=torch.arange(12).repeat_interleave(width)
            for i in range(12):
                self.assertTrue(torch.equal(drop(data,i,width),data[data!=i]))

    def test_disjoint(self):
        seen=set()
        blocks=0
        for ds,cat,start,end,q in partitions():
            self.assertTrue(0<end-start<=8)
            for row in q[start:end]:
                identity=ds,row['group_id']
                self.assertNotIn(identity,seen)
                seen.add(identity)
                self.assertGreaterEqual(len(q),12)
            blocks+=1
        self.assertEqual((len(seen),blocks),(876,110))

    def test_held_out_is_not_used(self):
        gen=torch.Generator().manual_seed(39)
        merger=torch.randn(3*576,8,generator=gen).bfloat16()
        layers={n:torch.randn(3*2304,8,generator=gen).bfloat16() for n in LAYERS}
        for i in (0,1):
            bank=SimpleNamespace(merger=merger.clone(),unit=normalize(merger),
                                 layers={n:normalize(t) for n,t in layers.items()})
            query=merger.view(3,576,-1)[i].clone()
            blocks={n:t.view(3,2304,-1)[i].clone() for n,t in layers.items()}
            orders,maps,j=route(query,blocks,bank,i)
            self.assertEqual(j,int(i==0))
            self.assertEqual(len(orders),22)
            self.assertEqual(tuple(orders),ARMS)
            for order in orders.values():
                self.assertEqual(len(set(order.tolist())),192)
            for name,vec in maps.items():
                self.assertGreater(unpack(vec).mean(),0.001)
            bank.merger.view(3,576,-1)[i].fill_(float('nan'))
            bank.unit.view(3,576,-1)[i].fill_(float('nan'))
            for t in bank.layers.values():
                t.view(3,2304,-1)[i].fill_(float('nan'))
            again,again_maps,_=route(query,blocks,bank,i)
            for a in orders:
                np.testing.assert_array_equal(orders[a],again[a])
            self.assertEqual(maps,again_maps)


if __name__=='__main__':
    version=digest(sources())
    result=unittest.TextTestRunner(verbosity=2,stream=sys.stdout).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(ReferenceCheck))
    require(result.wasSuccessful() and result.testsRun==4 and not result.skipped and
            digest(sources())==version,'reference checks')
    print('SUCCESS',version,flush=True)
