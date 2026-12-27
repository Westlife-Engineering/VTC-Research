import unittest
import numpy as np
import torch
from boundbank.bank import Shared,scatter,farthest,METHODS,KEYS


class Tests(unittest.TestCase):
    def test_strata(self):
        for n in (28,32):
            ids=scatter(n)
            self.assertEqual(len(set(ids.tolist())),KEYS)
            self.assertTrue(np.array_equal(ids,scatter(n)))
            self.assertEqual(ids.min()>=0,True)
            self.assertLess(ids.max(),n*n*32)
            self.assertTrue(np.all(np.bincount(ids//4%8)==64))

    def test_farthest(self):
        x=torch.randn(23,7,generator=torch.Generator().manual_seed(112))
        ids=farthest(x,23)
        self.assertEqual(len(ids.unique()),23)
        for i in range(1,len(x)):
            d=(1-x@x[ids[:i]].T).amin(1)
            d[ids[:i]]=-torch.inf
            self.assertEqual(int(ids[i]),int(d.argmax()))
        self.assertEqual(len(farthest(x*0,23).unique()),23)

    def test_refine(self):
        z=torch.randn((9,64,4,384),generator=torch.Generator().manual_seed(9))
        for k in METHODS:
            b=Shared(z[:-1],k)
            y=b.run(z[-1])[0]
            if k=="all":
                full=y
            else:
                self.assertTrue(torch.all(b.run(z[-1],True)[0]>=full-1e-5))
                torch.testing.assert_close(y.topk(2).values,full.topk(2).values)
            self.assertGreater(b.storage()[0],0)
