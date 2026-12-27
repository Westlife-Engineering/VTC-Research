"""PC. Test cache width, visibility and suffix semantics without the model."""
import unittest

import numpy as np
import torch
from kvreduce.core import mask
from layerbudget.columns import BANDS,GRIDS,account,adapt,schedule,select


class LayerBudget(unittest.TestCase):
    def test_partitions(self):
        for n in (28,36):
            for names in (BANDS,GRIDS):
                a = np.asarray([schedule(n,name) for name in names])
                self.assertEqual(a.shape,(4,n))
                self.assertTrue(np.all(a.sum(1)==49*n))
                self.assertTrue(np.all(a.sum(0)==196))
            bands = np.asarray([schedule(n,name) for name in BANDS])
            drops = np.asarray([schedule(n,"drop"+str(k)) for k in range(4)])
            self.assertTrue(np.all(bands+drops==196))
            core,outer = [np.asarray(schedule(n,key)) for key in ("center","edges")]
            self.assertTrue(np.array_equal(core,bands[1]+bands[2]))
            self.assertTrue(np.array_equal(outer,bands[0]+bands[3]))
            self.assertTrue(np.all(core+outer==196))
            self.assertTrue(np.array_equal(schedule(n,"front"),bands[0]+bands[1]))
            self.assertTrue(np.array_equal(schedule(n,"back"),bands[2]+bands[3]))

    def test_release(self):
        pre = 4
        c = tuple(tuple(torch.randn(1,2,200,16,dtype=torch.half) for _ in range(2)) for _ in range(4))
        widths = schedule(4,"step2")
        z = select(c,pre,widths)
        f = account(z,pre,widths)
        self.assertEqual(f["bytes_visual"],196*2*16*2*2)
        self.assertEqual(f["storage"],(4*pre+196)*2*16*2*2)
        for i,(w,d) in enumerate(zip(widths,z)):
            self.assertTrue(torch.equal(d[0],c[i][0][:,:,:w+pre]))
            self.assertEqual(d[1].untyped_storage().data_ptr()==c[i][1].untyped_storage().data_ptr(),bool(w))

    def test_causal(self):
        pre = 4
        def matrix(width,n):
            p = torch.ones(2,pre+width+7,dtype=torch.long)
            p[0,-4:-1] = 0
            return mask(p,n,pre,width,False)
        for n in (7,1):
            a,b = matrix(0,n),matrix(196,n)
            self.assertTrue(torch.equal(a,adapt(b,pre,196,0,False)))
            self.assertTrue(torch.equal(b,adapt(a,pre,0,196,False)))
            off = adapt(b,pre,196,0,True)
            self.assertTrue((off[:,:,:,pre:pre+196]==torch.finfo(b.dtype).min).all())
            self.assertTrue(torch.equal(off[:,:,:,pre+196:],a[:,:,:,pre:]))
            self.assertTrue(torch.equal(off[:,:,:,:pre],a[:,:,:,:pre]))
            self.assertFalse(torch.equal(off,b))
