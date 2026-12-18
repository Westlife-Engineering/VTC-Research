import math
from unittest import TestCase
import numpy as np

import hf_inputs as hf
import hf_core as co


class Grid(TestCase):
    def test_membership(self):
        rows=hf.catalog()
        self.assertEqual(50400,len(rows))
        self.assertEqual(8434,sum(bool(row['p23'])for row in rows))
        self.assertEqual(sum(row['low_family']==row['high_family']=='grid'for row in rows),8010)
        self.assertTrue(all(rows[row['reverse']]['reverse']==row['index'] for row in rows))

    def test_integer_coincedence(self):
        y=np.array([1,0,0,1,1,0],bool)
        risk=np.array([1.,0.,1.,1.,1.,0.])
        x=np.array([[.5,.25],[.5,.7],[.62,.32],[.2,.23],[.2,.3],[.3,.2]])
        levels=np.array([-1.,0.,.8,1.,2.,np.inf])
        divider=math.lcm(*range(1,7))
        weights=[0]+[divider//i for i in range(1,7)]
        n=hf.ev.num(x[:,0],y,weights)
        den=int(divider*y.sum())
        base=np.full(24,n/den)
        scores=[hf.ev.num(np.where(risk>=z,x[:,1],x[:,0]),y,weights) for z in levels]
        ap=np.array(scores)[None,:]/den+1.e-14
        mask,checks,changed=co.exact(base,ap,levels,np.array([0]),np.array([1]),0,
                                   (y,risk[:,None],x,weights,[n]*24,den))
        self.assertEqual(list(mask[0]),[hf.ev.FULL if s>n else 0 for s in scores])
        self.assertGreater(checks,0)
        self.assertGreater(changed,0)

    def test_large_indices(self):
        rng=np.random.default_rng(1804)
        a=rng.normal(size=(25,5))
        b=rng.normal(size=(15,5))
        y=np.array([0,1,2]*5,np.int8)
        cal=np.rint(rng.normal(size=(25,451))*8)/8
        test=np.rint(rng.normal(size=(15,451))*8)/8
        samples=dict(test=(a,b,y,cal,test,None,None,None))
        lo=np.array([0,1,32,448,129,2,450],np.int32)
        hi=np.array([449,378,129,448,313,233,218],np.int32)
        for j in (0,2):
            grid=hf.scan.axis(samples,j)
            c,r=co.part(samples,lo,hi,j,grid,True)
            for i,(l,h)in enumerate(zip(lo,hi,strict=True)):
                gold=hf.scan.oracle(a[:,j],b[:,j],y,cal,test,l,h,grid)
                np.testing.assert_array_equal(gold[:,[1,2,3,7,8,9,10]],c[i])
                gold[:,6]/=(y==1).sum()
                np.testing.assert_allclose(gold[:,4:7],r[i],atol=1.e-14,rtol=0)

    def test_shared_runs(self):
        x=np.zeros((96,23,4),np.uint32)
        x[2,3:,0]=1
        x[43,8:14,3]=hf.ev.FULL
        head,v=hf.p.compressed_runs(x)
        np.testing.assert_array_equal(x,hf.p.expand_runs(head,v,x.shape[:2]))
        self.assertIn(22*23,head)
