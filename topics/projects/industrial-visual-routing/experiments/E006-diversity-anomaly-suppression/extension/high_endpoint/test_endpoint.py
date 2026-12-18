"""Cross-check group locking, paired nulls, mean alignment and delete-one arithmetic."""
import unittest
from collections import defaultdict
from unittest.mock import patch

import numpy as np

import endpoint as p


class High(unittest.TestCase):
    def setUp(self):
        self.gen=np.random.default_rng(108)
        self.x=self.gen.integers(0,7,(30,20)).astype(float)
        self.y=np.repeat([0,1,2],10)
        self.mu=np.arange(20)/31.
        self.high=np.arange(30)%3==1

    def test_frequency(self):
        keep=np.arange(30)>6
        grid=p.specs(self.y,keep,self.high,[1,2,3])
        np.testing.assert_array_equal(grid,p.specs(self.y,keep,self.high,[1,2,3]))
        np.testing.assert_array_equal(grid[:,:,~keep],np.broadcast_to(self.high[~keep],(2,p.B,7)))
        self.assertGreater(np.ptp(grid[0,:,self.y==2].sum(0)),0)
        for cls in range(3):
            self.assertEqual(np.ptp(grid[1,:,self.y==cls].sum(0)),0)
        self.assertTrue((grid.sum(-1)==self.high.sum()).all())

    def test_delete_one(self):
        scores=p.outcomes(self.x,self.mu)
        for lo,hi in scores:
            y=self.y>0
            x=np.where(self.high[:,None],hi,lo[:,None])
            omit=p.delete_one(y,x)
            for row in range(len(x)):
                keep=np.arange(len(y))!=row
                p.audit(y[keep],x[np.ix_(keep,p.USE)],omit[row],range(3))

    def test_alignment(self):
        (lo,hi),(la,ha),(lr,hr),(lf,hf)=p.outcomes(self.x,self.mu)
        np.testing.assert_array_equal(la,lo)
        np.testing.assert_array_equal(hi[:,p.HIGH],ha[:,p.HIGH])
        np.testing.assert_array_equal(hf[:,p.p.ANCHOR],hr[:,p.p.ANCHOR])
        np.testing.assert_allclose(lr+lf,lo+self.x[:,p.p.ANCHOR])
        np.testing.assert_allclose(hr+hf,hi+self.x[:,[p.p.ANCHOR]])
        np.testing.assert_allclose(hr-ha,self.mu[p.p.ANCHOR]-self.mu[p.HIGH])

    def test_joint_family(self):
        with patch('endpoint.B',32):
            x=self.gen.uniform(size=(4,2,4,32,20,2))
            x[:,1,:,0]=x[:,0,:,0]
            x[...,0]=.7
            t=defaultdict(list)
            p.compare({},x,t)
            self.assertEqual(len(t['contrasts']),8*304)
            self.assertTrue(all(r['tail']<=r['joint']<=32 for r in t['contrasts']))
            self.assertTrue(all((r['joint']==32 and r['radius']==0.) for r in t['contrasts']
                                if r['metric']=='ap'))
            ref=p.NAMES.index('ST')
            j=p.NAMES.index('B1')
            effect=x[:,1,:,:,:,1]
            raw=effect-effect[...,ref,None]
            radius=np.quantile(np.abs(raw-raw.mean(2,keepdims=True)).max((0,1,3)),.95,method='higher')
            r=next(v for v in t['contrasts'] if v['high']=='B1' and v['reference']=='ST' and
                   v['metric']=='auroc' and v['kind']=='actual' and v['rule']=='labels')
            self.assertAlmostEqual(raw[0,0,0,j],r['actual'])
            self.assertAlmostEqual(r['radius'],radius)


if __name__=='__main__':
    unittest.main(verbosity=2)
