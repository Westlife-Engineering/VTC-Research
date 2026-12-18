"""P31 independent layout, inversion and full-archive checks."""
import unittest
import numpy as np

import rg_data as g


class Test(unittest.TestCase):
    def test_design(self):
        rows=g.labels()
        self.assertEqual([sum(v['type']==k for v in rows)for k in ('cross','W2','W2B')],[400,100,40])
        for j,row in enumerate(rows):
            self.assertEqual(rows[row['reverse']]['reverse'],j)
            self.assertEqual(rows[row['reverse']]['concentrated'],row['diffuse'])
            self.assertEqual(rows[row['reverse']]['diffuse'],row['concentrated'])
            if row['type']=='cross':
                self.assertEqual(rows[row['W2']]['other'],row['low'])
                self.assertEqual(rows[row['W2B']]['upper'],row['low'])
                self.assertEqual(rows[row['ST']]['other'],'ST')

    def test_selection(self):
        ids={k:i for i,k in enumerate(g.hf.ARMS)}
        for k in g.REF:
            ids.setdefault(k,len(ids))
        x=np.random.default_rng(331).normal(size=(17,len(ids)))
        cp=np.arange(17)>=8
        h=np.arange(17)%2==0
        refs=[ids[k]for k in g.REF]
        actual=g.matrix(x,cp,[ids[k]for k in g.LOW],np.array([[ids[a],ids[b]]for a,b in g.VIRTUAL]),refs)
        np.testing.assert_array_equal(actual[:,-24:],x[:,refs])
        for (l,u,b,side),(i,j)in zip(g.ACTIONS,g.CHOICES,strict=True):
            expected=np.where(h,np.where(cp if side==g.SIDES[0]else ~cp,x[:,ids[u]],x[:,ids[b]]),x[:,ids[l]])
            np.testing.assert_array_equal(expected,np.where(h,actual[:,j],actual[:,i]))

    def test_axes(self):
        cache={k:(np.arange(6*4).reshape(6,4),np.array([[0,.5,1.,1.]]*2),
                 np.full((5,2,4),.5))for k in g.SPLITS}
        idx=g.SETTINGS.index(('MS0296','CP31','normal',.5))
        risk,mask,grid,axis=g.experiment(idx,cache)
        for m in mask.values():
            np.testing.assert_array_equal(m,[False,True,True,True])
        np.testing.assert_array_equal(axis['joint'],[0,1,2,3,np.inf])
        self.assertEqual(len(g.SETTINGS),672)

    def test_namespace(self):
        self.assertEqual(len(g.block.__globals__['ARMS']),540)
        self.assertEqual(len(g.rb.block.__globals__['ARMS']),1274)
        self.assertEqual(len(g.source.__globals__['ARMS']),550)


if __name__=='__main__':
    unittest.main()
