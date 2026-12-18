import itertools
import unittest
import numpy as np
import swap as t


class Test(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(311)
        self.ch=np.asarray([0,0,0,0,1,6,6,6,6,6,5,7,7])
        mask=np.ones(len(self.ch),bool)
        mask[-1]=False
        self.v,self.s,self.x=t.strata(self.ch,mask,np.zeros(20,int))
        self.r=self.rng.normal(size=len(mask))
        self.matches=t.match(self.v,self.x,self.r)

    def test_exhaustive_minimum(self):
        for z in range(12):
            r=self.rng.integers(-10,10,10).astype(float)
            a,b=np.arange(4),np.arange(4,10)
            m=t.match(a,b,r)
            for k,(i,j) in m.items():
                answer=min(np.abs(r[list(v)]-r[list(w)]).sum()
                        for v in itertools.combinations(a,k) for w in itertools.permutations(b,k))
                self.assertEqual(np.abs(r[i]-r[j]).sum(),answer)

    def test_support(self):
        self.assertEqual((len(self.v),len(self.s),len(self.x)),(4,5,3))
        self.assertNotIn(12,self.x)

    def test_unpaired(self):
        tab=t.sample(self.v,self.s,self.x,self.matches,self.rng,4,'random',12)
        self.assertTrue((tab[:,1]==-1).all())
        with self.assertRaises(Exception):
            t.exchange(self.ch,tab,'X','both')

    def test_join(self):
        for k,mode in itertools.product((1,2,3),t.SELECTION):
            inputs=t.sample(self.v,self.s,self.x,self.matches,self.rng,k,mode,11)
            for name in ('V','X'):
                a,b,c=[t.exchange(self.ch,inputs,name,key) for key in t.DIRECTIONS]
                np.testing.assert_array_equal(np.where(b==self.ch,c,b),a)
                self.assertTrue((a[:,-1]==7).all())
                self.assertTrue(np.array_equal(np.sort(a),np.tile(np.sort(self.ch),(11,1))))

    def test_direct(self):
        for n in (4,20,51):
            v=self.rng.integers(-2,4,size=(20,n))
            y=np.arange(n)%3
            results,parts=t.score(v,y)
            for f,x in enumerate(v):
                for i,a in enumerate(x):
                    if y[i]==0:
                        np.testing.assert_array_equal(parts[f,i],np.zeros(2))
                    else:
                        p=((x>=a)&(y>0)).sum()/(x>=a).sum()
                        neg=x[y==0]
                        au=((a>neg).sum()+.5*(neg==a).sum())/len(neg)
                        np.testing.assert_allclose(parts[f,i]*(y>0).sum(),[au,p],atol=1.e-14)
            np.testing.assert_allclose(parts.sum(1),results)

    def test_order(self):
        y=np.arange(20)%2
        v=np.stack([y,1-y,y*0])
        metrics,_=t.score(v,y)
        np.testing.assert_allclose(metrics,[[1,1],[0,.5],[.5,.5]])

    def test_contributions(self):
        y=np.arange(len(self.ch))%3
        idx=t.sample(self.v,self.s,self.x,self.matches,self.rng,3,'matched',13)
        new=t.exchange(self.ch,idx,'V','both')
        a,parts=t.score(new,y)
        b,old=t.score(self.ch[None],y)
        stats=t.probes(new,self.ch,parts,old[0],y,[idx[:,0],idx[:,2]],4.)
        np.testing.assert_allclose(stats[:,:,2:4].sum(1),a-b,atol=1.e-12)
        np.testing.assert_array_equal(stats[:,:2,:2].sum(2),np.full((13,2),3))

    def test_seeds(self):
        for mode in t.SELECTION:
            def one():return t.sample(self.v,self.s,self.x,self.matches,np.random.default_rng(42),3,mode,17)
            np.testing.assert_array_equal(one(),one())
            self.assertGreater(len(np.unique(one()[:,2],axis=0)),1)


if __name__=='__main__':
    unittest.main()
