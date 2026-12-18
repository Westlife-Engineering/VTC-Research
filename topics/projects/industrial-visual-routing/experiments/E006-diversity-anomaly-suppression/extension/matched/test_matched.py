import itertools
import unittest
import numpy as np

import balanced as b
import assess_matched as report


class Match(unittest.TestCase):
    def setUp(self):
        self.gen=np.random.default_rng(622)
        self.n=9
        self.u=self.gen.uniform(-1,1,(self.n,len(b.OPS),len(b.HOST)))
        self.risk=np.arange(self.n)>=4
        self.y=self.gen.normal(size=(32,20))
        self.base={a:self.gen.integers(0,20,self.n) for a in b.BASE}
        self.base['AP192'][:]=b.ANCHOR
        self.coin=b.coins([f'{j:064x}' for j in range(self.n)])

    def run_route(self):
        return b.route(self.u,self.base,self.risk,self.coin,self.y)

    def test_support(self):
        mu=np.array([0.,0.,4.,5.,6.,8.,12.])
        l,r,p=b.supports(mu,3)
        self.assertEqual(len(l),10)
        self.assertEqual(set(zip(l[1:],r[1:])),set(itertools.product(range(3),range(4,7))))
        np.testing.assert_allclose(mu[l]*(1.-p)+mu[r]*p,5.,atol=1.e-14)
        self.assertEqual(len(b.supports(mu,3,.1)[0]),2)
        self.assertEqual(len(b.supports(mu,0,.01)[0]),2)
        self.assertEqual(b.supports(mu,1,.01)[0].tolist(),[1,0])
        self.assertEqual(len(b.supports(np.ones(20),3)[0]),20)

    def test_reference(self):
        mu=np.array([0.,1.,2.,3.,4.])
        u=np.array([[[0.,-2.,0.,1.,4.],[0.,0.,1.,0.,1.]]])
        _,actual=next(b.extrema(mu,np.array([2]),u,1.))
        for tag,goal in (('high',[2.,1.]),('low',[-.5,0.])):
            l,r,p,g=actual[tag]
            np.testing.assert_allclose(g+u[:,:,2],[goal])
        self.assertEqual(int(actual['high'][0][0,1]),2)

    def test_tie(self):
        self.u[:]=3.
        q,shift,var,effect=self.run_route()
        for j,a in enumerate(b.PATHS):
            v=b.DESIGN[a]
            target=b.HOST[self.base[v['base']]] if v['group']!='free' else b.HOST[0]
            np.testing.assert_array_equal(q[:,j],np.broadcast_to(target,(self.n,)))
        self.assertEqual(np.max(abs(effect)+abs(var)),0.)

    def test_coin(self):
        expected=[.07224082643665697,.6300587372599911,.9101287370723186]
        self.assertEqual(b.coins(['e'*64])[0].tolist(),expected)
        self.assertTrue(((self.coin>=0.)&(self.coin<1.)).all())
        self.assertEqual(np.unique(self.coin).size,self.coin.size)
        self.assertEqual(b.coins(['a'*64,'a'*64])[0].tolist(),b.coins(['a'*64])[0].tolist())

    def test_moments(self):
        q,shift,var,effect=self.run_route()
        mu=self.y.mean(0)
        for t,idx in self.base.items():
            for i,j in enumerate(idx):
                for cap in ((1.,.25,.5) if t in ('AP192','EL0580') else (1.,)):
                    l,r,p=b.supports(mu,j,cap)
                    for op in (b.FOCUS[2],b.FOCUS[5]):
                        x=self.u[i,b.OPS.index(op)]
                        reward=x[l]+p*(x[r]-x[l])
                        for f,k in (('high',reward.argmax()),('low',reward.argmin())):
                            z=b.PATHS.index(b.key(t,op,f,cap,314))
                            want=r[k] if self.coin[i,1]<p[k] else l[k]
                            self.assertEqual(q[i,z],b.HOST[want])
                            self.assertAlmostEqual(shift[i,z],mu[want]-mu[b.ANCHOR],14)
                            self.assertAlmostEqual(var[i,z],p[k]*(1.-p[k])*(mu[l[k]]-mu[r[k]])**2,14)
                            self.assertAlmostEqual(effect[i,z],reward[k]-x[j],14)

    def test_direction(self):
        for arr in self.run_route():
            for a,v in b.DESIGN.items():
                if v['group']=='risk':
                    use=self.risk if v['direction']=='rise' else ~self.risk
                    def plain(k):
                        return arr[:,b.PATHS.index(b.changed(a,direction=k))]
                    np.testing.assert_array_equal(arr[:,b.PATHS.index(a)],np.where(use,plain('high'),plain('low')))

    def test_retrieve(self):
        q,shift,_,_=self.run_route()
        old=self.gen.normal(size=(self.n,len(b.ALL)))
        replay=b.gather(old,q,shift)
        self.assertEqual(replay.shape,(self.n,len(b.ARMS)))
        for a in b.PATHS[::7]:
            j=b.PATHS.index(a)
            np.testing.assert_array_equal(replay[:,b.ARMS.index(a)],old[np.arange(self.n),q[:,j]])
            np.testing.assert_allclose(replay[:,b.ARMS.index('REM_'+a)]+shift[:,j],replay[:,b.ARMS.index(a)],atol=1.e-14)
            np.testing.assert_allclose(replay[:,b.ARMS.index('ONLY_'+a)]-shift[:,j],old[:,b.ALL.index('AP192')],atol=1.e-14)
        q[0,0]=b.ALL.index('D')
        with self.assertRaises(Exception):
            b.gather(old,q,shift)

    def test_structure(self):
        self.assertEqual(len(b.BALANCED),1992)
        valid=set(b.ARMS)
        self.assertEqual(len(set(b.PATHS)),2113)
        for rows in report.families().values():
            self.assertEqual(len(rows),len(set(rows)))
            self.assertTrue(all(a in valid and z in valid and a!=z for a,z in rows))
        groups=report.contrasts()
        self.assertEqual({k:len(v) for k,v in groups.items()},
                         dict(mean_parent=664,mean_direction=332,mean_cap=128,mean_gate=64))
        for v in groups.values():
            for tag,terms in v:
                self.assertAlmostEqual(sum(w for a,w in terms),0.,14)
                self.assertAlmostEqual(sum(abs(w) for a,w in terms),2.,14)
                self.assertTrue(all(a in valid for a,w in terms))
                self.assertEqual(len(set(a for a,w in terms)),len(terms))


if __name__=='__main__':
    unittest.main()
