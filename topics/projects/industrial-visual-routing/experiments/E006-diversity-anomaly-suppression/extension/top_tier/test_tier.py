"""Checks for single-band interventions with no test-set frequency matching."""
import unittest
import numpy as np
from common6 import ALL
import tier_assess as a
from tier_assess import p


class TestTier(unittest.TestCase):
    def setUp(self):
        r=np.random.default_rng(5)
        self.x=r.normal(1.,2.,(13,4))
        self.y=r.normal(0.,1.,(32,4))
        self.q=r.normal(0.,1.,(32,len(p.FORMULA)))
        self.old=np.array([p.HOST[0]]*len(self.x))

    def test_history(self):
        v,_=p.route(self.x,self.q,self.y,self.old)
        w,_=p.old.route(self.x,self.q,self.old)
        left=[p.PATHS.index(k) for k in p.CHECKS]
        right=[p.old.PATHS.index(k) for k in p.CHECKS.values()]
        self.assertEqual(len(left),199)
        np.testing.assert_array_equal(v[:,left],w[:,right])

    def test_shift(self):
        u,h=p.route(self.x,self.q,self.y,self.old)
        data=np.arange(len(u)*len(ALL),dtype=float).reshape(len(u),-1)
        score=p.gather(data,u,h)
        self.assertEqual(score.shape,(len(u),8581))
        for id in [p.P3,*a.DEV,p.PATHS[-1]]:
            j=p.PATHS.index(id)
            response=data[np.arange(len(u)),u[:,j]]
            np.testing.assert_array_equal(score[:,p.ARMS.index(id)],response)
            np.testing.assert_array_equal(score[:,p.ARMS.index('REM_'+id)],response-h[:,j])
            np.testing.assert_array_equal(score[:,p.ARMS.index('ONLY_'+id)],data[:,ALL.index('AP192')]+h[:,j])

    def test_one_image(self):
        a1,_=p.interventions(self.x,self.y)
        a2,_=p.interventions(self.x[5:6],self.y)
        for k in a1:
            self.assertEqual(a1[k][5],a2[k][0])

    def test_level_factorization(self):
        v,_=p.interventions(self.x,self.y)
        for s in p.SOURCE:
            for t in p.T:
                base=v[s,t,'base','']
                low=v['minimum',t,'base','']
                cap=v[s,t,'cap',0.]
                np.testing.assert_array_equal(base+low,v[s,t,'top','']+v[s,t,'lower',''])
                np.testing.assert_array_equal(cap==3,low==3)
                self.assertTrue(np.all((cap==base)|((base==3)&(cap==2))))

    def test_equality(self):
        z=np.array([[2.75,2.75,2.75,2.75],[2.75,1.,2.75,2.75],[2.74,1.,2.75,2.75]])
        v,_=p.interventions(z,self.y)
        np.testing.assert_array_equal(v['MS1339',2.,'base',''],[3,3,2])
        np.testing.assert_array_equal(v['MS1339',2.,'cap',0.],[3,2,2])
        np.testing.assert_array_equal(v['MS1339',2.,'top',''],[3,0,2])

    def test_empty_top(self):
        x=np.array([[2.75,1.,2.75,2.75]])
        v,s=p.interventions(x,np.zeros((12,4)))
        self.assertEqual(s['MS1339',2.,0.]['normal_top'],0)
        self.assertEqual(v['MS1339',2.,'matched',0.][0],3)

    def test_tied_reference(self):
        x=np.full((12,4),3.)
        x[:7,1]=0.
        v,s=p.interventions(x,x)
        self.assertEqual(s['MS1339',2.,0.]['normal_ties'],5)
        self.assertTrue((v['MS1339',2.,'matched',0.]==2).all())

    def test_continuous_reference(self):
        _,s=p.interventions(self.y,self.y)
        self.assertTrue(all(r['normal_match']==r['normal_pass'] for r in s.values()))

    def test_corrupt(self):
        with self.assertRaises(ValueError):
            p.interventions(self.x,self.y[:11])
        self.x[2,1]=np.nan
        with self.assertRaises(ValueError):
            p.interventions(self.x,self.y)

    def test_pairs(self):
        ids=set(p.ARMS)
        self.assertEqual(len(a.families()['matched']),1188)
        for group in a.families().values():
            self.assertEqual(len(set(group)),len(group))
            self.assertTrue(all(u in ids and v in ids and u!=v for u,v in group))
        for group in a.contrasts().values():
            self.assertTrue(all(abs(sum(t for _,t in terms))<1.e-12 for _,terms in group))


if __name__=='__main__':
    unittest.main()
