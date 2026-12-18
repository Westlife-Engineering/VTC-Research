import unittest
import numpy as np
import reassign as p
import run_check as s
import assess_reassign as a


class TestShuffle(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(511)
        self.x=self.rng.integers(0,20,51)
        self.code=np.arange(51)%4
        self.eligible=np.arange(51)>2
        self.u=self.rng.normal(size=51)
        self.y=self.rng.normal(size=len(p.HOST))

    def test_size(self):
        self.assertEqual(len(p.PATHS),26)
        self.assertEqual(len(p.SUB),156)
        self.assertEqual(len(p.ARMS),len(p.ALL)+26*3+26*6*8*4)

    def test_ranks(self):
        ranks=p.rank(np.array([5,3,5,1,2]),5)
        self.assertEqual(ranks.tolist(),[3,2,3,0,1])

    def test_same_image(self):
        q=[{'category':'c','group_id':g} for g in (2,1,2,3,8)]
        self.assertEqual(p.region(q,'c')[1].tolist(),[False,True,False,True,True])

    def test_counts(self):
        cases=p.shuffle(self.x,self.code,self.eligible,33)
        for k in range(4):
            values=np.sort(cases[:,self.code==k],axis=1)
            self.assertTrue(np.all(values==values[:1]))
        self.assertTrue(np.all(cases[:,:3]==self.x[:3]))
        np.testing.assert_array_equal(cases[0],self.x)

    def test_donor(self):
        cases=p.shuffle(self.x,self.code,self.eligible,33)
        gate,mag=s.donor(self.x,self.code,self.eligible,33,self.u+2,cases)
        self.assertGreater(gate.max(),2)
        self.assertEqual((gate[0],mag[0]),(0,0))

    def test_strata(self):
        z=self.u+2
        for name in ('gate','joint'):
            code=p.blocks(name,z,z,self.x,self.y)
            cases=p.shuffle(self.x,code,self.eligible,23)
            crossed,_=s.donor(self.x,code,self.eligible,23,z,cases)
            self.assertEqual(crossed.max(),0)
        for name in ('profile','joint'):
            code=p.blocks(name,z,z,self.x,self.y)
            cases=p.shuffle(self.x,code,self.eligible,23)
            self.assertTrue(np.all(p.rank(self.y,4)[cases]==p.rank(self.y,4)[self.x]))

    def test_shared_permutation(self):
        x=np.where(self.x>10,2,1)
        other=np.where(x==2,16,1)
        a=p.shuffle(x,self.code,self.eligible,55)
        b=p.shuffle(other,self.code,self.eligible,55)
        np.testing.assert_array_equal(a==2,b==16)

    def test_remove(self):
        test=self.rng.normal(size=(51,len(p.ALL)))
        rows=p.shuffle(self.x,self.code,self.eligible,31)
        raw,removed,only,restore=p.responses(test,rows,self.y)
        np.testing.assert_allclose(raw-removed,only-test[None,:,p.HOST[p.ANCHOR]],atol=1.e-14)
        np.testing.assert_array_equal(restore[0],raw[0])
        np.testing.assert_allclose(restore-removed,np.broadcast_to(raw[:1]-removed[:1],raw.shape),atol=1.e-14)

    def test_layout(self):
        raw=self.rng.normal(size=(51,len(p.ALL)))
        block=np.full((len(raw),len(p.ARMS)),np.nan)
        block[:,:s.A]=raw
        check=[]
        for h,(i,j) in enumerate(p.SUB):
            r=p.shuffle(self.x,self.code,self.eligible,5+h,8)
            x=p.responses(raw,r,self.y)
            s.subset(block,np.arange(len(raw)),h,x)
            check.extend(y[1:] for y in x)
        self.assertTrue(np.isfinite(block).all())
        np.testing.assert_array_equal(np.vstack(check),block[:,s.B:].T)

    def test_absent_moves(self):
        constant=np.full(51,4)
        r=p.shuffle(constant,self.code,self.eligible,9)
        x=self.rng.normal(size=(51,len(p.ALL)))
        scores=p.responses(x,r,self.y)[0]
        values=s.measure(scores,np.zeros(len(scores)),self.rng.integers(0,3,len(x)),r,self.y,
                         (np.zeros(len(scores)),np.zeros(len(scores))),
                         (np.zeros((len(x),20)),np.zeros((len(x),20),bool)))
        self.assertTrue(np.all(values[:,:6]==values[0,:6]))
        self.assertTrue(np.all(values[:,6:]==0.))

    def test_contrasts(self):
        k=a.comparisons()
        self.assertEqual(len(k['direction']),96)
        for key,terms in k.items():
            for _,term in terms:
                self.assertAlmostEqual(sum(v for _,v in term),0.)
                self.assertTrue(all(v in p.ARMS for v,_ in term))

    def test_reassignment_metrics(self):
        g=self.rng.normal(size=(len(p.ARMS),6))
        entries=np.empty((len(p.SUB),4,9,6))
        entries[:,:,1:]=g[s.B:].reshape(len(p.SUB),4,8,6)
        for h,(i,j) in enumerate(p.SUB):
            entries[h,:,0]=g[[s.A+3*i+k%3 for k in range(4)]]
        self.assertEqual(a.check_rows(entries,g),0)
        entries[-1,-1,-1,0]+=1
        with self.assertRaises(Exception):
            a.check_rows(entries,g)


if __name__=='__main__':
    unittest.main()
