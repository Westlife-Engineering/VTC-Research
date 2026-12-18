"""Small independent witnesses of joint threshold and rank calculations."""
import unittest
from collections import defaultdict
import numpy as np
import common_shift as s


class Curves(unittest.TestCase):
    def test_moments(self):
        rng=np.random.default_rng(7)
        for n in (12,32):
            u=rng.integers(-32768,32767,(n,20))
            v=u.astype(float)/s.DEN
            a=s.offsets(v)
            self.assertEqual(a[s.LOW],0)
            np.testing.assert_array_equal(a,(u.sum(0)-u[:,s.LOW].sum())*(96//n))
            np.testing.assert_array_equal(s.lattice(v)/s.UNIT,v)
        v[0,0]+=1/(2*s.DEN)
        with self.assertRaises(ValueError):
            s.lattice(v)

    def test_merging(self):
        rng=np.random.default_rng(541)
        for _ in range(10):
            examples=[]
            curves=[]
            for j,n in enumerate((16,7,11,22,19)):
                v=rng.integers(-6,7,n)
                y=rng.integers(0,3,n)
                y[0],y[1]=1,0
                c=rng.integers(-9,9,n+3)
                a=rng.random(n)<j/4
                b=rng.random(n+3)<(1-j/4)
                examples.append((v,a,y,c,b))
                curves.append(s.sweep(y,a,v,b,c))
            p,z=s.aggregate(curves)
            for step in range(-40,41):
                zz=np.stack([s.direct(*item,step,False) for item in examples])
                i=s.location(p*2,step)
                np.testing.assert_allclose(z[i,:2],np.mean(zz[:,:2],axis=0),atol=1.e-13,rtol=0)
                np.testing.assert_array_equal(z[i,2:],zz[:,2:].sum(0))
            ref=s.aggregate(curves[:2])
            common,a,b=s.intersect((p,z),ref)
            for step in range(-40,41):
                i=s.location(common*2,step)
                np.testing.assert_array_equal(a[i],z[s.location(p*2,step)])
                np.testing.assert_array_equal(b[i],ref[1][s.location(ref[0]*2,step)])

    def test_ranges(self):
        u=np.arange(0,5)*s.UNIT
        states=[1,0,0,1,0,1,1,1,1,0,1]
        self.assertEqual(s.runs(states),[(0,0),(3,3),(5,8),(10,10)])
        self.assertEqual(s.row_at(u,states),dict(segments=4,open_segments=3,points=1,
                                                 unbounded=2,widest_bounded=2.))
        self.assertEqual(s.row_at(u,np.zeros(11))['segments'],0)
        self.assertEqual(s.row_at(np.empty(0),[True])['unbounded'],1)
        self.assertEqual(s.row_at(u,[0,0,1,0,0,0,0,0,0,0,0])['widest_bounded'],1.)

    def test_assignment(self):
        labels=np.repeat(np.arange(3),7)
        high=np.arange(21)%2==0
        valid=np.arange(21)%7!=0
        baseline=np.tile(np.array([0,0,1,1,1,2,3]),3)
        masks,free,z=s.assign(labels,baseline,valid,high,[1])
        np.testing.assert_array_equal(z%2,np.tile([0,0,1,1,1,1,1],3))
        np.testing.assert_array_equal(masks[0],high)
        np.testing.assert_array_equal(free,(np.arange(21)%7>=2))
        for k in range(6):
            use=z==k
            self.assertTrue((masks[:,use].sum(1)==high[use].sum()).all())
        self.assertTrue((masks[:,~valid]==high[~valid]).all())

    def test_reassignment_family(self):
        z=np.zeros((len(s.SIGNAL),s.B,2,20,2),np.float64)
        z[:,0,0,s.HIGH,0]=.3
        t=defaultdict(list)
        s.inference('ds','all',z,t)
        a=t['residual']
        self.assertEqual(len(a),304)
        self.assertEqual(sum(r['joint']==1 for r in a),4)
        self.assertEqual(sum(r['joint']==s.B for r in a),300)
        self.assertEqual(set(r['family'] for r in a),{152})


if __name__=='__main__':
    unittest.main()
