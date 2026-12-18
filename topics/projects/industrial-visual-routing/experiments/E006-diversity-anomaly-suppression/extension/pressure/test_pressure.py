import unittest
from types import SimpleNamespace
import numpy as np
import study as st


class Numerics(unittest.TestCase):
    def test_components(self):
        a=np.array([2,1,3,4,2])
        f=np.array([7,5,6,5,4])
        u=np.array([.5,.75,.9,.75,.8])
        controls=[0,1]
        ok=st.strict('VisA',a,f,u,u,controls)
        self.assertEqual(ok.tolist(),[False,False,False,True,False])

    def test_kolektor(self):
        a=np.arange(4)
        ap=np.array([.6,.6,.58,.60000001])
        np.testing.assert_array_equal(st.strict('KSDD2',a,a,a,ap,[0]),[False,False,False,True])

    def test_tolerance(self):
        a=np.array([1,2,2])
        u=np.array([.6,.6-5.e-15,.6-2.e-14])
        np.testing.assert_array_equal(st.strict('MVTec',a,-a,u,u,[0]),[False,True,False])

    def test_joint(self):
        matrix=np.random.default_rng(943).normal(size=(23,1155))
        ref=[2,5,1033]
        keep=np.arange(11,1150)
        for k in ('ap','fp'):
            x,y=st.bound(matrix,keep,ref,k)
            z=matrix[1:]-matrix[0]
            err=(z[:,keep,None]-z[:,None,ref])*(-1 if k=='fp' else 1)
            np.testing.assert_allclose(x,abs(err).max((1,2)),atol=1.e-15)
            np.testing.assert_allclose(y,err.max((1,2)),atol=1.e-15)

    def test_alarms(self):
        q=[dict(category='a',micro=v==1,gold=v>0) for v in (1,0,2,0)]
        x=np.array([[0.,2.],[-1.,1.],[1.e-6,1.],[.25,-4.]])
        cal=SimpleNamespace(cuts={'a':{'a':0.,'b':1.}},arm_ids=('a','b'))
        data,cuts=st.collect(q,x,cal)
        self.assertEqual(data[0,1].tolist(),[[0,1],[1,0],[1,1]])
        self.assertEqual(data[0,2].tolist(),[[0,1],[1,0],[0,1]])
        self.assertEqual(data[0,0].tolist(),[[1,1],[1,1],[2,2]])

    def test_signature(self):
        x=np.resize(np.array([1.,2.,1.]),(11,3))
        y=x.copy()
        y[-1,2]+=1.e-13
        s=st.signature(x)
        self.assertEqual(s[0],s[2])
        self.assertNotEqual(s[2],st.signature(y)[2])
        self.assertEqual(s,st.signature(x.astype('>f8')))

    def test_roster(self):
        raw=st.lib.labels()
        self.assertEqual(len(st.lib.ids(raw)),37398)
        self.assertEqual(len(st.REF),24)
        self.assertEqual(len(raw['P20e']),1056)
        self.assertEqual(len(st.lib.WITNESS),7)


if __name__=='__main__':
    unittest.main()
