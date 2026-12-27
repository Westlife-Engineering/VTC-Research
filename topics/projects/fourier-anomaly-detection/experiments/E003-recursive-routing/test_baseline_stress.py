"""D120 synthetic checks on metric order, ties and omitted-product independence."""
from fractions import Fraction
import unittest
import numpy as np
import baseline_stress as b


class Stress(unittest.TestCase):
    def test_exact_order(self):
        rng=np.random.default_rng(42)
        den=rng.integers(1,100,size=(2,54,3))
        num=(rng.random(size=(2,54,16,3))*(den[:,:,None,:]+1)).astype(int)
        den[:,0]=100
        num[:,0]=0
        num[:,0,:,0]=15
        num[:,0,:,1]=30
        num[:,0,:,2]=5
        num[:,0,0,2]=6
        num[:,0,2:4,1]=31
        for n in (4,16):
            w=b.choose(num,den,n)
            self.assertEqual(w[0],2)
            for i in range(len(w)):
                def key(a):
                    tiny,recall,fpr=[sum(Fraction(int(num[d,i,a,k]),int(den[d,i,k]))
                                           for d in (0,1)) for k in range(3)]
                    return -tiny,fpr,-recall,a
                self.assertEqual(w[i],min(range(n),key=key))

    def test_selection_excludes_held_out_labels(self):
        parts={}
        number=8
        for i,d in enumerate(b.am.DS):
            for j in range(3):
                num=np.zeros((number,4,3),int)
                num[:,:,0]=num[:,:,1]=[[i+2,j,1,j+2]]*number
                den=np.full((number,3),10)
                parts[d,j]=(num,den,None)
        counts,den=b.totals(parts)
        x,y,z=b.rivals(parts,counts,den,4)
        self.assertTrue((y==3).all())
        np.testing.assert_array_equal(x[:,:,0],x[:,:,1])
        key=(b.am.DS[0],0)
        parts[key][0][:,1,:2]=10
        parts[key][0][:,3,:2]=0
        updated=b.rivals(parts,*b.totals(parts),4)
        np.testing.assert_array_equal(updated[2][key],z[key])
        self.assertFalse((updated[1]==y).all())
        folded=np.zeros_like(updated[0][:,:,2])
        for k,(a,c,_) in parts.items():
            other={r:v for r,v in parts.items() if k!=r}
            indices=b.choose(*b.totals(other),4)
            np.testing.assert_array_equal(indices,updated[2][k])
            for i,arm in enumerate(indices):
                folded[b.am.DS.index(k[0]),i]+=a[i,arm]
        np.testing.assert_array_equal(folded,updated[0][:,:,2])

    def test_curve_retains_same_opponent(self):
        num=np.array([[[[6,8,1],[8,8,7]],[[9,10,4],[5,8,1]]],
                      [[[5,7,2],[3,7,5]],[[6,8,3],[7,8,1]]]])
        den=np.ones((2,2,3),int)*10
        w=b.choose(num,den,2)
        np.testing.assert_array_equal(w,[0,0])
        val=b.percent(num,den)
        self.assertEqual(val[2,0,0,0],55.)
        self.assertEqual(val[2,0,0,2],15.)
        with self.assertRaises(AssertionError):
            b.choose(num,np.zeros_like(den),2)

    def test_coverage(self):
        self.assertEqual(len(set(b.SIMPLE)),16)
        self.assertEqual(b.ARMS[-1],b.R)
        self.assertEqual(b.config()["pred"],["R01","R03","R13","R69"])
        self.assertEqual(b.config()["samples"],["A","calibration"])


if __name__=="__main__":
    unittest.main()
