"""Small exact rational oracles for every open interval and every singleton."""
from fractions import Fraction
import unittest
import numpy as np
import crossings as c


def ref(groups,g):
    total=np.zeros(5)
    for cal,test in groups:
        score=[a-g*b for a,b,*_ in test]
        cutoff=sorted(a-g*b for a,b in cal)[(95*len(cal)+99)//100-1]
        y=[int(z[2]) for z in test]
        pos=sum(y)
        neg=len(y)-pos
        for i,s in enumerate(score):
            if s>cutoff:
                total[2 if y[i] else 1]+=1
                total[0]+=int(test[i][3])
            if y[i]:
                above=[y[j] for j,v in enumerate(score) if v>=s]
                total[3]+=sum((1. if s>v else .5 if s==v else 0.) for j,v in enumerate(score)
                         if not y[j])/(pos*neg*len(groups))
                total[4]+=sum(above)/(len(above)*pos*len(groups))
    return total


class Tests(unittest.TestCase):
    def compare(self,groups):
        keys,mat=c.sweep(groups)
        roots=[Fraction(*k) for k in keys]
        if roots:
            probes=[roots[0]-1,*roots,roots[-1]+1]
            probes.extend((a+b)/2 for a,b in zip(roots,roots[1:]))
        else:
            probes=[0]
        self.assertEqual(set(c.column(keys,g) for g in probes),set(range(len(mat))))
        for g in probes:
            np.testing.assert_allclose(mat[c.column(keys,g)],ref(groups,g),atol=5.e-14,rtol=0.)
        return keys,mat

    def test_random(self):
        rng=np.random.default_rng(23)
        for _ in range(10):
            groups=[]
            for k in (2,3):
                cal=[tuple(map(int,x)) for x in rng.integers(-4,5,size=(20*k,2))]
                test=[(int(a),int(b),i%2,i%4==1)
                    for i,(a,b) in enumerate(rng.integers(-3,4,size=(k+6,2)))]
                groups.append((cal,test))
            self.compare(groups)

    def test_identical(self):
        k,x=self.compare([([(1,3)]*20,[(1,3,1,1),(1,3,0,0)])])
        self.assertEqual(k,[])
        np.testing.assert_array_equal(x,[[0,0,0,.5,.5]])

    def test_floor(self):
        initial,changes=c.alarm(0,0,[(-1,0)]*18+[(0,-1),(0,1)],19)
        self.assertEqual((initial,changes),(1,[((0,1),-1,1)]))

    def test_near(self):
        big=2**61
        q=[(big,1,0,0),(big+1,1,0,0),(0,0,1,1),(1,0,1,0)]
        k,x=self.compare([([(0,0)]*2,q)])
        self.assertLess(len(set(float(Fraction(*r)) for r in k)),len(k))

    def test_nonintegral(self):
        a=c.integer_rows([1.e-10,33.,1.e4],[.51,-8.5,.15])
        self.assertEqual(Fraction(*a[0]),Fraction(1.e-10)/Fraction(.51))
        self.assertEqual(Fraction(a[0][0],a[1][0]),Fraction(1.e-10)/33)
        with self.assertRaises(ValueError):
            c.integer_rows([np.inf],[2.])

    def test_tied_classes(self):
        self.compare([([(1,1),(2,2)],[(0,0,1,1),(1,1,1,0),(2,2,0,0),(5,1,0,0)])])

    def test_spans(self):
        roots=[(-1,5),(1,1),(5,1)]
        self.assertEqual(c.segment(roots,1,1)['left'],'-1/5')
        self.assertEqual(c.segment(roots,1,1)['point'],1)
        self.assertEqual(c.segment(roots,0,3)['include_right'],1)
        self.assertEqual(c.segment(roots,2,6)['right'],'+inf')

    def test_closed_inequality(self):
        k,x=self.compare([([(1,2)]*7,[(1,1,1,1),(4,-1,0,0)])])
        self.assertEqual(x[c.column(k,0),0],0.)
        self.assertEqual(x[c.column(k,Fraction(1,2)),0],1.)


if __name__=='__main__':
    unittest.main()
