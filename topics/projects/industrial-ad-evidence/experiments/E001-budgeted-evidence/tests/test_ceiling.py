"""Exhaustive small finite populations for early stopping and shuffled controls."""
import unittest
import itertools
import numpy as np
from reexpand.ceiling import ceiling,evaluate,shuffled
from reexpand.lowgate import lowgate


class Ceiling(unittest.TestCase):
    def test_top_2(self):
        x=np.zeros((21,784),dtype=np.float32)
        x[:,17]=np.arange(21)
        x[:,18]=6
        np.testing.assert_array_equal(ceiling(x,1),np.maximum(6,np.arange(21)))
        np.testing.assert_array_equal(ceiling(x,2),(np.arange(21)+6)/2)
        g=dict(lowgate(x))
        np.testing.assert_array_equal(g["top2.rank4"]>0,np.arange(21)>3)
        self.assertEqual(sum(g["top1.rank1"][:16]<0),7)
        with self.assertRaises(ValueError):
            ceiling(x[:,1:],2)

    def test_edges(self):
        cap=np.array([-4,0,1,np.nextafter(1.,2.),4])
        x=np.array([2,1,1,2,-1.])
        t=np.array([-4.,0,1,2,4])
        go,live=evaluate(cap,x,t)
        np.testing.assert_array_equal(live,np.minimum(cap,x)[:,None]>t)
        self.assertFalse(go[0].any())
        self.assertFalse(live[-1,1:].any())
        with self.assertRaises(ValueError):
            evaluate(cap,x,np.array([np.nan]))

    def test_permutation(self):
        cap=np.array([1.,3.,2.,-4.])
        score=np.array([2.,2.,4.,4.])
        a=np.array([0.,1.,3.,3.,4.])
        b=np.array([2.,1.,3.,2.,1.])
        x=np.array(list(itertools.permutations(cap)))
        d=np.array(list(itertools.permutations(a)))
        for n in (3,5):
            for r in (1,2):
                table=shuffled(cap,score,a,b,n,r)
                ix=np.array(list(itertools.combinations(range(5),n)))
                z=np.sort(np.minimum(d,b)[:,ix],axis=-1)[:,:,-r]
                m=np.minimum(x,score)
                for key,left,right in (("both",m,z.ravel()),("query",m,z[0]),("donor",m[:1],z.ravel())):
                    empirical=(left[:,:,None]>right).mean((0,2))
                    np.testing.assert_allclose(empirical,table[key])
                np.testing.assert_allclose((cap[:,None]>z.ravel()).mean(1),table["shuffled_calls"])


if __name__=="__main__":
    unittest.main()
