import unittest
import numpy as np
import tri_select as t
import tri_replay as r


class ReplayTests(unittest.TestCase):
    def test_tied_thresholds(self):
        x=np.array([.4,.5,.6,.8])
        h=np.array([1,1,1,0],bool)
        for i,truth in enumerate(([2,1,1,0],[1,2,2,0])):
            np.testing.assert_array_equal(t.route(.5,h,x,t.td.LABEL[i]),truth)

    def test_components(self):
        l,u,b=t.TRIPLES[5967]
        q=dict(low=l,upper=u,other=b)
        a=t.roles(q)
        names=lambda k:tuple(t.UNION[n]for n in a[k])
        self.assertEqual(names('W'),(l,u,b))
        self.assertEqual(names('W2'),(l,u,l))
        self.assertEqual(names('W2B'),(l,l,b))
        self.assertEqual(names('Rev'),(l,b,u))
        self.assertEqual(names('GU'),(l,u,u))
        self.assertEqual(names('GB'),(l,b,b))
        self.assertEqual(names('Bm'),names('W'))
        self.assertEqual(len(t.UNION),len(set(t.CHOICES)|set(t.REF)))

    def test_criteria(self):
        a=np.zeros((4,13))
        a[:,0]=1
        a[1,1]=1
        a[2,7]=-1e-5
        a[3,8]=1e-5
        np.testing.assert_array_equal(r.wins(t.M,a,np.zeros_like(a)),[1,0,0,1])
        np.testing.assert_array_equal(r.wins(t.K,a,np.zeros_like(a)),[0,0,0,1])

    def test_centers(self):
        axis=dict(joint=np.r_[1.,2.,3.,np.inf],used=np.array([[3,2,1,0],[0,1,2,3]]))
        spans=np.array([[0,t.PAN.index('full_all'),1,2]])
        row=t.materialize('H04-CP48',axis,spans,0,5967,0,1,2,'full_all')
        self.assertEqual((row['U'],row['B'],row['t'],row['state']),(2,1,2.,1))
        self.assertEqual(row['full_all'],1)
        self.assertEqual(row['drop_all'],0)


if __name__=='__main__':
    unittest.main()
