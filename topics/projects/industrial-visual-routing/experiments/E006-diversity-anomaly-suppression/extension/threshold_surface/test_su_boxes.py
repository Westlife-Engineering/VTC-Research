import unittest
import numpy as np
import su_boxes as a


def objective(u,t,b):
    p,q,l,h=b
    x,y,z,w=a.split(u,t,b)
    real=np.isfinite([x,y,z,w]).all()
    return [(q-p+1)*(h-l+1),(y-x)*(w-z) if real else -1.,
            min((y-x)*1000,(w-z)*100) if real else -1.]


def brute(u,t,m):
    score=np.full(3,-1.)
    for x,y in zip(*np.nonzero(m)):
        for i in range(x+1):
            for j in range(y+1):
                if m[i:x+1,j:y+1].all():
                    score=np.maximum(score,objective(u,t,(i,x,j,y)))
    return score


class Boxes(unittest.TestCase):
    def test_brute(self):
        rng=np.random.default_rng(42)
        for _ in range(160):
            u,t=[np.r_[np.sort(rng.normal(size=rng.integers(1,8))),np.inf]for _ in range(2)]
            m=rng.random((len(u),len(t))) < rng.uniform()
            best=a.boxes(u,t,*np.nonzero(m))
            truth=brute(u,t,m)
            for i,k in enumerate(a.RULES):
                if k not in best:
                    self.assertEqual(-1,truth[i])
                else:
                    p,q,l,r=best[k]
                    self.assertTrue(m[p:q+1,l:r+1].all())
                    self.assertAlmostEqual(truth[i],objective(u,t,best[k])[i])

    def test_unsorted(self):
        v=np.array([1.,2.,3.])
        with self.assertRaises(ValueError):
            a.boxes(v,v,np.array([1,1]),np.array([2,2]))

    def test_high_equivalence(self):
        r=('z','w')
        q={k:np.array([1.,2.,3.,4.,5.,np.inf])for k in (*r,'c')}
        q.update({'c-p-d':np.array([4.,2.,1.,5.,3.]),'z-p-d':q['z'][:-1],
                  'w-p-d':np.array([2.,1.,3.,4.,5.])})
        rows=[]
        codes=[]
        for k,z in enumerate(r):
            for i,c in enumerate(q['c']):
                for j,t in enumerate(q[z]):
                    h=q[z+'-p-d']>=t
                    b=q['c-p-d']>=c
                    for line,(left,upper,other) in enumerate([[0,1,2],[0,1,3],[4,1,3]]):
                        rows.append([k*6+i,line,j])
                        codes.append(np.where(h,np.where(b,upper,other),left))
        cells,h=a.high_codes(q,r,[('p','d')],'c',np.array(rows),np.array([[0,1,2],[0,1,3],[4,1,3]]))
        truth=np.array(codes)
        self.assertTrue(np.array_equal(h,((truth>0)&(truth<4)).sum(1)))
        self.assertTrue(np.array_equal(np.all(cells[:,None]==cells,axis=2),np.all(truth[:,None]==truth,axis=2)))


if __name__=='__main__':
    unittest.main()
