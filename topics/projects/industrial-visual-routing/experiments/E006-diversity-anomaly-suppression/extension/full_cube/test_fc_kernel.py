"""Direct triplet versus the separable P40 kernel, including ties and empty branches."""
import unittest
import time, sys
import numpy as np
from itertools import product
import fc_kernel as m


def direct(x,n,y,branches,triple):
    z=x[np.arange(len(x)),np.asarray(triple)[branches]]
    tau=np.sort(z[:n])[(95*n+99)//100-1]
    test=z[n:]
    cut=np.rint(tau*8)
    merged=np.rint(test*8)
    c=[(active&(y==j)).sum()for active in (test>tau,merged>=cut,merged>cut)for j in (1,0)]
    r=[]; p=[]
    for v in (test,merged):
        positives=v[y>0]
        delta=positives[:,None]-v[y==0]
        r.append(np.mean((delta>0)+.5*(delta==0)))
        p.append(np.mean([(positives>=score).sum()/(v>=score).sum()for score in positives]))
    return np.asarray(c),np.asarray(r),np.asarray(p)


def evaluate(x,n,y,g):
    a=x.shape[1]
    c=np.zeros((a,a,a,6),np.int16)
    r=m.product_scores(x,n,y,g,c)
    p=m.product_scores(x,n,y,g,ap=True)
    return c,np.stack([m.roc_tile(table,0,a)for table in r],axis=-1),np.stack(p,axis=-1)


class Kernel(unittest.TestCase):
    def matching(self,x,n,y,g):
        a=x.shape[1]
        vals=evaluate(x,n,y,g)
        for pos in product(range(a),repeat=3):
            for i,view in enumerate(direct(x,n,y,g,pos)):
                np.testing.assert_allclose(view,vals[i][pos],rtol=0,atol=1e-14 if i else 0)

    def test_mixed(self):
        rng=np.random.default_rng(741)
        y=np.tile(np.array([0,1,2,0,0],np.int8),5)
        for n in (1,19,20,21,95,100,127,200):
            x=rng.normal(size=(n+len(y),5))
            g=rng.integers(0,3,size=len(x),dtype=np.uint8)
            self.matching(x,n,y,g)
            self.matching(np.rint(16*x)/16.,n,y,g)

    def test_empty_and_constant(self):
        y=np.array([0,1,0,0,0,2])
        x=np.ones((46,3))
        for b in range(3):
            g=np.full(46,b,np.uint8)
            self.matching(x,40,y,g)
            v=np.concatenate((np.arange(40),np.array([18,19,33,33,39,37])))[:,None].astype(float)
            self.matching(v+x*[0,-1,2],40,y,g)

    def test_repeated_totals(self):
        rng=np.random.default_rng(219)
        x=rng.integers(-3,12,size=(151,4)).astype(float)/37.
        y=rng.integers(0,3,size=26)
        g=np.arange(151,dtype=np.uint8)%3
        a=np.zeros((4,4,4,6),np.int16)
        for _ in range(3):m.product_scores(x,125,y,g,a)
        np.testing.assert_array_equal(a,3*evaluate(x,125,y,g)[0])


def real():
    import fc_inputs as h
    h.h.install()
    start=time.monotonic()
    data=h.inputs()
    a=len(h.ARMS)
    print('inputs',time.monotonic()-start,a,flush=True)
    coords=np.random.default_rng(508).integers(a,size=(100,3))
    for d in h.DS:
        t0=time.monotonic()
        part=data.products[d][0]
        g=m.branches(part,1,1.25,.435)
        n,y=part.n,part.y
        x=np.ascontiguousarray(part.scores[:,:a])
        c=None if d==h.DS[2]else np.zeros((a,a,a,6),np.int16)
        first=time.monotonic()
        ranks=m.product_scores(x,n,y,g,c,d==h.DS[2])
        elapsed=time.monotonic()-first
        err=0.
        for pos in map(tuple,coords):
            l,u,b=pos
            truth,auc,ap=direct(x,n,y,g,pos)
            if d==h.DS[2]:
                err=max(err,np.max(abs(ap-np.array([z[pos]for z in ranks]))))
            else:
                np.testing.assert_array_equal(truth,c[pos])
                err=max(err,np.max(abs(auc-np.array([z[0,l,u]+z[1,u,b]+z[2,b,l]for z in ranks]))))
        assert err<1e-14
        print(d,part.name,x.shape,np.bincount(g).tolist(),elapsed,err,time.monotonic()-t0,flush=True)
        del ranks,c


if __name__=='__main__':
    if '--real'in sys.argv:real()
    else:unittest.main()
