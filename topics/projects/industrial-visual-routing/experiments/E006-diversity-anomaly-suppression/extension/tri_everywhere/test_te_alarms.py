"""Check packed alarm/ROC draws including whole-group and calibration ties."""
from argparse import ArgumentParser
import time
import unittest
import numpy as np

import te_index as g
import te_alarms as a


def identical(part,codes,state):
    w=a.weights(part,state)
    out=a.compute(part,codes,w)
    earlier=g.draw.estimates(part,codes,state,False)
    v=a.expand(out,w)
    np.testing.assert_array_equal(v[0],earlier['alarms'][:,:,0])
    np.testing.assert_array_equal(v[1],earlier['alarms'][:,:,1])
    np.testing.assert_array_equal(v[2],earlier['rank'])


class CheckWeights(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        a.prepare()

    def test_groups(self):
        rng=np.random.default_rng(41)
        parts=[]
        for i,(c,n)in enumerate(((5,9),(22,16),(40,35),(78,38))):
            v=rng.integers(-3,4,(c+n,14))/8.
            v[:,-1]=0
            v[:,0]=np.nextafter(v[:,1],np.inf)
            labels=np.arange(n)%3
            p=g.fold.Product('x',np.arange(len(v)),c,v,g.fold.canonical(v),labels,
                [str(t//3)for t in range(c)],[str(t//2)for t in range(n)],{})
            parts.append(p)
        for p,state in zip(parts,g.draw.state_order(parts),strict=True):
            identical(p,p.reps,state)

    def test_strict_cut(self):
        n=100
        m=np.repeat(np.array([0,1,2,2,0,0,2,1,2,0]),10)
        values=np.zeros((2*n,3))
        values[n:,1]=1.e-8
        values[:5,2]=2.
        values[n:,2]=1.
        p=g.fold.Product('q',np.arange(2*n),n,values,g.fold.canonical(values),m,
               [str(i)for i in range(n)],[str(i) for i in range(n)],{})
        state=g.draw.state_order([p])[0]
        identical(p,p.reps,state)
        w=a.weights(p,state)
        y=a.expand(a.compute(p,p.reps,w),w)
        np.testing.assert_array_equal(y[0][:,0],[0,20,20])
        np.testing.assert_array_equal(y[1][:,0],[0,40,40])


def smoke(d):
    g.install()
    print(a.prepare(),flush=True)
    _,_,_,parts,*_=g.library(d)
    _,x=g.read_index(d,['code%02d'%i for i in range(len(parts))])
    states=g.draw.state_order(parts)
    for i,p in enumerate(parts):
        code=x['code%02d'%i]
        pick=np.linspace(0,len(code)-1,6,dtype=np.int64)
        identical(p,code[pick],states[i])
        n=1024
        w=a.weights(p,states[i])
        start=time.process_time()
        out=a.compute(p,code[:n],w)
        elapsed=time.process_time()-start
        print(d,i,len(code),int(out[:,-1].sum()),round(elapsed,4),'cpu est',elapsed*len(code)/n,flush=True)


if __name__=='__main__':
    arg=ArgumentParser()
    arg.add_argument('--smoke',choices=(g.t.V,g.t.M))
    ds=arg.parse_args().smoke
    if ds:
        smoke(ds)
    else:
        unittest.main()
