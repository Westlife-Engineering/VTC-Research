"""Check inclusive CP ties, reversed sides, degenerate arms, and signed sample order."""
import argparse
import unittest
import numpy as np
import te_index as g


class TestIndex(unittest.TestCase):
    def test_expand(self):
        spans=np.array([[0,0,0],[0,3,5],[1,1,1],[8,1,2]])
        i,k=g.expand(spans)
        np.testing.assert_array_equal(i,[0,0,0,0,1,8,8])
        np.testing.assert_array_equal(k,[0,3,4,5,1,1,2])

    def test_true_false(self):
        rng=np.random.default_rng(33)
        n=333
        v=rng.integers(-4,12,(n,8)).astype(np.float64)
        v[:,7]=v[:,4]
        v[3,7]=np.nextafter(v[3,7],np.inf)
        p=g.fold.Product('demo',rng.permutation(n),200,v,g.fold.canonical(v),None,None,None,{})
        cp=rng.integers(0,10,n)*.125
        acts=np.array([[2,1,4],[2,4,1],[0,0,3],[1,2,2],[7,4,7],[2,1,4]])
        cuts=np.array([*np.arange(10)/8,np.inf])
        for h in (np.ones(n,bool),np.zeros(n,bool),rng.random(n)>.4):
            u=np.tile(cuts,len(acts))
            row=np.repeat(np.arange(len(acts)),len(cuts))
            out=np.zeros(len(u),np.uint32)
            g.register(p,h,cp,u,g.fold.runs(row),acts,out)
            codes=p.codes()
            g.recover(p,codes,out,h,cp,u,acts[row])
            np.testing.assert_array_equal(out[:11],out[-11:])
            self.assertEqual(out[0],out[21])
            self.assertEqual(out[11],out[10])


def smoke():
    g.install()
    parent=g.tc.check()
    for d in g.DS:
        cal,test,order,parts,hh,cc=g.library(d)
        key='H05-CP31'
        z,r=g.spans(parent,key)
        x,y=g.t.KEYS[g.KEYS.index(key)]
        line,state=g.expand(r[:4])
        groups=g.fold.runs(line)
        for p in parts:
            out=np.zeros(len(line),np.uint32)
            g.register(p,hh[x],cc[:,y],z[state],groups,g.SIDES,out)
            g.recover(p,p.codes(),out,hh[x],cc[:,y],z[state],g.SIDES[line])
        print('signed',d,key,len(r),len(line),len(parts),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--smoke',action='store_true')
    if ap.parse_args().smoke:
        smoke()
    else:
        unittest.main()
