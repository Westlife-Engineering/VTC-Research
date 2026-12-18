"""Compare the fast mask against all twelve readings of every reference, including exact ties."""
from types import SimpleNamespace
import unittest
import numpy as np
import fc_panel as v
from fc_scan import h,ev,p,DS,TOL,EPS,native

class Comparisons(unittest.TestCase):
    def matching(self,a,lo,hi,rng):
        refs={}
        for d in DS:
            refs[d]={'alarm':rng.integers(0,31,(3,2,24)),'auc':rng.uniform(.45,.57,(2,24)),
                     'ap':rng.uniform(.35,.70,(2,24))}
            for m in range(2):
                refs[d]['alarm'][:,:,m]=[20,15]
            refs[d]['auc'][:,:4]=.5
            refs[d]['ap'][:,:4]=.65
        data=SimpleNamespace(references=refs)
        counts=[rng.integers(0,31,(hi-lo,a,a,6),dtype=np.int16)for _ in range(2)]
        ranks=[rng.uniform(.11,.22,(2,3,a,a))for _ in range(2)]
        ap=[rng.uniform(.2,.9,(hi-lo,a,a))for _ in range(2)]
        for c in counts:
            c[0,:,:,:]=[22,14,21,13,20,14]
        for r in ranks:r[0,0]=.5;r[0,1:]=0.
        ap[0][0,:,:]=.65
        ap[1][0,0,0]=.65+EPS/2
        n=(hi-lo)*a*a
        out=np.empty(n,np.uint64)
        prepared=v.prepare(data)
        self.assertEqual(0,v.kernel()[0](a,lo,hi,v.LIMIT,EPS,*counts,*ranks,*ap,*prepared,out))
        raw=np.full(n,ev.FULL,np.uint32)
        packed=np.full((3,n),p.ALL,np.uint16)
        for d,c,r in zip(DS[:2],counts,ranks,strict=True):
            scores=np.stack([native.roc_tile(x,lo,hi).reshape(-1)for x in r],axis=1)
            alerts=np.insert(c.reshape(n,6),2,0,axis=1)
            levels=p.levels(refs[d],alerts[:,None,:],scores[:,None,:1],scores[:,None,1:])
            raw&=levels[:,0,0]&levels[:,0,3]
            packed&=p.pack(levels,d)[:,:,0]
        k=np.column_stack([ev.masks(refs[DS[-1]]['ap'][i],'gt')(x.ravel())for i,x in enumerate(ap)])
        raw&=k[:,0]
        packed&=p.pack(k[:,None,:],DS[-1])[:,:,0]
        expected=raw.astype(np.uint64)
        for i in range(3):expected|=packed[i].astype(np.uint64)<<(24+12*i)
        for i,x in enumerate(ap):
            flag=np.min(np.abs(x.reshape(n,1)-refs[DS[-1]]['ap'][i]),axis=1)<=EPS
            expected|=flag.astype(np.uint64)<<(60+i)
        np.testing.assert_array_equal(out,expected)

    def test_subcube(self):
        random=np.random.default_rng(886)
        for args in ((8,0,8),(19,4,12),(30,29,30)):
            self.matching(*args,random)

    def test_universe(self):
        self.assertEqual(h.HOST.bit_count(),21)
        self.assertEqual(1<<h.REF.index('AP192'),next(iter(ev.GROUPS.values())))
        self.assertEqual(24,ev.FULL.bit_count())

if __name__=='__main__':
    unittest.main()
