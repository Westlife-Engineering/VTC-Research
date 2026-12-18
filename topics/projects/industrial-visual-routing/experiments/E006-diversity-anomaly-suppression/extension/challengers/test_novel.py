"""CPU checks for the additional fixed 192-row hypotheses and the runners."""
import unittest
import numpy as np
import torch

import features6
from common6 import DS, cohort, digest
from contract6 import unpack
from challenger_plan import PHASES, parts, samples
from nested_reference import check, scale
import novel_routes as nr
import cross_routes


class Operators(unittest.TestCase):
    def test_facility_against_dense(self):
        rng=np.random.default_rng(24)
        for n,k in [(7,7),(16,9),(576,192)]:
            points=rng.normal(size=(n,31)).astype(np.float32)
            points/=np.linalg.norm(points,axis=1,keepdims=True)
            gram=points@points.T
            order,meta=nr.facility(gram,k)
            sim=np.clip(gram.astype(np.float64),0.,1.)
            chosen=[]
            cover=np.zeros(n)
            for _ in range(k):
                gain=np.maximum(sim-cover[:,None],0.).sum(0)
                gain[chosen]=-1
                i=int(np.argmax(gain))
                cover=np.maximum(cover,sim[:,i])
                chosen.append(i)
            np.testing.assert_array_equal(order,chosen)
            self.assertAlmostEqual(meta['objective'],cover.sum(),places=11)

    def test_facility_ties_and_direction(self):
        for gram in (np.zeros((10,10)),np.ones((10,10)),np.eye(10)):
            np.testing.assert_array_equal(nr.facility(gram.astype(np.float32),8)[0],np.arange(8))
        g=np.array([[0,.2,.9],[0,1,.6],[.1,.9,0]],np.float32)
        self.assertEqual(nr.facility(g,2)[0].tolist(),[1,2])

    def test_nested(self):
        check()

    def test_signal_against_pooled(self):
        u=np.random.default_rng(178).random((13,3,576),dtype=np.float32)
        v=np.stack([scale(u[:-1,i]) for i in range(3)])
        maps={f'a2_block{k}':u[-1,i] for i,k in enumerate((8,16,24))}
        x=nr.signal(maps,v)
        w=u.astype(np.float64)
        median=np.median(w[:-1],axis=(0,2),keepdims=True)
        mad=np.median(abs(w[:-1]-median),axis=(0,2),keepdims=True)
        mixed=((w-median)/mad)[:,(0,1,2)].mean(1)
        np.testing.assert_array_equal(x,mixed[-1])

    def test_residual_and_deduction(self):
        rng=np.random.default_rng(765)
        def tensor(rows):
            return features6.normalize(torch.from_numpy(rng.normal(size=(rows,27)).astype(np.float32)))
        x,bank=tensor(576),tensor(80)
        gram=x@x.T
        a0,_,idx=features6.stable_neighbors(x,bank,k=10)
        mid=torch.from_numpy(rng.random(576,dtype=np.float32))
        _,res,count=cross_routes._residual_profile(x,bank,idx,need_sim=True)
        choices,info=nr.combined(gram,a0,res,mid.numpy().astype(np.float64),count)
        configs={a:dict(d='res',a='mid',lam=2,b=b,c=c,strength=s) for a,b,c,s in (
                 ('CA_res','off','base',0.),('CA_rank','fixed','rank',.1))}
        expected,meta=cross_routes.select(x=x,bank=bank,indices=idx,a0=a0,sim=gram,
                                         a16=mid,a24=mid,ref16=mid,specs=configs)
        for a in configs:
            np.testing.assert_array_equal(choices[a],expected[a])
            self.assertEqual(info[a],meta[a])

    def test_end_to_end_selection(self):
        g=torch.Generator().manual_seed(44)
        def raw(n): return torch.randn(2304*n,1280,generator=g).bfloat16()
        bank=features6.normalize(torch.randn(70,608,generator=g))
        merger=torch.randn(576,608,generator=g).bfloat16()
        a0=features6.stable_neighbors(features6.normalize(merger),bank,10)[0]
        x,b=raw(1),features6.normalize(raw(2))
        mid,ref=features6.patch_scores(x,b,True)
        maps={k:mid.numpy() for k in ('a2_block8','a2_block16','a2_block24')}
        maps['a0']=a0.numpy()
        question=torch.randn(576,generator=g).numpy()
        scales=np.array([[0.,1.]]*3)
        orders,anchors,diagnostics,ap=nr.choose(merger,x,bank,b,maps,scales,question)
        self.assertEqual(tuple(orders),nr.ARMS)
        self.assertEqual(tuple(anchors),nr.ANCHORS)
        self.assertEqual(len(digest(diagnostics)),64)
        np.testing.assert_array_equal(unpack(diagnostics['maps']['question']),question)
        np.testing.assert_array_equal(ap,(mid*(.5+.5*ref)).numpy())
        np.testing.assert_array_equal(orders['CA_only'],anchors['AN16'])

    def test_stage_coverage(self):
        actual={}
        for phase,ds in PHASES:
            ids=[]
            for source,cat,mode,first,last,keys in parts(phase,ds):
                job=dict(dataset=source,phase=phase,mode=mode,category=cat,start=first,stop=last,keyset=keys)
                ids.extend((source,r['id']) for r in samples(job))
            self.assertEqual(len(ids),len(set(ids)))
            if phase=='normal':
                self.assertEqual(len(ids),876)
            else:
                q=cohort(ds,phase)[1]
                pilots=actual.get(('smoke',ds),set()) if phase=='dev' else set()
                self.assertFalse(pilots & set(ids))
                self.assertEqual(set(ids)|pilots,{(ds,s['id']) for s in q})
            actual[phase,ds]=set(ids)
        self.assertEqual(sum(map(len,actual.values())),17906)


if __name__=='__main__':
    unittest.main()
