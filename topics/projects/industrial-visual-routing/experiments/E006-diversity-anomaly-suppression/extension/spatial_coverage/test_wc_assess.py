"""Numerical controls for P19 using only CPU data."""
from itertools import product
import unittest

import numpy as np

from extension.spatial_coverage.wc_routes import CELLS, D, A, WEIGHT, SUPPRESSION
from extension.spatial_coverage.wc_effects import GRID, comparisons, contrasts, REFERENCES, axes
from extension.spatial_coverage import wc_assess as w


def blocks():
    q=[dict(id='a'),dict(id='b')]
    start=np.arange(2*len(w.ALL),dtype=float).reshape(2,-1)
    return [(q,np.column_stack([start,np.full((2,len(names)-len(w.ALL)),k+1.)]))
            for k,names in enumerate((w.static.ARMS,w.site_plan.SCORED,w.plan.columns('cal')))]


class Assessment(unittest.TestCase):
    def test_coverage(self):
        c=comparisons()
        self.assertEqual(sum(map(len,c.values())),869)
        self.assertEqual(len(c),23)
        for ref in REFERENCES:
            self.assertEqual(c[ref],[(a,ref) for a in w.NEW if a!=ref])
        for edges in c.values():
            self.assertEqual(len(edges),len(set(edges)))
            self.assertTrue(all(a!=b and a in w.ARMS and b in w.ARMS for a,b in edges))
        self.assertEqual({k:len(v) for k,v in axes().items()},dict(on=32,beta=16,local=16,
            D=20,A=20,lambda_detail=10,weight=6,weight_size=4,variance=5,space_at_four=2,
            **{'lambda':20}))

    def test_full_rank(self):
        coeff=np.zeros((40,40))
        coeff[0]=1/40
        self.assertEqual(len(dict(contrasts())),39)
        for i,(_,terms) in enumerate(contrasts(),1):
            for a,weight in terms:
                coeff[i,GRID.index(a)]+=weight
            self.assertAlmostEqual(coeff[i].clip(min=0).sum(),1.)
            self.assertAlmostEqual(coeff[i].clip(max=0).sum(),-1.)
        corr=coeff@coeff.T
        np.testing.assert_allclose(corr,np.diag(corr.diagonal()),rtol=0,atol=1.e-14)
        self.assertEqual(np.linalg.matrix_rank(coeff),40)
        y=np.random.default_rng(712).normal(size=40)
        np.testing.assert_allclose(coeff.T@((coeff@y)/corr.diagonal()),y,rtol=0,atol=1.e-14)

    def test_signs(self):
        scores={}
        for (d,a,l,b,n),arm in CELLS.items():
            scores[arm]=(d==D[1])+2*(a==A[1])+3*(l==WEIGHT[1])+4*(b>0)+6*(b==4.)+8*n
        expected={'D':1.,'A':2.,'lambda':3.,'on':11.,'beta':6.,'local':8.}
        for name,terms in contrasts():
            self.assertAlmostEqual(sum(scores[a]*v for a,v in terms),expected.get(name,0.))

    def test_high_order(self):
        weights=dict(dict(contrasts())['D*A*lambda*beta*local'])
        for d,a,l,(b,n) in product(D,A,WEIGHT,SUPPRESSION):
            sign=(-1)**sum((d==D[0],a==A[0],l==WEIGHT[0],b==.25,not n))
            self.assertEqual(weights.get(CELLS[d,a,l,b,n],0.),sign/16 if b else 0.)

    def test_join(self):
        q,x=w.join(*blocks())
        self.assertEqual(x.shape,(2,347))
        self.assertEqual(q[0]['id'],'a')
        self.assertTrue((x[:,len(w.ALL):231]==1).all())
        self.assertTrue((x[:,231:287]==2).all())
        self.assertTrue((x[:,287:]==3).all())

    def test_bad_join(self):
        for i in (1,2):
            vals=blocks()
            vals[i][1][0,1]+=1.e-8
            with self.assertRaises(ValueError):
                w.join(*vals)
            vals=blocks()
            vals[i]=(vals[i][0][::-1],vals[i][1])
            with self.assertRaises(ValueError):
                w.join(*vals)
            vals=blocks()
            vals[i][1][0,-1]=np.nan
            with self.assertRaises(ValueError):
                w.join(*vals)

    def test_transfers_and_effects(self):
        q=[dict(category='x',gold=i<2,micro=i==0,texture='high') for i in range(4)]
        scores=np.zeros((4,len(w.ARMS)))
        scores[[0,2,3],w.ARMS.index('WC01')]=1.
        scores[[1,2],w.ARMS.index('AP192')]=1.
        r=list(w.transfers('VisA',q,scores,{'x':{a:0. for a in w.ARMS}}))
        row=next(t for t in r if t['group']=='AP192' and t['arm']=='WC01')
        self.assertEqual((row['tp_plus'],row['tp_minus'],row['micro_tp_plus'],row['fp_plus'],
                          row['fp_both'],row['high_texture_fp_plus']),(1,1,1,1,1,1))
        x={k:np.zeros((4,len(w.ARMS))) for k in w.rs.METRICS}
        for k,sel in (('tp',[0,1]),('micro_tp',[0]),('fp',[2,3])):
            x[k][:]=scores[sel].sum(axis=0)
        data=dict(quality=[dict(arm=a,**{k:v[0,i] for k,v in x.items()}) for i,a in enumerate(w.ARMS)],
                  transfers=r,paired=list(w.rs.comparisons('VisA',w.ARMS,x,comparisons())),
                  interactions=list(w.rs.higher_order('VisA',w.ARMS,x,contrasts(),'coverage_grid')))
        w.inspect(data)
        data['paired'][0]['delta']+=1
        with self.assertRaises(ValueError):
            w.inspect(data)


if __name__=='__main__':
    unittest.main()
