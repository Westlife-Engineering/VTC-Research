"""Independent checks for U22 and the U23 exact conditional counterfactual."""
from itertools import combinations,permutations,product
import unittest
import numpy as np
from decision.sequence import forward,reference,decisions,expected_cost
from decision.counterfactual import exact,distribution,prefixes


class Sequence(unittest.TestCase):
    def test_all_thresholds_disjoint(self):
        z=dict(zip([1,2,3,4],np.asarray(list(product([-3.,-.5,0.,1.,4.],repeat=4))).T))
        pair=(3,4)
        for radii in [(1.5,1.,.5),(0.,0.,0.),(.5,0.,2.)]:
            guards=tuple(zip((1,2,3),radii))
            levels,scores=prefixes(z,pair,guards)
            full=.5*(z[3]+z[4])
            for j,r in reversed(guards):
                full=np.maximum(z[j]-r,np.minimum(z[j]+r,full))
            np.testing.assert_array_equal(reference(z,pair,guards),full)
            tests=np.unique(np.concatenate([full]+[z[j]+sign*r for j,r in guards for sign in (-1,1)]))
            for t in tests:
                expected=np.ones_like(full,bool)
                observed=[]
                def read(j,mask):
                    nonlocal expected
                    np.testing.assert_array_equal(mask,expected)
                    if mask.any():
                        observed.append(j)
                    if j<4:
                        r=radii[j-1]
                        expected=expected&(z[j]-r<=t)&(z[j]+r>t)
                    return z[j][mask]
                answer,depth,count=forward(read,np.full(full.shape,t),pair,guards,full.shape)
                np.testing.assert_array_equal(answer,full>t)
                np.testing.assert_array_equal(depth,count)
                np.testing.assert_array_equal(levels[depth-1],depth)
                self.assertEqual(observed,list(range(1,depth.max()+1)))
                self.assertFalse(np.any((scores>t)!=(full[:,None]>t),where=levels>=depth[:,None]))

    def test_cost(self):
        ix=np.arange(20)
        z={j:np.random.default_rng(j).integers(-3,4,size=len(ix)).astype(float) for j in (1,2,3,4)}
        neg=ix[:17]
        for pair,guards in [((3,4),((1,1.),(2,.5),(3,.5))),((3,4),((3,0.),)),((1,1),()),((3,4),())]:
            score=reference(z,pair,guards)
            for rows,leave in [(neg,True),(ix[17:],False)]:
                a,b=expected_cost(z,score,pair,guards,rows,neg,leave)
                for i,u,v in zip(rows,a,b,strict=True):
                    cuts=np.array([score[list(s)].max() for s in combinations(neg[neg!=i],14)])
                    pred,d,c=decisions({k:x[i:i+1] for k,x in z.items()},cuts,pair,guards)
                    np.testing.assert_array_equal(pred,score[i]>cuts)
                    self.assertAlmostEqual(u,d.mean(),places=11)
                    self.assertAlmostEqual(v,c.mean(),places=11)

    def test_assignments(self):
        rng=np.random.default_rng(17)
        for normal,dev in [([0,1,1,2,2],[0,0,1,2]),([0,0,0,0],[1,1,1,2]),([2,2,0,0],[2,0,1,0])]:
            scores=rng.integers(-2,3,size=(len(normal),3))
            sample=rng.integers(-2,4,size=(len(dev),3))
            t,w=distribution(scores,np.bincount(normal,minlength=3))
            cuts=[scores[np.arange(len(normal)),list(idx)].max() for idx in set(permutations(normal))]
            truth,freq=np.unique(cuts,return_counts=True)
            np.testing.assert_array_equal(t,truth)
            np.testing.assert_array_equal(w,freq)
            result=exact(sample,np.bincount(dev,minlength=3),t,w)
            brute=np.stack([sample[np.arange(len(dev)),list(idx)]>x for x in cuts for idx in set(permutations(dev))])
            np.testing.assert_allclose(result,brute.mean(0),rtol=0,atol=1.e-12)


if __name__=="__main__":
    unittest.main()
