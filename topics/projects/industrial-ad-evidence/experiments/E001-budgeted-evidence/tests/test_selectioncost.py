"""D75 numerical checks on small, fully enumerable fixtures."""
import itertools
import unittest
import numpy as np
from selectioncost.panel import aggregate,choose,partition,study
from selectioncost.redraw import expected,evaluate,shapley
from selectioncost.expand import policies,pick
from selectioncost.covary import breakdown,permutation


class Selection(unittest.TestCase):
    def test_winners(self):
        x=np.array([[[30,2],[31,3],[31,8]],[[10,3],[15,2],[10,5]]],float)
        y=x[::-1]
        a=choose(x)
        np.testing.assert_array_equal(a,[[0,.5,.5],[0,1,0]])
        np.testing.assert_array_equal(choose(x,True),[[1,0,0],[0,1,0]])
        d=study(x,y,a,np.array([0,1,2]))
        np.testing.assert_array_equal(d["verified"],[2.5,1])
        np.testing.assert_array_equal(d["regret"],[2.5,0])
        np.testing.assert_array_equal(d["tie"],[.5,0])

    def test_rates(self):
        den=np.array([[10,3],[20,5],[50,2]])
        obs=np.array([[[[2,0]],[[8,2]],[[5,1]]]])
        sel,hold=partition(3,2)
        y=aggregate(obs,den,sel)
        self.assertAlmostEqual(y[0,0,0,0],100/3)
        self.assertAlmostEqual(aggregate(obs,den,sel,True)[0,0,0,0],30.)
        self.assertAlmostEqual(aggregate(obs,den,hold)[0,0,0,0],10.)
        np.testing.assert_array_equal(pick(obs,den,np.ones((1,1)),sel),y)
        self.assertEqual(policies(8,4,3).shape,(35,8))
        self.assertEqual(policies(8,4,3)[:,4].sum(),0)

    def test_common_donors(self):
        rng=np.random.default_rng(7502)
        x=rng.integers(0,5,(3,4,7))
        query=rng.integers(0,5,(3,4,6,2))
        levels=(query[:,:,None]>x[:,:,:,None,None]).sum(3)
        draws=np.asarray(list(itertools.combinations(range(7),4)))
        common=np.repeat(draws[:,None,:],3,axis=1)
        sample=evaluate(x,levels,common)
        for j,d in enumerate(draws):
            threshold=np.sort(x[:,:,d],axis=2)[:,:,-2]
            np.testing.assert_array_equal(sample[j],(query>threshold[:,:,None,None]).sum(2))
        np.testing.assert_allclose(sample.mean(0),expected(x,levels,4,2),rtol=0,atol=1.e-12)

    def test_interaction(self):
        v=[np.array([10-(i&1)-2*((i>>1)&1)-4*((i>>2)&1)-6*(i==7)],float) for i in range(8)]
        np.testing.assert_allclose(shapley(v)[:,0],[3,4,6])
        rng=np.random.default_rng(7301)
        obs=rng.normal(size=(3,2,4))
        votes=rng.dirichlet(np.ones(4),size=(3,2))
        by=breakdown(votes,obs)
        values=permutation(votes,obs)
        for i,p in enumerate(itertools.permutations(range(3))):
            self.assertAlmostEqual(values[i],(votes*obs[list(p)]).sum()/6)
        self.assertAlmostEqual(values.mean(),by["mix"]+by["bank"])
        both=[(votes*obs[list(p)][:,list(q)]).sum()/6 for p in itertools.permutations(range(3))
              for q in itertools.permutations(range(2))]
        self.assertAlmostEqual(np.mean(both),by["mix"])


if __name__=="__main__":
    import os
    from common import save
    result=unittest.main(exit=False).result
    assert result.wasSuccessful()
    if "IED_OUT" in os.environ:
        save("summary.json",dict(tests=result.testsRun,ok=True))
