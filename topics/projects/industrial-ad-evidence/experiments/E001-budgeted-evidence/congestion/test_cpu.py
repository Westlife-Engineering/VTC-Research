import unittest
import numpy as np
from flow.simulate import fifo
from congestion.schedule import eligible,accept,causal,match,baseline,LOW,BASE
from congestion.direction import choose


class Queue(unittest.TestCase):
    def test_edges(self):
        x=np.array([-1.5,-1.,0.,1.,1.5,2.])
        np.testing.assert_array_equal(eligible(x,0.),[0,1,1,1,1,0])
        self.assertTrue(accept(26.,50.))
        self.assertFalse(accept(np.nextafter(26.,30.),50.))

    def test_prefix(self):
        a=np.array([[24.,24.,24.,24.,24.,24.]])
        b=np.full_like(a,6.)
        m=np.ones_like(a,bool)
        select,wait=causal(a,b,m,14.,50.)
        np.testing.assert_array_equal(select,[[1,1,1,0,1,0]])
        np.testing.assert_array_equal(wait,[[0,10,20,30,22,32]])
        # An unknown service time on this item must not change its own action.
        for i in range(a.size):
            z=a.copy()
            z[:,i:]=50.
            change=causal(z,b,m,14.,50.)[0]
            np.testing.assert_array_equal(select[:,:i+1],change[:,:i+1])

    def test_sufficient_condition(self):
        rnd=np.random.default_rng(3420)
        shape=(40,120)
        need=rnd.random(shape)>.2
        low=rnd.uniform(1.,14.,shape)
        high=np.where(need,rnd.uniform(15.,24.,shape),low)
        chosen,waits=causal(high,low,need,14.,50.)
        actual=np.where(chosen,high,low)
        direct,response=fifo(actual,np.full(shape[0],14.))
        np.testing.assert_allclose(waits,direct,atol=1.e-7)
        self.assertTrue(np.all(response<=50.+1.e-9))
        bad=np.array([[24.,24.,20.,24.05]])
        fallback=np.full_like(bad,6.)
        calls,queue=causal(bad,fallback,np.ones_like(bad,bool),14.,50.)
        self.assertTrue(calls.all())
        self.assertGreater((bad+queue).max(),50.)

    def test_matched(self):
        p=np.array([[0,0,0,1,1,0]])
        need=np.array([[1,1,1,1,0,1]],bool)
        ref=baseline("alternate",np.where(need,0.,2.),np.zeros_like(p),p)
        np.testing.assert_array_equal(ref,[[1,0,1,1,0,0]])
        shuffled=match(ref,need,p,np.array([[5.,6.,2.,3.,1.,2.]]))
        np.testing.assert_array_equal(shuffled,[[0,0,1,1,0,1]])

    def test_strip(self):
        # At W=18 still admissible, at W=26 only an eligible direction gets a read.
        high=np.array([[23.,23.,22.,23.]])
        low=np.full_like(high,6.)
        yes=np.ones_like(high,bool)
        flags=np.array([[0,0,0,1]],bool)
        out=choose({BASE+".ms":high,LOW+".ms":low,"first":flags,"required":yes},
                   np.zeros_like(high),23.)
        self.assertTrue(np.all(out[:,:,:3]))
        np.testing.assert_array_equal(out[:,0,3],[1,1,0,1,0,1])

    def test_offline_spacing(self):
        from congestion.smooth import slots
        rng=np.random.default_rng(1313)
        need=rng.random((20,53))>.4
        product=rng.integers(6,size=need.shape)
        for ref in (np.zeros_like(need),need,need&(rng.random(need.shape)<.5)):
            result=slots(ref,need,product)
            self.assertTrue(np.all(~result|need))
            for p in range(6):
                self.assertTrue(np.all((result&(product==p)).sum(2)==(ref&(product==p)).sum(1)))

    def test_prearrival_policy(self):
        from congestion.switch import assign
        full=np.array([[24.,24.,24.,20.,24.]])
        cheap=np.full_like(full,10.)
        choice,wait=assign(full,cheap,14.)
        np.testing.assert_array_equal(choice,[[0,0,0,1,0]])
        np.testing.assert_array_equal(wait,[[0,10,20,30,26]])
