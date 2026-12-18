import unittest
import numpy as np
import torch
import end_paths as ep
import routes


class TestPaths(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        rng=np.random.default_rng(915)
        x=rng.standard_normal((ep.N,48),dtype=np.float32)
        x/=np.linalg.norm(x,axis=1)[:,None]
        cls.g=x@x.T
        cls.d=1.-cls.g
        cls.a=rng.random(ep.N,dtype=np.float32)
        cls.st=routes._trajectory(cls.g,cls.d,cls.a,k=ep.K)[0]
        cls.high=np.zeros(ep.N,np.uint8)
        cls.high[routes._stable_top(cls.a,ep.K)]=1
        cls.limits=ep.local_constraints(cls.g,cls.d,cls.a,cls.st,cls.high)

    def test_integer_constraints_match_every_neighborhood(self):
        div,score,cover,num,floor,strict=self.limits
        for t,i in enumerate(self.st):
            prev=set(self.st[:t].tolist())
            neighbors=[s for s in prev if max(abs(i//24-s//24),abs(i%24-s%24))==1]
            expected=max([np.float32(0)]+[self.a[j]*self.g[j,i] for j in neighbors])
            self.assertEqual(expected,cover[t])
            self.assertEqual(sum(int(self.high[k]) for k in neighbors),num[t])
            distances=self.d[list(prev)].min(axis=0) if t else ep.initial(self.d)
            self.assertEqual(distances[i],div[t])
            self.assertEqual(score[t],self.a[i])
            p=distances+4*self.a
            p[list(prev|{i})]=-np.inf
            self.assertEqual(p.max(),floor[t])
            self.assertEqual(p.argmax()<i,strict[t])

    def test_integer_certificate_replay(self):
        h=ep.local_bound(*self.limits)
        self.assertIsNotNone(h)
        for j in (h,min(ep.MAX_INT,2*h),ep.MAX_INT):
            trial=routes._trajectory(self.g,self.d,self.a,k=ep.K,high=self.high,local_count=j)[0]
            np.testing.assert_array_equal(trial,self.st)
        div,score,cover,count,floor,strict=self.limits
        def ok(q):
            p=div+4*np.maximum(0.,score-np.minimum(1.,count/np.float32(q))*cover)
            return ((p>floor)|((p==floor)&~strict)).all()
        if h>1:
            self.assertFalse(ok(h-1))
        self.assertTrue(ok(h))

    def test_tie_by_order(self):
        make=lambda x:np.array([x],np.float32)
        args=[make(v) for v in (0,1,1,1,3)]
        self.assertEqual(4,ep.local_bound(*args,np.array([False])))
        self.assertEqual(5,ep.local_bound(*args,np.array([True])))
        args[4]=make(4)
        self.assertIsNone(ep.local_bound(*args,np.array([True])))
        args[2]=make(0)
        self.assertEqual(1,ep.local_bound(*args,np.array([False])))

    def test_power_and_zeros(self):
        lo,hi=ep.extremes()
        for v,q in ((min(ep.SHAPE),lo),(max(ep.SHAPE),hi)):
            np.testing.assert_array_equal(routes._progress('power_mean025',v,ep.K),q)
        self.assertAlmostEqual(float(hi[-1]),48.)
        self.assertEqual(float(lo[0]),0.)
        self.assertTrue((routes._progress('power_mean025',0.,ep.K)==.25).all())

    def test_direction_limit(self):
        x=torch.eye(2)
        c=torch.tensor([[3.,-4.],[0.,0.]])
        ideal=ep.use_directions(x,c)
        np.testing.assert_allclose(ideal.numpy(),[[-.6,.8],[0,1]],atol=2.e-7,rtol=0.)
        np.testing.assert_allclose(ep.geom.directions(x,c,max(ep.GAIN)),(1.-ideal@ideal.T).numpy(),
                                   rtol=0.,atol=2.e-7)

    def test_coverage_support(self):
        sim=np.zeros_like(self.g)
        evidence=ep.upper_support(self.g,sim,self.a)
        self.assertEqual(evidence['lost_positive'],evidence['base_positive'])
        self.assertEqual(evidence['raw_positive'],0)
        paths=[]
        for coverage in ep.CLEVELS:
            order,_=ep.cross._trajectory(self.g,self.d,self.a,self.a,lam=4.,c=coverage,residual_sim=sim,
                                      beta=ep.cross._beta_schedule('linear',ep.BETA[-1]))
            paths.append(order)
        np.testing.assert_array_equal(paths[1],self.st)
        np.testing.assert_array_equal(paths[0],paths[2])
        self.assertFalse(np.array_equal(paths[0],self.st))

    def test_rank_nonconstant(self):
        rng=np.random.default_rng(221)
        sim=rng.random(self.g.shape,dtype=np.float32)-np.float32(.25)
        checks=ep.upper_support(self.g,sim,self.a)
        self.assertGreater(checks['lost_positive'],0)
        for b in (0.,ep.BETA[-1]):
            trials=[]
            for c in ('base','rank'):
                val,stats=ep.cross._trajectory(self.g,self.d,self.a,self.a[::-1].copy(),lam=64.,
                                     c=c,residual_sim=sim,beta=ep.cross._beta_schedule('fixed',b))
                trials.append(val)
                self.assertLess(stats['max_step_candidate_mass_error'],1.e-8)
            np.testing.assert_array_equal(*trials)

    def test_all_bounds_on_old_grids(self):
        for levels,prev in ((ep.COUNTS,ep.geom.COUNT),(ep.GAIN,ep.geom.GAIN),(ep.SHAPE,ep.geom.POW)):
            self.assertEqual(list(levels),sorted(set(levels)))
            self.assertTrue(set(prev)<=set(levels))


if __name__=='__main__':
    unittest.main()
