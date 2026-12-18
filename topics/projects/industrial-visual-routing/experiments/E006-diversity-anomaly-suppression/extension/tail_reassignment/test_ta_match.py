import unittest
import numpy as np
import ta_match as m


class MatchedReplay(unittest.TestCase):
    def test_seed_identity(self):
        import random
        seed = np.random.SeedSequence(42,spawn_key=(1855,1,0))
        old = random.Random(seed.generate_state(4).astype('<u4').tobytes()).random()
        samples = [m.ref_rng('CQ01855',m.DS[1],'cal',v).random() for v in m.LEVELS]
        self.assertEqual(samples[0],old)
        self.assertEqual(len(set(samples)),6)

    def test_risk_gap(self):
        masks = np.array([[1,0,1,0],[0,1,1,0]],bool)
        allowed = np.array([1,1,1,0],bool)
        possible = np.array([1,1,0,0],bool)
        data = m.route_summary(masks,allowed,np.array([1.,3.,5.,10.]),possible)
        np.testing.assert_array_equal(data['gap'],[0.,3.])
        np.testing.assert_array_equal(data['changed'],[0,2])
        np.testing.assert_array_equal(data['abs_gap_shift'],[0.,3.])

    def test_identity(self):
        ix,names = m.indices()
        self.assertEqual(ix.shape,(512,4))
        self.assertEqual([names[j] for j in ix[211]],['W211','Bm211','G','Lambda211'])
        self.assertEqual(len(names),len(m.REF)+1+512*3)

    def test_joint_requires_same_draw(self):
        flags = np.ones((512,4,6),bool)
        flags[131:,0,5] = False
        out = np.zeros((512,4,4),bool)
        out[130:200,0,0] = True
        r = list(m.counts(dict(case='x'),4,'joint',flags,out))[0]
        self.assertEqual((r['full_signed'],r['full'],r['gain'],r['full_gain']),(1,130,70,1))

    def test_all_assigned(self):
        h=np.array([True,True,False])
        masks = h[None,:].repeat(2,axis=0)
        data = m.route_summary(masks,h,np.arange(3.),np.zeros_like(h))
        np.testing.assert_array_equal(data['abs_gap_shift'],[0.,0.])
        self.assertTrue(np.isfinite(data['back_mean']).all())


if __name__=='__main__':
    unittest.main()
