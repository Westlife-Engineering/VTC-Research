import unittest
import numpy as np
import cp_masks as m


class ExactRoute(unittest.TestCase):
    def test_support_and_ties(self):
        for n in (1,7,8,9,31,65,2001):
            q=np.arange(n)%5
            for h in (np.ones(n,bool),np.arange(n)%3==0):
                z,t,k=m.packed(h,q)
                straight=h[None,:]&(q>=z[:,None])
                full=np.stack((straight,h[None,:]&~straight))
                np.testing.assert_array_equal(k,full.sum(-1))
                np.testing.assert_array_equal(t,np.packbits(full,axis=-1,bitorder='little'))

    def test_complements(self):
        rng=np.random.default_rng(42)
        for n in (15,16,17,16399):
            b=rng.random((12,n))<.35
            b=np.concatenate((b,b,~b))
            u,v=m.normalize(np.packbits(b,axis=-1,bitorder='little'),n)
            ids,_=m.identify(u,v)
            np.testing.assert_array_equal(ids[:12],ids[12:24])
            np.testing.assert_array_equal(ids[:12]^1,ids[24:])
            self.assertEqual(len(set(ids)),len(np.unique(b,axis=0)))

    def test_swap(self):
        masks=np.arange(len(m.PAIRS),dtype=np.int32)
        np.testing.assert_array_equal(m.route(m.LEFT,masks),m.route(m.REVERSE,masks^1))
        self.assertTrue(np.all(m.route(m.LEFT,masks)!=m.route(m.REVERSE,masks)))


if __name__=='__main__':
    unittest.main()
